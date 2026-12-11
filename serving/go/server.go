package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"sync"
	"sync/atomic"
	"time"
)

const maxBatch = 512
const maxBody = 1 << 20

type Stats struct {
	requests      atomic.Uint64
	errors        atomic.Uint64
	predictions   atomic.Uint64
	rejections    atomic.Uint64
	latencyMicros atomic.Uint64
	buckets       [7]atomic.Uint64
}

var latencyBounds = []uint64{100, 500, 1000, 5000, 10000, 50000}

func (s *Stats) observe(status int, elapsed time.Duration) {
	micros := uint64(elapsed.Microseconds())
	s.requests.Add(1)
	if status >= 400 {
		s.errors.Add(1)
	}
	if status == http.StatusTooManyRequests {
		s.rejections.Add(1)
	}
	s.latencyMicros.Add(micros)
	for i, bound := range latencyBounds {
		if micros <= bound {
			s.buckets[i].Add(1)
		}
	}
	s.buckets[len(latencyBounds)].Add(1)
}

type Service struct {
	model    *Model
	workers  int
	slots    chan struct{}
	requests chan struct{}
	timeout  time.Duration
	stats    Stats
}

func newService(model *Model, workers, inflight int, timeout time.Duration) *Service {
	return &Service{model: model, workers: workers, slots: make(chan struct{}, workers),
		requests: make(chan struct{}, inflight), timeout: timeout}
}

func response(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

func failure(w http.ResponseWriter, status int, message string) {
	response(w, status, map[string]string{"error": message})
}

func decode(w http.ResponseWriter, r *http.Request, value any) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxBody)
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(value); err != nil {
		return err
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return fmt.Errorf("expected one JSON value")
	}
	return nil
}

func decodeError(w http.ResponseWriter, err error) int {
	var tooLarge *http.MaxBytesError
	if errors.As(err, &tooLarge) {
		failure(w, 413, "JSON body too large")
		return 413
	}
	failure(w, 400, "invalid JSON input")
	return 400
}

func (s *Service) predict(ctx context.Context, records []Record) ([]float64, error) {
	probs := make([]float64, len(records))
	// A fixed number of workers per request and a shared semaphore bound
	// active inference work across all HTTP requests, including batches.
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var next atomic.Uint64
	var wg sync.WaitGroup
	var once sync.Once
	var firstErr error
	for i := 0; i < min(s.workers, len(records)); i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				index := int(next.Add(1) - 1)
				if index >= len(records) {
					return
				}
				if ctx.Err() != nil {
					return
				}
				select {
				case s.slots <- struct{}{}:
				case <-ctx.Done():
					return
				}
				p, err := s.model.predict(records[index])
				<-s.slots
				if err != nil {
					once.Do(func() { firstErr = err; cancel() })
					return
				}
				probs[index] = p
			}
		}()
	}
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return probs, nil
}

func (s *Service) handler(batch bool) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		status := 200
		defer func() { s.stats.observe(status, time.Since(start)) }()
		if r.Method != http.MethodPost {
			w.Header().Set("Allow", http.MethodPost)
			status = 405
			failure(w, status, "POST required")
			return
		}
		select {
		case s.requests <- struct{}{}:
			defer func() { <-s.requests }()
		default:
			status = 429
			failure(w, status, "too many in-flight requests")
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), s.timeout)
		defer cancel()
		var records []Record
		if batch {
			var payload struct {
				Records []*Record `json:"records"`
			}
			if err := decode(w, r, &payload); err != nil {
				status = decodeError(w, err)
				return
			}
			if len(payload.Records) < 1 || len(payload.Records) > maxBatch {
				status = 400
				failure(w, status, "records must contain 1 to 512 items")
				return
			}
			for _, row := range payload.Records {
				if row == nil {
					status = 400
					failure(w, status, "each record must be a JSON object")
					return
				}
				records = append(records, *row)
			}
		} else {
			var row *Record
			if err := decode(w, r, &row); err != nil {
				status = decodeError(w, err)
				return
			}
			if row == nil {
				status = 400
				failure(w, status, "record must be a JSON object")
				return
			}
			records = []Record{*row}
		}
		probs, err := s.predict(ctx, records)
		if err != nil {
			if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
				status = 504
				failure(w, status, "inference deadline exceeded")
			} else {
				status = 400
				failure(w, status, "input exceeds supported numerical range")
			}
			return
		}
		s.stats.predictions.Add(uint64(len(probs)))
		if batch {
			response(w, status, map[string]any{"model_id": s.model.ID, "probabilities": probs})
		} else {
			response(w, status, map[string]any{"model_id": s.model.ID, "probability": probs[0]})
		}
	}
}

func (s *Service) routes() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("/predict", s.handler(false))
	mux.HandleFunc("/predict/batch", s.handler(true))
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		response(w, 200, map[string]any{"status": "ok", "model_id": s.model.ID})
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, _ *http.Request) {
		h := map[string]uint64{}
		for i, bound := range latencyBounds {
			h[fmt.Sprint(bound)] = s.stats.buckets[i].Load()
		}
		h["+Inf"] = s.stats.buckets[len(latencyBounds)].Load()
		response(w, 200, map[string]any{"requests": s.stats.requests.Load(), "errors": s.stats.errors.Load(),
			"predictions": s.stats.predictions.Load(), "rejections": s.stats.rejections.Load(),
			"request_latency_sum_us": s.stats.latencyMicros.Load(), "request_latency_cumulative_buckets_us": h})
	})
	return mux
}
