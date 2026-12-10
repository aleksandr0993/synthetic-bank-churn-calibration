package main

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

func testService(t *testing.T) *Service { return newService(testModel(t), 4, 4, time.Second) }

func request(s *Service, method, path, body string) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	s.routes().ServeHTTP(w, httptest.NewRequest(method, path, strings.NewReader(body)))
	return w
}

func TestHTTPContracts(t *testing.T) {
	s := testService(t)
	cases := []struct {
		method, path, body string
		code               int
	}{
		{"GET", "/health", "", 200},
		{"POST", "/predict", `{}`, 200},
		{"POST", "/predict", `{"monthly_fee":null,"plan":"unseen"}`, 200},
		{"POST", "/predict/batch", `{"records":[{},{"plan":"premium"}]}`, 200},
		{"POST", "/predict", `null`, 400},
		{"POST", "/predict", `{"extra":1}`, 400},
		{"POST", "/predict", `{"monthly_fee":"invalid"}`, 400},
		{"POST", "/predict", `{} {}`, 400},
		{"POST", "/predict/batch", `{"records":[]}`, 400},
		{"POST", "/predict/batch", `{"records":[null]}`, 400},
		{"POST", "/predict/batch", `{"records":[` + strings.Repeat("{},", 512) + `{}]}`, 400},
		{"POST", "/predict", `{"plan":"` + strings.Repeat("x", maxBody) + `"}`, 413},
		{"GET", "/predict", "", 405},
	}
	for i, c := range cases {
		w := request(s, c.method, c.path, c.body)
		if w.Code != c.code {
			t.Fatalf("case %d: expected %d, got %d (%s)", i, c.code, w.Code, w.Body.String())
		}
	}
	if s.stats.requests.Load() != 12 || s.stats.predictions.Load() != 4 || s.stats.errors.Load() != 9 {
		t.Fatalf("unexpected counts requests=%d predictions=%d errors=%d", s.stats.requests.Load(), s.stats.predictions.Load(), s.stats.errors.Load())
	}
	w := request(s, "GET", "/metrics", "")
	if w.Code != 200 || !strings.Contains(w.Body.String(), "request_latency_cumulative_buckets_us") {
		t.Fatal(w.Body.String())
	}
}

func TestDeadlineAndOverload(t *testing.T) {
	s := newService(testModel(t), 1, 1, time.Millisecond)
	// Hold the sole global inference slot so a new request must time out.
	s.slots <- struct{}{}
	w := request(s, "POST", "/predict", `{}`)
	<-s.slots
	if w.Code != 504 {
		t.Fatalf("deadline: %d", w.Code)
	}
	s.requests <- struct{}{}
	w = request(s, "POST", "/predict", `{}`)
	<-s.requests
	if w.Code != 429 || s.stats.rejections.Load() != 1 {
		t.Fatalf("overload: %d", w.Code)
	}
}

func TestOrderAndConcurrentSafety(t *testing.T) {
	s := testService(t)
	plan := "plus"
	records := []Record{{}, {Plan: &plan}, {}, {}}
	expected, err := s.predict(context.Background(), records)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, err := s.predict(context.Background(), records)
			if err != nil {
				t.Error(err)
				return
			}
			if len(got) != len(expected) {
				t.Error("length")
				return
			}
			for i := range got {
				if got[i] != expected[i] {
					t.Error("prediction order changed")
				}
			}
		}()
	}
	wg.Wait()
}
func TestSingleBatchAgreement(t *testing.T) {
	s := testService(t)
	one := request(s, "POST", "/predict", `{"monthly_fee":50}`)
	two := request(s, "POST", "/predict/batch", `{"records":[{"monthly_fee":50},{}]}`)
	var a struct {
		Probability float64 `json:"probability"`
	}
	var b struct {
		Probabilities []float64 `json:"probabilities"`
	}
	if json.Unmarshal(one.Body.Bytes(), &a) != nil || json.Unmarshal(two.Body.Bytes(), &b) != nil || len(b.Probabilities) != 2 || a.Probability != b.Probabilities[0] {
		t.Fatal("inconsistent result")
	}
}
