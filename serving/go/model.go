package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
)

const (
	modelID    = "sber-mbd-mini-inactivity-platt-v1"
	modelLimit = 1 << 20
)

var orderedFeatures = []string{"count_m3", "count_m2", "count_m1", "active_days", "recency_days", "types"}

type Record struct {
	CountM3     *float64 `json:"count_m3"`
	CountM2     *float64 `json:"count_m2"`
	CountM1     *float64 `json:"count_m1"`
	ActiveDays  *float64 `json:"active_days"`
	RecencyDays *float64 `json:"recency_days"`
	Types       *float64 `json:"types"`
}

// fittedVector rejects absent elements instead of silently coercing null to zero.
type fittedVector []float64

func (v *fittedVector) UnmarshalJSON(data []byte) error {
	var raw []*float64
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	values := make(fittedVector, len(raw))
	for i, value := range raw {
		if value == nil {
			return fmt.Errorf("missing fitted numeric element at index %d", i)
		}
		values[i] = *value
	}
	*v = values
	return nil
}

type Model struct {
	Version     int          `json:"schema_version"`
	ID          string       `json:"model_id"`
	Source      string       `json:"source"`
	Revision    string       `json:"revision"`
	License     string       `json:"license"`
	Target      string       `json:"target"`
	Features    []string     `json:"features"`
	Transform   string       `json:"transform"`
	Mean        fittedVector `json:"scaler_mean"`
	Scale       fittedVector `json:"scaler_scale"`
	Weights     fittedVector `json:"logistic_weights"`
	Bias        *float64     `json:"logistic_bias"`
	PlattWeight *float64     `json:"platt_weight"`
	PlattBias   *float64     `json:"platt_bias"`
}

func loadModel(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > modelLimit {
		return nil, fmt.Errorf("expected a regular model artifact of at most 1 MiB")
	}
	var m Model
	dec := json.NewDecoder(io.LimitReader(f, modelLimit+1))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&m); err != nil {
		return nil, err
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return nil, fmt.Errorf("unexpected trailing model data")
	}
	if err := m.validate(); err != nil {
		return nil, err
	}
	return &m, nil
}

func finite(v float64) bool { return !math.IsNaN(v) && !math.IsInf(v, 0) }

func (m *Model) validate() error {
	if m.Version != 2 || m.ID != modelID || !slices.Equal(m.Features, orderedFeatures) ||
		m.Transform != "log1p_then_standard_scale" ||
		m.Source != "https://huggingface.co/datasets/ai-lab/MBD-mini" ||
		m.Revision != "4b0d5b4c0b014e02af6c2e6b7b27851e6fb0d5c3" ||
		m.License != "CC BY 4.0" ||
		m.Target != "no observed transactions in next three calendar months, not account closure" {
		return fmt.Errorf("unsupported Sber model schema, feature order, or provenance")
	}
	for _, values := range []fittedVector{m.Mean, m.Scale, m.Weights} {
		if len(values) != len(orderedFeatures) {
			return fmt.Errorf("incorrect fitted vector dimension")
		}
		for _, v := range values {
			if !finite(v) {
				return fmt.Errorf("non-finite fitted parameter")
			}
		}
	}
	for _, v := range m.Scale {
		if v <= 0 {
			return fmt.Errorf("non-positive scaler parameter")
		}
	}
	for _, v := range []*float64{m.Bias, m.PlattWeight, m.PlattBias} {
		if v == nil || !finite(*v) {
			return fmt.Errorf("missing or non-finite scalar parameter")
		}
	}
	return nil
}

func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1 + e)
}

func (m *Model) predict(r Record) (float64, error) {
	raw := []*float64{r.CountM3, r.CountM2, r.CountM1, r.ActiveDays, r.RecencyDays, r.Types}
	logit := *m.Bias
	for j, value := range raw {
		// All six inputs are observed counts or days, before log1p scaling.
		if value == nil || !finite(*value) || *value < 0 || *value > (1<<53)-1 || math.Trunc(*value) != *value {
			return 0, fmt.Errorf("invalid nonnegative integer for %s", orderedFeatures[j])
		}
		z := (math.Log1p(*value) - m.Mean[j]) / m.Scale[j]
		logit += z * m.Weights[j]
	}
	calibrated := *m.PlattWeight*logit + *m.PlattBias
	if !finite(calibrated) {
		return 0, fmt.Errorf("input exceeds supported numerical range")
	}
	return sigmoid(calibrated), nil
}
