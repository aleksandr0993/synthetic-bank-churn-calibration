package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
)

type Record struct {
	MonthsActive *float64 `json:"months_active"`
	MonthlyFee   *float64 `json:"monthly_fee"`
	ServiceCalls *float64 `json:"service_calls"`
	UsageChange  *float64 `json:"usage_change"`
	Plan         *string  `json:"plan"`
	RegionGroup  *string  `json:"region_group"`
}

// fittedVector rejects absent numeric elements instead of silently interpreting
// JSON null as a fitted zero. Shape and finite-value checks remain in validate.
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

type Fold struct {
	Median       fittedVector `json:"numeric_median"`
	Mean         fittedVector `json:"numeric_mean"`
	Scale        fittedVector `json:"numeric_scale"`
	Mode         []string     `json:"category_mode"`
	Categories   [][]string   `json:"categories"`
	Coefficients fittedVector `json:"coefficients"`
	Intercept    *float64     `json:"intercept"`
	A            *float64     `json:"sigmoid_a"`
	B            *float64     `json:"sigmoid_b"`
}

type Model struct {
	Version     int      `json:"schema_version"`
	ID          string   `json:"model_id"`
	Sklearn     string   `json:"sklearn_version"`
	Seed        int      `json:"seed"`
	Numeric     []string `json:"numeric_features"`
	Categorical []string `json:"categorical_features"`
	Folds       []Fold   `json:"folds"`
}

func loadModel(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var m Model
	dec := json.NewDecoder(io.LimitReader(f, 1<<20))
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
	if m.Version != 1 || m.ID != "synthetic-churn-sigmoid-v1" || len(m.Folds) != 5 ||
		!slices.Equal(m.Numeric, []string{"months_active", "monthly_fee", "service_calls", "usage_change"}) ||
		!slices.Equal(m.Categorical, []string{"plan", "region_group"}) {
		return fmt.Errorf("unsupported model schema, feature order or fold count")
	}
	for i, f := range m.Folds {
		bad := func() error { return fmt.Errorf("invalid fold %d", i) }
		if len(f.Median) != 4 || len(f.Mean) != 4 || len(f.Scale) != 4 || len(f.Mode) != 2 || len(f.Categories) != 2 {
			return bad()
		}
		width := 4
		for j, categories := range f.Categories {
			seen := make(map[string]bool)
			if len(categories) == 0 || !slices.Contains(categories, f.Mode[j]) {
				return bad()
			}
			for _, c := range categories {
				if seen[c] {
					return bad()
				}
				seen[c] = true
			}
			width += len(categories)
		}
		// A missing or null scalar is not equivalent to the valid value zero.
		// Validate presence before dereferencing fitted model parameters.
		if len(f.Coefficients) != width || f.Intercept == nil || f.A == nil || f.B == nil ||
			!finite(*f.Intercept) || !finite(*f.A) || !finite(*f.B) {
			return bad()
		}
		for _, vals := range []fittedVector{f.Median, f.Mean, f.Scale, f.Coefficients} {
			for _, v := range vals {
				if !finite(v) {
					return bad()
				}
			}
		}
		for _, x := range f.Scale {
			if x <= 0 {
				return bad()
			}
		}
	}
	return nil
}

// stable sigmoid preserves correctness for extreme logits without overflowing exp.
func sigmoid(x float64) float64 {
	if x >= 0 {
		return 1 / (1 + math.Exp(-x))
	}
	e := math.Exp(x)
	return e / (1 + e)
}

func (m *Model) predict(r Record) (float64, error) {
	numeric := []*float64{r.MonthsActive, r.MonthlyFee, r.ServiceCalls, r.UsageChange}
	categorical := []*string{r.Plan, r.RegionGroup}
	result := 0.0
	for _, f := range m.Folds {
		logit := *f.Intercept
		for j, value := range numeric {
			x := f.Median[j]
			if value != nil {
				x = *value
			}
			logit += ((x - f.Mean[j]) / f.Scale[j]) * f.Coefficients[j]
		}
		offset := len(numeric)
		for j, value := range categorical {
			x := f.Mode[j]
			if value != nil {
				x = *value
			}
			for k, c := range f.Categories[j] {
				if x == c {
					logit += f.Coefficients[offset+k]
					break
				}
			}
			offset += len(f.Categories[j])
		}
		// sklearn calibrates decision_function via expit(-(a * decision + b)),
		// then averages all calibrated fold probabilities.
		p := sigmoid(-(*f.A*logit + *f.B))
		if !finite(p) {
			return 0, fmt.Errorf("input exceeds supported numerical range")
		}
		result += p
	}
	return result / float64(len(m.Folds)), nil
}
