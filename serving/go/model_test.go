package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func testModel(t *testing.T) *Model {
	t.Helper()
	model, err := loadModel("../generated/model.json")
	if err != nil {
		t.Fatalf("run python serving/export_model.py first: %v", err)
	}
	return model
}

func TestPythonParity(t *testing.T) {
	model := testModel(t)
	data, err := os.ReadFile("../generated/parity.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixture struct {
		Records       []Record  `json:"records"`
		Probabilities []float64 `json:"probabilities"`
		HoldoutCount  int       `json:"holdout_count"`
		EdgeCount     int       `json:"edge_count"`
	}
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	if fixture.HoldoutCount != 1000 || fixture.EdgeCount != 3 || len(fixture.Records) != 1003 || len(fixture.Probabilities) != 1003 {
		t.Fatalf("incomplete fixtures: %d", len(fixture.Records))
	}
	worst := 0.0
	for i, r := range fixture.Records {
		p, err := model.predict(r)
		if err != nil {
			t.Fatalf("record %d: %v", i, err)
		}
		diff := math.Abs(p - fixture.Probabilities[i])
		worst = math.Max(worst, diff)
		if diff > 1e-12 || p < 0 || p > 1 {
			t.Fatalf("record %d: Go %.16f Python %.16f", i, p, fixture.Probabilities[i])
		}
	}
	t.Logf("parity=%d/%d, maximum absolute error=%.3g", len(fixture.Records), len(fixture.Records), worst)
}

func TestSchemaValidation(t *testing.T) {
	t.Run("version", func(t *testing.T) {
		m := testModel(t)
		m.Version = 9
		if m.validate() == nil {
			t.Fatal("accepted version")
		}
	})
	t.Run("zero scale", func(t *testing.T) {
		m := testModel(t)
		m.Folds[0].Scale[0] = 0
		if m.validate() == nil {
			t.Fatal("accepted zero scale")
		}
	})
	t.Run("feature order", func(t *testing.T) {
		m := testModel(t)
		m.Numeric[0] = "wrong"
		if m.validate() == nil {
			t.Fatal("accepted feature order")
		}
	})
	t.Run("wrong width", func(t *testing.T) {
		m := testModel(t)
		m.Folds[0].Coefficients = m.Folds[0].Coefficients[:1]
		if m.validate() == nil {
			t.Fatal("accepted coefficient width")
		}
	})
}

func TestModelRequiredScalarParameters(t *testing.T) {
	raw, err := os.ReadFile("../generated/model.json")
	if err != nil {
		t.Fatal(err)
	}

	for _, field := range []string{"intercept", "sigmoid_a", "sigmoid_b"} {
		for _, mode := range []string{"missing", "null", "zero"} {
			t.Run(field+"/"+mode, func(t *testing.T) {
				var model map[string]json.RawMessage
				if err := json.Unmarshal(raw, &model); err != nil {
					t.Fatal(err)
				}
				var folds []map[string]json.RawMessage
				if err := json.Unmarshal(model["folds"], &folds); err != nil {
					t.Fatal(err)
				}
				switch mode {
				case "missing":
					delete(folds[0], field)
				case "null":
					folds[0][field] = json.RawMessage("null")
				case "zero":
					// A fitted scalar may legitimately be zero.
					folds[0][field] = json.RawMessage("0")
				}
				model["folds"], err = json.Marshal(folds)
				if err != nil {
					t.Fatal(err)
				}
				data, err := json.Marshal(model)
				if err != nil {
					t.Fatal(err)
				}
				path := filepath.Join(t.TempDir(), "model.json")
				if err := os.WriteFile(path, data, 0600); err != nil {
					t.Fatal(err)
				}
				fitted, err := loadModel(path)
				if mode == "zero" {
					if err != nil {
						t.Fatalf("explicit zero should be valid: %v", err)
					}
					p, err := fitted.predict(Record{})
					if err != nil || !finite(p) || p < 0 || p > 1 {
						t.Fatalf("predict: %v %v", p, err)
					}
				} else if err == nil {
					t.Fatalf("%s %s should be rejected during load", field, mode)
				}
			})
		}
	}
}

func TestModelRequiredVectorElements(t *testing.T) {
	raw, err := os.ReadFile("../generated/model.json")
	if err != nil {
		t.Fatal(err)
	}

	for _, field := range []string{"numeric_median", "numeric_mean", "numeric_scale", "coefficients"} {
		for _, mode := range []string{"null_element", "null_vector", "missing", "zero", "one"} {
			t.Run(field+"/"+mode, func(t *testing.T) {
				var model map[string]json.RawMessage
				if err := json.Unmarshal(raw, &model); err != nil {
					t.Fatal(err)
				}
				var folds []map[string]json.RawMessage
				if err := json.Unmarshal(model["folds"], &folds); err != nil {
					t.Fatal(err)
				}
				var values []json.RawMessage
				if err := json.Unmarshal(folds[0][field], &values); err != nil {
					t.Fatal(err)
				}
				switch mode {
				case "missing":
					delete(folds[0], field)
				case "null_vector":
					folds[0][field] = json.RawMessage("null")
				default:
					element := map[string]string{"null_element": "null", "zero": "0", "one": "1"}[mode]
					values[0] = json.RawMessage(element)
					encoded, err := json.Marshal(values)
					if err != nil {
						t.Fatal(err)
					}
					folds[0][field] = encoded
				}
				model["folds"], err = json.Marshal(folds)
				if err != nil {
					t.Fatal(err)
				}
				data, err := json.Marshal(model)
				if err != nil {
					t.Fatal(err)
				}
				path := filepath.Join(t.TempDir(), "model.json")
				if err := os.WriteFile(path, data, 0600); err != nil {
					t.Fatal(err)
				}
				fitted, err := loadModel(path)
				valid := mode == "one" || (mode == "zero" && field != "numeric_scale")
				if valid {
					if err != nil {
						t.Fatalf("explicit fitted value should be valid: %v", err)
					}
					p, err := fitted.predict(Record{})
					if err != nil || !finite(p) || p < 0 || p > 1 {
						t.Fatalf("predict: %v %v", p, err)
					}
				} else if err == nil {
					t.Fatalf("%s %s should be rejected during load", field, mode)
				}
			})
		}
	}
}
