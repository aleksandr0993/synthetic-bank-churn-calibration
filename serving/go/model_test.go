package main

import (
	"encoding/json"
	"math"
	"os"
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
