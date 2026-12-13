package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
)

const firstRecord = `{"count_m3":1,"count_m2":3,"count_m1":9,"active_days":8,"recency_days":2,"types":3}`
const secondRecord = `{"count_m3":5,"count_m2":2,"count_m1":0,"active_days":4,"recency_days":39,"types":2}`

const fixtureModel = `{
  "schema_version":2, "model_id":"sber-mbd-mini-inactivity-platt-v1",
  "source":"https://huggingface.co/datasets/ai-lab/MBD-mini",
  "revision":"4b0d5b4c0b014e02af6c2e6b7b27851e6fb0d5c3", "license":"CC BY 4.0",
  "target":"no observed transactions in next three calendar months, not account closure",
  "features":["count_m3","count_m2","count_m1","active_days","recency_days","types"],
  "transform":"log1p_then_standard_scale",
  "scaler_mean":[0,0,0,0,0,0], "scaler_scale":[1,1,1,1,1,1],
  "logistic_weights":[1,0,0,0,0,0], "logistic_bias":0, "platt_weight":1, "platt_bias":0
}`

func loadBytes(t *testing.T, data []byte) (*Model, error) {
	t.Helper()
	p := filepath.Join(t.TempDir(), "model.json")
	if err := os.WriteFile(p, data, 0600); err != nil {
		t.Fatal(err)
	}
	return loadModel(p)
}

func testModel(t *testing.T) *Model {
	t.Helper()
	m, err := loadBytes(t, []byte(fixtureModel))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func decodeRecord(t *testing.T, data string) Record {
	t.Helper()
	var r Record
	if err := json.Unmarshal([]byte(data), &r); err != nil {
		t.Fatal(err)
	}
	return r
}

func TestFormula(t *testing.T) {
	m := testModel(t)
	m.Mean[0] = 0.125
	m.Scale[0] = 2
	bias, slope, offset := 0.25, 0.8, -0.5
	m.Bias, m.PlattWeight, m.PlattBias = &bias, &slope, &offset
	p, err := m.predict(decodeRecord(t, firstRecord))
	expected := 1 / (1 + math.Exp(-((0.25+(math.Log(2)-0.125)/2)*0.8 - 0.5)))
	if err != nil || math.Abs(p-expected) > 1e-14 {
		t.Fatalf("formula: got %.17g expected %.17g, %v", p, expected, err)
	}
}

func TestSchemaValidation(t *testing.T) {
	cases := map[string]string{
		"schema_version": "1", "model_id": "\"synthetic-churn-sigmoid-v1\"",
		"features":  "[\"types\",\"count_m2\",\"count_m1\",\"active_days\",\"recency_days\",\"count_m3\"]",
		"transform": "\"none\"", "scaler_scale": "[1,1,0,1,1,1]",
		"scaler_mean": "[1,1,1,1,null,1]", "logistic_weights": "[1]", "platt_weight": "null",
		"logistic_bias": "", "revision": "\"unknown\"",
	}
	for k, value := range cases {
		t.Run(k, func(t *testing.T) {
			var m map[string]json.RawMessage
			if err := json.Unmarshal([]byte(fixtureModel), &m); err != nil {
				t.Fatal(err)
			}
			if value == "" {
				delete(m, k)
			} else {
				m[k] = json.RawMessage(value)
			}
			data, err := json.Marshal(m)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := loadBytes(t, data); err == nil {
				t.Fatal("accepted invalid artifact")
			}
		})
	}
}
