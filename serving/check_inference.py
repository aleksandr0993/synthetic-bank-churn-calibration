"""Smoke-test the serving API against the released coefficients, without data files."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from urllib.request import Request, urlopen


def probability(model, row):
    z = model["logistic_bias"] + math.fsum(
        w * (math.log1p(row[k]) - mean) / scale
        for k, w, mean, scale in zip(
            model["features"], model["logistic_weights"], model["scaler_mean"],
            model["scaler_scale"], strict=True
        )
    )
    x = model["platt_weight"] * z + model["platt_bias"]
    if x < 0:
        value = math.exp(x)
        return value / (1 + value)
    return 1 / (1 + math.exp(-x))


def request(url, body=None):
    if body is not None:
        url = Request(url, data=json.dumps(body).encode("utf-8"),
                      headers={"Content-Type": "application/json"})
    with urlopen(url, timeout=4) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default=Path(__file__).with_name("model.json"), type=Path)
    args = parser.parse_args()
    model = json.loads(args.model.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 35
    while True:
        try:
            if request(args.url + "/health")["status"] == "ok":
                break
        except (OSError, ValueError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.25)
        if time.monotonic() >= deadline:
            raise TimeoutError("service did not become healthy")
    # Hand-written protocol fixtures; not used to fit or evaluate the model.
    fixtures = [
        dict(zip(model["features"], row, strict=True))
        for row in [(8, 6, 3, 10, 12, 4), (0, 0, 1, 1, 5, 1), (12, 17, 26, 28, 1, 9)]
    ]
    expected = [probability(model, row) for row in fixtures]
    batch = request(args.url + "/predict/batch", {"records": fixtures})
    single = request(args.url + "/predict", fixtures[0])
    assert batch["model_id"] == single["model_id"] == model["model_id"]
    assert len(batch["probabilities"]) == len(expected)
    error = max(abs(a - b) for a, b in zip(batch["probabilities"], expected, strict=True))
    assert error <= 1e-12 and abs(single["probability"] - expected[0]) <= 1e-12
    print(f"Serving parity: {len(expected)} batch fixtures and 1 single fixture, max error {error:.3g}")


if __name__ == "__main__":
    main()
