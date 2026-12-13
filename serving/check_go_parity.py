"""Compare Go HTTP and portable Python scores on the Sber holdout, keeping rows in memory."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import urllib.request

import duckdb
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trx-dir", type=Path, required=True)
    parser.add_argument("--experiment-script", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--server-bin", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("experiment", args.experiment_script)
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    paths = pipeline.verify_transaction_files(args.trx_dir)
    with duckdb.connect(config={"threads": 2, "memory_limit": "4GB"}) as con:
        df, *_ = pipeline.prepare_features(con, paths)
    model = json.loads(args.model.read_text(encoding="utf-8"))
    test = df.loc[df.stage == "test", model["features"]]
    if test.empty:
        raise RuntimeError("empty holdout")
    portable_score = (
        (np.log1p(test.to_numpy(dtype=float)) - np.asarray(model["scaler_mean"]))
        / np.asarray(model["scaler_scale"])
    ) @ np.asarray(model["logistic_weights"]) + model["logistic_bias"]
    logits = model["platt_weight"] * portable_score + model["platt_bias"]
    expected = np.exp(-np.logaddexp(0.0, -logits))
    max_diff = 0.0
    with subprocess.Popen(
        [str(args.server_bin.resolve()), "-addr", "127.0.0.1:0", "-model", str(args.model.resolve())],
        stdout=subprocess.PIPE,
        text=True,
    ) as server:
        try:
            prefix = f'Serving {model["model_id"]} at '
            ready = server.stdout.readline().strip()
            if not ready.startswith(prefix) or not ready[len(prefix):].startswith("127.0.0.1:"):
                raise RuntimeError("Go server did not start on loopback")
            url = f"http://{ready[len(prefix):]}/predict/batch"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for start in range(0, len(test), 512):
                records = test.iloc[start:start+512].to_dict("records")
                req = urllib.request.Request(
                    url,
                    json.dumps({"records": records}, allow_nan=False).encode(),
                    {"Content-Type": "application/json"},
                )
                with opener.open(req, timeout=5) as response:
                    output = json.load(response)
                p = np.asarray(output["probabilities"])
                if output["model_id"] != model["model_id"] or p.shape != (len(records),):
                    raise RuntimeError("Go probability contract mismatch")
                if not np.all(np.isfinite(p)):
                    raise RuntimeError("Go served non-finite probability")
                max_diff = max(max_diff, float(np.max(np.abs(p - expected[start:start+len(records)]))))
            if max_diff > 1e-12:
                raise RuntimeError(f"Go parity tolerance failed: {max_diff:.17g}")
            print(json.dumps({"holdout_rows": len(test), "maximum_absolute_difference": max_diff}))
        finally:
            server.terminate()
            try:
                server.wait(timeout=12)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
