"""Check actual Go/Python HTTP entry points and measure a local synthetic workload."""
from __future__ import annotations
import argparse
import concurrent.futures
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import platform
import socket
import statistics
import sklearn
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "serving" / "generated"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(port, path, payload=None, raw=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        body = raw if raw is not None else json.dumps(payload).encode() if payload is not None else None
        conn.request("POST" if body is not None else "GET", path, body, {"Content-Type": "application/json"})
        r = conn.getresponse()
        return r.status, json.loads(r.read())
    finally:
        conn.close()


@contextmanager
def run_server(cmd, port, name):
    log = GEN / (name + ".log")
    with log.open("w") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=f,
                             env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        try:
            end = time.monotonic() + 30
            while time.monotonic() < end:
                if p.poll() is not None:
                    raise RuntimeError(f"{name} exited: {log.read_text()}")
                try:
                    status, _ = request(port, "/health")
                    if status == 200:
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError(f"{name} did not become healthy")
            yield
        finally:
            p.terminate()
            try:
                p.wait(timeout=12)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def parity(port, fixture):
    records, expected = fixture["records"], fixture["probabilities"]
    actual = []
    for start in range(0, len(records), 100):
        code, response = request(port, "/predict/batch", {"records": records[start:start + 100]})
        assert code == 200, response
        actual.extend(response["probabilities"])
    assert len(actual) == len(expected)
    error = max(abs(a - b) for a, b in zip(actual, expected))
    assert error <= 1e-12, error
    for i in [0, 1000, 1001, 1002]:
        code, result = request(port, "/predict", records[i])
        assert code == 200 and abs(result["probability"] - expected[i]) <= 1e-12
    return {"count": len(expected), "max_abs_error": error, "single_checks": 4}


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, max(0, int(q * len(values) + 0.999999) - 1))]


def measure(port, records, count, batch_size, concurrency, duration=0):
    path = "/predict" if batch_size == 1 else "/predict/batch"
    payloads = []
    for i in range(count):
        rows = [records[(i * batch_size + j) % len(records)] for j in range(batch_size)]
        payloads.append(json.dumps(rows[0] if batch_size == 1 else {"records": rows}).encode())

    deadline = time.perf_counter() + duration if duration else None

    def worker(start):
        latencies, errors = [], 0
        # One persistent connection per load client, same on both servers.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        try:
            i = start
            while (time.perf_counter() < deadline) if deadline is not None else (i < count):
                then = time.perf_counter()
                try:
                    conn.request("POST", path, payloads[i % count], {"Content-Type": "application/json"})
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status != 200:
                        errors += 1
                    else:
                        value = json.loads(raw)
                        if batch_size == 1:
                            assert 0 <= value["probability"] <= 1
                        else:
                            assert len(value["probabilities"]) == batch_size
                except (OSError, http.client.HTTPException, AssertionError, ValueError, KeyError):
                    errors += 1
                    conn.close()
                finally:
                    latencies.append((time.perf_counter() - then) * 1000)
                    i += concurrency
        finally:
            conn.close()
        return latencies, errors

    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        result = list(executor.map(worker, range(concurrency)))
    elapsed = time.perf_counter() - start
    values = [v for latencies, _ in result for v in latencies]
    errors = sum(e for _, e in result)
    count = len(values)
    if not count:
        raise RuntimeError("empty benchmark run")
    return {"requests": count, "batch_size": batch_size, "concurrency": concurrency, "errors": errors,
            "target_duration_s": duration or None,
            "elapsed_s": elapsed, "successful_requests_s": (count-errors)/elapsed,
            "successful_predictions_s": (count-errors)*batch_size/elapsed,
            "p50_ms": statistics.median(values), "p95_ms": percentile(values, .95),
            "p99_ms": percentile(values, .99)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--go-binary", type=Path, default=GEN / "churn-go")
    parser.add_argument("--requests", type=int, default=200, help="request count or deterministic payload pool size in duration mode")
    parser.add_argument("--duration", type=float, default=2, help="seconds per measurement; 0 uses fixed request count")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    if min(args.requests, args.concurrency, args.workers, args.repetitions) < 1 or args.concurrency > 64 or args.duration < 0:
        parser.error("positive limits required; concurrency <= 64")
    fixture = json.loads((GEN / "parity.json").read_text())
    go_port, py_port = free_port(), free_port()
    while py_port == go_port:
        py_port = free_port()
    go_cmd = [str(args.go_binary.resolve()), "--addr", f"127.0.0.1:{go_port}", "--model", str(GEN / "model.json"),
              "--workers", str(args.workers)]
    py_cmd = [sys.executable, str(ROOT / "serving" / "python_reference.py"), "--port", str(py_port)]
    report = {"scope": "synthetic data; local loopback HTTP; no production claim",
              "machine": {"platform": platform.platform(), "cpu_count": os.cpu_count(),
                          "python": platform.python_version(), "sklearn": sklearn.__version__,
                          "cpu_affinity": len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
                          "go_workers": args.workers,
                          "blas_threads": 1}, "parity": {}, "benchmark": []}
    with run_server(go_cmd, go_port, "go"), run_server(py_cmd, py_port, "python"):
        report["parity"] = {"go_http": parity(go_port, fixture), "python_http": parity(py_port, fixture)}
        for raw, code in [(b'null', 400), (b'{"unexpected":1}', 400), (b'{} {}', 400)]:
            assert request(go_port, "/predict", raw=raw)[0] == code
        status, metrics = request(go_port, "/metrics")
        assert status == 200 and metrics["predictions"] == 1007 and metrics["errors"] == 3
        report["go_metrics_after_parity"] = metrics
        if not args.skip_benchmark:
            for batch in (1, 32):
                for _, port in [("go", go_port), ("python", py_port)]:
                    measure(port, fixture["records"], 20, batch, args.concurrency)  # warm-up, not counted
                for i in range(args.repetitions):
                    order = [("go", go_port), ("python", py_port)]
                    if i % 2:
                        order.reverse()
                    for name, port in order:
                        row = measure(port, fixture["records"], args.requests, batch, args.concurrency, args.duration)
                        report["benchmark"].append({"implementation": name, "repeat": i + 1, **row})
                        if row["errors"]:
                            print(f"Warning: {name} returned {row['errors']} errors", file=sys.stderr)
    out = GEN / "benchmark.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if any(row["errors"] for row in report["benchmark"]):
        raise SystemExit("benchmark workload had errors; not a PASS")


if __name__ == "__main__":
    main()
