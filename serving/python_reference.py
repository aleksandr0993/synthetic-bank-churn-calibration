"""HTTP reference using original sklearn model, used only for parity/benchmark."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import socket
import threading

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import churn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--max-inflight", type=int, default=64)
    args = parser.parse_args()
    x, y = churn.synthetic_data()
    xt, _, yt, _ = churn.split_data(x, y)
    _, model = churn.fit_models(xt, yt)
    gate = threading.BoundedSemaphore(args.max_inflight)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, code, payload):
            raw = json.dumps(payload, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            # Close on errors so an unread body cannot corrupt the next request.
            if code >= 400:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(raw)

        def setup(self):
            super().setup()
            self.connection.settimeout(10)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok", "model_id": "synthetic-churn-sigmoid-v1"})
            else:
                self.reply(404, {"error": "unknown route"})

        def do_POST(self):
            if self.path not in {"/predict", "/predict/batch"}:
                self.reply(404, {"error": "unknown route"})
                return
            if not gate.acquire(blocking=False):
                self.reply(429, {"error": "too many in-flight requests"})
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 1 << 20:
                    self.reply(413, {"error": "invalid body size"})
                    return
                data = json.loads(self.rfile.read(size))
                batch = self.path == "/predict/batch"
                records = data["records"] if batch else [data]
                if batch and set(data) != {"records"}:
                    raise ValueError("unknown field")
                if not isinstance(records, list) or not 1 <= len(records) <= 512:
                    raise ValueError("batch size")
                # Keep explicit dtype semantics identical to training, including
                # all-null categorical columns and unknown-category behavior.
                for row in records:
                    if not isinstance(row, dict) or not set(row).issubset(churn.FEATURES):
                        raise ValueError("unexpected record")
                    for k in churn.NUMERIC:
                        if row.get(k) is not None and (type(row[k]) not in {int, float} or not np.isfinite(row[k])):
                            raise ValueError("numeric type")
                    for k in churn.CATEGORICAL:
                        if row.get(k) is not None and not isinstance(row[k], str):
                            raise ValueError("category type")
                frame = pd.DataFrame(records, columns=churn.FEATURES)
                for k in churn.NUMERIC:
                    frame[k] = pd.to_numeric(frame[k]).astype(float)
                for k in churn.CATEGORICAL:
                    frame[k] = frame[k].astype(object).where(frame[k].notna(), np.nan)
                p = model.predict_proba(frame)[:, 1].tolist()
                self.reply(200, {"model_id": "synthetic-churn-sigmoid-v1",
                                  **({"probabilities": p} if batch else {"probability": p[0]})})
            except (ValueError, TypeError, KeyError, OverflowError):
                self.reply(400, {"error": "invalid input"})
            finally:
                gate.release()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
