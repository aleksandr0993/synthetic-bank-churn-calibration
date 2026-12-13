#!/usr/bin/env python3
"""Train and evaluate a transaction inactivity proxy using Sber MBD-mini only."""
import argparse
import hashlib
import json
import re
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "https://huggingface.co/datasets/ai-lab/MBD-mini"
REVISION = "4b0d5b4c0b014e02af6c2e6b7b27851e6fb0d5c3"
ARCHIVE_SHA256 = "3f5cba0deb0ace86a7c5dd76ffc39f3320c0920b01ee2e034bdf92c1835f7e11"
SEED = 42
STAGES = ("train", "calibration", "test")
FEATURES = ["count_m3", "count_m2", "count_m1", "active_days", "recency_days", "types"]


TRANSACTION_MANIFEST = "verified-sber-transactions.json"
TRANSACTION_FILE_COUNT = 400
TRANSACTION_PATH = re.compile(r"fold=[0-4]/[^/]+[.]parquet")
SHA256 = re.compile(r"[a-f0-9]{64}")


def file_digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_transaction_files(root):
    """Reject mixed or modified inputs relative to the verified extractor output."""
    manifest = root / TRANSACTION_MANIFEST
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 1_000_000:
        raise ValueError("Use the pinned archive with extract_sber.py before training")
    provenance = json.loads(manifest.read_text(encoding="utf-8"))
    if (not isinstance(provenance, dict) or provenance.get("revision") != REVISION
            or provenance.get("archive_sha256") != ARCHIVE_SHA256):
        raise ValueError("Unexpected Sber archive revision or SHA-256")
    files = provenance.get("files")
    if (not isinstance(files, dict) or len(files) != TRANSACTION_FILE_COUNT
            or any(not TRANSACTION_PATH.fullmatch(k) or not isinstance(v, str)
                   or not SHA256.fullmatch(v) for k, v in files.items())):
        raise ValueError("Unexpected Sber manifest transaction file entries")
    if {key.split("/")[0] for key in files} != {f"fold={f}" for f in range(5)}:
        raise ValueError("Expected publisher transaction files from all five folds")
    paths = {path.relative_to(root).as_posix(): path for path in root.rglob("*.parquet")}
    if paths.keys() != files.keys():
        raise ValueError("Transaction files do not match the verified extraction manifest")
    for rel, expected in files.items():
        path = paths[rel]
        if path.is_symlink() or path.parent.is_symlink() or not path.is_file() or file_digest(path) != expected:
            raise ValueError("A transaction file does not match the verified extraction manifest")
    return [str(paths[rel]) for rel in sorted(paths)]


def month_add(m, amount):
    index = m.year * 12 + m.month - 1 + amount
    return date(index // 12, 1 + index % 12, 1)


def windows_from_coverage(months):
    """Exclude possibly truncated edge months, fix the latest 18 full months."""
    months = sorted(set(months))
    if len(months) < 20:
        raise ValueError(f"Need 18 inner months, observed {len(months)} total")
    complete = months[1:-1]
    if complete != [month_add(complete[0], k) for k in range(len(complete))]:
        raise ValueError("Missing calendar month in transaction coverage")
    complete = complete[-18:]
    return [(stage, complete[i], month_add(complete[i], 3),
             month_add(complete[i], 6))
            for stage, i in zip(STAGES, (0, 6, 12))]


def prepare_features(connection, paths):
    # The publisher supplies UTC event_time. DuckDB's session TIMEZONE is UTC;
    # explicitly add the Moscow offset (UTC+3 throughout this date range).
    connection.execute("SET TimeZone='UTC'")
    connection.read_parquet(paths, hive_partitioning=True).create_view("trx_raw")
    typ = next((x[1] for x in connection.execute("DESCRIBE trx_raw").fetchall()
                if x[0] == "event_time"), "")
    if typ not in ("TIMESTAMP", "TIMESTAMP_NS", "TIMESTAMP_MS", "TIMESTAMP_S",
                   "TIMESTAMP WITH TIME ZONE"):
        raise ValueError(f"Unexpected publisher event_time data type: {typ}")
    connection.execute("""
        CREATE TEMP VIEW trx AS
        SELECT client_id, fold, CAST(event_time AS TIMESTAMP) + INTERVAL 3 HOURS AS t,
               event_type
        FROM trx_raw
    """)
    totals = connection.execute("""
        SELECT count(*), count(*) FILTER (WHERE client_id IS NULL OR t IS NULL
                OR fold IS NULL OR fold NOT IN (0, 1, 2, 3, 4))
        FROM trx
    """).fetchone()
    if totals[1]:
        raise ValueError(f"{totals[1]} records have invalid client, fold, or timestamp")
    conflicts = connection.execute("""
        SELECT count(*) FROM (
            SELECT client_id FROM trx GROUP BY client_id
            HAVING count(DISTINCT fold) != 1
        )
    """).fetchone()[0]
    if conflicts:
        raise ValueError(f"{conflicts} clients occur in multiple publisher folds")
    months = [d[0] for d in connection.execute(
        "SELECT DISTINCT CAST(date_trunc('month', t) AS DATE) FROM trx ORDER BY 1").fetchall()]
    windows = windows_from_coverage(months)
    connection.execute("""
        CREATE TEMP TABLE window_spec (
            stage VARCHAR, feature_start DATE, index_date DATE, label_end DATE
        )
    """)
    connection.executemany("INSERT INTO window_spec VALUES (?, ?, ?, ?)", windows)
    data = connection.execute("""
        WITH agg AS (
          SELECT w.stage, client_id,
             count(*) FILTER (
                 WHERE t < feature_start + INTERVAL 1 MONTH) AS count_m3,
             count(*) FILTER (
                 WHERE t >= feature_start + INTERVAL 1 MONTH
                   AND t < feature_start + INTERVAL 2 MONTHS) AS count_m2,
             count(*) FILTER (
                 WHERE t >= feature_start + INTERVAL 2 MONTHS
                   AND t < index_date) AS count_m1,
             count(DISTINCT CAST(t AS DATE)) FILTER (WHERE t < index_date) AS active_days,
             date_diff('day', CAST(max(t) FILTER (WHERE t < index_date) AS DATE),
                       index_date) AS recency_days,
             count(DISTINCT event_type) FILTER (WHERE t < index_date) AS types,
             CAST(count(*) FILTER (WHERE t >= index_date) = 0 AS INTEGER) AS target
          FROM trx
          JOIN window_spec w ON t >= feature_start AND t < label_end
             AND (CASE WHEN fold IN (0, 1, 2) THEN 'train' WHEN fold = 3 THEN
                   'calibration' ELSE 'test' END) = w.stage
          GROUP BY w.stage, client_id, feature_start, index_date
          HAVING count(*) FILTER (WHERE t < index_date) > 0
        )
        SELECT stage, count_m3, count_m2, count_m1, active_days, recency_days, types, target
        FROM agg
        ORDER BY stage, client_id
    """).df()
    return data, totals[0], months, windows


def evaluate(data):
    cohorts = {stage: data[data.stage == stage] for stage in STAGES}
    for stage, cohort in cohorts.items():
        if cohort.target.nunique() != 2:
            raise ValueError(f"Need both outcomes in {stage}")
    train, cal, test = (cohorts[key] for key in STAGES)
    features = lambda df: np.log1p(df[FEATURES].to_numpy(dtype=float))
    model = make_pipeline(StandardScaler(), LogisticRegression(random_state=SEED, max_iter=500))
    model.fit(features(train), train.target.to_numpy())
    platt = LogisticRegression(random_state=SEED, max_iter=500)
    platt.fit(model.decision_function(features(cal)).reshape(-1, 1), cal.target.to_numpy())
    score = model.decision_function(features(test))
    pred = {
        "train_prevalence": np.full(len(test), train.target.mean()),
        "logistic": model.predict_proba(features(test))[:, 1],
        "platt": platt.predict_proba(score.reshape(-1, 1))[:, 1],
    }
    scaler, estimator = model.steps[0][1], model.steps[1][1]
    model_data = {
        "schema_version": 2,
        "model_id": "sber-mbd-mini-inactivity-platt-v1",
        "source": SOURCE, "revision": REVISION, "license": "CC BY 4.0",
        "target": "no observed transactions in next three calendar months, not account closure",
        "features": FEATURES, "transform": "log1p_then_standard_scale",
        "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist(),
        "logistic_weights": estimator.coef_[0].tolist(),
        "logistic_bias": float(estimator.intercept_[0]),
        "platt_weight": float(platt.coef_[0][0]),
        "platt_bias": float(platt.intercept_[0]),
    }
    exported_score = ((features(test) - np.array(model_data["scaler_mean"])) /
                      np.array(model_data["scaler_scale"])) @ np.array(
                          model_data["logistic_weights"]) + model_data["logistic_bias"]
    exported_p = 1.0 / (1.0 + np.exp(-(
        model_data["platt_weight"] * exported_score + model_data["platt_bias"])))
    max_diff = float(np.max(np.abs(exported_p - pred["platt"])))
    if max_diff > 1e-12:
        raise RuntimeError(f"Portable model failed numerical parity: {max_diff}")
    return {
        "portable_formula_parity": {"rows": len(test), "max_absolute_difference": max_diff},
        "cohorts": {key: {"clients": len(df), "positive": int(df.target.sum()),
                         "rate": float(df.target.mean())} for key, df in cohorts.items()},
        "test_metrics": {
            name: {"brier": brier_score_loss(test.target, values),
                   "log_loss": log_loss(test.target, values),
                   "roc_auc": roc_auc_score(test.target, values)}
            for name, values in pred.items()
        },
        "calibration_slope": float(platt.coef_[0][0]),
    }, model_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trx-dir", type=Path, required=True,
                        help="Directory holding ONLY verified Sber MBD-mini detail/trx Parquet files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, help="Optional portable JSON: aggregate fitted parameters, no input rows")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    try:
        paths = verify_transaction_files(args.trx_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.threads not in range(1, 9):
        parser.error("--threads must be between 1 and 8")
    with duckdb.connect(config={"threads": args.threads, "memory_limit": "4GB"}) as con:
        data, rows, months, windows = prepare_features(con, paths)
    scores, model_data = evaluate(data)
    result = {
        "source": SOURCE, "publisher": "Sber", "license": "CC BY 4.0", "revision": REVISION,
        "official_detail_archive_sha256": ARCHIVE_SHA256,
        "raw_transaction_rows": rows,
        "observed_moscow_months": [str(months[0]), str(months[-1])],
        "window_convention": "start inclusive, end exclusive; each stage uses separate publisher folds",
        "target": "no observed transactions in next three calendar months, not account closure",
        "features": FEATURES, "seed": SEED,
        "windows": {stage: {"feature_start": s, "index": i, "label_end": e}
                    for stage, s, i, e in windows},
        **scores,
    }
    args.output.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    if args.model is not None:
        args.model.write_text(json.dumps(model_data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
