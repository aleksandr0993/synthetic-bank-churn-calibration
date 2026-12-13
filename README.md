# Sber MBD-mini: customer transaction inactivity

This experiment uses only transaction events from [MBD-mini, Sber AI Lab](https://huggingface.co/datasets/ai-lab/MBD-mini) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The dataset is anonymized by the publisher. No customer rows are committed or exported. The task is to predict the absence of observed transactions over the next three calendar months among customers with past activity. This is a proxy for inactivity, not an account-closure label or a business-impact claim.

## Reproduce

Use Python 3.12. Download the pinned publisher archive to a separate data directory; it is 1,968,727,441 bytes. The extractor verifies the publisher SHA-256, copies only the 400 transaction Parquet files from the five official customer folds, and records their hashes locally. Training and holdout parity require that extractor output; they reject missing, extra, or changed Parquet files. Keep this directory private and unchanged while a run is in progress.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
mkdir -p data
curl -fL 'https://huggingface.co/datasets/ai-lab/MBD-mini/resolve/4b0d5b4c0b014e02af6c2e6b7b27851e6fb0d5c3/detail.tar.gz' -o data/detail.tar.gz
python extract_sber.py --archive data/detail.tar.gz --output data/trx
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python run_sber.py --trx-dir data/trx --threads 3 --output docs/metrics.json --model serving/model.json
```

Archive SHA-256: `3f5cba0deb0ace86a7c5dd76ffc39f3320c0920b01ee2e034bdf92c1835f7e11`. Do not add the data directory to Git. The model JSON comprises fitted coefficients and scaling parameters only; no rows or customer IDs.

## Design

The archive contained 38,764,930 transaction events, January 2021 through December 2022 in Moscow time (UTC+03). We exclude the possibly partial edge months and use the latest 18 inner calendar months, with observations present in every month. The six-month windows do not overlap; each contains three observed months of features and three subsequent months for the outcome. Customers are disjoint by Sber's folds and a runtime cross-fold check. Each customer appears at most once in this experiment.

| Stage | Folds | Feature start | Index date | Label end (exclusive) | Eligible clients | Inactive |
|---|---|---|---|---|---:|---:|
| Train | 0–2 | 2021-06-01 | 2021-09-01 | 2021-12-01 | 47,240 | 1,544 |
| Calibration | 3 | 2021-12-01 | 2022-03-01 | 2022-06-01 | 16,468 | 805 |
| Test | 4 | 2022-06-01 | 2022-09-01 | 2022-12-01 | 17,129 | 1,075 |

Only backward-looking transaction counts by month, active days, recency and event-type diversity are features. They are log-transformed and standardized using only the training cohort. Logistic regression uses the training cohort, and a separate logistic fit on the earlier calibration cohort implements Platt scaling. The only test evaluation is on the held-out later fold. A fixed training-prevalence model is the no-feature baseline.

| Test model | Brier ↓ | Log loss ↓ | ROC-AUC ↑ |
|---|---:|---:|---:|
| Training prevalence | 0.059725 | 0.245835 | 0.500000 |
| Logistic regression | 0.044340 | 0.144907 | 0.934038 |
| Platt calibrated | 0.042696 | 0.139307 | 0.934038 |

Relative Brier improvement vs uncalibrated logistic: 3.71%. Python's independent portable inference formula matched the fitted pipeline on all 17,129 holdout inputs (max absolute difference 1.11e-16). Two runs reproduced the aggregate model metrics. Go HTTP predictions also matched the Python formula on all 17,129 held-out observations (maximum difference 3.33e-16). This is one held-out observation period; it does not establish a general calibration advantage or production robustness. Interest in other Sber products, moves to different payment methods, and transactions outside the tracked stream are not observable.

## Go inference

The published model file contains aggregate coefficients for the same fitted
Sber model. Building the Go service does not download the data or retrain it.
Run with Docker Compose (`docker compose up --build`), or from `serving/go`:

```sh
go run . --addr 127.0.0.1:8080 --model ../model.json
```

`GET /health` and `GET /metrics` expose service state. For a single prediction,
send the six numeric transaction aggregates as a JSON object to `POST /predict`;
`POST /predict/batch` accepts a `records` array. Use the same feature definitions
and Moscow-calendar windows as the Python pipeline. Do not send customer IDs
or raw transactions to the service.

```sh
curl -fsS http://127.0.0.1:8080/predict \
  -H 'Content-Type: application/json' \
  --data '{"count_m3":8,"count_m2":6,"count_m1":3,"active_days":10,"recency_days":12,"types":4}'
```

The example shows the input shape only; it is not a training or evaluation
record. The committed model and metrics are at [serving/model.json](serving/model.json)
and [docs/metrics.json](docs/metrics.json). See [PROVENANCE.md](PROVENANCE.md)
for attribution and scope.

To reproduce the Go/Python comparison after extracting the transaction data:

```sh
(cd serving/go && go build -o ../generated/churn-go .)
python serving/check_go_parity.py --trx-dir data/trx --experiment-script run_sber.py \
  --model serving/model.json --server-bin serving/generated/churn-go
```
