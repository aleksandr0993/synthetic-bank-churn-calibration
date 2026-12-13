# Data and model provenance

- Source: [MBD-mini by Sber AI Lab](https://huggingface.co/datasets/ai-lab/MBD-mini), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The publisher anonymized the records. Dataset paper: [Multimodal Banking Dataset](https://doi.org/10.48550/arXiv.2409.17587). Credit belongs to Sber AI Lab and the MBD dataset contributors. The release is not affiliated with or endorsed by Sber.
- Publisher revision: `4b0d5b4c0b014e02af6c2e6b7b27851e6fb0d5c3`. Input: only the transaction part of `detail.tar.gz`, SHA-256 `3f5cba0deb0ace86a7c5dd76ffc39f3320c0920b01ee2e034bdf92c1835f7e11`.
- Changes to the source data for this experiment: conversion to Moscow-local calendar dates, aggregation into six trailing transaction features, and a label of zero observed transactions in the following three months. This is not an account-closure label.
- Training, calibration and evaluation all use only Sber transaction data. The checked-in model contains aggregate fitted parameters, and the metrics contain counts and scores only. No raw records, customer identifiers, or per-customer predictions are published.
- The evaluation uses a single held-out period and the published customer folds. It does not establish a general calibration advantage, business impact, or production performance.
