"""Export the unchanged synthetic sklearn model to a language-neutral format."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import churn


def export(calibrated) -> dict:
    """Encode only the fitted binary linear classifiers and sigmoid calibrators."""
    folds = []
    if list(calibrated.classes_) != [0, 1]:
        raise ValueError("only binary class order [0, 1] is supported")
    for fold in calibrated.calibrated_classifiers_:
        if fold.method != "sigmoid" or len(fold.calibrators) != 1:
            raise ValueError("the serving schema requires binary sigmoid calibration")
        pipeline = fold.estimator
        transform = pipeline.named_steps["transform"]
        numeric = transform.named_transformers_["numeric"].named_steps
        category = transform.named_transformers_["category"].named_steps
        classifier = pipeline.named_steps["classifier"]
        if list(classifier.classes_) != [0, 1] or classifier.coef_.shape[0] != 1:
            raise ValueError("unsupported classifier class order")
        calibrator = fold.calibrators[0]
        folds.append({
            "numeric_median": numeric["imputer"].statistics_.tolist(),
            "numeric_mean": numeric["scale"].mean_.tolist(),
            "numeric_scale": numeric["scale"].scale_.tolist(),
            "category_mode": category["imputer"].statistics_.tolist(),
            "categories": [c.tolist() for c in category["onehot"].categories_],
            "coefficients": classifier.coef_[0].tolist(),
            "intercept": float(classifier.intercept_[0]),
            "sigmoid_a": float(calibrator.a_),
            "sigmoid_b": float(calibrator.b_),
        })
    if len(folds) != 5:
        raise ValueError("expected the original five-fold calibrated model")
    return {"schema_version": 1, "model_id": "synthetic-churn-sigmoid-v1",
            "sklearn_version": sklearn.__version__, "seed": churn.SEED,
            "numeric_features": churn.NUMERIC, "categorical_features": churn.CATEGORICAL,
            "folds": folds}


def records(frame):
    return frame.astype(object).where(pd.notna(frame), None).to_dict(orient="records")


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("serving/generated/model.json"))
    parser.add_argument("--fixtures", type=Path, default=Path("serving/generated/parity.json"))
    args = parser.parse_args()
    x, y = churn.synthetic_data()
    x_train, x_test, y_train, _ = churn.split_data(x, y)
    _, calibrated = churn.fit_models(x_train, y_train)
    edge = pd.DataFrame([
        {name: np.nan for name in churn.FEATURES},
        {"months_active": 2, "monthly_fee": 39.9, "service_calls": 7,
         "usage_change": -2.4, "plan": "unseen", "region_group": "group_z"},
        {"months_active": 400, "monthly_fee": None, "service_calls": 0,
         "usage_change": 10, "plan": "premium", "region_group": None},
    ], columns=churn.FEATURES)
    all_cases = pd.concat([x_test, edge], ignore_index=True)
    # JSON null is the API missing-value representation. sklearn SimpleImputer
    # uses np.nan by default, so normalize Python None to np.nan before the
    # reference call (not only during JSON serialization).
    for feature in churn.CATEGORICAL:
        all_cases[feature] = all_cases[feature].astype(object).where(all_cases[feature].notna(), np.nan)
    write_json(args.model, export(calibrated))
    write_json(args.fixtures, {"records": records(all_cases),
        "probabilities": calibrated.predict_proba(all_cases)[:, 1].tolist(),
        "holdout_count": len(x_test), "edge_count": len(edge)})
    print(f"Exported {len(calibrated.calibrated_classifiers_)} folds and {len(all_cases)} parity records")


if __name__ == "__main__":
    main()
