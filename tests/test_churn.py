import unittest
import numpy as np
import pandas as pd
from churn import FEATURES, NUMERIC, synthetic_data, split_data, build_pipeline, fit_models, metrics, experiment

class ChurnTest(unittest.TestCase):
    def test_reproducibility_and_schema(self):
        x, y = synthetic_data(1000)
        x2, y2 = synthetic_data(1000)
        pd.testing.assert_frame_equal(x, x2)
        pd.testing.assert_series_equal(y, y2)
        self.assertListEqual(list(x.columns), FEATURES)
        self.assertEqual(set(y), {0, 1})

    def test_split_is_disjoint_and_stratified(self):
        x, y = synthetic_data(1000)
        a, b, c, d = split_data(x, y)
        self.assertFalse(set(a.index) & set(b.index))
        self.assertEqual(len(a) + len(b), len(x))
        self.assertLess(abs(c.mean() - d.mean()), .02)

    def test_preprocessing_fit_train_only_and_unknown_category(self):
        x, y = synthetic_data(1000)
        a, b, c, _ = split_data(x, y)
        model = build_pipeline().fit(a, c)
        numeric = model.named_steps["transform"].named_transformers_["numeric"]
        np.testing.assert_allclose(numeric.named_steps["imputer"].statistics_, a[NUMERIC].median().to_numpy())
        unknown = b.copy()
        unknown["plan"] = "unseen"
        unknown["monthly_fee"] = 100000
        self.assertTrue(np.isfinite(model.predict_proba(unknown)).all())
        np.testing.assert_allclose(numeric.named_steps["imputer"].statistics_, a[NUMERIC].median().to_numpy())

    def test_probability_metrics_and_calibration(self):
        r = experiment(4000)
        for key in ("uncalibrated", "sigmoid_calibrated", "constant_baseline"):
            m = r[key]
            self.assertTrue(0 <= m["brier"] <= 1)
            self.assertTrue(0 <= m["roc_auc"] <= 1)
            self.assertTrue(np.isfinite(m["log_loss"]))
            self.assertTrue(m["reliability_curve"])
        self.assertLess(r["sigmoid_calibrated"]["brier"], r["uncalibrated"]["brier"])
        self.assertLess(r["sigmoid_calibrated"]["log_loss"], r["uncalibrated"]["log_loss"])

    def test_calibration_is_repeatable(self):
        self.assertEqual(experiment(1000), experiment(1000))

if __name__ == "__main__":
    unittest.main()
