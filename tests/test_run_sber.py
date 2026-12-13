"""Small boundary fixtures; not a data source for the BankChurn experiment."""
import tempfile
import unittest
from datetime import date
from pathlib import Path

import duckdb
from run_sber import month_add, prepare_features, windows_from_coverage


class CalendarTest(unittest.TestCase):
    def setUp(self):
        self.months = [month_add(date(2021, 1, 1), i) for i in range(22)]

    def test_strictly_disjoint_full_windows(self):
        self.assertEqual(windows_from_coverage(self.months), [
            ("train", date(2021, 4, 1), date(2021, 7, 1), date(2021, 10, 1)),
            ("calibration", date(2021, 10, 1), date(2022, 1, 1), date(2022, 4, 1)),
            ("test", date(2022, 4, 1), date(2022, 7, 1), date(2022, 10, 1)),
        ])

    def test_missing_month_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing calendar month"):
            windows_from_coverage(self.months[:7] + self.months[8:])

    def test_no_training_borrow_from_short_target_table(self):
        with self.assertRaisesRegex(ValueError, "Need 18 inner months"):
            windows_from_coverage(self.months[:12])

    def _parquet(self, db, path, conflict=False):
        db.execute("""CREATE TEMP TABLE events (
            client_id VARCHAR, fold INT, event_time TIMESTAMP, event_type INT
        )""")
        db.executemany("INSERT INTO events VALUES (?, ?, ?, ?)",
                       [("coverage", 0, m, 1) for m in self.months])
        db.execute("""INSERT INTO events VALUES
            ('test-quiet', 4, '2022-05-01 09:00:00', 1),
            ('test-quiet', 4, '2022-09-30 21:00:00', 2),
            ('test-active',4, '2022-06-30 20:59:59', 3),
            ('test-active',4, '2022-06-30 21:00:00', 4),
            ('no-history', 4, '2022-07-01 10:00:00', 5)
        """)
        if conflict:
            db.execute("INSERT INTO events VALUES ('test-active',3,'2022-05-01',6)")
        db.execute("COPY events TO ? (FORMAT PARQUET)", [str(path)])

    def test_boundary_and_no_leakage(self):
        with tempfile.TemporaryDirectory() as d, duckdb.connect() as db:
            path = Path(d) / "trx.parquet"
            self._parquet(db, path)
            features, _, _, _ = prepare_features(db, [str(path)])
            result = [(int(r.count_m1), int(r.types), int(r.target))
                       for r in features[features.stage == "test"].itertuples()]
            self.assertEqual(result, [(1, 1, 0), (0, 1, 1)])

    def test_cross_fold_client_is_rejected(self):
        with tempfile.TemporaryDirectory() as d, duckdb.connect() as db:
            path = Path(d) / "trx.parquet"
            self._parquet(db, path, conflict=True)
            with self.assertRaisesRegex(ValueError, "multiple publisher folds"):
                prepare_features(db, [str(path)])


if __name__ == "__main__":
    unittest.main()
