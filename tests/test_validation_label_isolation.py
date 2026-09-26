from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from a_share_quant_model import validation
from a_share_quant_model.features import build_feature_frame, feature_columns
from a_share_quant_model.synthetic import generate_synthetic_ohlcv


class ValidationLabelIsolationTests(unittest.TestCase):
    def _calibration_frame(self, horizon: int) -> pd.DataFrame:
        dates = pd.bdate_range("2025-01-02", periods=60)
        return pd.DataFrame({
            "date": dates[:40],
            "symbol": "000001",
            "factor": np.sin(np.arange(40)),
            "target": np.arange(40) % 2,
            "future_return": np.where(np.arange(40) % 2, 0.01, -0.01),
            "target_end_date": dates[horizon:40 + horizon],
        })

    def _calibrate(self, train: pd.DataFrame) -> tuple[float, pd.DataFrame]:
        return validation._calibrate_threshold(
            train, ["factor"], date_col="date", symbol_col="symbol",
            thresholds=[0.45, 0.55], transaction_cost_bps=2.0,
            long_only=True, model_type="logistic",
        )

    def test_calibration_excludes_labels_reaching_validation_start(self) -> None:
        for horizon, expected_rows in ((1, 31), (3, 29), (5, 27)):
            with self.subTest(horizon=horizon):
                frame = self._calibration_frame(horizon)
                # Retain real training; inspect the actual data passed into it.
                with patch.object(validation, "_train_probabilities", wraps=validation._train_probabilities) as train:
                    _, table = self._calibrate(frame)
                fit, score, _ = train.call_args.args
                self.assertEqual(len(fit), expected_rows)
                self.assertTrue((fit["target_end_date"] < score["date"].min()).all())
                self.assertEqual(len(table), 2)

    def test_calibration_purges_suspended_symbol_by_actual_label_date(self) -> None:
        first = self._calibration_frame(1)
        second = first.assign(symbol="000002")
        # An earlier observation can still use a price from after a suspension.
        second.loc[10, "target_end_date"] = first.loc[36, "date"]
        frame = pd.concat([first, second], ignore_index=True).sort_values(["date", "symbol"])
        with patch.object(validation, "_train_probabilities", wraps=validation._train_probabilities) as train:
            self._calibrate(frame)
        fit, score, _ = train.call_args.args
        self.assertEqual(len(fit), 61)
        self.assertTrue((fit["target_end_date"] < score["date"].min()).all())

    def test_calibration_falls_back_when_purging_removes_training_data(self) -> None:
        frame = self._calibration_frame(1)
        frame["target_end_date"] = frame["date"].max()
        threshold, table = self._calibrate(frame)
        self.assertEqual(threshold, 0.5)
        self.assertTrue(table.empty)

    def test_calibration_falls_back_when_purging_leaves_one_class(self) -> None:
        frame = self._calibration_frame(1)
        frame.loc[frame["target"].eq(1), "target_end_date"] = frame["date"].max()
        threshold, table = self._calibrate(frame)
        self.assertEqual(threshold, 0.5)
        self.assertTrue(table.empty)

    def test_label_dates_follow_each_symbol_and_never_become_model_features(self) -> None:
        raw = generate_synthetic_ohlcv(n_symbols=2, n_days=260)
        dates = raw["date"].drop_duplicates().sort_values()
        raw = raw.loc[~(raw["symbol"].eq("SYM01") & raw["date"].isin(dates.iloc[160:180]))]
        expected = raw.sort_values(["symbol", "date"]).copy()
        expected["expected_end"] = expected.groupby("symbol")["date"].shift(-3)
        features = build_feature_frame(raw, horizon=3)
        self.assertIn("target_end_date", features.columns)
        joined = features.merge(expected[["symbol", "date", "expected_end"]], on=["symbol", "date"])
        self.assertTrue(joined["target_end_date"].eq(joined["expected_end"]).all())
        self.assertNotIn("target_end_date", feature_columns(features))
        numeric_metadata = features.assign(target_end_date=features["target_end_date"].astype("int64"))
        self.assertNotIn("target_end_date", feature_columns(numeric_metadata))
        inference = build_feature_frame(raw, horizon=3, include_target=False)
        self.assertNotIn("target_end_date", inference.columns)
        self.assertEqual(feature_columns(features), feature_columns(inference))

    def test_walk_forward_keeps_all_training_labels_before_scoring_dates(self) -> None:
        raw = generate_synthetic_ohlcv(n_symbols=2, n_days=360, seed=7)
        dates = raw["date"].drop_duplicates().sort_values()
        raw = raw.loc[~(raw["symbol"].eq("SYM01") & raw["date"].isin(dates.iloc[210:245]))]
        for horizon in (1, 5):
            with self.subTest(horizon=horizon):
                expected = raw.sort_values(["symbol", "date"]).copy()
                expected["expected_end"] = expected.groupby("symbol")["date"].shift(-horizon)
                with patch.object(validation, "_train_probabilities", wraps=validation._train_probabilities) as train:
                    outputs = validation.walk_forward_validate(
                        raw, horizon=horizon, min_train_size=0.45,
                        test_size=0.2, step_size=0.2, thresholds=[0.45, 0.55],
                    )
                self.assertFalse(outputs.folds.empty)
                self.assertFalse(outputs.predictions.empty)
                for call in train.call_args_list:
                    fit, score, _ = call.args
                    ends = fit[["symbol", "date"]].merge(
                        expected[["symbol", "date", "expected_end"]], on=["symbol", "date"]
                    )
                    self.assertTrue(
                        (ends["expected_end"] < score["date"].min()).all(),
                        f"Training labels overlap scoring period starting {score['date'].min()}",
                    )


if __name__ == "__main__":
    unittest.main()
