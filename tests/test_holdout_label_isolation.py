from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from a_share_quant_model.data import train_test_split_by_date
from a_share_quant_model.features import build_feature_frame, feature_columns
from a_share_quant_model.pipeline import TrendPipeline
from a_share_quant_model.synthetic import generate_synthetic_ohlcv


class HoldoutLabelIsolationTests(unittest.TestCase):
    def test_embargo_removes_gap_dates_without_moving_test_start(self) -> None:
        dates = pd.bdate_range("2026-01-05", periods=20)
        frame = pd.DataFrame({"date": dates})
        train, test = train_test_split_by_date(frame, test_ratio=0.2, embargo=3)
        self.assertEqual(train["date"].tolist(), dates[:13].tolist())
        self.assertEqual(test["date"].tolist(), dates[16:].tolist())
        self.assertEqual(len(frame) - len(train) - len(test), 3)

    def test_zero_embargo_keeps_original_date_split(self) -> None:
        dates = pd.bdate_range("2026-01-05", periods=20)
        frame = pd.DataFrame({"date": dates})
        train, test = train_test_split_by_date(frame, test_ratio=0.2)
        self.assertEqual(train["date"].tolist(), dates[:16].tolist())
        self.assertEqual(test["date"].tolist(), dates[16:].tolist())

    def test_embargo_groups_panel_by_dates_using_custom_column(self) -> None:
        dates = pd.bdate_range("2026-01-05", periods=20)
        frame = pd.DataFrame({"session": np.repeat(dates, 2), "symbol": ["A", "B"] * 20})
        frame = frame.sample(frac=1, random_state=5)
        train, test = train_test_split_by_date(frame, date_col="session", test_ratio=0.2, embargo=3)
        self.assertEqual(set(train["session"]), set(dates[:13]))
        self.assertEqual(set(test["session"]), set(dates[16:]))
        self.assertEqual(len(train), 26)
        self.assertEqual(len(test), 8)

    def test_pipeline_trains_only_on_labels_observed_before_fixed_holdout(self) -> None:
        raw = generate_synthetic_ohlcv(n_symbols=2, n_days=360, seed=11)
        dates = raw["date"].drop_duplicates().sort_values()
        raw = raw.loc[~(raw["symbol"].eq("SYM01") & raw["date"].isin(dates.iloc[290:325]))]
        for horizon in (1, 3, 5):
            with self.subTest(horizon=horizon):
                features = build_feature_frame(raw, horizon=horizon)
                feature_dates = pd.DatetimeIndex(features["date"].unique()).sort_values()
                cut = int(len(feature_dates) * 0.8)
                # Label end dates come from raw observations, independently of features.
                labels = raw.sort_values(["symbol", "date"]).copy()
                labels["expected_end"] = labels.groupby("symbol")["date"].shift(-horizon)
                eligible = features.merge(labels[["symbol", "date", "expected_end"]], on=["symbol", "date"])
                expected_train = eligible.loc[
                    eligible["date"].isin(feature_dates[:cut - horizon])
                    & (eligible["expected_end"] < feature_dates[cut])
                ]
                expected_test = features.loc[features["date"] >= feature_dates[cut]]
                self.assertGreater(len(expected_train), 0)
                pipeline = TrendPipeline(horizon=horizon)
                result = pipeline.fit(raw)
                self.assertEqual(result.n_test, len(expected_test))
                self.assertEqual(result.n_train, len(expected_train))
                np.testing.assert_allclose(
                    pipeline.scaler.mean_,
                    expected_train[feature_columns(features)].to_numpy(dtype=float).mean(axis=0),
                )


if __name__ == "__main__":
    unittest.main()
