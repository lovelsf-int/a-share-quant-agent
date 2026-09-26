from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from a_share_quant_model.features import build_feature_frame, feature_columns


class FeatureCausalityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dates = pd.bdate_range("2025-01-02", periods=230)
        frames = []
        for symbol, start, end, slope in (
            ("A", 0, 192, 0.004),
            ("B", 0, 220, -0.003),
            ("C", 0, 230, 0.002),
            # This recent listing has not completed the feature warmup.
            ("D", 180, 230, -0.005),
        ):
            t = np.arange(start, end)
            close = 30.0 * np.exp(slope * t + 0.002 * np.sin(t / 3.0))
            frames.append(pd.DataFrame({
                "date": self.dates[start:end],
                "symbol": symbol,
                "open": close * 0.999,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 10000.0 + t * 11.0 + 100.0 * np.sin(t),
            }))
        raw = pd.concat(frames, ignore_index=True)
        suspended = raw["symbol"].eq("B") & raw["date"].isin(self.dates[166:181])
        self.raw = raw.loc[~suspended].reset_index(drop=True)

    def assert_common_features_equal(self, left: pd.DataFrame, right: pd.DataFrame) -> None:
        columns = feature_columns(left)
        self.assertEqual(columns, feature_columns(right))
        self.assertIn("breadth_pos_ratio_1", columns)
        indexed_left = left.set_index(["date", "symbol"])
        indexed_right = right.set_index(["date", "symbol"])
        common = indexed_left.index.intersection(indexed_right.index).sort_values()
        self.assertGreater(len(common), 50)
        pd.testing.assert_frame_equal(
            indexed_left.loc[common, columns],
            indexed_right.loc[common, columns],
            check_exact=True,
        )

    def test_current_features_do_not_depend_on_label_inclusion(self) -> None:
        # Dropping unlabeled symbol tails before breadth breaks this contract.
        for horizon in (1, 5):
            with self.subTest(horizon=horizon):
                labeled = build_feature_frame(self.raw, horizon=horizon)
                inference = build_feature_frame(self.raw, horizon=horizon, include_target=False)
                self.assert_common_features_equal(labeled, inference)

    def test_current_features_do_not_depend_on_forecast_horizon(self) -> None:
        short = build_feature_frame(self.raw, horizon=1)
        for horizon in (3, 10):
            with self.subTest(horizon=horizon):
                long = build_feature_frame(self.raw, horizon=horizon)
                self.assert_common_features_equal(short, long)

    def test_future_observations_do_not_change_existing_features(self) -> None:
        # Prefix ends during B's suspension, before A's asymmetric tail.
        prefix = self.raw.loc[self.raw["date"] <= self.dates[175]]
        for include_target in (True, False):
            with self.subTest(include_target=include_target):
                before = build_feature_frame(prefix, horizon=5, include_target=include_target)
                after = build_feature_frame(self.raw, horizon=5, include_target=include_target)
                self.assert_common_features_equal(before, after)

    def test_breadth_includes_current_valid_symbols_without_future_labels(self) -> None:
        features = build_feature_frame(self.raw, horizon=5)
        terminal_date = self.dates[191]
        observed = features.loc[features["date"].eq(terminal_date)]
        self.assertEqual(set(observed["symbol"]), {"B", "C"})
        # A and C rose, B fell. D lacks warmup. A still contributes to breadth
        # even though its final observation cannot produce a future label.
        for breadth in observed["breadth_pos_ratio_1"]:
            self.assertAlmostEqual(breadth, 2.0 / 3.0)

    def test_current_feature_warmup_excludes_recent_listings_from_breadth(self) -> None:
        inference = build_feature_frame(self.raw, include_target=False)
        observed = inference.loc[inference["date"].eq(self.dates[190])]
        self.assertEqual(set(observed["symbol"]), {"A", "B", "C"})
        for breadth in observed["breadth_pos_ratio_1"]:
            self.assertAlmostEqual(breadth, 2.0 / 3.0)

    def test_label_end_dates_remain_metadata_after_breadth_calculation(self) -> None:
        features = build_feature_frame(self.raw, horizon=5)
        self.assertTrue(features["target_end_date"].notna().all())
        self.assertTrue((features["target_end_date"] > features["date"]).all())
        numeric_dates = features.assign(target_end_date=features["target_end_date"].astype("int64"))
        self.assertNotIn("target_end_date", feature_columns(numeric_dates))


if __name__ == "__main__":
    unittest.main()
