from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from a_share_quant_model.market_regime_gate import build_market_regime_gate
from a_share_quant_model.market_regime_threshold_stability import _promotion_status


class MarketRegimeThresholdPromotionGateTests(unittest.TestCase):
    def test_missing_required_recent_window_keeps_delta_guard_assisted(self) -> None:
        passed, required, score, status, reason, promotion_passed, promotion_required, missing = _promotion_status(
            0.01,
            [
                {"window": "all_regime_dates", "window_pass": True},
                {"window": "recent_40_regime_dates", "window_pass": True},
                {"window": "recent_80_regime_dates", "window_pass": True},
                {"window": "recent_20_regime_dates", "window_pass": False},
            ],
            "index",
        )

        self.assertEqual(passed, 3)
        self.assertEqual(required, 3)
        self.assertEqual(promotion_passed, 2)
        self.assertEqual(promotion_required, 3)
        self.assertAlmostEqual(score, 2 / 3)
        self.assertEqual(status, "guard_assisted")
        self.assertIn("recent_20_regime_dates", missing)
        self.assertIn("missed required promotion windows", reason)

    def test_trade_gate_surfaces_missing_required_promotion_windows(self) -> None:
        with TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "market_regime_trade_gate.csv"
            result = build_market_regime_gate(
                market_regime_daily=pd.DataFrame(
                    [
                        {
                            "date": "2026-07-10",
                            "benchmark_symbol": "sh000300",
                            "trend_regime": "rebound_or_chop",
                            "volatility_regime": "high_volatility",
                            "liquidity_regime": "normal_liquidity",
                            "combined_regime": "rebound_or_chop|high_volatility",
                        }
                    ]
                ),
                market_regime_validation=pd.DataFrame(
                    [
                        {
                            "module_key": "index",
                            "regime_dimension": "combined_regime",
                            "regime": "rebound_or_chop|high_volatility",
                            "samples": 500,
                            "recent_dates": 120,
                            "signal_hit_rate": 0.60,
                            "signal_total_return": 0.12,
                            "signal_sharpe": 1.5,
                            "balanced_accuracy": 0.57,
                            "coverage": 0.30,
                        }
                    ]
                ),
                output_path=output_path,
                model_health=pd.DataFrame(
                    [
                        {
                            "module_key": "index",
                            "health_score": 75,
                            "signal_permission": "normal",
                        }
                    ]
                ),
                live_scorecard=pd.DataFrame(
                    [
                        {
                            "module_key": "index",
                            "window": "recent_20d",
                            "settled_records": 50,
                            "accuracy": 0.60,
                            "signal_hit_rate": 0.50,
                            "signal_total_return": 0.01,
                        }
                    ]
                ),
                calibration_summary=pd.DataFrame(
                    [
                        {
                            "module_key": "index",
                            "calibration_level": "good",
                            "ece": 0.03,
                        }
                    ]
                ),
                threshold_delta_lookup=pd.DataFrame(
                    [
                        {
                            "module_key": "index",
                            "regime_dimension": "combined_regime",
                            "regime": "rebound_or_chop|high_volatility",
                            "selected": True,
                            "threshold_delta": 0.01,
                            "selection_reason": "selected by out-of-sample regime return with guard checks",
                            "return_lift_vs_baseline": 0.02,
                            "hit_rate_lift_vs_baseline": 0.01,
                        }
                    ]
                ),
                threshold_delta_stability=pd.DataFrame(
                    [
                        {
                            "module_key": "index",
                            "regime_dimension": "combined_regime",
                            "regime": "rebound_or_chop|high_volatility",
                            "threshold_delta": 0.01,
                            "window": "summary",
                            "passed_windows": 3,
                            "required_windows": 3,
                            "promotion_passed_windows": 2,
                            "promotion_required_windows": 3,
                            "promotion_missing_windows": "recent_20_regime_dates",
                            "stability_score": 2 / 3,
                            "promotion_status": "guard_assisted",
                            "promotion_reason": "delta passed 3/3 stability windows but missed required promotion windows: recent_20_regime_dates",
                        }
                    ]
                ),
            )

        row = result.frame.loc[result.frame["module_key"] == "index"].iloc[0]
        self.assertEqual(row["threshold_delta_source"], "learned_lookup_guarded")
        self.assertEqual(row["threshold_stability_promotion_passed_windows"], 2)
        self.assertEqual(row["threshold_stability_promotion_required_windows"], 3)
        self.assertEqual(row["threshold_stability_missing_windows"], "recent_20_regime_dates")
        self.assertIn("missed required promotion windows", row["threshold_note"])


if __name__ == "__main__":
    unittest.main()
