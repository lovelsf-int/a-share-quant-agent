from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.watchlist_composite_confirmation_gate import (
    build_watchlist_composite_confirmation_gate,
)


class WatchlistCompositeConfirmationGateTests(unittest.TestCase):
    def test_tomorrow_risk_control_overrides_supportive_external_and_volume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            result = build_watchlist_composite_confirmation_gate(
                output_path=base / "watchlist_composite_confirmation_gate.csv",
                overnight_us_market_signal=pd.DataFrame(
                    [
                        {
                            "context_date": "2026-07-09",
                            "external_risk_level": "supportive_external_risk",
                            "external_risk_score": 20,
                            "suggested_gate_action": "allow_normal_gate_with_local_confirmation",
                            "evidence": "risk proxy rebounded",
                        }
                    ]
                ),
                market_volume_signal=pd.DataFrame(
                    [
                        {"metric": "market_date", "value": "2026-07-09"},
                        {"metric": "signal", "value": "volume_expansion"},
                        {"metric": "signal_text", "value": "strong volume expansion"},
                        {"metric": "projected_vs_previous_pct", "value": 1.26},
                        {"metric": "projected_vs_last5_pct", "value": 0.95},
                    ]
                ),
                watchlist_tomorrow_feedback_gate=pd.DataFrame(
                    [
                        {
                            "gate_date": "2026-07-09",
                            "symbol": "000988",
                            "stock_name": "HGT",
                            "gate_level": "block_new_position",
                            "gate_action": "risk_control_first",
                            "allow_new_position": False,
                            "max_position_cap": 0.0,
                            "required_confirmation": "reclaim_level_and_volume_confirmation",
                            "feedback_label": "risk_control_validated",
                        }
                    ]
                ),
                watchlist_profit_rank=pd.DataFrame(
                    [{"date": "2026-07-09", "symbol": "000988", "stock_name": "HGT", "position_cap": 0.08}]
                ),
                generated_at="2026-07-09 23:10:00",
            )

            row = result.iloc[0]
            self.assertEqual(row["symbol"], "000988")
            self.assertEqual(row["composite_action"], "risk_control_first")
            self.assertFalse(bool(row["allow_signal_upgrade"]))
            self.assertFalse(bool(row["allow_new_position"]))
            self.assertEqual(float(row["max_position_cap"]), 0.0)
            self.assertEqual(row["external_risk_level"], "supportive_external_risk")
            self.assertEqual(row["market_volume_signal"], "volume_expansion")
            self.assertIn("tomorrow gate", row["reason"])

            saved = pd.read_csv(base / "watchlist_composite_confirmation_gate.csv", dtype={"symbol": str})
            self.assertEqual(saved.iloc[0]["composite_action"], "risk_control_first")

    def test_supportive_external_and_expanding_volume_can_upgrade_conditional_gate_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            result = build_watchlist_composite_confirmation_gate(
                output_path=base / "watchlist_composite_confirmation_gate.csv",
                overnight_us_market_signal=pd.DataFrame(
                    [
                        {
                            "context_date": "2026-07-09",
                            "external_risk_level": "supportive_external_risk",
                            "external_risk_score": 18,
                            "suggested_gate_action": "allow_normal_gate_with_local_confirmation",
                            "evidence": "risk proxy rebounded",
                        }
                    ]
                ),
                market_volume_signal=pd.DataFrame(
                    [
                        {"metric": "market_date", "value": "2026-07-09"},
                        {"metric": "signal", "value": "volume_expansion"},
                        {"metric": "signal_text", "value": "strong volume expansion"},
                    ]
                ),
                watchlist_tomorrow_feedback_gate=pd.DataFrame(
                    [
                        {
                            "gate_date": "2026-07-09",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "gate_level": "confirmation_required",
                            "gate_action": "conditional_reclaim_only",
                            "allow_new_position": True,
                            "max_position_cap": 0.05,
                            "required_confirmation": "reclaim_level_and_sector_confirmation",
                            "feedback_label": "possible_missed_rebound",
                        }
                    ]
                ),
                watchlist_profit_rank=pd.DataFrame(
                    [{"date": "2026-07-09", "symbol": "300604", "stock_name": "CCT", "position_cap": 0.12}]
                ),
                generated_at="2026-07-09 23:15:00",
            )

            row = result.iloc[0]
            self.assertEqual(row["composite_action"], "confirmed_reclaim_watch")
            self.assertTrue(bool(row["allow_signal_upgrade"]))
            self.assertTrue(bool(row["allow_new_position"]))
            self.assertLessEqual(float(row["max_position_cap"]), 0.05)
            self.assertGreaterEqual(float(row["confidence_score"]), 70.0)
            self.assertIn("external supportive", row["reason"])
            self.assertIn("volume confirmed", row["reason"])

    def test_external_or_volume_risk_blocks_conditional_upgrade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            result = build_watchlist_composite_confirmation_gate(
                output_path=base / "watchlist_composite_confirmation_gate.csv",
                overnight_us_market_signal=pd.DataFrame(
                    [
                        {
                            "context_date": "2026-07-09",
                            "external_risk_level": "high_external_risk",
                            "external_risk_score": 88,
                            "suggested_gate_action": "tighten_tech_growth_gate",
                            "evidence": "SOX fell sharply",
                        }
                    ]
                ),
                market_volume_signal=pd.DataFrame(
                    [
                        {"metric": "market_date", "value": "2026-07-09"},
                        {"metric": "signal", "value": "volume_contraction"},
                        {"metric": "signal_text", "value": "strong volume contraction"},
                    ]
                ),
                watchlist_tomorrow_feedback_gate=pd.DataFrame(
                    [
                        {
                            "gate_date": "2026-07-09",
                            "symbol": "300223",
                            "stock_name": "BJ",
                            "gate_level": "confirmation_required",
                            "gate_action": "conditional_reclaim_only",
                            "allow_new_position": True,
                            "max_position_cap": 0.05,
                            "required_confirmation": "reclaim_level_and_sector_confirmation",
                        }
                    ]
                ),
                generated_at="2026-07-09 23:20:00",
            )

            row = result.iloc[0]
            self.assertEqual(row["composite_action"], "external_or_volume_risk_control")
            self.assertFalse(bool(row["allow_signal_upgrade"]))
            self.assertFalse(bool(row["allow_new_position"]))
            self.assertEqual(float(row["max_position_cap"]), 0.0)
            self.assertIn("external_risk_relief", row["required_confirmation"])
            self.assertLess(float(row["confidence_score"]), 50.0)

    def test_unreliable_external_risk_does_not_block_without_local_volume_risk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            result = build_watchlist_composite_confirmation_gate(
                output_path=base / "watchlist_composite_confirmation_gate.csv",
                overnight_us_market_signal=pd.DataFrame(
                    [
                        {
                            "context_date": "2026-07-09",
                            "external_risk_level": "high_external_risk",
                            "external_risk_score": 84,
                            "suggested_gate_action": "tighten_tech_growth_gate",
                            "evidence": "SOX fell sharply",
                        }
                    ]
                ),
                overnight_signal_scorecard=pd.DataFrame(
                    [
                        {
                            "external_risk_level": "high_external_risk",
                            "suggested_gate_action": "tighten_tech_growth_gate",
                            "settled_records": 6,
                            "risk_warning_validated_count": 1,
                            "risk_warning_overcautious_count": 4,
                            "external_reliability_weight": 0.5,
                            "external_reliability_label": "downweight_external_risk",
                            "external_reliability_reason": "overcautious=4 exceeds validated=1",
                        }
                    ]
                ),
                market_volume_signal=pd.DataFrame(
                    [
                        {"metric": "market_date", "value": "2026-07-09"},
                        {"metric": "signal", "value": "volume_expansion"},
                        {"metric": "signal_text", "value": "strong volume expansion"},
                    ]
                ),
                watchlist_tomorrow_feedback_gate=pd.DataFrame(
                    [
                        {
                            "gate_date": "2026-07-09",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "gate_level": "confirmation_required",
                            "gate_action": "conditional_reclaim_only",
                            "allow_new_position": True,
                            "max_position_cap": 0.05,
                            "required_confirmation": "reclaim_level_and_sector_confirmation",
                        }
                    ]
                ),
                generated_at="2026-07-09 23:25:00",
            )

            row = result.iloc[0]
            self.assertEqual(row["composite_action"], "wait_for_reclaim_confirmation")
            self.assertFalse(bool(row["allow_signal_upgrade"]))
            self.assertFalse(bool(row["allow_new_position"]))
            self.assertEqual(float(row["external_reliability_weight"]), 0.5)
            self.assertEqual(row["external_reliability_label"], "downweight_external_risk")
            self.assertIn("external reliability downweighted", row["reason"])


if __name__ == "__main__":
    unittest.main()
