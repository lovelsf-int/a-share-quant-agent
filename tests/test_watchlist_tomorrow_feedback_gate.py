from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.watchlist_morning_plan import build_watchlist_morning_plan
from a_share_quant_model.watchlist_tomorrow_feedback_gate import build_watchlist_tomorrow_feedback_gate


class WatchlistTomorrowFeedbackGateTests(unittest.TestCase):
    def test_risk_control_feedback_blocks_next_day_new_position(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            result = build_watchlist_tomorrow_feedback_gate(
                output_path=base / "watchlist_tomorrow_feedback_gate.csv",
                agent_self_review=pd.DataFrame(
                    [
                        {
                            "review_type": "tomorrow_downweight",
                            "subject": "华工科技",
                            "status": "谨慎",
                            "priority_score": 76.65,
                            "evidence": "edge=-1.65%; cap=0.00%",
                            "tomorrow_action": "除非模型边际转正且实时价格收复关键位，否则继续降权或只观察。",
                            "source_files": "final_signal_decisions.csv",
                        }
                    ]
                ),
                watchlist_execution_intraday_review=pd.DataFrame(
                    [
                        {
                            "decision_date": "2026-07-09",
                            "symbol": "000988",
                            "stock_name": "华工科技",
                            "same_day_learning_label": "risk_control_validated",
                            "defense_broken_intraday": True,
                            "intraday_low_return_from_reference": -0.044,
                            "evidence": "defense broken intraday",
                        }
                    ]
                ),
                watchlist_execution_scorecard=pd.DataFrame(),
                watchlist_profit_rank=pd.DataFrame(
                    [
                        {
                            "date": "2026-07-09",
                            "symbol": "000988",
                            "stock_name": "华工科技",
                            "position_cap": 0.10,
                            "model_edge": -0.0165,
                            "risk_adjusted_score": 21.36,
                        }
                    ]
                ),
                generated_at="2026-07-09 22:30:00",
            )

            row = result.iloc[0]
            self.assertEqual(row["symbol"], "000988")
            self.assertEqual(row["gate_level"], "block_new_position")
            self.assertEqual(row["gate_action"], "risk_control_first")
            self.assertFalse(bool(row["allow_new_position"]))
            self.assertEqual(float(row["max_position_cap"]), 0.0)
            self.assertIn("reclaim", row["required_confirmation"])
            self.assertIn("risk_control_validated", row["feedback_label"])

            saved = pd.read_csv(base / "watchlist_tomorrow_feedback_gate.csv", dtype={"symbol": str})
            self.assertEqual(saved.iloc[0]["gate_action"], "risk_control_first")

    def test_possible_missed_rebound_allows_only_small_confirmed_reclaim_trade(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            result = build_watchlist_tomorrow_feedback_gate(
                output_path=base / "watchlist_tomorrow_feedback_gate.csv",
                watchlist_execution_intraday_review=pd.DataFrame(
                    [
                        {
                            "decision_date": "2026-07-09",
                            "symbol": "300604",
                            "stock_name": "长川科技",
                            "same_day_learning_label": "possible_missed_rebound",
                            "reclaim_touched_intraday": True,
                            "same_day_return": 0.046,
                            "evidence": "reclaimed after defensive open",
                        }
                    ]
                ),
                watchlist_profit_rank=pd.DataFrame(
                    [
                        {
                            "date": "2026-07-09",
                            "symbol": "300604",
                            "stock_name": "长川科技",
                            "position_cap": 0.12,
                            "model_edge": 0.025,
                            "risk_adjusted_score": 66.0,
                        }
                    ]
                ),
                generated_at="2026-07-09 22:35:00",
            )

            row = result.iloc[0]
            self.assertEqual(row["gate_level"], "confirmation_required")
            self.assertEqual(row["gate_action"], "conditional_reclaim_only")
            self.assertTrue(bool(row["allow_new_position"]))
            self.assertLessEqual(float(row["max_position_cap"]), 0.05)
            self.assertIn("sector", row["required_confirmation"])

    def test_morning_plan_applies_tomorrow_gate_before_stance_and_position(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "date": "2026-07-09",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "close": 153.59,
                        "pct_change": 1.8,
                        "prob_up": 0.64,
                        "ma20": 146.0,
                    }
                ]
            ).to_csv(base / "watchlist_stock_focus.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "date": "2026-07-09",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "position_cap": 0.10,
                        "risk_adjusted_score": 68.0,
                        "prob_up": 0.64,
                    }
                ]
            ).to_csv(base / "watchlist_profit_rank.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "as_of": "2026-07-09",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "confirmation_score": 0.67,
                    }
                ]
            ).to_csv(base / "watchlist_sector_confirmation.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "as_of": "2026-07-09",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "blended_next_day_up_prob": 0.70,
                        "historical_reversal_prob": 0.63,
                        "move_setup": "rebound_setup",
                        "key_levels": "near_stop=146.00;reclaim=153.00",
                    }
                ]
            ).to_csv(base / "watchlist_reversal_setup.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-09 22:30:00",
                        "gate_date": "2026-07-09",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "gate_level": "block_new_position",
                        "gate_action": "risk_control_first",
                        "allow_new_position": False,
                        "max_position_cap": 0.0,
                        "required_confirmation": "reclaim_level_and_volume_confirmation",
                        "gate_reason": "risk-control feedback validated",
                    }
                ]
            ).to_csv(base / "watchlist_tomorrow_feedback_gate.csv", index=False, encoding="utf-8-sig")

            plan = build_watchlist_morning_plan(
                output_path=base / "watchlist_morning_plan.csv",
                watchlist_path=base / "watchlist_stock_focus.csv",
                profit_rank_path=base / "watchlist_profit_rank.csv",
                sector_confirmation_path=base / "watchlist_sector_confirmation.csv",
                reversal_setup_path=base / "watchlist_reversal_setup.csv",
                stock_panel_path=base / "missing_stock_panel.csv",
                tomorrow_feedback_gate_path=base / "watchlist_tomorrow_feedback_gate.csv",
                generated_at="2026-07-09 22:40:00",
            )

            row = plan.iloc[0]
            self.assertEqual(float(row["position_cap"]), 0.0)
            self.assertEqual(row["morning_stance"], "risk_control_first")
            self.assertEqual(row["primary_action"], "reduce_on_weak_rebound")
            self.assertEqual(row["tomorrow_gate_action"], "risk_control_first")
            self.assertFalse(bool(row["tomorrow_allow_new_position"]))
            self.assertIn("risk-control feedback", row["tomorrow_gate_reason"])
            self.assertIn("tomorrow_gate", row["reason"])


if __name__ == "__main__":
    unittest.main()
