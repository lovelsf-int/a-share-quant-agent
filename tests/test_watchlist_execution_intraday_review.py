from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.watchlist_execution_intraday_review import build_watchlist_execution_intraday_review
from a_share_quant_model.workflow import _build_quant_agent_state


class WatchlistExecutionIntradayReviewTests(unittest.TestCase):
    def test_marks_risk_first_validated_when_same_day_low_breaks_defense(self) -> None:
        opening = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-07 15:10:00",
                    "quote_time": "2026-07-07 09:40:00",
                    "symbol": "000988",
                    "stock_name": "华工科技",
                    "open": 149.09,
                    "current_price": 153.59,
                    "defense_level": 150.52,
                    "reclaim_level": 157.43,
                    "pressure_level": 187.66,
                    "opening_action_code": "risk_first",
                    "opening_action": "风险控制优先",
                    "allow_new_position": False,
                    "urgency_score": 96,
                }
            ]
        )
        intraday = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-07 15:10:00",
                    "quote_time": "2026-07-07 15:00:00",
                    "symbol": "000988",
                    "stock_name": "华工科技",
                    "current_price": 153.59,
                    "high": 155.60,
                    "low": 148.01,
                    "quote_status": "live_sina",
                }
            ]
        )
        sizing = pd.DataFrame([{"symbol": "000988", "suggested_new_position_pct": 0.0, "sizing_action_code": "no_new_position"}])

        review = build_watchlist_execution_intraday_review(
            opening_execution=opening,
            intraday_snapshot=intraday,
            position_sizing=sizing,
            generated_at="2026-07-07 15:10:00",
        )

        row = review.iloc[0]
        self.assertEqual(row["same_day_learning_label"], "risk_control_validated")
        self.assertEqual(row["reference_price_source"], "open")
        self.assertAlmostEqual(float(row["reference_price"]), 149.09)
        self.assertTrue(bool(row["defense_broken_intraday"]))
        self.assertAlmostEqual(float(row["same_day_return"]), 153.59 / 149.09 - 1.0)
        self.assertAlmostEqual(float(row["intraday_low_return_from_reference"]), 148.01 / 149.09 - 1.0)

    def test_missing_quote_time_uses_generated_at_for_decision_fields(self) -> None:
        opening = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-10 17:50:32",
                    "quote_time": "",
                    "symbol": "000988",
                    "stock_name": "HGT",
                    "open": 165.98,
                    "current_price": 158.07,
                    "defense_level": 150.0,
                    "reclaim_level": 162.0,
                    "pressure_level": 180.0,
                    "opening_action_code": "zero_cap_observe",
                    "opening_action": "observe",
                    "allow_new_position": False,
                }
            ]
        )
        intraday = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-10 17:50:32",
                    "quote_time": "",
                    "symbol": "000988",
                    "stock_name": "HGT",
                    "current_price": 158.07,
                    "high": 168.98,
                    "low": 157.8,
                }
            ]
        )

        review = build_watchlist_execution_intraday_review(
            opening_execution=opening,
            intraday_snapshot=intraday,
            position_sizing=pd.DataFrame(),
        )

        row = review.iloc[0]
        self.assertEqual(row["decision_date"], "2026-07-10")
        self.assertEqual(row["quote_time"], "2026-07-10 17:50:32")
        self.assertEqual(row["generated_at"], "2026-07-10 17:50:32")

    def test_quant_agent_state_summarizes_intraday_execution_learning(self) -> None:
        review = pd.DataFrame(
            [
                {
                    "symbol": "000988",
                    "stock_name": "华工科技",
                    "same_day_learning_label": "risk_control_validated",
                    "defense_broken_intraday": True,
                    "possible_missed_rebound": False,
                    "same_day_return": 0.01,
                },
                {
                    "symbol": "300604",
                    "stock_name": "长川科技",
                    "same_day_learning_label": "possible_missed_rebound",
                    "defense_broken_intraday": False,
                    "possible_missed_rebound": True,
                    "same_day_return": 0.04,
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            _, summary_path, state = _build_quant_agent_state(
                Path(tmp),
                started_at="2026-07-07 15:00:00",
                finished_at="2026-07-07 15:10:00",
                duration_seconds=10.0,
                index_latest=pd.DataFrame(),
                industry_latest=pd.DataFrame(),
                watchlist_focus=pd.DataFrame(),
                final_decisions=pd.DataFrame(),
                trade_gate_summary=pd.DataFrame(),
                model_health=pd.DataFrame(),
                data_health=pd.DataFrame(),
                reliability_alerts=pd.DataFrame(),
                live_scorecard=pd.DataFrame(),
                watchlist_execution_intraday_review=review,
            )
            summary = pd.read_csv(summary_path, encoding="utf-8-sig")

        learning = state["watchlist_execution_intraday_learning"]
        self.assertEqual(learning["records"], 2)
        self.assertEqual(learning["risk_control_validated_count"], 1)
        self.assertEqual(learning["possible_missed_rebound_count"], 1)
        self.assertIn("watchlist_execution_intraday_learning_status", set(summary["metric"]))


if __name__ == "__main__":
    unittest.main()
