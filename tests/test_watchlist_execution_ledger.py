from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.watchlist_execution_ledger import build_watchlist_execution_ledger


class WatchlistExecutionLedgerTests(unittest.TestCase):
    def test_scores_risk_first_as_helpful_when_later_prices_break_defense(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            opening = pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-01 09:40:00",
                        "quote_time": "2026-07-01 09:35:00",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "current_price": 100.0,
                        "defense_level": 98.0,
                        "reclaim_level": 103.0,
                        "pressure_level": 110.0,
                        "opening_action_code": "risk_first",
                        "opening_action": "风险控制优先",
                        "allow_new_position": False,
                        "urgency_score": 96,
                    }
                ]
            )
            sizing = pd.DataFrame(
                [
                    {
                        "symbol": "000988",
                        "suggested_new_position_pct": 0.0,
                        "sizing_action_code": "no_new_position",
                        "risk_budget_per_trade_pct": 0.005,
                        "stop_distance_pct": 0.02,
                    }
                ]
            )
            stock_panel = pd.DataFrame(
                [
                    {"date": "2026-07-01", "symbol": "000988", "stock_name": "华工科技", "close": 100.0, "low": 99.0},
                    {"date": "2026-07-02", "symbol": "000988", "stock_name": "华工科技", "close": 94.0, "low": 93.0},
                    {"date": "2026-07-03", "symbol": "000988", "stock_name": "华工科技", "close": 92.0, "low": 90.0},
                    {"date": "2026-07-06", "symbol": "000988", "stock_name": "华工科技", "close": 91.0, "low": 89.0},
                ]
            )

            result = build_watchlist_execution_ledger(
                output_path=output / "watchlist_execution_ledger.csv",
                scorecard_output_path=output / "watchlist_execution_scorecard.csv",
                opening_execution=opening,
                position_sizing=sizing,
                stock_panel=stock_panel,
                generated_at="2026-07-01 09:40:00",
            )

            row = result.ledger.iloc[0]
            self.assertEqual(row["outcome_status"], "settled_3d")
            self.assertAlmostEqual(float(row["return_1d"]), -0.06)
            self.assertTrue(bool(row["risk_triggered_after_decision"]))
            self.assertTrue(bool(row["avoided_loss_flag"]))
            self.assertEqual(row["execution_result_label"], "risk_control_helped")
            score = result.scorecard.iloc[0]
            self.assertEqual(int(score["settled_records"]), 1)
            self.assertEqual(int(score["avoided_loss_count"]), 1)

    def test_marks_no_new_position_as_missed_rebound_after_strong_follow_through(self) -> None:
        opening = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-01 09:40:00",
                    "quote_time": "2026-07-01 09:35:00",
                    "symbol": "300604",
                    "stock_name": "长川科技",
                    "current_price": 100.0,
                    "defense_level": 96.0,
                    "reclaim_level": 103.0,
                    "pressure_level": 110.0,
                    "opening_action_code": "plan_observe",
                    "opening_action": "按计划观察",
                    "allow_new_position": False,
                    "urgency_score": 52,
                }
            ]
        )
        sizing = pd.DataFrame(
            [
                {
                    "symbol": "300604",
                    "suggested_new_position_pct": 0.0,
                    "sizing_action_code": "no_new_position",
                    "risk_budget_per_trade_pct": 0.005,
                    "stop_distance_pct": 0.04,
                }
            ]
        )
        stock_panel = pd.DataFrame(
            [
                {"date": "2026-07-01", "symbol": "300604", "stock_name": "长川科技", "close": 100.0, "low": 99.0},
                {"date": "2026-07-02", "symbol": "300604", "stock_name": "长川科技", "close": 104.0, "low": 101.0},
                {"date": "2026-07-03", "symbol": "300604", "stock_name": "长川科技", "close": 106.0, "low": 103.0},
                {"date": "2026-07-06", "symbol": "300604", "stock_name": "长川科技", "close": 108.0, "low": 105.0},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = build_watchlist_execution_ledger(
                output_path=output / "watchlist_execution_ledger.csv",
                scorecard_output_path=None,
                opening_execution=opening,
                position_sizing=sizing,
                stock_panel=stock_panel,
                generated_at="2026-07-01 09:40:00",
            )

        row = result.ledger.iloc[0]
        self.assertEqual(row["execution_result_label"], "missed_rebound")
        self.assertTrue(bool(row["missed_rebound_flag"]))
        self.assertAlmostEqual(float(row["return_3d"]), 0.08)
        score = result.scorecard.iloc[0]
        self.assertEqual(int(score["missed_rebound_count"]), 1)

    def test_current_day_without_future_prices_stays_pending(self) -> None:
        opening = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-07 15:40:00",
                    "quote_time": "2026-07-07 15:35:00",
                    "symbol": "002415",
                    "stock_name": "海康威视",
                    "current_price": 33.86,
                    "defense_level": 33.18,
                    "reclaim_level": 34.71,
                    "pressure_level": 36.16,
                    "opening_action_code": "plan_observe",
                    "opening_action": "按计划观察",
                    "allow_new_position": False,
                    "urgency_score": 52,
                }
            ]
        )
        stock_panel = pd.DataFrame(
            [{"date": "2026-07-07", "symbol": "002415", "stock_name": "海康威视", "close": 33.86, "low": 33.55}]
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = build_watchlist_execution_ledger(
                output_path=output / "watchlist_execution_ledger.csv",
                scorecard_output_path=None,
                opening_execution=opening,
                position_sizing=pd.DataFrame(),
                stock_panel=stock_panel,
                generated_at="2026-07-07 15:40:00",
            )

        row = result.ledger.iloc[0]
        self.assertEqual(row["outcome_status"], "pending")
        self.assertTrue(pd.isna(row["return_1d"]))
        self.assertEqual(row["execution_result_label"], "pending")
        self.assertEqual(int(result.scorecard.iloc[0]["pending_records"]), 1)

    def test_existing_pending_rows_are_backfilled_when_future_prices_arrive(self) -> None:
        existing = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-07 15:40:00",
                    "decision_date": "2026-07-07",
                    "quote_time": "2026-07-07 15:35:00",
                    "symbol": "000988",
                    "stock_name": "HGT",
                    "reference_price": 100.0,
                    "defense_level": 98.0,
                    "reclaim_level": 103.0,
                    "pressure_level": 110.0,
                    "opening_action_code": "risk_first",
                    "opening_action": "risk first",
                    "allow_new_position": False,
                    "urgency_score": 96,
                    "suggested_new_position_pct": 0.0,
                    "sizing_action_code": "no_new_position",
                    "risk_budget_per_trade_pct": 0.005,
                    "stop_distance_pct": 0.02,
                    "outcome_status": "pending",
                    "next_1d_date": "",
                    "next_3d_date": "",
                    "next_5d_date": "",
                    "return_1d": float("nan"),
                    "return_3d": float("nan"),
                    "return_5d": float("nan"),
                    "min_low_after_decision": float("nan"),
                    "risk_triggered_after_decision": False,
                    "avoided_loss_flag": False,
                    "missed_rebound_flag": False,
                    "execution_result_label": "pending",
                    "source_files": "watchlist_opening_execution.csv;watchlist_position_sizing.csv;watchlist_stock_panel.csv",
                }
            ]
        )
        stock_panel = pd.DataFrame(
            [
                {"date": "2026-07-07", "symbol": "000988", "stock_name": "HGT", "close": 100.0, "low": 99.0},
                {"date": "2026-07-08", "symbol": "000988", "stock_name": "HGT", "close": 94.0, "low": 93.0},
                {"date": "2026-07-09", "symbol": "000988", "stock_name": "HGT", "close": 95.0, "low": 94.0},
                {"date": "2026-07-10", "symbol": "000988", "stock_name": "HGT", "close": 91.0, "low": 89.0},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = build_watchlist_execution_ledger(
                output_path=output / "watchlist_execution_ledger.csv",
                scorecard_output_path=None,
                opening_execution=pd.DataFrame(),
                position_sizing=pd.DataFrame(),
                stock_panel=stock_panel,
                existing_ledger=existing,
                generated_at="2026-07-10 18:00:00",
            )

        row = result.ledger.iloc[0]
        self.assertEqual(row["outcome_status"], "settled_3d")
        self.assertEqual(row["next_1d_date"], "2026-07-08")
        self.assertEqual(row["next_3d_date"], "2026-07-10")
        self.assertAlmostEqual(float(row["return_1d"]), -0.06)
        self.assertAlmostEqual(float(row["return_3d"]), -0.09)
        self.assertTrue(bool(row["risk_triggered_after_decision"]))
        self.assertTrue(bool(row["avoided_loss_flag"]))
        self.assertEqual(row["execution_result_label"], "risk_control_helped")
        self.assertEqual(int(result.scorecard.iloc[0]["settled_records"]), 1)

    def test_missing_quote_time_uses_generated_at_for_decision_date(self) -> None:
        opening = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-09 21:34:32",
                    "quote_time": "",
                    "symbol": "000988",
                    "stock_name": "HGT",
                    "current_price": 159.0,
                    "defense_level": 150.0,
                    "reclaim_level": 162.0,
                    "pressure_level": 180.0,
                    "opening_action_code": "risk_first",
                    "opening_action": "risk first",
                    "allow_new_position": False,
                    "urgency_score": 95,
                }
            ]
        )
        stock_panel = pd.DataFrame(
            [
                {"date": "2026-07-09", "symbol": "000988", "stock_name": "HGT", "close": 159.0, "low": 158.0},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = build_watchlist_execution_ledger(
                output_path=output / "watchlist_execution_ledger.csv",
                scorecard_output_path=None,
                opening_execution=opening,
                position_sizing=pd.DataFrame(),
                stock_panel=stock_panel,
                generated_at="2026-07-09 21:34:32",
            )

        row = result.ledger.iloc[0]
        self.assertEqual(row["decision_date"], "2026-07-09")
        self.assertEqual(row["outcome_status"], "pending")


if __name__ == "__main__":
    unittest.main()
