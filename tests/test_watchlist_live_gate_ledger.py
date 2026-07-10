from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.watchlist_live_gate_ledger import build_watchlist_live_gate_ledger


class WatchlistLiveGateLedgerTests(unittest.TestCase):
    def test_scores_risk_control_as_avoided_loss_after_negative_follow_through(self) -> None:
        live_gate = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-01 09:40:00",
                    "quote_time": "2026-07-01 09:35:00",
                    "symbol": "000988",
                    "stock_name": "HGT",
                    "current_price": 100.0,
                    "reference_price": 100.0,
                    "live_gate_action": "risk_control_first",
                    "allow_intraday_execution": False,
                    "allow_new_position": False,
                    "max_position_cap": 0.0,
                    "required_confirmation": "break_reclaim_with_volume",
                    "composite_action": "risk_control_first",
                    "opening_action_code": "risk_first",
                }
            ]
        )
        stock_panel = pd.DataFrame(
            [
                {"date": "2026-07-01", "symbol": "000988", "close": 100.0, "low": 99.0},
                {"date": "2026-07-02", "symbol": "000988", "close": 96.0, "low": 95.0},
                {"date": "2026-07-03", "symbol": "000988", "close": 94.0, "low": 93.0},
                {"date": "2026-07-06", "symbol": "000988", "close": 92.0, "low": 91.0},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = build_watchlist_live_gate_ledger(
                output_path=output / "watchlist_live_gate_ledger.csv",
                scorecard_output_path=output / "watchlist_live_gate_scorecard.csv",
                live_confirmation_gate=live_gate,
                stock_panel=stock_panel,
                generated_at="2026-07-01 09:40:00",
            )

        row = result.ledger.iloc[0]
        self.assertEqual(row["outcome_status"], "settled_3d")
        self.assertAlmostEqual(float(row["return_3d"]), -0.08)
        self.assertTrue(bool(row["avoided_loss_flag"]))
        self.assertFalse(bool(row["missed_rebound_flag"]))
        self.assertEqual(row["live_gate_result_label"], "avoided_loss")
        score = result.scorecard.iloc[0]
        self.assertEqual(score["live_gate_action"], "risk_control_first")
        self.assertEqual(int(score["settled_records"]), 1)
        self.assertEqual(int(score["avoided_loss_count"]), 1)

    def test_marks_defensive_gate_as_missed_rebound_after_strong_follow_through(self) -> None:
        live_gate = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-01 09:40:00",
                    "quote_time": "2026-07-01 09:35:00",
                    "symbol": "300604",
                    "stock_name": "CCT",
                    "current_price": 100.0,
                    "live_gate_action": "risk_control_first",
                    "allow_intraday_execution": False,
                    "allow_new_position": False,
                    "max_position_cap": 0.0,
                    "required_confirmation": "wait_for_reclaim",
                    "composite_action": "risk_control_first",
                    "opening_action_code": "plan_observe",
                }
            ]
        )
        stock_panel = pd.DataFrame(
            [
                {"date": "2026-07-01", "symbol": "300604", "close": 100.0},
                {"date": "2026-07-02", "symbol": "300604", "close": 103.0},
                {"date": "2026-07-03", "symbol": "300604", "close": 105.0},
                {"date": "2026-07-06", "symbol": "300604", "close": 108.0},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = build_watchlist_live_gate_ledger(
                output_path=output / "watchlist_live_gate_ledger.csv",
                scorecard_output_path=None,
                live_confirmation_gate=live_gate,
                stock_panel=stock_panel,
                generated_at="2026-07-01 09:40:00",
            )

        row = result.ledger.iloc[0]
        self.assertEqual(row["live_gate_result_label"], "missed_rebound")
        self.assertTrue(bool(row["missed_rebound_flag"]))
        self.assertAlmostEqual(float(row["return_3d"]), 0.08)
        self.assertEqual(int(result.scorecard.iloc[0]["missed_rebound_count"]), 1)

    def test_scores_confirmed_small_position_as_confirmed_gain(self) -> None:
        live_gate = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-01 09:40:00",
                    "quote_time": "2026-07-01 09:35:00",
                    "symbol": "300223",
                    "stock_name": "BJJC",
                    "current_price": 100.0,
                    "live_gate_action": "confirmed_small_position_watch",
                    "allow_intraday_execution": True,
                    "allow_new_position": True,
                    "max_position_cap": 0.08,
                    "required_confirmation": "already_confirmed",
                    "composite_action": "confirmed_small_position_watch",
                    "opening_action_code": "small_position_watch",
                }
            ]
        )
        stock_panel = pd.DataFrame(
            [
                {"date": "2026-07-01", "symbol": "300223", "close": 100.0},
                {"date": "2026-07-02", "symbol": "300223", "close": 101.0},
                {"date": "2026-07-03", "symbol": "300223", "close": 102.0},
                {"date": "2026-07-06", "symbol": "300223", "close": 103.0},
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = build_watchlist_live_gate_ledger(
                output_path=output / "watchlist_live_gate_ledger.csv",
                scorecard_output_path=None,
                live_confirmation_gate=live_gate,
                stock_panel=stock_panel,
                generated_at="2026-07-01 09:40:00",
            )

        row = result.ledger.iloc[0]
        self.assertEqual(row["live_gate_result_label"], "confirmed_gain")
        self.assertTrue(bool(row["confirmed_gain_flag"]))
        self.assertEqual(int(result.scorecard.iloc[0]["confirmed_gain_count"]), 1)
        self.assertAlmostEqual(float(result.scorecard.iloc[0]["confirmed_gain_rate"]), 1.0)

    def test_current_day_without_future_prices_stays_pending(self) -> None:
        live_gate = pd.DataFrame(
            [
                {
                    "generated_at": "2026-07-09 21:34:32",
                    "quote_time": "",
                    "symbol": "002415",
                    "stock_name": "HKWS",
                    "current_price": 33.86,
                    "live_gate_action": "risk_control_first",
                    "allow_intraday_execution": False,
                    "allow_new_position": False,
                    "max_position_cap": 0.0,
                }
            ]
        )
        stock_panel = pd.DataFrame(
            [{"date": "2026-07-09", "symbol": "002415", "close": 33.86, "low": 33.55}]
        )

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            result = build_watchlist_live_gate_ledger(
                output_path=output / "watchlist_live_gate_ledger.csv",
                scorecard_output_path=None,
                live_confirmation_gate=live_gate,
                stock_panel=stock_panel,
                generated_at="2026-07-09 21:34:32",
            )

        row = result.ledger.iloc[0]
        self.assertEqual(row["decision_date"], "2026-07-09")
        self.assertEqual(row["outcome_status"], "pending")
        self.assertTrue(pd.isna(row["return_1d"]))
        self.assertEqual(row["live_gate_result_label"], "pending")
        self.assertEqual(int(result.scorecard.iloc[0]["pending_records"]), 1)


if __name__ == "__main__":
    unittest.main()
