from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.watchlist_live_confirmation_gate import build_watchlist_live_confirmation_gate


class WatchlistLiveConfirmationGateTests(unittest.TestCase):
    def test_session_observe_only_blocks_intraday_execution_even_with_supportive_composite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            result = build_watchlist_live_confirmation_gate(
                output_path=base / "watchlist_live_confirmation_gate.csv",
                session_signal_gate=pd.DataFrame(
                    [
                        {
                            "session_date": "2026-07-10",
                            "session_phase": "premarket",
                            "daily_signal_scope": "previous_close_model",
                            "execution_mode": "observe_only",
                            "blocks_current_day_confirmation": True,
                            "recommended_action": "observe only",
                        }
                    ]
                ),
                intraday_snapshot=pd.DataFrame(),
                opening_execution=pd.DataFrame(
                    [
                        {
                            "quote_time": "2026-07-10 09:35:00",
                            "symbol": "000988",
                            "stock_name": "HGT",
                            "opening_action_code": "confirmed_small_position_watch",
                            "allow_new_position": True,
                            "position_cap": 0.05,
                        }
                    ]
                ),
                composite_confirmation_gate=pd.DataFrame(
                    [
                        {
                            "gate_date": "2026-07-09",
                            "symbol": "000988",
                            "stock_name": "HGT",
                            "composite_action": "confirmed_reclaim_watch",
                            "allow_signal_upgrade": True,
                            "allow_new_position": True,
                            "max_position_cap": 0.05,
                            "required_confirmation": "reclaim_level_and_sector_confirmation",
                            "confidence_score": 74,
                        }
                    ]
                ),
                generated_at="2026-07-10 09:10:00",
            )

            row = result.iloc[0]
            self.assertEqual(row["live_gate_action"], "observe_only_stale_session")
            self.assertFalse(bool(row["allow_intraday_execution"]))
            self.assertFalse(bool(row["allow_new_position"]))
            self.assertEqual(float(row["max_position_cap"]), 0.0)
            self.assertIn("current_day_live_data", row["required_confirmation"])

    def test_composite_risk_control_dominates_live_price_reclaim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            result = build_watchlist_live_confirmation_gate(
                output_path=base / "watchlist_live_confirmation_gate.csv",
                session_signal_gate=pd.DataFrame(
                    [
                        {
                            "session_date": "2026-07-10",
                            "session_phase": "morning_session",
                            "daily_signal_scope": "previous_close_model",
                            "execution_mode": "live_overlay_required",
                            "blocks_current_day_confirmation": False,
                        }
                    ]
                ),
                intraday_snapshot=pd.DataFrame(
                    [
                        {
                            "quote_time": "2026-07-10 10:05:00",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "current_price": 388.0,
                            "pct_change": 3.2,
                            "quote_status": "live_sina",
                        }
                    ]
                ),
                opening_execution=pd.DataFrame(
                    [
                        {
                            "quote_time": "2026-07-10 10:05:00",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "opening_action_code": "confirmed_small_position_watch",
                            "allow_new_position": True,
                            "position_cap": 0.05,
                            "current_price": 388.0,
                            "reclaim_level": 383.0,
                        }
                    ]
                ),
                composite_confirmation_gate=pd.DataFrame(
                    [
                        {
                            "gate_date": "2026-07-09",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "composite_action": "risk_control_first",
                            "allow_signal_upgrade": False,
                            "allow_new_position": False,
                            "max_position_cap": 0.0,
                            "required_confirmation": "reclaim_level_and_volume_confirmation",
                            "confidence_score": 55,
                        }
                    ]
                ),
                generated_at="2026-07-10 10:05:00",
            )

            row = result.iloc[0]
            self.assertEqual(row["live_gate_action"], "risk_control_first")
            self.assertFalse(bool(row["allow_intraday_execution"]))
            self.assertFalse(bool(row["allow_new_position"]))
            self.assertIn("composite gate", row["reason"])

    def test_confirmed_composite_and_live_reclaim_allow_small_capped_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            result = build_watchlist_live_confirmation_gate(
                output_path=base / "watchlist_live_confirmation_gate.csv",
                session_signal_gate=pd.DataFrame(
                    [
                        {
                            "session_date": "2026-07-10",
                            "session_phase": "morning_session",
                            "daily_signal_scope": "previous_close_model",
                            "execution_mode": "live_overlay_required",
                            "blocks_current_day_confirmation": False,
                        }
                    ]
                ),
                intraday_snapshot=pd.DataFrame(
                    [
                        {
                            "quote_time": "2026-07-10 10:08:00",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "current_price": 386.5,
                            "pct_change": 2.9,
                            "quote_status": "live_sina",
                        }
                    ]
                ),
                opening_execution=pd.DataFrame(
                    [
                        {
                            "quote_time": "2026-07-10 10:08:00",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "opening_action_code": "confirmed_small_position_watch",
                            "allow_new_position": True,
                            "position_cap": 0.05,
                            "current_price": 386.5,
                            "reclaim_level": 383.0,
                        }
                    ]
                ),
                composite_confirmation_gate=pd.DataFrame(
                    [
                        {
                            "gate_date": "2026-07-09",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "composite_action": "confirmed_reclaim_watch",
                            "allow_signal_upgrade": True,
                            "allow_new_position": True,
                            "max_position_cap": 0.05,
                            "required_confirmation": "reclaim_level_and_sector_confirmation",
                            "confidence_score": 78,
                        }
                    ]
                ),
                position_sizing=pd.DataFrame(
                    [
                        {
                            "quote_time": "2026-07-10 10:08:00",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "suggested_new_position_pct": 0.03,
                        }
                    ]
                ),
                generated_at="2026-07-10 10:08:00",
            )

            row = result.iloc[0]
            self.assertEqual(row["live_gate_action"], "confirmed_small_position_watch")
            self.assertTrue(bool(row["allow_intraday_execution"]))
            self.assertTrue(bool(row["allow_new_position"]))
            self.assertEqual(float(row["max_position_cap"]), 0.03)
            self.assertGreaterEqual(float(row["confidence_score"]), 75.0)

            saved = pd.read_csv(base / "watchlist_live_confirmation_gate.csv", dtype={"symbol": str})
            self.assertEqual(saved.iloc[0]["symbol"], "300604")

    def test_live_quote_uses_generated_at_when_quote_time_is_missing(self) -> None:
        result = build_watchlist_live_confirmation_gate(
            session_signal_gate=pd.DataFrame(
                [
                    {
                        "session_date": "2026-07-10",
                        "session_phase": "morning_session",
                        "daily_signal_scope": "previous_close_model",
                        "execution_mode": "live_overlay_required",
                        "blocks_current_day_confirmation": False,
                    }
                ]
            ),
            intraday_snapshot=pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-10 10:08:00",
                        "quote_time": "",
                        "symbol": "300604",
                        "stock_name": "CCT",
                        "current_price": 386.5,
                        "pct_change": 2.9,
                        "quote_status": "live",
                    }
                ]
            ),
            opening_execution=pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-10 10:08:00",
                        "quote_time": "",
                        "symbol": "300604",
                        "stock_name": "CCT",
                        "opening_action_code": "confirmed_small_position_watch",
                        "allow_new_position": True,
                        "position_cap": 0.05,
                        "current_price": 386.5,
                        "reclaim_level": 383.0,
                    }
                ]
            ),
            composite_confirmation_gate=pd.DataFrame(
                [
                    {
                        "gate_date": "2026-07-09",
                        "symbol": "300604",
                        "stock_name": "CCT",
                        "composite_action": "confirmed_reclaim_watch",
                        "allow_signal_upgrade": True,
                        "allow_new_position": True,
                        "max_position_cap": 0.05,
                        "required_confirmation": "reclaim_level_and_sector_confirmation",
                        "confidence_score": 78,
                    }
                ]
            ),
            position_sizing=pd.DataFrame(
                [
                    {
                        "symbol": "300604",
                        "stock_name": "CCT",
                        "suggested_new_position_pct": 0.03,
                    }
                ]
            ),
            generated_at="2026-07-10 10:08:00",
        )

        row = result.iloc[0]
        self.assertEqual(row["live_gate_action"], "confirmed_small_position_watch")
        self.assertEqual(row["quote_time"], "2026-07-10 10:08:00")
        self.assertTrue(bool(row["allow_intraday_execution"]))


if __name__ == "__main__":
    unittest.main()
