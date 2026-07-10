import unittest

import pandas as pd

from a_share_quant_model.watchlist_opening_execution import build_watchlist_opening_execution


class WatchlistOpeningExecutionTests(unittest.TestCase):
    def test_gap_down_below_defense_triggers_risk_first(self):
        result = build_watchlist_opening_execution(
            intraday_snapshot=pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-07 09:32:00",
                        "quote_time": "2026-07-07 09:31:30",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "open": 144.0,
                        "current_price": 145.0,
                        "previous_close": 149.7,
                        "pct_change": -3.14,
                    }
                ]
            ),
            morning_plan=pd.DataFrame(
                [
                    {
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "defense_level": 146.0,
                        "reclaim_level": 153.0,
                        "pressure_level": 156.0,
                        "position_cap": 0.0,
                        "sector_confirmation_score": 0.48,
                        "gap_down_plan": "if breaks 146.00: reduce/avoid",
                    }
                ]
            ),
            session_signal_gate=pd.DataFrame(
                [
                    {
                        "daily_signal_scope": "previous_close_model",
                        "execution_mode": "live_overlay_required",
                        "blocks_current_day_confirmation": False,
                    }
                ]
            ),
        )

        row = result.iloc[0]
        self.assertEqual(row["opening_scenario"], "gap_down")
        self.assertEqual(row["opening_price_zone"], "open_below_defense")
        self.assertEqual(row["opening_action_code"], "risk_first")
        self.assertFalse(bool(row["allow_new_position"]))
        self.assertGreaterEqual(int(row["urgency_score"]), 90)

    def test_gap_up_near_pressure_does_not_chase_even_with_live_overlay(self):
        result = build_watchlist_opening_execution(
            intraday_snapshot=pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-07 09:40:00",
                        "quote_time": "2026-07-07 09:39:30",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "open": 154.5,
                        "current_price": 156.2,
                        "previous_close": 149.7,
                        "pct_change": 4.34,
                    }
                ]
            ),
            morning_plan=pd.DataFrame(
                [
                    {
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "defense_level": 146.0,
                        "reclaim_level": 153.0,
                        "pressure_level": 156.0,
                        "position_cap": 0.0,
                        "sector_confirmation_score": 0.62,
                        "gap_up_plan": "if opens above 153.00: observe; if fails near 156.00: reduce into rebound",
                    }
                ]
            ),
            session_signal_gate=pd.DataFrame(
                [
                    {
                        "daily_signal_scope": "previous_close_model",
                        "execution_mode": "live_overlay_required",
                        "blocks_current_day_confirmation": False,
                    }
                ]
            ),
        )

        row = result.iloc[0]
        self.assertEqual(row["opening_scenario"], "gap_up")
        self.assertEqual(row["execution_permission"], "live_overlay_only")
        self.assertEqual(row["opening_action_code"], "do_not_chase")
        self.assertFalse(bool(row["allow_new_position"]))

    def test_current_close_model_can_allow_small_position_after_reclaim(self):
        result = build_watchlist_opening_execution(
            intraday_snapshot=pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-07 14:10:00",
                        "quote_time": "2026-07-07 14:09:30",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "open": 150.0,
                        "current_price": 153.5,
                        "previous_close": 149.7,
                        "pct_change": 2.54,
                    }
                ]
            ),
            morning_plan=pd.DataFrame(
                [
                    {
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "defense_level": 146.0,
                        "reclaim_level": 153.0,
                        "pressure_level": 156.0,
                        "position_cap": 0.08,
                        "sector_confirmation_score": 0.66,
                        "flat_open_plan": "if holds 146.00 and reclaims 153.00: wait",
                    }
                ]
            ),
            session_signal_gate=pd.DataFrame(
                [
                    {
                        "daily_signal_scope": "current_close_model",
                        "execution_mode": "close_model_available",
                        "blocks_current_day_confirmation": False,
                    }
                ]
            ),
        )

        row = result.iloc[0]
        self.assertEqual(row["opening_scenario"], "flat_open")
        self.assertEqual(row["execution_permission"], "close_model_available")
        self.assertEqual(row["opening_action_code"], "confirmed_small_position_watch")
        self.assertTrue(bool(row["allow_new_position"]))


if __name__ == "__main__":
    unittest.main()
