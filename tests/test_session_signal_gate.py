import unittest
from datetime import datetime

import pandas as pd

from a_share_quant_model.session_signal_gate import build_session_signal_gate


class SessionSignalGateTests(unittest.TestCase):
    def test_premarket_previous_close_model_without_live_data_is_observe_only(self):
        result = build_session_signal_gate(
            final_decisions=pd.DataFrame(
                [
                    {
                        "module_key": "watchlist",
                        "entity_name": "华工科技",
                        "date": "2026-07-06",
                        "freshness_source_date": "2026-07-06",
                    }
                ]
            ),
            market_volume_signal=pd.DataFrame(),
            watchlist_intraday_snapshot=pd.DataFrame(),
            now=datetime(2026, 7, 7, 8, 45),
        )

        row = result.iloc[0]
        self.assertEqual(row["session_phase"], "premarket")
        self.assertEqual(row["daily_signal_scope"], "previous_close_model")
        self.assertFalse(bool(row["current_day_live_available"]))
        self.assertEqual(row["execution_mode"], "observe_only")
        self.assertTrue(bool(row["blocks_current_day_confirmation"]))

    def test_intraday_live_data_requires_live_overlay_not_fresh_daily_model(self):
        result = build_session_signal_gate(
            final_decisions=pd.DataFrame(
                [
                    {
                        "module_key": "watchlist",
                        "entity_name": "华工科技",
                        "date": "2026-07-06",
                        "freshness_source_date": "2026-07-06",
                    }
                ]
            ),
            market_volume_signal=pd.DataFrame([{"metric": "market_date", "value": "2026-07-07"}]),
            watchlist_intraday_snapshot=pd.DataFrame(
                [
                    {
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "quote_time": "2026-07-07 10:30:00",
                        "pct_change": 1.2,
                    }
                ]
            ),
            now=datetime(2026, 7, 7, 10, 45),
        )

        row = result.iloc[0]
        self.assertEqual(row["session_phase"], "morning_session")
        self.assertEqual(row["daily_signal_scope"], "previous_close_model")
        self.assertTrue(bool(row["current_day_live_available"]))
        self.assertEqual(row["execution_mode"], "live_overlay_required")
        self.assertFalse(bool(row["blocks_current_day_confirmation"]))

    def test_after_close_current_daily_model_can_be_marked_current_close(self):
        result = build_session_signal_gate(
            final_decisions=pd.DataFrame(
                [
                    {
                        "module_key": "watchlist",
                        "entity_name": "华工科技",
                        "date": "2026-07-07",
                        "freshness_source_date": "2026-07-07",
                    }
                ]
            ),
            market_volume_signal=pd.DataFrame([{"metric": "market_date", "value": "2026-07-07"}]),
            watchlist_intraday_snapshot=pd.DataFrame(),
            now=datetime(2026, 7, 7, 16, 10),
        )

        row = result.iloc[0]
        self.assertEqual(row["session_phase"], "after_close")
        self.assertEqual(row["daily_signal_scope"], "current_close_model")
        self.assertEqual(row["execution_mode"], "close_model_available")
        self.assertFalse(bool(row["blocks_current_day_confirmation"]))


if __name__ == "__main__":
    unittest.main()
