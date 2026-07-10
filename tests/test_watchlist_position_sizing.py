import unittest

import pandas as pd

from a_share_quant_model.watchlist_position_sizing import build_watchlist_position_sizing


class WatchlistPositionSizingTests(unittest.TestCase):
    def test_zero_new_position_when_opening_execution_disallows_add(self):
        result = build_watchlist_position_sizing(
            opening_execution=pd.DataFrame(
                [
                    {
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "current_price": 153.59,
                        "defense_level": 150.52,
                        "position_cap": 0.02625,
                        "allow_new_position": False,
                        "opening_action_code": "risk_first",
                        "urgency_score": 96,
                    }
                ]
            ),
            risk_budget_per_trade_pct=0.005,
        )

        row = result.iloc[0]
        self.assertEqual(row["sizing_action_code"], "no_new_position")
        self.assertEqual(float(row["suggested_new_position_pct"]), 0.0)
        self.assertFalse(bool(row["allow_new_position"]))

    def test_uses_model_cap_when_risk_budget_allows_more(self):
        result = build_watchlist_position_sizing(
            opening_execution=pd.DataFrame(
                [
                    {
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "current_price": 153.5,
                        "defense_level": 146.0,
                        "position_cap": 0.08,
                        "allow_new_position": True,
                        "opening_action_code": "confirmed_small_position_watch",
                        "urgency_score": 58,
                    }
                ]
            ),
            risk_budget_per_trade_pct=0.005,
        )

        row = result.iloc[0]
        self.assertEqual(row["sizing_action_code"], "use_model_cap")
        self.assertAlmostEqual(float(row["stop_distance_pct"]), (153.5 - 146.0) / 153.5, places=6)
        self.assertAlmostEqual(float(row["suggested_new_position_pct"]), 0.08, places=6)
        self.assertAlmostEqual(float(row["estimated_loss_at_stop_pct"]), 0.08 * ((153.5 - 146.0) / 153.5), places=6)

    def test_risk_budget_caps_wide_stop_even_when_model_cap_is_higher(self):
        result = build_watchlist_position_sizing(
            opening_execution=pd.DataFrame(
                [
                    {
                        "symbol": "300604",
                        "stock_name": "长川科技",
                        "current_price": 100.0,
                        "defense_level": 90.0,
                        "position_cap": 0.12,
                        "allow_new_position": True,
                        "opening_action_code": "confirmed_small_position_watch",
                        "urgency_score": 55,
                    }
                ]
            ),
            risk_budget_per_trade_pct=0.005,
        )

        row = result.iloc[0]
        self.assertEqual(row["sizing_action_code"], "risk_budget_cap")
        self.assertAlmostEqual(float(row["risk_budget_position_pct"]), 0.05, places=6)
        self.assertAlmostEqual(float(row["suggested_new_position_pct"]), 0.05, places=6)

    def test_missing_stop_level_blocks_position_sizing(self):
        result = build_watchlist_position_sizing(
            opening_execution=pd.DataFrame(
                [
                    {
                        "symbol": "002415",
                        "stock_name": "海康威视",
                        "current_price": 33.86,
                        "defense_level": "",
                        "position_cap": 0.05,
                        "allow_new_position": True,
                        "opening_action_code": "confirmed_small_position_watch",
                        "urgency_score": 55,
                    }
                ]
            ),
            risk_budget_per_trade_pct=0.005,
        )

        row = result.iloc[0]
        self.assertEqual(row["sizing_action_code"], "missing_stop")
        self.assertEqual(float(row["suggested_new_position_pct"]), 0.0)


if __name__ == "__main__":
    unittest.main()
