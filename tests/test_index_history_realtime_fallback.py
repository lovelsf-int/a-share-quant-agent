from __future__ import annotations

import unittest

import pandas as pd

from a_share_quant_model.akshare_data import augment_index_history_with_eastmoney_klines, augment_index_history_with_sina_spot


class IndexHistoryRealtimeFallbackTests(unittest.TestCase):
    def test_augments_lagging_index_history_with_newer_eastmoney_kline(self) -> None:
        base = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2026-07-06"),
                    "symbol": "sh000001",
                    "open": 4059.194,
                    "high": 4060.069,
                    "low": 4005.414,
                    "close": 4041.238,
                    "volume": 59036490300,
                }
            ]
        )
        klines = [
            "2026-07-06,4059.19,4041.24,4060.07,4005.41,590364903,1432112821099.20,1.35,-0.06,-2.40,1.22",
            "2026-07-07,4019.49,3990.24,4028.51,3971.71,514453091,1196371087894.40,1.41,-1.26,-51.00,1.07",
        ]

        result = augment_index_history_with_eastmoney_klines(base, symbol="sh000001", klines=klines)

        self.assertEqual(result["date"].dt.strftime("%Y-%m-%d").tolist(), ["2026-07-06", "2026-07-07"])
        latest = result.iloc[-1]
        self.assertEqual(latest["symbol"], "sh000001")
        self.assertAlmostEqual(float(latest["close"]), 3990.24)
        self.assertEqual(int(latest["volume"]), 51445309100)

    def test_augments_current_day_from_sina_index_spot(self) -> None:
        base = pd.DataFrame(
            [
                {
                    "date": pd.Timestamp("2026-07-06"),
                    "symbol": "sh000001",
                    "open": 4059.194,
                    "high": 4060.069,
                    "low": 4005.414,
                    "close": 4041.238,
                    "volume": 59036490300,
                }
            ]
        )
        spot = pd.DataFrame(
            [
                {
                    "代码": "sh000001",
                    "名称": "上证指数",
                    "最新价": 3990.2353,
                    "今开": 4019.4942,
                    "最高": 4028.5139,
                    "最低": 3971.7126,
                    "成交量": 514453091,
                }
            ]
        )

        result = augment_index_history_with_sina_spot(base, symbol="sh000001", spot=spot, trade_date="2026-07-07")

        self.assertEqual(result["date"].dt.strftime("%Y-%m-%d").tolist(), ["2026-07-06", "2026-07-07"])
        latest = result.iloc[-1]
        self.assertAlmostEqual(float(latest["close"]), 3990.2353)
        self.assertEqual(int(latest["volume"]), 51445309100)


if __name__ == "__main__":
    unittest.main()
