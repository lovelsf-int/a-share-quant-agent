from __future__ import annotations

import json
import unittest
from urllib.error import URLError
from unittest.mock import patch

from a_share_quant_model.watchlist_intraday import fetch_watchlist_intraday_snapshot


class _Response:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class _RawResponse:
    def __init__(self, text: str) -> None:
        self._text = text

    def read(self) -> bytes:
        return self._text.encode("gbk")


class WatchlistIntradayTests(unittest.TestCase):
    def test_eastmoney_snapshot_exposes_time_fields_when_quote_time_is_unavailable(self) -> None:
        payload = {
            "data": {
                "diff": [
                    {
                        "f12": "000988",
                        "f14": "HGT",
                        "f2": 158.07,
                        "f3": -0.58,
                        "f4": -0.93,
                        "f5": 737614,
                        "f6": 12113923352.05,
                        "f15": 168.98,
                        "f16": 157.8,
                        "f17": 165.98,
                        "f18": 159.0,
                        "f20": 158939812895,
                        "f21": 158858082802,
                        "f62": -266019888,
                        "f184": -2.2,
                    }
                ]
            }
        }

        with patch("a_share_quant_model.watchlist_intraday.urlopen", return_value=_Response(payload)):
            frame = fetch_watchlist_intraday_snapshot(symbols={"000988": "HGT"})

        row = frame.iloc[0]
        self.assertIn("quote_time", frame.columns)
        self.assertIn("trade_date", frame.columns)
        self.assertEqual(row["quote_time"], row["generated_at"])
        self.assertEqual(row["trade_date"], str(row["generated_at"])[:10])
        self.assertEqual(row["quote_status"], "live")

    def test_sina_fallback_exposes_trade_date_from_quote_time(self) -> None:
        values = [""] * 32
        values[0] = "HGT"
        values[1] = "165.98"
        values[2] = "159.00"
        values[3] = "158.07"
        values[4] = "168.98"
        values[5] = "157.80"
        values[8] = "737614"
        values[9] = "12113923352.05"
        values[30] = "2026-07-10"
        values[31] = "15:35:15"
        sina_text = f'var hq_str_sz000988="{",".join(values)}";'
        calls = {"count": 0}

        def fake_urlopen(_request: object, timeout: float = 0) -> _RawResponse:
            calls["count"] += 1
            if calls["count"] <= 3:
                raise URLError("eastmoney failed")
            return _RawResponse(sina_text)

        with patch("a_share_quant_model.watchlist_intraday.urlopen", side_effect=fake_urlopen):
            frame = fetch_watchlist_intraday_snapshot(symbols={"000988": "HGT"})

        row = frame.iloc[0]
        self.assertIn("trade_date", frame.columns)
        self.assertEqual(row["quote_time"], "2026-07-10 15:35:15")
        self.assertEqual(row["trade_date"], "2026-07-10")
        self.assertEqual(row["quote_status"], "live_sina")


if __name__ == "__main__":
    unittest.main()
