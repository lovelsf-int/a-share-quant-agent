from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Mapping
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from .akshare_data import DEFAULT_WATCHLIST_STOCKS


EASTMONEY_QUOTE_URL = "https://push2.eastmoney.com/api/qt/ulist.np/get"
SINA_QUOTE_URL = "https://hq.sinajs.cn/list="
QUOTE_FIELDS = "f12,f14,f2,f3,f4,f5,f6,f15,f16,f17,f18,f20,f21,f62,f184"


def _market_prefix(symbol: str) -> str:
    value = str(symbol).strip().zfill(6)
    if value.startswith(("6", "5", "9")):
        return "1"
    return "0"


def _to_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _symbol_map(symbols: Mapping[str, str] | None = None) -> dict[str, str]:
    source = symbols or DEFAULT_WATCHLIST_STOCKS
    return {str(symbol).zfill(6): str(name) for symbol, name in source.items()}


def _fetch_sina_snapshot(stock_map: dict[str, str], *, timeout: float) -> pd.DataFrame:
    sina_symbols = ",".join(f"sh{symbol}" if _market_prefix(symbol) == "1" else f"sz{symbol}" for symbol in stock_map)
    request = Request(
        f"{SINA_QUOTE_URL}{sina_symbols}",
        headers={
            "Referer": "https://finance.sina.com.cn/",
            "User-Agent": "Mozilla/5.0",
        },
    )
    text = urlopen(request, timeout=timeout).read().decode("gbk", errors="ignore")
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    by_symbol: dict[str, list[str]] = {}
    for line in text.splitlines():
        if "hq_str_" not in line or '="' not in line:
            continue
        code = line.split("hq_str_", 1)[1].split("=", 1)[0]
        symbol = code[-6:]
        values = line.split('="', 1)[1].rsplit('"', 1)[0].split(",")
        by_symbol[symbol] = values

    records: list[dict[str, object]] = []
    for symbol, name in stock_map.items():
        values = by_symbol.get(symbol, [])
        open_price = _to_float(values[1]) if len(values) > 1 else float("nan")
        previous_close = _to_float(values[2]) if len(values) > 2 else float("nan")
        current = _to_float(values[3]) if len(values) > 3 else float("nan")
        high = _to_float(values[4]) if len(values) > 4 else float("nan")
        low = _to_float(values[5]) if len(values) > 5 else float("nan")
        volume = _to_float(values[8]) if len(values) > 8 else float("nan")
        amount = _to_float(values[9]) if len(values) > 9 else float("nan")
        change_amount = current - previous_close if pd.notna(current) and pd.notna(previous_close) else float("nan")
        pct_change = change_amount / previous_close * 100.0 if pd.notna(change_amount) and previous_close else float("nan")
        quote_time = " ".join(item for item in [values[30] if len(values) > 30 else "", values[31] if len(values) > 31 else ""] if item)
        trade_date = quote_time[:10] if quote_time else generated_at[:10]
        records.append(
            {
                "generated_at": generated_at,
                "trade_date": trade_date,
                "quote_time": quote_time,
                "symbol": symbol,
                "stock_name": name,
                "current_price": current,
                "pct_change": pct_change,
                "change_amount": change_amount,
                "open": open_price,
                "high": high,
                "low": low,
                "previous_close": previous_close,
                "volume": volume,
                "amount_billion": amount / 100000000.0 if pd.notna(amount) else float("nan"),
                "main_net_inflow_billion": float("nan"),
                "main_net_inflow_pct": float("nan"),
                "market_cap_billion": float("nan"),
                "float_market_cap_billion": float("nan"),
                "quote_status": "live_sina" if values else "missing",
            }
        )
    return pd.DataFrame(records)


def fetch_watchlist_intraday_snapshot(
    *,
    symbols: Mapping[str, str] | None = None,
    output_path: str | Path | None = None,
    timeout: float = 8.0,
) -> pd.DataFrame:
    """Fetch a lightweight intraday quote snapshot for the configured watchlist."""

    stock_map = _symbol_map(symbols)
    secids = ",".join(f"{_market_prefix(symbol)}.{symbol}" for symbol in stock_map)
    params = urlencode(
        {
            "fltt": "2",
            "invt": "2",
            "fields": QUOTE_FIELDS,
            "secids": secids,
        }
    )
    url = f"{EASTMONEY_QUOTE_URL}?{params}"
    payload: dict[str, object] | None = None
    last_error: Exception | None = None
    for _ in range(3):
        request = Request(
            url,
            headers={
                "Accept": "application/json,text/plain,*/*",
                "Connection": "close",
                "Referer": "https://quote.eastmoney.com/",
                "User-Agent": "Mozilla/5.0",
            },
        )
        try:
            payload = json.loads(urlopen(request, timeout=timeout).read().decode("utf-8"))
            break
        except (OSError, URLError) as exc:
            last_error = exc
    if payload is None:
        frame = _fetch_sina_snapshot(stock_map, timeout=timeout)
        frame["fallback_reason"] = f"eastmoney_failed: {last_error}"
        if output_path is not None:
            output = Path(output_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(output, index=False, encoding="utf-8-sig")
        return frame
    rows = payload.get("data", {}).get("diff", []) or []
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    trade_date = generated_at[:10]
    records: list[dict[str, object]] = []
    by_symbol = {str(row.get("f12", "")).zfill(6): row for row in rows}
    for symbol, name in stock_map.items():
        row = by_symbol.get(symbol, {})
        current = _to_float(row.get("f2"))
        previous_close = _to_float(row.get("f18"))
        pct_change = _to_float(row.get("f3"))
        amount = _to_float(row.get("f6"))
        main_net_inflow = _to_float(row.get("f62"))
        records.append(
            {
                "generated_at": generated_at,
                "trade_date": trade_date,
                "quote_time": generated_at,
                "symbol": symbol,
                "stock_name": name,
                "current_price": current,
                "pct_change": pct_change,
                "change_amount": _to_float(row.get("f4")),
                "open": _to_float(row.get("f17")),
                "high": _to_float(row.get("f15")),
                "low": _to_float(row.get("f16")),
                "previous_close": previous_close,
                "volume": _to_float(row.get("f5")),
                "amount_billion": amount / 100000000.0 if pd.notna(amount) else float("nan"),
                "main_net_inflow_billion": main_net_inflow / 100000000.0 if pd.notna(main_net_inflow) else float("nan"),
                "main_net_inflow_pct": _to_float(row.get("f184")),
                "market_cap_billion": _to_float(row.get("f20")) / 100000000.0,
                "float_market_cap_billion": _to_float(row.get("f21")) / 100000000.0,
                "quote_status": "live" if row else "missing",
            }
        )
    frame = pd.DataFrame(records)
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output, index=False, encoding="utf-8-sig")
    return frame
