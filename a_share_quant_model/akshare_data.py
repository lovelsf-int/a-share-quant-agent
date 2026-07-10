from __future__ import annotations

import json
import urllib.request
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd

DEFAULT_INDEX_SYMBOLS = ("sh000001", "sh000300", "sz399001", "sz399006")
EASTMONEY_INDEX_SECIDS = {
    "sh000001": "1.000001",
    "sh000300": "1.000300",
    "sz399001": "0.399001",
    "sz399006": "0.399006",
}
DEFAULT_INDUSTRY_START_DATE = "20200101"
DEFAULT_WATCHLIST_STOCKS = {
    "002415": "海康威视",
    "000988": "华工科技",
    "300604": "长川科技",
    "300223": "北京君正",
}

def _eastmoney_index_kline_url(secid: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    return (
        "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid={secid}"
        "&fields1=f1,f2,f3,f4,f5,f6"
        "&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
        "&klt=101&fqt=1"
        f"&beg={start:%Y%m%d}&end={end:%Y%m%d}"
    )


def _fetch_eastmoney_index_klines(symbol: str, *, start: pd.Timestamp, end: pd.Timestamp) -> list[str]:
    secid = EASTMONEY_INDEX_SECIDS.get(str(symbol))
    if not secid:
        return []
    try:
        req = urllib.request.Request(
            _eastmoney_index_kline_url(secid, start, end),
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return []
    return list(payload.get("data", {}).get("klines") or [])


def augment_index_history_with_eastmoney_klines(
    frame: pd.DataFrame,
    *,
    symbol: str,
    klines: Iterable[str],
) -> pd.DataFrame:
    """Append newer Eastmoney index K-line rows when the primary daily source lags."""

    base = frame.copy()
    if not base.empty:
        base["date"] = pd.to_datetime(base["date"], errors="coerce")
    rows: list[dict[str, object]] = []
    for item in klines:
        parts = str(item).split(",")
        if len(parts) < 6:
            continue
        parsed_date = pd.to_datetime(parts[0], errors="coerce")
        if pd.isna(parsed_date):
            continue
        rows.append(
            {
                "date": pd.Timestamp(parsed_date),
                "symbol": str(symbol),
                "open": pd.to_numeric(parts[1], errors="coerce"),
                "close": pd.to_numeric(parts[2], errors="coerce"),
                "high": pd.to_numeric(parts[3], errors="coerce"),
                "low": pd.to_numeric(parts[4], errors="coerce"),
                "volume": pd.to_numeric(parts[5], errors="coerce") * 100,
            }
        )
    if not rows:
        return base

    supplemental = pd.DataFrame(rows)
    latest_base_date = base["date"].max() if not base.empty and "date" in base.columns else pd.NaT
    if pd.notna(latest_base_date):
        supplemental = supplemental.loc[supplemental["date"] > latest_base_date]
    if supplemental.empty:
        return base.sort_values("date").reset_index(drop=True)

    combined = pd.concat([base, supplemental], ignore_index=True)
    cols = ["date", "symbol", "open", "high", "low", "close", "volume"]
    return combined[cols].sort_values("date").reset_index(drop=True)


@lru_cache(maxsize=1)
def _fetch_sina_index_spot_cached() -> pd.DataFrame:
    try:
        import akshare as ak

        return ak.stock_zh_index_spot_sina()
    except Exception:
        return pd.DataFrame()


def _fetch_sina_index_spot() -> pd.DataFrame:
    return _fetch_sina_index_spot_cached().copy()


def augment_index_history_with_sina_spot(
    frame: pd.DataFrame,
    *,
    symbol: str,
    spot: pd.DataFrame,
    trade_date: str | pd.Timestamp,
) -> pd.DataFrame:
    """Append the current trading day from Sina index spot quotes."""

    base = frame.copy()
    if not base.empty:
        base["date"] = pd.to_datetime(base["date"], errors="coerce")
    required = {"代码", "最新价", "今开", "最高", "最低", "成交量"}
    if spot.empty or not required.issubset(set(spot.columns)):
        return base
    matched = spot.loc[spot["代码"].astype(str) == str(symbol)].copy()
    if matched.empty:
        return base

    parsed_date = pd.to_datetime(trade_date, errors="coerce")
    if pd.isna(parsed_date):
        return base
    latest_base_date = base["date"].max() if not base.empty and "date" in base.columns else pd.NaT
    parsed_date = pd.Timestamp(parsed_date).normalize()
    if pd.notna(latest_base_date) and parsed_date <= pd.Timestamp(latest_base_date).normalize():
        return base.sort_values("date").reset_index(drop=True)

    row = matched.iloc[0]
    supplemental = pd.DataFrame(
        [
            {
                "date": parsed_date,
                "symbol": str(symbol),
                "open": pd.to_numeric(row.get("今开"), errors="coerce"),
                "high": pd.to_numeric(row.get("最高"), errors="coerce"),
                "low": pd.to_numeric(row.get("最低"), errors="coerce"),
                "close": pd.to_numeric(row.get("最新价"), errors="coerce"),
                "volume": pd.to_numeric(row.get("成交量"), errors="coerce") * 100,
            }
        ]
    )
    combined = pd.concat([base, supplemental], ignore_index=True)
    cols = ["date", "symbol", "open", "high", "low", "close", "volume"]
    return combined[cols].sort_values("date").reset_index(drop=True)


def fetch_index_history(
    symbol: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch historical index data from AKShare's Sina endpoint."""

    try:
        import akshare as ak
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise ImportError("AKShare is required for live market data. Install it with `pip install akshare`.") from exc

    frame = ak.stock_zh_index_daily(symbol=symbol)
    if frame.empty:
        raise ValueError(f"No data returned for symbol {symbol}")

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    if start_date is not None:
        frame = frame.loc[frame["date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        frame = frame.loc[frame["date"] <= pd.to_datetime(end_date)]
    frame["symbol"] = symbol
    frame = frame[["date", "symbol", "open", "high", "low", "close", "volume"]].reset_index(drop=True)

    today = pd.Timestamp(datetime.now().date())
    fallback_end = pd.to_datetime(end_date, errors="coerce") if end_date is not None else today
    if pd.isna(fallback_end):
        fallback_end = today
    latest = frame["date"].max() if not frame.empty else pd.NaT
    if pd.isna(latest):
        fallback_start = pd.to_datetime(start_date, errors="coerce") if start_date is not None else fallback_end - pd.Timedelta(days=10)
    else:
        fallback_start = max(pd.Timestamp(latest) - pd.Timedelta(days=10), pd.Timestamp(fallback_end) - pd.Timedelta(days=45))
    if pd.isna(fallback_start):
        fallback_start = pd.Timestamp(fallback_end) - pd.Timedelta(days=10)
    if pd.isna(latest) or pd.Timestamp(latest).normalize() < pd.Timestamp(fallback_end).normalize():
        klines = _fetch_eastmoney_index_klines(symbol, start=pd.Timestamp(fallback_start), end=pd.Timestamp(fallback_end))
        frame = augment_index_history_with_eastmoney_klines(frame, symbol=symbol, klines=klines)
    latest = frame["date"].max() if not frame.empty else pd.NaT
    if (
        today.dayofweek < 5
        and pd.Timestamp(fallback_end).normalize() >= today
        and (pd.isna(latest) or pd.Timestamp(latest).normalize() < today)
    ):
        frame = augment_index_history_with_sina_spot(
            frame,
            symbol=symbol,
            spot=_fetch_sina_index_spot(),
            trade_date=today,
        )
    return frame


def fetch_index_panel(
    symbols: Iterable[str] = DEFAULT_INDEX_SYMBOLS,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch a panel of major A-share indices."""

    frames = []
    for symbol in symbols:
        frames.append(fetch_index_history(symbol, start_date=start_date, end_date=end_date))
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


def save_index_panel_csv(
    path: str | Path,
    *,
    symbols: Iterable[str] = DEFAULT_INDEX_SYMBOLS,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame:
    """Fetch the panel and persist it as CSV."""

    frame = fetch_index_panel(symbols, start_date=start_date, end_date=end_date)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def _load_akshare():
    try:
        import akshare as ak
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise ImportError("AKShare is required for live market data. Install it with `pip install akshare`.") from exc
    return ak


def _with_market_prefix(symbol: str) -> str:
    symbol = str(symbol)
    if symbol.startswith(("sh", "sz", "bj")):
        return symbol
    if symbol.startswith(("6", "5", "9")):
        return f"sh{symbol}"
    if symbol.startswith(("4", "8")):
        return f"bj{symbol}"
    return f"sz{symbol}"


def _slice_date_range(frame: pd.DataFrame, start_date: str | None, end_date: str | None) -> pd.DataFrame:
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"])
    if start_date is not None:
        out = out.loc[out["date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        out = out.loc[out["date"] <= pd.to_datetime(end_date)]
    return out.sort_values("date").reset_index(drop=True)


def _normalize_stock_frame(
    frame: pd.DataFrame,
    *,
    symbol: str,
    stock_name: str | None,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    df = _slice_date_range(frame, start_date, end_date)
    if df.empty:
        raise ValueError(f"No stock history returned for {symbol}")

    df["symbol"] = str(symbol)
    df["stock_name"] = stock_name or str(symbol)
    for col in ["open", "high", "low", "close", "volume", "amount", "amplitude", "pct_change", "change_amount", "turnover"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    ordered_cols = [
        "date",
        "symbol",
        "stock_name",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "amplitude",
        "pct_change",
        "change_amount",
        "turnover",
    ]
    available_cols = [col for col in ordered_cols if col in df.columns]
    return df[available_cols].sort_values("date").reset_index(drop=True)


def fetch_ths_industry_names() -> pd.DataFrame:
    """Fetch 同花顺 industry names and codes."""

    ak = _load_akshare()
    names = ak.stock_board_industry_name_ths()
    names = names.rename(columns={"name": "industry_name", "code": "industry_code"})
    return names[["industry_name", "industry_code"]].copy()


def fetch_ths_industry_history(
    industry_name: str,
    *,
    start_date: str = DEFAULT_INDUSTRY_START_DATE,
    end_date: str = "20500101",
) -> pd.DataFrame:
    """Fetch one 同花顺 industry index as normalized OHLCV."""

    ak = _load_akshare()
    frame = ak.stock_board_industry_index_ths(
        symbol=industry_name,
        start_date=start_date,
        end_date=end_date,
    )
    if frame.empty:
        raise ValueError(f"No industry history returned for {industry_name}")

    frame = frame.rename(
        columns={
            "日期": "date",
            "开盘价": "open",
            "最高价": "high",
            "最低价": "low",
            "收盘价": "close",
            "成交量": "volume",
            "成交额": "amount",
        }
    )
    frame["date"] = pd.to_datetime(frame["date"])
    frame["symbol"] = industry_name
    frame["industry_name"] = industry_name
    return frame[["date", "symbol", "industry_name", "open", "high", "low", "close", "volume", "amount"]].copy()


def fetch_ths_industry_panel(
    *,
    start_date: str = DEFAULT_INDUSTRY_START_DATE,
    end_date: str = "20500101",
    limit: int | None = None,
) -> pd.DataFrame:
    """Fetch all 同花顺 industry indices as an OHLCV panel."""

    names = fetch_ths_industry_names()
    if limit is not None:
        names = names.head(limit)

    frames = []
    failures: list[str] = []
    for industry_name in names["industry_name"]:
        try:
            frames.append(fetch_ths_industry_history(str(industry_name), start_date=start_date, end_date=end_date))
        except Exception as exc:  # pragma: no cover - network dependent
            failures.append(f"{industry_name}: {exc}")

    if not frames:
        raise ValueError("No industry history could be fetched")

    panel = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
    if failures:
        panel.attrs["failures"] = failures
    return panel


def save_ths_industry_panel_csv(
    path: str | Path,
    *,
    start_date: str = DEFAULT_INDUSTRY_START_DATE,
    end_date: str = "20500101",
    limit: int | None = None,
) -> pd.DataFrame:
    frame = fetch_ths_industry_panel(start_date=start_date, end_date=end_date, limit=limit)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return frame


def fetch_stock_history(
    symbol: str,
    *,
    stock_name: str | None = None,
    start_date: str = "20150101",
    end_date: str = "20500101",
    adjust: str = "qfq",
) -> pd.DataFrame:
    """Fetch one A-share stock history from AKShare and normalize columns."""

    ak = _load_akshare()

    # Prefer the Sina endpoint because it has been more stable than Eastmoney
    # in the current network environment.
    failures: list[str] = []

    try:
        market_symbol = _with_market_prefix(symbol)
        df = ak.stock_zh_a_daily(
            symbol=market_symbol,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        ).copy()
        if not df.empty:
            prev_close = df["close"].shift(1)
            df["pct_change"] = df["close"].pct_change() * 100.0
            df["change_amount"] = df["close"].diff()
            df["amplitude"] = ((df["high"] - df["low"]) / prev_close.replace(0.0, pd.NA)) * 100.0
            if "turnover" in df.columns:
                df["turnover"] = pd.to_numeric(df["turnover"], errors="coerce") * 100.0
            return _normalize_stock_frame(
                df,
                symbol=symbol,
                stock_name=stock_name,
                start_date=start_date,
                end_date=end_date,
            )
        failures.append("sina: empty frame")
    except Exception as exc:  # pragma: no cover - network dependent
        failures.append(f"sina: {exc}")

    try:
        em = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        )
        rename_map = {
            "日期": "date",
            "股票代码": "symbol",
            "开盘": "open",
            "收盘": "close",
            "最高": "high",
            "最低": "low",
            "成交量": "volume",
            "成交额": "amount",
            "振幅": "amplitude",
            "涨跌幅": "pct_change",
            "涨跌额": "change_amount",
            "换手率": "turnover",
        }
        df = em.rename(columns=rename_map).copy()
        if not df.empty:
            return _normalize_stock_frame(
                df,
                symbol=symbol,
                stock_name=stock_name,
                start_date=start_date,
                end_date=end_date,
            )
        failures.append("eastmoney: empty frame")
    except Exception as exc:  # pragma: no cover - network dependent
        failures.append(f"eastmoney: {exc}")

    try:
        market_symbol = _with_market_prefix(symbol)
        tx = ak.stock_zh_a_hist_tx(
            symbol=market_symbol,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust,
        ).copy()
        if not tx.empty:
            tx["volume"] = pd.to_numeric(tx["amount"], errors="coerce") * 100.0
            tx["amount"] = pd.NA
            prev_close = tx["close"].shift(1)
            tx["pct_change"] = tx["close"].pct_change() * 100.0
            tx["change_amount"] = tx["close"].diff()
            tx["amplitude"] = ((tx["high"] - tx["low"]) / prev_close.replace(0.0, pd.NA)) * 100.0
            tx["turnover"] = pd.NA
            return _normalize_stock_frame(
                tx,
                symbol=symbol,
                stock_name=stock_name,
                start_date=start_date,
                end_date=end_date,
            )
        failures.append("tencent: empty frame")
    except Exception as exc:  # pragma: no cover - network dependent
        failures.append(f"tencent: {exc}")

    raise ValueError(f"Unable to fetch stock history for {symbol}. Tried: {'; '.join(failures)}")


def fetch_stock_panel(
    symbols: dict[str, str] | Iterable[tuple[str, str]] = DEFAULT_WATCHLIST_STOCKS,
    *,
    start_date: str = "20150101",
    end_date: str = "20500101",
    adjust: str = "qfq",
) -> pd.DataFrame:
    """Fetch a stock panel for the configured watchlist."""

    items = symbols.items() if isinstance(symbols, dict) else symbols
    frames = []
    for symbol, stock_name in items:
        frames.append(
            fetch_stock_history(
                str(symbol),
                stock_name=str(stock_name),
                start_date=start_date,
                end_date=end_date,
                adjust=adjust,
            )
        )
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["symbol", "date"]).reset_index(drop=True)


def save_stock_panel_csv(
    path: str | Path,
    *,
    symbols: dict[str, str] | Iterable[tuple[str, str]] = DEFAULT_WATCHLIST_STOCKS,
    start_date: str = "20150101",
    end_date: str = "20500101",
    adjust: str = "qfq",
) -> pd.DataFrame:
    """Fetch the watchlist stock panel and persist it as CSV."""

    frame = fetch_stock_panel(symbols, start_date=start_date, end_date=end_date, adjust=adjust)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return frame
