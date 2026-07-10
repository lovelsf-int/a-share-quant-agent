from __future__ import annotations

import json
import math
import re
import time as time_module
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


INDEX_AMOUNT_SOURCES = {
    "sh000001": {"name": "SSE Composite", "secid": "1.000001"},
    "sz399106": {"name": "SZSE Composite", "secid": "0.399106"},
}


@dataclass(frozen=True)
class MarketVolumeArtifacts:
    summary: pd.DataFrame
    json_path: Path
    csv_path: Path
    state: dict[str, Any]


def _now() -> datetime:
    return datetime.now()


def _to_json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _to_json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_to_json_ready(item) for item in value]
    if isinstance(value, (datetime, pd.Timestamp)):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _trading_progress(current: datetime) -> float | None:
    current_time = current.time()
    morning_start = time(9, 30)
    morning_end = time(11, 30)
    afternoon_start = time(13, 0)
    afternoon_end = time(15, 0)
    total_minutes = 240.0

    if current_time < morning_start:
        return None
    if morning_start <= current_time <= morning_end:
        elapsed = (datetime.combine(current.date(), current_time) - datetime.combine(current.date(), morning_start)).total_seconds() / 60.0
        return max(0.01, min(1.0, elapsed / total_minutes))
    if morning_end < current_time < afternoon_start:
        return 0.5
    if afternoon_start <= current_time <= afternoon_end:
        elapsed = 120.0 + (
            datetime.combine(current.date(), current_time) - datetime.combine(current.date(), afternoon_start)
        ).total_seconds() / 60.0
        return max(0.5, min(1.0, elapsed / total_minutes))
    return 1.0


def _eastmoney_kline_url(secid: str, start: date, end: date) -> str:
    return (
        "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid={secid}"
        "&fields1=f1,f2,f3,f4,f5,f6"
        "&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
        "&klt=101&fqt=1"
        f"&beg={start:%Y%m%d}&end={end:%Y%m%d}"
    )


def _fetch_eastmoney_amount_history(*, now: datetime, lookback_days: int = 45) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    start = now.date() - timedelta(days=lookback_days)
    end = now.date()
    for symbol, meta in INDEX_AMOUNT_SOURCES.items():
        url = _eastmoney_kline_url(str(meta["secid"]), start, end)
        last_error = ""
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=15) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                klines = payload.get("data", {}).get("klines") or []
                for item in klines:
                    parts = str(item).split(",")
                    if len(parts) < 7:
                        continue
                    rows.append(
                        {
                            "date": parts[0],
                            "symbol": symbol,
                            "index_name": meta["name"],
                            "amount_yuan": float(parts[6]),
                            "source": "eastmoney_index_kline",
                        }
                    )
                last_error = ""
                break
            except Exception as exc:
                last_error = f"{symbol}: {type(exc).__name__}: {exc}"
                time_module.sleep(0.4 * (attempt + 1))
        if last_error:
            errors.append(last_error)
    return pd.DataFrame(rows), errors


def _fetch_sina_current_amount(*, now: datetime) -> tuple[pd.DataFrame, list[str]]:
    codes = {"s_sh000001": ("sh000001", "SSE Composite"), "s_sz399106": ("sz399106", "SZSE Composite")}
    url = "https://hq.sinajs.cn/list=" + ",".join(codes)
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        req = urllib.request.Request(url, headers={"Referer": "https://finance.sina.com.cn", "User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as response:
            text = response.read().decode("gbk", errors="replace")
        for match in re.finditer(r"var hq_str_(s_[a-z]{2}\d+)=\"([^\"]*)\";", text):
            code = match.group(1)
            if code not in codes:
                continue
            parts = match.group(2).split(",")
            if len(parts) < 6:
                continue
            amount_wan = pd.to_numeric(pd.Series([parts[-1]]), errors="coerce").iloc[0]
            if pd.isna(amount_wan) or float(amount_wan) <= 0:
                continue
            symbol, index_name = codes[code]
            rows.append(
                {
                    "date": now.date().isoformat(),
                    "symbol": symbol,
                    "index_name": index_name,
                    "amount_yuan": float(amount_wan) * 10_000.0,
                    "source": "sina_realtime_index",
                }
            )
    except Exception as exc:
        errors.append(f"sina: {type(exc).__name__}: {exc}")
    return pd.DataFrame(rows), errors


def _load_local_industry_amount_history(output_dir: Path) -> pd.DataFrame:
    path = output_dir / "a_share_industry_panel.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, encoding="utf-8-sig", usecols=lambda col: col in {"date", "amount"})
    if frame.empty or "amount" not in frame.columns:
        return pd.DataFrame()
    frame["amount_yuan"] = pd.to_numeric(frame["amount"], errors="coerce")
    daily = frame.groupby("date", as_index=False)["amount_yuan"].sum()
    daily["symbol"] = "local_industry_sum"
    daily["index_name"] = "Local industry amount sum"
    daily["source"] = "local_industry_panel_fallback"
    return daily[["date", "symbol", "index_name", "amount_yuan", "source"]]


def _signal_text(vs_previous: float | None, vs_5d: float | None) -> tuple[str, str]:
    if vs_previous is None or vs_5d is None:
        return "unknown", "unknown"
    if vs_previous >= 0.10 and vs_5d >= 0.10:
        return "volume_expansion", "strong volume expansion"
    if vs_previous >= 0.03 and vs_5d >= 0.03:
        return "mild_expansion", "mild volume expansion"
    if vs_previous <= -0.10 and vs_5d <= -0.10:
        return "volume_contraction", "strong volume contraction"
    if vs_previous <= -0.03 and vs_5d <= -0.03:
        return "mild_contraction", "mild volume contraction"
    return "flat", "flat volume"


def _pct(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator == 0 or pd.isna(denominator):
        return None
    return float(numerator / denominator - 1.0)


def build_market_volume_signal(
    *,
    output_dir: str | Path,
    generated_at: str | None = None,
    now: datetime | None = None,
) -> MarketVolumeArtifacts:
    """Create a daily market volume expansion/contraction signal."""
    output = Path(output_dir)
    current = now or _now()
    generated = generated_at or current.strftime("%Y-%m-%d %H:%M:%S")

    history, errors = _fetch_eastmoney_amount_history(now=current)
    source = "eastmoney_index_kline"
    if history.empty:
        local_history = _load_local_industry_amount_history(output)
        sina_current, sina_errors = _fetch_sina_current_amount(now=current)
        errors.extend(sina_errors)
        if not sina_current.empty:
            history = pd.concat([local_history, sina_current], ignore_index=True) if not local_history.empty else sina_current
            source = "sina_realtime_plus_local_industry_history" if not local_history.empty else "sina_realtime_only"
        else:
            history = local_history
            source = "local_industry_panel_fallback"
        if history.empty:
            errors.append("fallback: local industry amount history missing")

    if history.empty:
        state = {
            "generated_at": generated,
            "status": "unavailable",
            "signal": "unknown",
            "signal_text": "unknown",
            "source": source,
            "errors": errors,
        }
        summary = pd.DataFrame(
            [
                {"metric": "status", "value": state["status"]},
                {"metric": "signal_text", "value": state["signal_text"]},
                {"metric": "source", "value": source},
            ]
        )
    else:
        history = history.copy()
        history["date"] = pd.to_datetime(history["date"], errors="coerce").dt.strftime("%Y-%m-%d")
        history["amount_yuan"] = pd.to_numeric(history["amount_yuan"], errors="coerce")
        daily = (
            history.dropna(subset=["date", "amount_yuan"])
            .groupby("date", as_index=False)["amount_yuan"]
            .sum()
            .sort_values("date")
        )
        current_date = str(daily.iloc[-1]["date"])
        current_amount = float(daily.iloc[-1]["amount_yuan"])
        prior = daily.loc[daily["date"] < current_date].tail(10).copy()
        previous_amount = float(prior.iloc[-1]["amount_yuan"]) if len(prior) else None
        last5_avg = float(prior.tail(5)["amount_yuan"].mean()) if len(prior) else None
        last10_avg = float(prior.tail(10)["amount_yuan"].mean()) if len(prior) else None

        progress = _trading_progress(current) if current_date == current.date().isoformat() else 1.0
        early_session = current_date == current.date().isoformat() and progress is not None and progress < 0.35
        pre_market = current_date == current.date().isoformat() and progress is None
        projected_amount = current_amount / progress if progress and progress < 1.0 and not early_session else current_amount
        vs_previous = _pct(projected_amount, previous_amount) if not early_session and not pre_market else None
        vs_5d = _pct(projected_amount, last5_avg) if not early_session and not pre_market else None
        vs_10d = _pct(projected_amount, last10_avg) if not early_session and not pre_market else None
        signal, signal_text = _signal_text(vs_previous, vs_5d)
        if pre_market:
            status = "pre_market_realtime"
            signal = "unknown"
            signal_text = "pre-market - wait for live turnover"
        elif early_session:
            status = "early_session_realtime"
            signal = "unknown"
            signal_text = "early session - wait for volume confirmation"
        else:
            status = "partial_session_projection" if progress and progress < 1.0 else "closed_or_latest_full_day"
        if source == "local_industry_panel_fallback" and current_date != current.date().isoformat():
            status = "stale_historical_fallback"
            signal = "unknown"
            signal_text = "unknown_current_day_volume"

        state = {
            "generated_at": generated,
            "status": status,
            "signal": signal,
            "signal_text": signal_text,
            "source": source,
            "market_date": current_date,
            "trading_progress": progress,
            "current_amount_yuan": current_amount,
            "current_amount_yi": current_amount / 100_000_000.0,
            "projected_amount_yuan": projected_amount,
            "projected_amount_yi": projected_amount / 100_000_000.0,
            "previous_amount_yuan": previous_amount,
            "previous_amount_yi": previous_amount / 100_000_000.0 if previous_amount else None,
            "last5_avg_amount_yuan": last5_avg,
            "last5_avg_amount_yi": last5_avg / 100_000_000.0 if last5_avg else None,
            "last10_avg_amount_yuan": last10_avg,
            "last10_avg_amount_yi": last10_avg / 100_000_000.0 if last10_avg else None,
            "projected_vs_previous_pct": vs_previous,
            "projected_vs_last5_pct": vs_5d,
            "projected_vs_last10_pct": vs_10d,
            "errors": errors,
        }
        summary = pd.DataFrame(
            [
                {"metric": "generated_at", "value": generated},
                {"metric": "market_date", "value": current_date},
                {"metric": "status", "value": status},
                {"metric": "signal", "value": signal},
                {"metric": "signal_text", "value": signal_text},
                {"metric": "current_amount_yi", "value": state["current_amount_yi"]},
                {"metric": "projected_amount_yi", "value": state["projected_amount_yi"]},
                {"metric": "previous_amount_yi", "value": state["previous_amount_yi"]},
                {"metric": "last5_avg_amount_yi", "value": state["last5_avg_amount_yi"]},
                {"metric": "projected_vs_previous_pct", "value": vs_previous},
                {"metric": "projected_vs_last5_pct", "value": vs_5d},
                {"metric": "source", "value": source},
            ]
        )

    json_path = output / "market_volume_signal.json"
    csv_path = output / "market_volume_signal.csv"
    json_path.write_text(json.dumps(_to_json_ready(state), ensure_ascii=False, indent=2), encoding="utf-8")
    summary.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return MarketVolumeArtifacts(summary=summary, json_path=json_path, csv_path=csv_path, state=state)