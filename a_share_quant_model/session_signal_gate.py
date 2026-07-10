from __future__ import annotations

from datetime import datetime, time
from pathlib import Path
from typing import Any

import pandas as pd


def _now() -> datetime:
    return datetime.now()


def _read_frame(source: pd.DataFrame | str | Path | None) -> pd.DataFrame:
    if source is None:
        return pd.DataFrame()
    if isinstance(source, pd.DataFrame):
        frame = source.copy()
    else:
        path = Path(source)
        if not path.exists():
            return pd.DataFrame()
        frame = pd.read_csv(path, encoding="utf-8-sig")
    if {"metric", "value"}.issubset(frame.columns):
        return pd.DataFrame([{str(row["metric"]): row["value"] for _, row in frame.iterrows()}])
    return frame


def _as_date(value: Any) -> pd.Timestamp | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).normalize()


def _latest_date(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.Timestamp | None:
    dates: list[pd.Timestamp] = []
    if frame.empty:
        return None
    for column in columns:
        if column not in frame.columns:
            continue
        for value in frame[column].dropna():
            parsed = _as_date(value)
            if parsed is not None:
                dates.append(parsed)
    return max(dates) if dates else None


def _session_phase(current: datetime) -> str:
    current_time = current.time()
    if current.weekday() >= 5:
        return "non_trading_day"
    if current_time < time(9, 15):
        return "premarket"
    if current_time < time(9, 30):
        return "opening_auction"
    if current_time <= time(11, 30):
        return "morning_session"
    if current_time < time(13, 0):
        return "lunch_break"
    if current_time <= time(15, 0):
        return "afternoon_session"
    return "after_close"


def _text_date(value: pd.Timestamp | None) -> str:
    return str(value.date()) if value is not None else ""


def _build_evidence(
    *,
    daily_model_date: pd.Timestamp | None,
    live_reference_date: pd.Timestamp | None,
    daily_signal_scope: str,
    current_day_live_available: bool,
) -> str:
    daily_text = _text_date(daily_model_date) or "missing"
    live_text = _text_date(live_reference_date) or "missing"
    if daily_signal_scope == "current_close_model":
        return f"日线模型日期={daily_text}，可按今日收盘模型复核。"
    if current_day_live_available:
        return f"日线模型日期={daily_text}，实时观察日期={live_text}；今日只能按 live overlay 复核，不能把昨收模型当今日收盘信号。"
    return f"日线模型日期={daily_text}，实时观察日期={live_text}；缺少今日实时确认，只允许观察。"


def build_session_signal_gate(
    *,
    output_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    final_decisions: pd.DataFrame | str | Path | None = None,
    market_volume_signal: pd.DataFrame | str | Path | None = None,
    watchlist_intraday_snapshot: pd.DataFrame | str | Path | None = None,
    now: datetime | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Classify whether the visible signal is previous-close, live-overlay, or current-close."""

    base = Path(output_dir) if output_dir is not None else None
    if final_decisions is None and base is not None:
        final_decisions = base / "final_signal_decisions.csv"
    if market_volume_signal is None and base is not None:
        market_volume_signal = base / "market_volume_signal.csv"
    if watchlist_intraday_snapshot is None and base is not None:
        watchlist_intraday_snapshot = base / "watchlist_intraday_snapshot.csv"

    current = now or _now()
    generated = generated_at or current.strftime("%Y-%m-%d %H:%M:%S")
    final_frame = _read_frame(final_decisions)
    volume_frame = _read_frame(market_volume_signal)
    intraday_frame = _read_frame(watchlist_intraday_snapshot)

    daily_model_date = _latest_date(final_frame, ("freshness_source_date", "date"))
    market_date = _latest_date(volume_frame, ("market_date", "date", "generated_at"))
    quote_date = _latest_date(intraday_frame, ("quote_time", "generated_at"))
    live_dates = [value for value in (market_date, quote_date) if value is not None]
    live_reference_date = max(live_dates) if live_dates else None
    session_date = pd.Timestamp(current.date())

    if daily_model_date is None:
        daily_signal_scope = "missing_daily_model"
    elif daily_model_date == session_date:
        daily_signal_scope = "current_close_model"
    elif daily_model_date < session_date:
        daily_signal_scope = "previous_close_model"
    else:
        daily_signal_scope = "future_or_invalid_model"

    current_day_live_available = any(value == session_date for value in live_dates)
    if daily_signal_scope == "current_close_model":
        execution_mode = "close_model_available"
        blocks_current_day_confirmation = False
        recommended_action = "可按今日收盘模型复核；仍需结合模型健康、量能和风控门禁。"
    elif current_day_live_available:
        execution_mode = "live_overlay_required"
        blocks_current_day_confirmation = False
        recommended_action = "只把日线预测当昨收基准，必须结合今日分时、量能和动作表复核。"
    else:
        execution_mode = "observe_only"
        blocks_current_day_confirmation = True
        recommended_action = "缺少今日实时确认，不做今日方向确认，只保留观察。"

    row = {
        "generated_at": generated,
        "session_date": session_date.date().isoformat(),
        "session_phase": _session_phase(current),
        "daily_model_date": _text_date(daily_model_date),
        "live_reference_date": _text_date(live_reference_date),
        "daily_signal_scope": daily_signal_scope,
        "current_day_live_available": bool(current_day_live_available),
        "execution_mode": execution_mode,
        "blocks_current_day_confirmation": bool(blocks_current_day_confirmation),
        "recommended_action": recommended_action,
        "evidence": _build_evidence(
            daily_model_date=daily_model_date,
            live_reference_date=live_reference_date,
            daily_signal_scope=daily_signal_scope,
            current_day_live_available=current_day_live_available,
        ),
        "source_files": "final_signal_decisions.csv;market_volume_signal.csv;watchlist_intraday_snapshot.csv",
    }
    result = pd.DataFrame([row])
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
