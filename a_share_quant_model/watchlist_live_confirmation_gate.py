from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "quote_time",
    "session_date",
    "symbol",
    "stock_name",
    "live_gate_action",
    "allow_intraday_execution",
    "allow_new_position",
    "max_position_cap",
    "required_confirmation",
    "confidence_score",
    "session_phase",
    "daily_signal_scope",
    "execution_mode",
    "composite_action",
    "composite_allow_signal_upgrade",
    "composite_allow_new_position",
    "opening_action_code",
    "opening_allow_new_position",
    "current_price",
    "intraday_pct_change",
    "reclaim_level",
    "pressure_level",
    "quote_status",
    "freshness_status",
    "reason",
    "source_files",
    "note",
]


def _read_frame(value: pd.DataFrame | str | Path | None) -> pd.DataFrame:
    if value is None:
        return pd.DataFrame()
    if isinstance(value, pd.DataFrame):
        return value.copy()
    path = Path(value)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def _symbol(value: object) -> str:
    text = str(value or "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else text


def _bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"nan", "nat", "none"} else text


def _first_text(*values: object) -> str:
    for value in values:
        text = _text(value)
        if text:
            return text
    return ""


def _lookup(frame: pd.DataFrame, symbol_col: str = "symbol") -> dict[str, dict[str, object]]:
    if frame.empty or symbol_col not in frame.columns:
        return {}
    rows: dict[str, dict[str, object]] = {}
    for _, row in frame.iterrows():
        symbol = _symbol(row.get(symbol_col))
        if symbol:
            rows[symbol] = row.to_dict()
    return rows


def _first_row(frame: pd.DataFrame) -> dict[str, object]:
    return frame.iloc[0].to_dict() if not frame.empty else {}


def _symbols(*frames: pd.DataFrame) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for frame in frames:
        if frame.empty or "symbol" not in frame.columns:
            continue
        for value in frame["symbol"].dropna():
            symbol = _symbol(value)
            if symbol and symbol not in seen:
                seen.add(symbol)
                ordered.append(symbol)
    return ordered


def _valid_live_quote(live_row: dict[str, object], opening_row: dict[str, object]) -> bool:
    quote_time = _first_text(
        live_row.get("quote_time"),
        opening_row.get("quote_time"),
        live_row.get("generated_at"),
        opening_row.get("generated_at"),
    )
    quote_status = _text(live_row.get("quote_status", "")).strip().lower()
    current_price = _float(live_row.get("current_price", opening_row.get("current_price")))
    if not quote_time:
        return False
    if quote_status in {"unavailable", "missing", "error", "failed"}:
        return False
    return pd.notna(current_price) and current_price > 0


def _cap_from(*values: object) -> float:
    caps = [_float(value) for value in values]
    positive = [value for value in caps if pd.notna(value) and value > 0]
    return round(min(positive), 4) if positive else 0.0


def _session_blocks(session: dict[str, object]) -> bool:
    if _bool(session.get("blocks_current_day_confirmation")):
        return True
    return _text(session.get("execution_mode")).strip() == "observe_only"


def _composite_blocks(composite: dict[str, object]) -> bool:
    action = _text(composite.get("composite_action"))
    if action in {"risk_control_first", "external_or_volume_risk_control"}:
        return True
    if not _bool(composite.get("allow_signal_upgrade")):
        return True
    if not _bool(composite.get("allow_new_position")):
        return True
    return _float(composite.get("max_position_cap"), 0.0) <= 0


def _decide(
    *,
    session: dict[str, object],
    live_row: dict[str, object],
    opening_row: dict[str, object],
    composite_row: dict[str, object],
    sizing_row: dict[str, object],
) -> tuple[str, bool, bool, float, str, float, str, str]:
    opening_code = _text(opening_row.get("opening_action_code"))
    composite_action = _text(composite_row.get("composite_action"))
    composite_reason = "composite gate does not allow signal upgrade or new exposure"
    base_required = _text(composite_row.get("required_confirmation")) or "live_reclaim_confirmation"
    composite_confidence = _float(composite_row.get("confidence_score"), 50.0)
    opening_cap = opening_row.get("position_cap")
    sizing_cap = sizing_row.get("suggested_new_position_pct")
    composite_cap = composite_row.get("max_position_cap")
    cap = _cap_from(composite_cap, opening_cap, sizing_cap)

    if _session_blocks(session):
        return (
            "observe_only_stale_session",
            False,
            False,
            0.0,
            "current_day_live_data",
            20.0,
            "session gate blocks current-day confirmation",
            "session_stale",
        )

    if not _valid_live_quote(live_row, opening_row):
        return (
            "blocked_missing_live_quote",
            False,
            False,
            0.0,
            "live_quote_refresh",
            25.0,
            "missing valid live quote",
            "missing_live_quote",
        )

    if _composite_blocks(composite_row):
        return (
            "risk_control_first",
            False,
            False,
            0.0,
            base_required,
            min(composite_confidence, 55.0),
            composite_reason,
            "current",
        )

    if opening_code == "risk_first":
        return (
            "risk_control_first",
            False,
            False,
            0.0,
            base_required,
            min(composite_confidence, 58.0),
            "opening execution is still risk_first despite composite confirmation",
            "current",
        )

    if opening_code == "do_not_chase":
        return (
            "do_not_chase",
            False,
            False,
            0.0,
            "avoid_chasing_near_pressure",
            min(composite_confidence, 60.0),
            "live price is near pressure; do not chase",
            "current",
        )

    if opening_code in {"wait_reclaim", "weak_recovery_watch", "plan_observe", "zero_cap_observe", "observe_only"}:
        return (
            "wait_for_live_reclaim",
            False,
            False,
            0.0,
            base_required,
            min(composite_confidence, 65.0),
            "live execution has not confirmed reclaim",
            "current",
        )

    opening_allows = _bool(opening_row.get("allow_new_position"))
    if opening_code == "confirmed_small_position_watch" and opening_allows and cap > 0:
        return (
            "confirmed_small_position_watch",
            True,
            True,
            cap,
            base_required,
            max(composite_confidence, 75.0),
            "composite gate and live reclaim both confirmed small capped execution",
            "current",
        )

    return (
        "wait_for_live_reclaim",
        False,
        False,
        0.0,
        base_required,
        min(composite_confidence, 62.0),
        "no executable live confirmation yet",
        "current",
    )


def build_watchlist_live_confirmation_gate(
    *,
    output_path: str | Path | None = None,
    session_signal_gate: pd.DataFrame | str | Path | None = None,
    intraday_snapshot: pd.DataFrame | str | Path | None = None,
    opening_execution: pd.DataFrame | str | Path | None = None,
    composite_confirmation_gate: pd.DataFrame | str | Path | None = None,
    position_sizing: pd.DataFrame | str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Build the final live execution confirmation gate for watchlist names."""

    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    session = _first_row(_read_frame(session_signal_gate))
    intraday = _read_frame(intraday_snapshot)
    opening = _read_frame(opening_execution)
    composite = _read_frame(composite_confirmation_gate)
    sizing = _read_frame(position_sizing)

    intraday_by_symbol = _lookup(intraday)
    opening_by_symbol = _lookup(opening)
    composite_by_symbol = _lookup(composite)
    sizing_by_symbol = _lookup(sizing)

    rows: list[dict[str, object]] = []
    for symbol in _symbols(composite, opening, intraday, sizing):
        live_row = intraday_by_symbol.get(symbol, {})
        opening_row = opening_by_symbol.get(symbol, {})
        composite_row = composite_by_symbol.get(symbol, {})
        sizing_row = sizing_by_symbol.get(symbol, {})
        action, allow_execute, allow_new, cap, required, confidence, reason, freshness = _decide(
            session=session,
            live_row=live_row,
            opening_row=opening_row,
            composite_row=composite_row,
            sizing_row=sizing_row,
        )
        rows.append(
            {
                "generated_at": generated,
                "quote_time": _first_text(
                    live_row.get("quote_time"),
                    opening_row.get("quote_time"),
                    live_row.get("generated_at"),
                    opening_row.get("generated_at"),
                    generated,
                ),
                "session_date": session.get("session_date", ""),
                "symbol": symbol,
                "stock_name": live_row.get("stock_name", opening_row.get("stock_name", composite_row.get("stock_name", symbol))),
                "live_gate_action": action,
                "allow_intraday_execution": bool(allow_execute),
                "allow_new_position": bool(allow_new),
                "max_position_cap": cap,
                "required_confirmation": required,
                "confidence_score": round(confidence, 2),
                "session_phase": session.get("session_phase", ""),
                "daily_signal_scope": session.get("daily_signal_scope", ""),
                "execution_mode": session.get("execution_mode", ""),
                "composite_action": composite_row.get("composite_action", ""),
                "composite_allow_signal_upgrade": bool(_bool(composite_row.get("allow_signal_upgrade"))),
                "composite_allow_new_position": bool(_bool(composite_row.get("allow_new_position"))),
                "opening_action_code": opening_row.get("opening_action_code", ""),
                "opening_allow_new_position": bool(_bool(opening_row.get("allow_new_position"))),
                "current_price": _float(live_row.get("current_price", opening_row.get("current_price"))),
                "intraday_pct_change": _float(live_row.get("pct_change", opening_row.get("intraday_pct_change"))),
                "reclaim_level": _float(opening_row.get("reclaim_level")),
                "pressure_level": _float(opening_row.get("pressure_level")),
                "quote_status": live_row.get("quote_status", ""),
                "freshness_status": freshness,
                "reason": reason,
                "source_files": "session_signal_gate.csv;watchlist_intraday_snapshot.csv;watchlist_opening_execution.csv;watchlist_composite_confirmation_gate.csv;watchlist_position_sizing.csv",
                "note": "Live confirmation gate is a rule-based risk overlay, not investment advice.",
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if not result.empty:
        action_order = {
            "risk_control_first": 0,
            "observe_only_stale_session": 1,
            "blocked_missing_live_quote": 2,
            "do_not_chase": 3,
            "wait_for_live_reclaim": 4,
            "confirmed_small_position_watch": 5,
        }
        result["_action_order"] = result["live_gate_action"].map(action_order).fillna(9)
        result = (
            result.sort_values(["_action_order", "confidence_score", "symbol"], ascending=[True, False, True])
            .drop(columns=["_action_order"])
            .reset_index(drop=True)
        )

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
