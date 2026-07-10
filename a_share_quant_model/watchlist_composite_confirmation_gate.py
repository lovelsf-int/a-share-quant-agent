from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "gate_date",
    "symbol",
    "stock_name",
    "composite_action",
    "allow_signal_upgrade",
    "allow_new_position",
    "max_position_cap",
    "required_confirmation",
    "confidence_score",
    "external_risk_level",
    "external_risk_score",
    "external_gate_action",
    "external_reliability_weight",
    "external_reliability_label",
    "external_reliability_reason",
    "external_context",
    "market_volume_signal",
    "market_volume_text",
    "market_volume_score",
    "market_volume_context",
    "tomorrow_gate_level",
    "tomorrow_gate_action",
    "tomorrow_allow_new_position",
    "tomorrow_max_position_cap",
    "tomorrow_gate_context",
    "reason",
    "source_files",
    "note",
]


def _read_frame(value: pd.DataFrame | str | Path | None, *, dtype: dict[str, object] | None = None) -> pd.DataFrame:
    if value is None:
        return pd.DataFrame()
    if isinstance(value, pd.DataFrame):
        return value.copy()
    path = Path(value)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype=dtype, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=dtype)


def _metric_frame_to_row(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or not {"metric", "value"}.issubset(frame.columns):
        return frame
    return pd.DataFrame([{str(row["metric"]): row["value"] for _, row in frame.iterrows()}])


def _normalize_symbol(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if "." in text and text.replace(".", "", 1).isdigit():
        text = text.split(".", 1)[0]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else text


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if pd.isna(number):
        return default
    return number


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _latest_by_symbol(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "symbol" not in frame.columns:
        return frame.copy()
    data = frame.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    sort_columns = [
        column
        for column in ["date", "gate_date", "as_of", "generated_at"]
        if column in data.columns
    ]
    if sort_columns:
        for column in sort_columns:
            data[f"_{column}_sort"] = pd.to_datetime(data[column], errors="coerce", format="mixed")
        data = data.sort_values(["symbol", *[f"_{column}_sort" for column in sort_columns]])
        data = data.drop(columns=[f"_{column}_sort" for column in sort_columns], errors="ignore")
    return data.drop_duplicates("symbol", keep="last")


def _rows_by_symbol(frame: pd.DataFrame) -> dict[str, pd.Series]:
    if frame.empty or "symbol" not in frame.columns:
        return {}
    latest = _latest_by_symbol(frame)
    return {str(row["symbol"]): row for _, row in latest.iterrows()}


def _ordered_symbols(*frames: pd.DataFrame) -> list[str]:
    ordered: list[str] = []
    for frame in frames:
        if frame.empty or "symbol" not in frame.columns:
            continue
        data = frame.copy()
        if "rank" in data.columns:
            data["_rank_sort"] = pd.to_numeric(data["rank"], errors="coerce")
            data = data.sort_values("_rank_sort", na_position="last")
        for raw_symbol in data["symbol"]:
            symbol = _normalize_symbol(raw_symbol)
            if symbol and symbol not in ordered:
                ordered.append(symbol)
    return ordered


def _source_names(items: Iterable[pd.DataFrame | str | Path | None]) -> str:
    names: list[str] = []
    for item in items:
        if isinstance(item, (str, Path)):
            path = Path(item)
            if path.exists():
                names.append(path.name)
    return ";".join(names)


def _first_row(frame: pd.DataFrame) -> pd.Series:
    return frame.iloc[0] if not frame.empty else pd.Series(dtype=object)


def _external_reliability(scorecard: pd.DataFrame, *, level: str, action: str) -> dict[str, object]:
    if scorecard.empty:
        return {
            "weight": 1.0,
            "label": "no_learning_evidence",
            "reason": "overnight signal scorecard unavailable",
        }
    data = scorecard.copy()
    if "external_risk_level" not in data.columns:
        return {
            "weight": 1.0,
            "label": "invalid_learning_evidence",
            "reason": "scorecard missing external_risk_level",
        }
    data["_level"] = data["external_risk_level"].astype(str)
    rows = data.loc[data["_level"] == str(level)].copy()
    if "suggested_gate_action" in rows.columns and action:
        action_rows = rows.loc[rows["suggested_gate_action"].astype(str) == str(action)].copy()
        if not action_rows.empty:
            rows = action_rows
    if rows.empty:
        return {
            "weight": 1.0,
            "label": "no_matching_learning_evidence",
            "reason": f"no scorecard row for {level}",
        }
    if "settled_records" in rows.columns:
        rows["_settled"] = pd.to_numeric(rows["settled_records"], errors="coerce").fillna(0)
        rows = rows.sort_values("_settled", ascending=False)
    row = rows.iloc[0]
    weight = _as_float(row.get("external_reliability_weight"), 1.0)
    weight = max(0.25, min(1.25, weight))
    return {
        "weight": weight,
        "label": str(row.get("external_reliability_label", "") or "learned_reliability"),
        "reason": str(row.get("external_reliability_reason", "") or "scorecard evidence applied"),
    }


def _external_context(overnight: pd.DataFrame, scorecard: pd.DataFrame) -> dict[str, object]:
    row = _first_row(overnight)
    level = str(row.get("external_risk_level", "unknown") or "unknown")
    score = _as_float(row.get("external_risk_score"), 50.0)
    action = str(row.get("suggested_gate_action", "") or "")
    evidence = str(row.get("evidence", "") or "")
    if score >= 80 or level == "high_external_risk":
        bias_score = -30.0
        state = "external high risk"
    elif score >= 60 or level == "elevated_external_risk":
        bias_score = -15.0
        state = "external elevated risk"
    elif score <= 25 or level == "supportive_external_risk":
        bias_score = 15.0
        state = "external supportive"
    else:
        bias_score = 0.0
        state = "external neutral"
    reliability = _external_reliability(scorecard, level=level, action=action)
    weighted_bias_score = bias_score * float(reliability["weight"])
    return {
        "level": level,
        "score": score,
        "action": action,
        "bias_score": weighted_bias_score,
        "raw_bias_score": bias_score,
        "reliability_weight": reliability["weight"],
        "reliability_label": reliability["label"],
        "reliability_reason": reliability["reason"],
        "state": state,
        "evidence": evidence,
    }


def _volume_context(volume: pd.DataFrame) -> dict[str, object]:
    row = _first_row(_metric_frame_to_row(volume))
    signal = str(row.get("signal", row.get("signal_text", "unknown")) or "unknown")
    text = str(row.get("signal_text", signal) or signal)
    if signal == "volume_expansion":
        score = 20.0
        state = "volume confirmed"
    elif signal == "mild_expansion":
        score = 10.0
        state = "volume partly confirmed"
    elif signal == "volume_contraction":
        score = -20.0
        state = "volume contraction"
    elif signal == "mild_contraction":
        score = -10.0
        state = "volume mild contraction"
    elif signal in {"unknown", "unknown_current_day_volume"} or "wait" in text:
        score = -5.0
        state = "volume unconfirmed"
    else:
        score = 0.0
        state = "volume neutral"
    return {
        "signal": signal,
        "text": text,
        "score": score,
        "state": state,
    }


def _rank_cap(rank_row: pd.Series, default: float) -> float:
    cap = _as_float(rank_row.get("position_cap"), default)
    return max(cap, 0.0)


def build_watchlist_composite_confirmation_gate(
    *,
    output_path: str | Path,
    overnight_us_market_signal: pd.DataFrame | str | Path | None = None,
    overnight_signal_scorecard: pd.DataFrame | str | Path | None = None,
    market_volume_signal: pd.DataFrame | str | Path | None = None,
    watchlist_tomorrow_feedback_gate: pd.DataFrame | str | Path | None = None,
    watchlist_profit_rank: pd.DataFrame | str | Path | None = None,
    watchlist_morning_plan: pd.DataFrame | str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Build a per-stock composite confirmation gate from external, volume, and feedback layers."""

    output = Path(output_path)
    base_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)

    overnight_source = (
        overnight_us_market_signal
        if overnight_us_market_signal is not None
        else base_dir / "overnight_us_market_signal.csv"
    )
    scorecard_source = (
        overnight_signal_scorecard
        if overnight_signal_scorecard is not None
        else base_dir / "overnight_us_signal_scorecard.csv"
    )
    volume_source = market_volume_signal if market_volume_signal is not None else base_dir / "market_volume_signal.csv"
    tomorrow_source = (
        watchlist_tomorrow_feedback_gate
        if watchlist_tomorrow_feedback_gate is not None
        else base_dir / "watchlist_tomorrow_feedback_gate.csv"
    )
    rank_source = watchlist_profit_rank if watchlist_profit_rank is not None else base_dir / "watchlist_profit_rank.csv"
    morning_source = watchlist_morning_plan if watchlist_morning_plan is not None else base_dir / "watchlist_morning_plan.csv"

    overnight = _read_frame(overnight_source)
    scorecard = _read_frame(scorecard_source)
    volume = _read_frame(volume_source)
    tomorrow = _read_frame(tomorrow_source, dtype={"symbol": str})
    rank = _read_frame(rank_source, dtype={"symbol": str})
    morning = _read_frame(morning_source, dtype={"symbol": str})

    tomorrow_by_symbol = _rows_by_symbol(tomorrow)
    rank_by_symbol = _rows_by_symbol(rank)
    morning_by_symbol = _rows_by_symbol(morning)
    symbols = _ordered_symbols(tomorrow, rank, morning)
    external = _external_context(overnight, scorecard)
    volume_state = _volume_context(volume)
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gate_date = generated[:10]
    source_files = _source_names([overnight_source, scorecard_source, volume_source, tomorrow_source, rank_source, morning_source])

    rows: list[dict[str, object]] = []
    for symbol in symbols:
        tomorrow_row = tomorrow_by_symbol.get(symbol, pd.Series(dtype=object))
        rank_row = rank_by_symbol.get(symbol, pd.Series(dtype=object))
        morning_row = morning_by_symbol.get(symbol, pd.Series(dtype=object))
        stock_name = str(
            tomorrow_row.get("stock_name", "")
            or rank_row.get("stock_name", "")
            or morning_row.get("stock_name", "")
            or symbol
        )

        tomorrow_action = str(tomorrow_row.get("gate_action", "") or "")
        tomorrow_level = str(tomorrow_row.get("gate_level", "") or "")
        tomorrow_allow = _truthy(tomorrow_row.get("allow_new_position", False))
        tomorrow_cap = _as_float(tomorrow_row.get("max_position_cap"), _rank_cap(rank_row, 0.0))
        rank_cap = _rank_cap(rank_row, tomorrow_cap)
        tomorrow_confirmation = str(tomorrow_row.get("required_confirmation", "") or "follow_existing_plan_confirmation")
        external_risky = external["score"] >= 60 or external["level"] in {"high_external_risk", "elevated_external_risk"}
        volume_risky = volume_state["signal"] in {"volume_contraction", "mild_contraction"} or volume_state["score"] < -10
        reliable_external = float(external["reliability_weight"]) >= 0.75
        external_supportive = (external["score"] <= 25 or external["level"] == "supportive_external_risk") and reliable_external
        volume_confirmed = volume_state["signal"] in {"volume_expansion", "mild_expansion"}

        confidence = max(0.0, min(100.0, 50.0 + float(external["bias_score"]) + float(volume_state["score"])))
        composite_action = "follow_existing_plan"
        allow_upgrade = False
        allow_new = bool(tomorrow_allow)
        max_cap = min(max(tomorrow_cap, 0.0), rank_cap if rank_cap > 0 else max(tomorrow_cap, 0.0))
        required_confirmation = tomorrow_confirmation
        reason_parts = [str(external["state"]), str(volume_state["state"])]

        if (external_risky and reliable_external) or volume_risky:
            composite_action = "external_or_volume_risk_control"
            allow_upgrade = False
            allow_new = False
            max_cap = 0.0
            required_confirmation = "reclaim_level_volume_and_external_risk_relief"
            confidence = min(confidence, 45.0)
            reason_parts.append("external or market volume risk blocks conditional upgrade")
        elif external_risky and not reliable_external:
            reason_parts.append("external reliability downweighted; local confirmation required")
            if tomorrow_action == "conditional_reclaim_only":
                composite_action = "wait_for_reclaim_confirmation"
                allow_upgrade = False
                allow_new = False
                max_cap = 0.0
                required_confirmation = tomorrow_confirmation
                confidence = min(confidence, 60.0)
        elif tomorrow_action == "risk_control_first" or tomorrow_level == "block_new_position" or not tomorrow_allow:
            composite_action = "risk_control_first"
            allow_upgrade = False
            allow_new = False
            max_cap = 0.0
            required_confirmation = tomorrow_confirmation
            confidence = min(confidence, 55.0)
            reason_parts.append("external supportive and volume confirmed cannot override tomorrow gate")
        elif tomorrow_action == "conditional_reclaim_only" and external_supportive and volume_confirmed:
            composite_action = "confirmed_reclaim_watch"
            allow_upgrade = True
            allow_new = True
            max_cap = min(max(tomorrow_cap, 0.0), rank_cap if rank_cap > 0 else tomorrow_cap, 0.05)
            required_confirmation = tomorrow_confirmation
            confidence = max(confidence, 70.0)
            reason_parts.append("conditional gate can upgrade only after reclaim confirmation")
        elif tomorrow_action == "conditional_reclaim_only":
            composite_action = "wait_for_reclaim_confirmation"
            allow_upgrade = False
            allow_new = False
            max_cap = 0.0
            required_confirmation = tomorrow_confirmation
            confidence = min(confidence, 60.0)
            reason_parts.append("conditional gate remains waiting for stronger confirmation")
        else:
            reason_parts.append("no composite blocker beyond existing plan")

        rows.append(
            {
                "generated_at": generated,
                "gate_date": gate_date,
                "symbol": symbol,
                "stock_name": stock_name,
                "composite_action": composite_action,
                "allow_signal_upgrade": bool(allow_upgrade),
                "allow_new_position": bool(allow_new),
                "max_position_cap": round(max_cap, 6),
                "required_confirmation": required_confirmation,
                "confidence_score": round(confidence, 2),
                "external_risk_level": external["level"],
                "external_risk_score": round(float(external["score"]), 2),
                "external_gate_action": external["action"],
                "external_reliability_weight": round(float(external["reliability_weight"]), 4),
                "external_reliability_label": external["reliability_label"],
                "external_reliability_reason": external["reliability_reason"],
                "external_context": external["evidence"],
                "market_volume_signal": volume_state["signal"],
                "market_volume_text": volume_state["text"],
                "market_volume_score": round(float(volume_state["score"]), 2),
                "market_volume_context": volume_state["state"],
                "tomorrow_gate_level": tomorrow_level,
                "tomorrow_gate_action": tomorrow_action,
                "tomorrow_allow_new_position": bool(tomorrow_allow),
                "tomorrow_max_position_cap": round(tomorrow_cap, 6),
                "tomorrow_gate_context": str(tomorrow_row.get("feedback_label", "") or tomorrow_confirmation),
                "reason": "; ".join(part for part in reason_parts if part),
                "source_files": source_files,
                "note": "Composite confirmation gate for signal upgrades; not investment advice.",
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
