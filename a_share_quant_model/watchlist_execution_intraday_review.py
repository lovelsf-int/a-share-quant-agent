from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


REVIEW_COLUMNS = [
    "generated_at",
    "decision_date",
    "quote_time",
    "symbol",
    "stock_name",
    "reference_price",
    "reference_price_source",
    "current_price",
    "high",
    "low",
    "defense_level",
    "reclaim_level",
    "pressure_level",
    "opening_action_code",
    "opening_action",
    "allow_new_position",
    "suggested_new_position_pct",
    "sizing_action_code",
    "same_day_return",
    "intraday_low_return_from_reference",
    "intraday_high_return_from_reference",
    "defense_broken_intraday",
    "reclaim_touched_intraday",
    "pressure_touched_intraday",
    "possible_missed_rebound",
    "same_day_learning_label",
    "evidence",
    "source_files",
]

DEFENSIVE_ACTIONS = {
    "risk_first",
    "weak_recovery_watch",
    "plan_observe",
    "zero_cap_observe",
    "do_not_chase",
    "session_observe_only",
}


def _read_frame(value: pd.DataFrame | str | Path | None) -> pd.DataFrame:
    if value is None:
        return pd.DataFrame()
    if isinstance(value, pd.DataFrame):
        return value.copy()
    path = Path(value)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"symbol": "string"})


def _symbol(value: Any) -> str:
    text = str(value or "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else text


def _number(value: Any) -> float:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(parsed) if pd.notna(parsed) else float("nan")


def _text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return "" if text.lower() in {"nan", "nat", "none"} else text


def _first_text(*values: Any) -> str:
    for value in values:
        text = _text(value)
        if text:
            return text
    return ""


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or pd.isna(value):
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _prepare_by_symbol(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if frame.empty or "symbol" not in frame.columns:
        return {}
    prepared = frame.copy()
    prepared["symbol"] = prepared["symbol"].map(_symbol)
    return {
        str(row.get("symbol")): row.to_dict()
        for _, row in prepared.drop_duplicates(subset=["symbol"], keep="last").iterrows()
    }


def _return(price: float, reference: float) -> float:
    if pd.isna(price) or pd.isna(reference) or reference == 0:
        return float("nan")
    return float(price / reference - 1.0)


def _reference_price(row: pd.Series) -> tuple[float, str]:
    for column in ("open", "previous_close", "current_price"):
        value = _number(row.get(column))
        if pd.notna(value) and value > 0:
            return value, column
    return float("nan"), "missing"


def _is_defensive(*, action_code: str, allow_new: bool, sizing_action: str) -> bool:
    return (not allow_new) or action_code in DEFENSIVE_ACTIONS or sizing_action == "no_new_position"


def _learning_label(
    *,
    defensive: bool,
    allow_new: bool,
    defense_broken: bool,
    reclaim_touched: bool,
    same_day_return: float,
    low_return: float,
) -> tuple[str, bool]:
    possible_missed = bool(
        defensive
        and not defense_broken
        and (
            (pd.notna(same_day_return) and same_day_return >= 0.03)
            or (reclaim_touched and pd.notna(same_day_return) and same_day_return > 0.01)
        )
    )
    if defensive and (defense_broken or (pd.notna(low_return) and low_return <= -0.02)):
        return "risk_control_validated", possible_missed
    if possible_missed:
        return "possible_missed_rebound", possible_missed
    if allow_new and not defense_broken and pd.notna(same_day_return) and same_day_return >= 0.01:
        return "same_day_position_worked", possible_missed
    if allow_new and defense_broken:
        return "same_day_risk_review", possible_missed
    return "neutral_intraday", possible_missed


def build_watchlist_execution_intraday_review(
    *,
    opening_execution: pd.DataFrame | str | Path | None,
    intraday_snapshot: pd.DataFrame | str | Path | None,
    position_sizing: pd.DataFrame | str | Path | None = None,
    output_path: str | Path | None = None,
    generated_at: str = "",
) -> pd.DataFrame:
    """Build same-day learning hints for watchlist opening execution.

    This is an intraday preview layer. It does not settle the 1/3/5-day
    execution ledger; it only records whether the same-day high/low already
    validates or challenges the opening advice.
    """

    opening = _read_frame(opening_execution)
    intraday_by_symbol = _prepare_by_symbol(_read_frame(intraday_snapshot))
    sizing_by_symbol = _prepare_by_symbol(_read_frame(position_sizing))
    if opening.empty:
        result = pd.DataFrame(columns=REVIEW_COLUMNS)
        if output_path is not None:
            output = Path(output_path)
            output.parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(output, index=False, encoding="utf-8-sig")
        return result

    rows: list[dict[str, Any]] = []
    for _, source in opening.iterrows():
        symbol = _symbol(source.get("symbol"))
        live = intraday_by_symbol.get(symbol, {})
        sizing = sizing_by_symbol.get(symbol, {})
        generated = _first_text(generated_at, live.get("generated_at"), source.get("generated_at"))
        decision_time = _first_text(
            live.get("quote_time"),
            source.get("quote_time"),
            live.get("generated_at"),
            source.get("generated_at"),
            generated_at,
        )
        quote_time = _first_text(live.get("quote_time"), source.get("quote_time"), decision_time)
        decision_date = ""
        parsed_date = pd.to_datetime(decision_time, errors="coerce")
        if pd.notna(parsed_date):
            decision_date = pd.Timestamp(parsed_date).date().isoformat()

        reference, reference_source = _reference_price(source)
        current = _number(live.get("current_price", source.get("current_price")))
        high = _number(live.get("high", max(current, reference) if pd.notna(current) and pd.notna(reference) else float("nan")))
        low = _number(live.get("low", min(current, reference) if pd.notna(current) and pd.notna(reference) else float("nan")))
        defense = _number(source.get("defense_level"))
        reclaim = _number(source.get("reclaim_level"))
        pressure = _number(source.get("pressure_level"))
        same_day_return = _return(current, reference)
        low_return = _return(low, reference)
        high_return = _return(high, reference)
        defense_broken = bool(pd.notna(low) and pd.notna(defense) and low < defense)
        reclaim_touched = bool(pd.notna(high) and pd.notna(reclaim) and high >= reclaim)
        pressure_touched = bool(pd.notna(high) and pd.notna(pressure) and high >= pressure)
        action_code = str(source.get("opening_action_code", "") or "")
        allow_new = _bool(source.get("allow_new_position"))
        sizing_action = str(sizing.get("sizing_action_code", "") or "")
        defensive = _is_defensive(action_code=action_code, allow_new=allow_new, sizing_action=sizing_action)
        label, possible_missed = _learning_label(
            defensive=defensive,
            allow_new=allow_new,
            defense_broken=defense_broken,
            reclaim_touched=reclaim_touched,
            same_day_return=same_day_return,
            low_return=low_return,
        )
        row = {
            "generated_at": generated,
            "decision_date": decision_date,
            "quote_time": quote_time,
            "symbol": symbol,
            "stock_name": str(source.get("stock_name", live.get("stock_name", symbol)) or symbol),
            "reference_price": reference,
            "reference_price_source": reference_source,
            "current_price": current,
            "high": high,
            "low": low,
            "defense_level": defense,
            "reclaim_level": reclaim,
            "pressure_level": pressure,
            "opening_action_code": action_code,
            "opening_action": str(source.get("opening_action", "") or ""),
            "allow_new_position": allow_new,
            "suggested_new_position_pct": _number(sizing.get("suggested_new_position_pct")),
            "sizing_action_code": sizing_action,
            "same_day_return": same_day_return,
            "intraday_low_return_from_reference": low_return,
            "intraday_high_return_from_reference": high_return,
            "defense_broken_intraday": defense_broken,
            "reclaim_touched_intraday": reclaim_touched,
            "pressure_touched_intraday": pressure_touched,
            "possible_missed_rebound": possible_missed,
            "same_day_learning_label": label,
            "evidence": (
                f"low={low:.2f}; defense={defense:.2f}; high={high:.2f}; "
                f"reclaim={reclaim:.2f}; reference={reference_source}; same_day_return={same_day_return:.2%}"
            ),
            "source_files": (
                "watchlist_opening_execution.csv;"
                "watchlist_intraday_snapshot.csv;"
                "watchlist_position_sizing.csv"
            ),
        }
        rows.append(row)

    result = pd.DataFrame(rows, columns=REVIEW_COLUMNS)
    if not result.empty:
        severity = {"risk_control_validated": 0, "possible_missed_rebound": 1, "same_day_risk_review": 2}
        result["_severity"] = result["same_day_learning_label"].map(severity).fillna(9)
        result = result.sort_values(["_severity", "symbol"]).drop(columns=["_severity"]).reset_index(drop=True)
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
