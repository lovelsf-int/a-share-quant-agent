from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "as_of",
    "symbol",
    "stock_name",
    "close",
    "pct_change",
    "prob_up",
    "position_cap",
    "risk_adjusted_score",
    "reversal_prob",
    "historical_reversal_prob",
    "sector_confirmation_score",
    "funding_alignment",
    "move_setup",
    "morning_bias_score",
    "morning_stance",
    "primary_action",
    "defense_level",
    "reclaim_level",
    "pressure_level",
    "ma20",
    "gap_up_plan",
    "flat_open_plan",
    "gap_down_plan",
    "confirmation_trigger",
    "risk_trigger",
    "position_guidance",
    "tomorrow_gate_level",
    "tomorrow_gate_action",
    "tomorrow_allow_new_position",
    "tomorrow_max_position_cap",
    "tomorrow_required_confirmation",
    "tomorrow_gate_reason",
    "reason",
    "source_files",
    "note",
]


def _read_csv(path: str | Path | None, *, dtype: dict[str, object] | None = None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    resolved = Path(path)
    if not resolved.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(resolved, dtype=dtype, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(resolved, dtype=dtype)


def _normalize_symbol(value: object) -> str:
    if pd.isna(value):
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


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _latest_by_symbol(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "symbol" not in frame.columns:
        return frame.copy()
    data = frame.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    sort_col = "date" if "date" in data.columns else "as_of" if "as_of" in data.columns else None
    if sort_col is not None:
        data["_sort_date"] = pd.to_datetime(data[sort_col], errors="coerce", format="mixed")
        data = data.sort_values(["symbol", "_sort_date"]).drop(columns=["_sort_date"])
    return data.drop_duplicates("symbol", keep="last")


def _indexed(frame: pd.DataFrame) -> dict[str, pd.Series]:
    if frame.empty or "symbol" not in frame.columns:
        return {}
    data = _latest_by_symbol(frame)
    return {str(row["symbol"]): row for _, row in data.iterrows()}


def _source_names(paths: Iterable[Path]) -> str:
    return ";".join(path.name for path in paths if path.exists())


def _truthy(value: object, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    return default


def _parse_key_levels(text: object) -> dict[str, float]:
    levels: dict[str, float] = {}
    for key, value in re.findall(r"([a-zA-Z0-9_]+)=(-?\d+(?:\.\d+)?)", str(text or "")):
        levels[key] = _as_float(value, 0.0)
    return levels


def _stock_history_levels(panel: pd.DataFrame, symbol: str, latest_date: object) -> dict[str, float]:
    if panel.empty or "symbol" not in panel.columns:
        return {}
    data = panel.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    data = data.loc[data["symbol"] == symbol].copy()
    if data.empty:
        return {}
    data["date"] = pd.to_datetime(data["date"], errors="coerce", format="mixed")
    target_date = pd.to_datetime(latest_date, errors="coerce", format="mixed")
    if pd.notna(target_date):
        data = data.loc[data["date"] <= target_date].copy()
    data = data.sort_values("date")
    if data.empty:
        return {}
    close = pd.to_numeric(data["close"], errors="coerce")
    high = pd.to_numeric(data.get("high"), errors="coerce")
    low = pd.to_numeric(data.get("low"), errors="coerce")
    latest = data.iloc[-1]
    prior = data.iloc[-2] if len(data) >= 2 else latest
    return {
        "latest_low": _as_float(latest.get("low"), 0.0),
        "latest_high": _as_float(latest.get("high"), 0.0),
        "prior_close": _as_float(prior.get("close"), _as_float(latest.get("close"), 0.0)),
        "high_5d": _as_float(high.tail(5).max(), 0.0),
        "low_5d": _as_float(low.tail(5).min(), 0.0),
        "ma5": _as_float(close.tail(5).mean(), 0.0),
    }


def _morning_bias(
    *,
    reversal_prob: float,
    model_prob: float,
    sector_score: float,
    risk_adjusted_score: float,
    position_cap: float,
) -> float:
    position_score = _clip(position_cap / 0.12)
    rank_score = _clip(risk_adjusted_score / 75.0)
    return _clip(
        0.34 * reversal_prob
        + 0.24 * model_prob
        + 0.18 * sector_score
        + 0.16 * rank_score
        + 0.08 * position_score
    )


def _stance(bias: float, position_cap: float, sector_score: float, move_setup: str, pct_change: float) -> str:
    if position_cap <= 0 or sector_score < 0.42:
        if pct_change <= -4.0 or "large_drop" in move_setup:
            return "risk_control_first"
        return "wait_for_confirmation"
    if bias >= 0.58:
        return "rebound_watch"
    if bias >= 0.52:
        return "hold_observe"
    return "wait_for_confirmation"


def _primary_action(stance: str) -> str:
    return {
        "risk_control_first": "reduce_on_weak_rebound",
        "wait_for_confirmation": "do_not_add_before_confirmation",
        "rebound_watch": "watch_confirmed_rebound",
        "hold_observe": "hold_light_and_observe",
    }.get(stance, "observe")


def _position_guidance(stance: str, position_cap: float) -> str:
    if stance == "risk_control_first":
        return "heavy_position: cut into rebound; light_position: observe only"
    if stance == "wait_for_confirmation":
        return "no_new_buy; keep position below cap"
    if stance == "rebound_watch":
        return f"only after trigger; cap={position_cap:.2%}"
    return f"light hold; cap={position_cap:.2%}"


def _round_price(value: float) -> float:
    return round(float(value), 2) if value and np.isfinite(value) else 0.0


def build_watchlist_morning_plan(
    *,
    output_path: str | Path,
    watchlist_path: str | Path | None = None,
    profit_rank_path: str | Path | None = None,
    sector_confirmation_path: str | Path | None = None,
    reversal_setup_path: str | Path | None = None,
    stock_panel_path: str | Path | None = None,
    tomorrow_feedback_gate_path: str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Build a scenario-based next-session morning plan for watchlist names."""

    output = Path(output_path)
    base_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)

    watchlist_path = Path(watchlist_path or base_dir / "watchlist_stock_focus.csv")
    profit_rank_path = Path(profit_rank_path or base_dir / "watchlist_profit_rank.csv")
    sector_confirmation_path = Path(sector_confirmation_path or base_dir / "watchlist_sector_confirmation.csv")
    reversal_setup_path = Path(reversal_setup_path or base_dir / "watchlist_reversal_setup.csv")
    stock_panel_path = Path(stock_panel_path or base_dir / "watchlist_stock_panel.csv")
    tomorrow_feedback_gate_path = Path(tomorrow_feedback_gate_path or base_dir / "watchlist_tomorrow_feedback_gate.csv")

    watchlist = _latest_by_symbol(_read_csv(watchlist_path, dtype={"symbol": str}))
    profit_rank = _latest_by_symbol(_read_csv(profit_rank_path, dtype={"symbol": str}))
    sector_confirmation = _latest_by_symbol(_read_csv(sector_confirmation_path, dtype={"symbol": str}))
    reversal_setup = _latest_by_symbol(_read_csv(reversal_setup_path, dtype={"symbol": str}))
    stock_panel = _read_csv(stock_panel_path, dtype={"symbol": str})
    tomorrow_gate = _latest_by_symbol(_read_csv(tomorrow_feedback_gate_path, dtype={"symbol": str}))

    rank_by_symbol = _indexed(profit_rank)
    sector_by_symbol = _indexed(sector_confirmation)
    reversal_by_symbol = _indexed(reversal_setup)
    tomorrow_gate_by_symbol = _indexed(tomorrow_gate)
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source_files = _source_names(
        [
            watchlist_path,
            profit_rank_path,
            sector_confirmation_path,
            reversal_setup_path,
            stock_panel_path,
            tomorrow_feedback_gate_path,
        ]
    )

    if watchlist.empty:
        result = pd.DataFrame(columns=OUTPUT_COLUMNS)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        return result

    rows: list[dict[str, object]] = []
    for _, row in watchlist.iterrows():
        symbol = _normalize_symbol(row.get("symbol"))
        rank_row = rank_by_symbol.get(symbol, pd.Series(dtype=object))
        sector_row = sector_by_symbol.get(symbol, pd.Series(dtype=object))
        reversal_row = reversal_by_symbol.get(symbol, pd.Series(dtype=object))
        gate_row = tomorrow_gate_by_symbol.get(symbol, pd.Series(dtype=object))

        close = _as_float(row.get("close"), 0.0)
        pct_change = _as_float(row.get("pct_change"), 0.0)
        model_prob = _as_float(row.get("prob_up"), _as_float(rank_row.get("prob_up"), 0.50))
        position_cap = _as_float(rank_row.get("position_cap"), 0.0)
        risk_adjusted_score = _as_float(rank_row.get("risk_adjusted_score"), 0.0)
        reversal_prob = _as_float(reversal_row.get("blended_next_day_up_prob"), 0.50)
        historical_reversal_prob = _as_float(reversal_row.get("historical_reversal_prob"), 0.50)
        sector_score = _as_float(sector_row.get("confirmation_score"), _as_float(rank_row.get("sector_confirmation_score"), 0.50))
        funding_alignment = str(sector_row.get("funding_alignment", rank_row.get("funding_alignment", "")) or "")
        move_setup = str(reversal_row.get("move_setup", "") or "")
        gate_level = str(gate_row.get("gate_level", "") or "")
        gate_action = str(gate_row.get("gate_action", "") or "")
        gate_reason = str(gate_row.get("gate_reason", "") or "")
        gate_required_confirmation = str(gate_row.get("required_confirmation", "") or "")
        gate_allow = _truthy(gate_row.get("allow_new_position"), default=True) if not gate_row.empty else True
        gate_max_position_cap = _as_float(gate_row.get("max_position_cap"), position_cap) if not gate_row.empty else position_cap
        if not gate_row.empty:
            position_cap = min(position_cap, max(gate_max_position_cap, 0.0))
            if not gate_allow:
                position_cap = 0.0

        key_levels = _parse_key_levels(reversal_row.get("key_levels", ""))
        hist_levels = _stock_history_levels(stock_panel, symbol, row.get("date", ""))
        defense_level = _round_price(
            key_levels.get("near_stop")
            or max(_as_float(row.get("ma20"), 0.0), hist_levels.get("latest_low", close * 0.98))
            if close
            else 0.0
        )
        reclaim_level = _round_price(key_levels.get("reclaim") or close * 1.025)
        pressure_candidates = [
            hist_levels.get("prior_close", 0.0),
            hist_levels.get("latest_high", 0.0),
            hist_levels.get("high_5d", 0.0),
            close * 1.04 if close else 0.0,
        ]
        pressure_level = _round_price(max(value for value in pressure_candidates if value))
        ma20 = _round_price(_as_float(row.get("ma20"), 0.0))

        bias = _morning_bias(
            reversal_prob=reversal_prob,
            model_prob=model_prob,
            sector_score=sector_score,
            risk_adjusted_score=risk_adjusted_score,
            position_cap=position_cap,
        )
        stance = _stance(bias, position_cap, sector_score, move_setup, pct_change)
        if gate_action == "risk_control_first" or gate_level == "block_new_position":
            stance = "risk_control_first"
        action = _primary_action(stance)

        gap_up_plan = (
            f"if opens above {reclaim_level:.2f} and holds with sector strength: observe; "
            f"if fails near {pressure_level:.2f}: reduce into rebound"
        )
        flat_open_plan = (
            f"if holds {defense_level:.2f} and reclaims {reclaim_level:.2f}: wait; "
            f"otherwise keep risk control first"
        )
        gap_down_plan = (
            f"if breaks {defense_level:.2f}: reduce/avoid; "
            f"if quickly recovers {defense_level:.2f}: observe only"
        )
        confirmation_trigger = f"hold above {reclaim_level:.2f} plus sector_confirmation_score >= 0.50"
        if gate_required_confirmation:
            confirmation_trigger = f"{confirmation_trigger}; tomorrow gate requires {gate_required_confirmation}"
        risk_trigger = f"break {defense_level:.2f} or sector funding remains divergent"
        reason = (
            f"bias={bias:.2f}; reversal={reversal_prob:.2f}; model={model_prob:.2f}; "
            f"sector={sector_score:.2f}; risk_score={risk_adjusted_score:.2f}; cap={position_cap:.2%}"
        )
        if gate_action:
            reason = (
                f"{reason}; tomorrow_gate={gate_action}; gate_level={gate_level}; "
                f"gate_cap={gate_max_position_cap:.2%}; gate_allow={gate_allow}"
            )

        rows.append(
            {
                "generated_at": generated,
                "as_of": row.get("date", ""),
                "symbol": symbol,
                "stock_name": row.get("stock_name", rank_row.get("stock_name", symbol)),
                "close": close,
                "pct_change": pct_change,
                "prob_up": model_prob,
                "position_cap": position_cap,
                "risk_adjusted_score": risk_adjusted_score,
                "reversal_prob": reversal_prob,
                "historical_reversal_prob": historical_reversal_prob,
                "sector_confirmation_score": sector_score,
                "funding_alignment": funding_alignment,
                "move_setup": move_setup,
                "morning_bias_score": round(bias, 4),
                "morning_stance": stance,
                "primary_action": action,
                "defense_level": defense_level,
                "reclaim_level": reclaim_level,
                "pressure_level": pressure_level,
                "ma20": ma20,
                "gap_up_plan": gap_up_plan,
                "flat_open_plan": flat_open_plan,
                "gap_down_plan": gap_down_plan,
                "confirmation_trigger": confirmation_trigger,
                "risk_trigger": risk_trigger,
                "position_guidance": _position_guidance(stance, position_cap),
                "tomorrow_gate_level": gate_level,
                "tomorrow_gate_action": gate_action,
                "tomorrow_allow_new_position": gate_allow,
                "tomorrow_max_position_cap": gate_max_position_cap,
                "tomorrow_required_confirmation": gate_required_confirmation,
                "tomorrow_gate_reason": gate_reason,
                "reason": reason,
                "source_files": source_files,
                "note": "Morning plan is scenario-based risk guidance, not investment advice.",
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    result = result.sort_values(
        ["morning_bias_score", "risk_adjusted_score", "reversal_prob"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
