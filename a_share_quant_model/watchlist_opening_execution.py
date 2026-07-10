from __future__ import annotations

from pathlib import Path

import pandas as pd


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


def _float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _lookup(frame: pd.DataFrame, symbol_col: str = "symbol") -> dict[str, dict[str, object]]:
    if frame.empty or symbol_col not in frame.columns:
        return {}
    rows: dict[str, dict[str, object]] = {}
    for _, row in frame.iterrows():
        rows[_symbol(row.get(symbol_col))] = row.to_dict()
    return rows


def _first_row(frame: pd.DataFrame) -> dict[str, object]:
    return frame.iloc[0].to_dict() if not frame.empty else {}


def _bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _gap_scenario(gap_pct: float) -> str:
    if pd.isna(gap_pct):
        return "missing_open"
    if gap_pct >= 0.01:
        return "gap_up"
    if gap_pct <= -0.01:
        return "gap_down"
    return "flat_open"


def _price_zone(prefix: str, price: float, defense: float, reclaim: float, pressure: float) -> str:
    if pd.isna(price):
        return f"{prefix}_missing_price"
    if pd.notna(defense) and price < defense:
        return f"{prefix}_below_defense"
    if pd.notna(reclaim) and price < reclaim:
        return f"{prefix}_between_defense_and_reclaim"
    if pd.notna(pressure) and price >= pressure:
        return f"{prefix}_near_or_above_pressure"
    if pd.notna(reclaim) and price >= reclaim:
        return f"{prefix}_reclaimed"
    return f"{prefix}_unknown"


def _execution_permission(gate: dict[str, object]) -> str:
    if _bool(gate.get("blocks_current_day_confirmation")):
        return "observe_only"
    mode = str(gate.get("execution_mode", "") or "")
    scope = str(gate.get("daily_signal_scope", "") or "")
    if mode == "live_overlay_required" or scope == "previous_close_model":
        return "live_overlay_only"
    if mode == "close_model_available" or scope == "current_close_model":
        return "close_model_available"
    return mode or "unknown"


def _select_plan(row: dict[str, object], scenario: str) -> str:
    column = {
        "gap_up": "gap_up_plan",
        "gap_down": "gap_down_plan",
        "flat_open": "flat_open_plan",
    }.get(scenario, "flat_open_plan")
    return str(row.get(column, "") or "")


def _action(
    *,
    execution_permission: str,
    opening_scenario: str,
    opening_price_zone: str,
    current_price_zone: str,
    position_cap: float,
    sector_confirmation_score: float,
) -> tuple[str, str, bool, int, str]:
    if execution_permission == "observe_only":
        return (
            "只观察",
            "当前会话缺少今日实时确认，不把开盘动作升级为今日方向信号。",
            False,
            90,
            "session_observe_only",
        )
    if opening_price_zone == "open_below_defense" or current_price_zone == "current_below_defense":
        return (
            "风险控制优先",
            "开盘或当前价低于盘前防守位，先执行风险纪律，不用反抽替代止损。",
            False,
            96,
            "risk_first",
        )
    if current_price_zone == "current_near_or_above_pressure":
        return (
            "冲高不追",
            "价格接近或越过压力位，优先看反弹兑现，不把冲高当成新增仓位信号。",
            False,
            84,
            "do_not_chase",
        )
    if pd.notna(position_cap) and position_cap <= 0:
        return (
            "零仓位观察",
            "最终门禁没有给出可用仓位，开盘强弱只能作为跟踪证据。",
            False,
            76,
            "zero_cap_observe",
        )
    if current_price_zone in {"current_reclaimed", "current_near_or_above_pressure"} and sector_confirmation_score >= 0.50:
        return (
            "收复确认后小仓观察",
            "价格已站回修复位且板块确认不弱；若仓位上限允许，只能按小仓观察处理。",
            True,
            58,
            "confirmed_small_position_watch",
        )
    if opening_scenario == "gap_down":
        return (
            "弱修复观察",
            "低开后尚未形成收复确认，先看能否站回修复位。",
            False,
            72,
            "weak_recovery_watch",
        )
    return (
        "按计划观察",
        "开盘未触发明确风险或收复确认，按盘前计划轻仓观察。",
        False,
        52,
        "plan_observe",
    )


def build_watchlist_opening_execution(
    *,
    intraday_snapshot: pd.DataFrame | str | Path | None = None,
    morning_plan: pd.DataFrame | str | Path | None = None,
    intraday_action: pd.DataFrame | str | Path | None = None,
    session_signal_gate: pd.DataFrame | str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build a session-aware opening execution check for watchlist names."""

    intraday = _read_frame(intraday_snapshot)
    morning = _lookup(_read_frame(morning_plan))
    actions = _lookup(_read_frame(intraday_action))
    gate = _first_row(_read_frame(session_signal_gate))
    permission = _execution_permission(gate)

    rows: list[dict[str, object]] = []
    for _, live_row in intraday.iterrows():
        symbol = _symbol(live_row.get("symbol"))
        morning_row = morning.get(symbol, {})
        action_row = actions.get(symbol, {})
        open_price = _float(live_row.get("open"))
        previous_close = _float(live_row.get("previous_close"), _float(morning_row.get("close")))
        current_price = _float(live_row.get("current_price"))
        gap_pct = open_price / previous_close - 1.0 if pd.notna(open_price) and pd.notna(previous_close) and previous_close else float("nan")
        scenario = _gap_scenario(gap_pct)
        defense = _float(morning_row.get("defense_level"))
        reclaim = _float(morning_row.get("reclaim_level"))
        pressure = _float(morning_row.get("pressure_level"))
        opening_zone = _price_zone("open", open_price, defense, reclaim, pressure)
        current_zone = str(action_row.get("price_zone", "") or "")
        if current_zone:
            current_zone = "current_" + current_zone
        else:
            current_zone = _price_zone("current", current_price, defense, reclaim, pressure)
        position_cap = _float(action_row.get("position_cap"), _float(morning_row.get("position_cap"), 0.0))
        sector_score = _float(morning_row.get("sector_confirmation_score"), _float(action_row.get("sector_confirmation_score"), 0.0))
        label, rationale, allow_new_position, urgency, code = _action(
            execution_permission=permission,
            opening_scenario=scenario,
            opening_price_zone=opening_zone,
            current_price_zone=current_zone,
            position_cap=position_cap,
            sector_confirmation_score=sector_score,
        )
        rows.append(
            {
                "generated_at": live_row.get("generated_at", ""),
                "quote_time": live_row.get("quote_time", ""),
                "symbol": symbol,
                "stock_name": live_row.get("stock_name", morning_row.get("stock_name", symbol)),
                "previous_close": previous_close,
                "open": open_price,
                "current_price": current_price,
                "gap_pct": gap_pct,
                "intraday_pct_change": live_row.get("pct_change", action_row.get("intraday_pct_change", float("nan"))),
                "opening_scenario": scenario,
                "opening_price_zone": opening_zone,
                "current_price_zone": current_zone,
                "execution_permission": permission,
                "daily_signal_scope": gate.get("daily_signal_scope", ""),
                "execution_mode": gate.get("execution_mode", ""),
                "defense_level": defense,
                "reclaim_level": reclaim,
                "pressure_level": pressure,
                "position_cap": position_cap,
                "sector_confirmation_score": sector_score,
                "selected_opening_plan": _select_plan(morning_row, scenario),
                "opening_action": label,
                "opening_action_code": code,
                "allow_new_position": bool(allow_new_position),
                "urgency_score": urgency,
                "action_rationale": rationale,
                "source_files": "watchlist_intraday_snapshot.csv;watchlist_morning_plan.csv;watchlist_intraday_action.csv;session_signal_gate.csv",
                "note": "Opening execution check is a rule-based risk overlay, not investment advice.",
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["urgency_score", "gap_pct"], ascending=[False, True]).reset_index(drop=True)
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
