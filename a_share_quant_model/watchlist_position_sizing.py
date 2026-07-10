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


def _bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or pd.isna(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _stop_distance(current_price: float, defense_level: float) -> float:
    if pd.isna(current_price) or pd.isna(defense_level) or current_price <= 0:
        return float("nan")
    distance = (current_price - defense_level) / current_price
    return distance if distance > 0 else float("nan")


def _sizing_action(
    *,
    allow_new_position: bool,
    stop_distance_pct: float,
    risk_budget_position_pct: float,
    position_cap: float,
) -> tuple[str, str, float]:
    if not allow_new_position:
        return "no_new_position", "开盘执行检查不允许新增仓位，风险预算仓位设为 0。", 0.0
    if pd.isna(stop_distance_pct):
        return "missing_stop", "缺少有效防守位或当前价未高于防守位，不能按风险预算计算新增仓位。", 0.0
    if pd.isna(position_cap) or position_cap <= 0:
        return "zero_model_cap", "模型/风控仓位上限为 0，不允许新增仓位。", 0.0
    suggested = min(position_cap, risk_budget_position_pct)
    if risk_budget_position_pct < position_cap:
        return "risk_budget_cap", "止损距离较宽，按单笔风险预算下调新增仓位。", suggested
    return "use_model_cap", "单笔风险预算允许更高仓位，沿用模型/风控仓位上限。", suggested


def build_watchlist_position_sizing(
    *,
    opening_execution: pd.DataFrame | str | Path | None = None,
    output_path: str | Path | None = None,
    risk_budget_per_trade_pct: float = 0.005,
    max_position_pct: float = 0.12,
) -> pd.DataFrame:
    """Convert execution permission and stop distance into percent-of-account sizing."""

    opening = _read_frame(opening_execution)
    rows: list[dict[str, object]] = []
    for _, row in opening.iterrows():
        current_price = _float(row.get("current_price"))
        defense_level = _float(row.get("defense_level"))
        position_cap = min(_float(row.get("position_cap"), 0.0), max_position_pct)
        allow_new = _bool(row.get("allow_new_position"))
        stop_distance_pct = _stop_distance(current_price, defense_level)
        risk_budget_position_pct = (
            risk_budget_per_trade_pct / stop_distance_pct if pd.notna(stop_distance_pct) and stop_distance_pct > 0 else float("nan")
        )
        action_code, rationale, suggested = _sizing_action(
            allow_new_position=allow_new,
            stop_distance_pct=stop_distance_pct,
            risk_budget_position_pct=risk_budget_position_pct,
            position_cap=position_cap,
        )
        estimated_loss = suggested * stop_distance_pct if suggested > 0 and pd.notna(stop_distance_pct) else 0.0
        rows.append(
            {
                "generated_at": row.get("generated_at", ""),
                "quote_time": row.get("quote_time", ""),
                "symbol": _symbol(row.get("symbol")),
                "stock_name": row.get("stock_name", row.get("symbol", "")),
                "current_price": current_price,
                "defense_level": defense_level,
                "stop_distance_pct": stop_distance_pct,
                "risk_budget_per_trade_pct": float(risk_budget_per_trade_pct),
                "risk_budget_position_pct": risk_budget_position_pct,
                "model_position_cap": position_cap,
                "suggested_new_position_pct": suggested,
                "estimated_loss_at_stop_pct": estimated_loss,
                "allow_new_position": bool(allow_new),
                "opening_action_code": row.get("opening_action_code", ""),
                "opening_action": row.get("opening_action", ""),
                "execution_permission": row.get("execution_permission", ""),
                "urgency_score": row.get("urgency_score", ""),
                "sizing_action_code": action_code,
                "sizing_rationale": rationale,
                "source_files": "watchlist_opening_execution.csv",
                "note": "Position sizing is expressed as percent of account equity; convert to shares only after account equity is provided.",
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["suggested_new_position_pct", "urgency_score"], ascending=[False, False]).reset_index(drop=True)
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
