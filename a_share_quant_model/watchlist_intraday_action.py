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
    result: dict[str, dict[str, object]] = {}
    for _, row in frame.iterrows():
        result[_symbol(row.get(symbol_col))] = row.to_dict()
    return result


def _price_zone(price: float, defense: float, reclaim: float, pressure: float) -> str:
    if pd.isna(price):
        return "missing_price"
    if pd.notna(defense) and price < defense:
        return "below_defense"
    if pd.notna(reclaim) and price < reclaim:
        return "between_defense_and_reclaim"
    if pd.notna(pressure) and price >= pressure:
        return "near_or_above_pressure"
    if pd.notna(reclaim) and price >= reclaim:
        return "reclaimed"
    return "unknown"


def _action(
    *,
    price_zone: str,
    pct_change: float,
    position_cap: float,
    primary_action: str,
    move_setup: str,
    funding_alignment: str,
    risk_level: str,
    model_edge: float,
) -> tuple[str, str, int, str]:
    high_risk = "高位" in risk_level or "crowded" in move_setup or "large_drop" in move_setup
    weak_model = pd.notna(model_edge) and model_edge < 0
    blocked = pd.notna(position_cap) and position_cap <= 0
    if price_zone == "below_defense":
        return (
            "风险控制优先",
            "跌破盘前防守位，先按风险触发处理，不用盘中反抽替代止损纪律。",
            95,
            "risk_trigger",
        )
    if price_zone == "between_defense_and_reclaim":
        return (
            "等待收复确认",
            "价格仍在防守位和收复位之间，反弹质量不足，等收复位站稳再重新评估。",
            78,
            "wait_reclaim",
        )
    if price_zone == "near_or_above_pressure":
        return (
            "冲高不追",
            "已经接近或越过压力位，若持仓较重更适合看反弹兑现，不适合新增追涨。",
            82,
            "do_not_chase",
        )
    if high_risk and pct_change >= 3:
        return (
            "反弹减仓观察",
            "昨日大跌且拥挤风险仍在，盘中反弹优先看作修复/减压，不当成新开仓信号。",
            86,
            "reduce_into_rebound",
        )
    if blocked or weak_model:
        return (
            "只观察不新增",
            "最终决策没有给出可用仓位，实时上涨只能作为跟踪证据，不能替代模型门控。",
            72,
            "observe_only",
        )
    if funding_alignment == "diverges_from_model":
        return (
            "等资金确认",
            "板块或资金确认仍和模型不一致，先看持续性，不急于扩大仓位。",
            66,
            "wait_funding",
        )
    if "reduce" in primary_action:
        return (
            "反弹减仓观察",
            "盘前计划倾向弱反弹减仓，盘中动作应优先服从既定风控剧本。",
            76,
            "reduce_into_rebound",
        )
    return (
        "观察持有",
        "价格结构暂未触发防守位，且未接近压力位；按计划观察，不主动追涨。",
        52,
        "hold_observe",
    )


def build_watchlist_intraday_action(
    *,
    intraday_snapshot: pd.DataFrame | str | Path | None,
    final_decisions: pd.DataFrame | str | Path | None,
    morning_plan: pd.DataFrame | str | Path | None,
    reversal_setup: pd.DataFrame | str | Path | None = None,
    profit_rank: pd.DataFrame | str | Path | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    intraday = _read_frame(intraday_snapshot)
    final = _lookup(_read_frame(final_decisions))
    morning = _lookup(_read_frame(morning_plan))
    reversal = _lookup(_read_frame(reversal_setup))
    rank = _lookup(_read_frame(profit_rank))

    rows: list[dict[str, object]] = []
    if intraday.empty:
        result = pd.DataFrame()
    else:
        for _, live_row in intraday.iterrows():
            symbol = _symbol(live_row.get("symbol"))
            final_row = final.get(symbol, {})
            morning_row = morning.get(symbol, {})
            reversal_row = reversal.get(symbol, {})
            rank_row = rank.get(symbol, {})
            price = _float(live_row.get("current_price"))
            pct_change = _float(live_row.get("pct_change"))
            defense = _float(morning_row.get("defense_level"))
            reclaim = _float(morning_row.get("reclaim_level"))
            pressure = _float(morning_row.get("pressure_level"))
            position_cap = _float(final_row.get("position_cap"), _float(morning_row.get("position_cap"), 0.0))
            model_edge = _float(final_row.get("prob_edge"), _float(rank_row.get("model_edge")))
            move_setup = str(reversal_row.get("move_setup", morning_row.get("move_setup", "")) or "")
            funding_alignment = str(morning_row.get("funding_alignment", rank_row.get("funding_alignment", "")) or "")
            risk_level = str(final_row.get("risk_level", rank_row.get("risk_level", "")) or "")
            primary_action = str(morning_row.get("primary_action", "") or "")
            zone = _price_zone(price, defense, reclaim, pressure)
            label, rationale, urgency, code = _action(
                price_zone=zone,
                pct_change=pct_change,
                position_cap=position_cap,
                primary_action=primary_action,
                move_setup=move_setup,
                funding_alignment=funding_alignment,
                risk_level=risk_level,
                model_edge=model_edge,
            )
            rows.append(
                {
                    "generated_at": live_row.get("generated_at", ""),
                    "quote_time": live_row.get("quote_time", ""),
                    "symbol": symbol,
                    "stock_name": live_row.get("stock_name", final_row.get("entity_name", symbol)),
                    "current_price": price,
                    "intraday_pct_change": pct_change,
                    "final_decision": final_row.get("final_decision", ""),
                    "position_cap": position_cap,
                    "prob_up": final_row.get("prob_up", morning_row.get("prob_up", float("nan"))),
                    "threshold": final_row.get("threshold", float("nan")),
                    "model_edge": model_edge,
                    "morning_stance": morning_row.get("morning_stance", ""),
                    "primary_action": primary_action,
                    "move_setup": move_setup,
                    "reversal_prob": morning_row.get("reversal_prob", reversal_row.get("blended_next_day_up_prob", float("nan"))),
                    "sector_confirmation_score": morning_row.get("sector_confirmation_score", rank_row.get("sector_confirmation_score", float("nan"))),
                    "funding_alignment": funding_alignment,
                    "defense_level": defense,
                    "reclaim_level": reclaim,
                    "pressure_level": pressure,
                    "price_zone": zone,
                    "intraday_action": label,
                    "action_code": code,
                    "urgency_score": urgency,
                    "action_rationale": rationale,
                    "quote_status": live_row.get("quote_status", ""),
                    "source_files": "watchlist_intraday_snapshot.csv;final_signal_decisions.csv;watchlist_morning_plan.csv;watchlist_reversal_setup.csv;watchlist_profit_rank.csv",
                    "note": "Intraday action is a rule-based risk overlay, not investment advice.",
                }
            )
        result = pd.DataFrame(rows).sort_values(["urgency_score", "intraday_pct_change"], ascending=[False, False]).reset_index(drop=True)

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
