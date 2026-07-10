from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


def _read_csv(path: str | Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    file_path = Path(path)
    if not file_path.exists():
        return pd.DataFrame()
    return pd.read_csv(file_path)


def _fmt_pct(value: object, *, default: str = "-") -> str:
    if pd.isna(value):
        return default
    return f"{float(value) * 100:.2f}%"


def _fmt_num(value: object, digits: int = 2, *, default: str = "-") -> str:
    if pd.isna(value):
        return default
    return f"{float(value):.{digits}f}"


def _normalize_symbol(value: object) -> str:
    return str(value).split(".")[0].strip().zfill(6)


def _merge_row(frame: pd.DataFrame, symbol: str, *, module_key: str | None = None) -> dict[str, object]:
    if frame.empty or "symbol" not in frame.columns:
        return {}
    working = frame.copy()
    working["symbol"] = working["symbol"].map(_normalize_symbol)
    mask = working["symbol"] == symbol
    if module_key and "module_key" in working.columns:
        mask &= working["module_key"].astype(str) == module_key
    rows = working.loc[mask]
    if rows.empty:
        return {}
    return rows.iloc[0].to_dict()


def _top_factor_text(explanations: pd.DataFrame, symbol: str, *, positive: bool, limit: int = 3) -> str:
    if explanations.empty or "symbol" not in explanations.columns:
        return "暂无解释因子"
    working = explanations.copy()
    working["symbol"] = working["symbol"].map(_normalize_symbol)
    module_mask = working["module_key"].astype(str).eq("watchlist") if "module_key" in working.columns else True
    rows = working.loc[(working["symbol"] == symbol) & module_mask].copy()
    if rows.empty:
        return "暂无解释因子"
    if "contribution" not in rows.columns:
        return "暂无解释因子"
    rows["contribution"] = pd.to_numeric(rows["contribution"], errors="coerce")
    rows = rows.dropna(subset=["contribution"])
    rows = rows.loc[rows["contribution"] > 0] if positive else rows.loc[rows["contribution"] < 0]
    if rows.empty:
        return "暂无明显推高因子" if positive else "暂无明显压低因子"
    rows = rows.sort_values("contribution", ascending=not positive).head(limit)
    return "；".join(
        f"{row.get('feature_label', row.get('feature_name', '因子'))}{_fmt_pct(row.get('contribution'))}"
        for _, row in rows.iterrows()
    )


def _policy_context(policy_matrix: pd.DataFrame, theme: str) -> str:
    if policy_matrix.empty:
        return "暂无政策/国际矩阵"
    if not theme:
        rows = policy_matrix.head(2)
    else:
        rows = policy_matrix.loc[policy_matrix["theme"].astype(str).str.contains(str(theme).split("、")[0], na=False)].head(2)
        if rows.empty:
            rows = policy_matrix.loc[policy_matrix["layer"].isin(["宏观政策", "国际联动"])].head(2)
    return "；".join(
        f"{row.get('layer', '')}-{row.get('stance', '')}：{row.get('action', '')}"
        for _, row in rows.iterrows()
    )


def _international_text(context: pd.DataFrame) -> str:
    if context.empty:
        return "暂无国际联动快照"
    parts = []
    for _, row in context.iterrows():
        parts.append(
            f"{row.get('context_name', '国际指标')}{row.get('view', '')}"
            f"(1日{_fmt_pct(row.get('return_1d'))},5日{_fmt_pct(row.get('return_5d'))},20日{_fmt_pct(row.get('return_20d'))})"
        )
    return "；".join(parts)


def _entry_condition(row: dict[str, object], decision: dict[str, object]) -> str:
    signal = row.get("signal_text", decision.get("model_signal_text", ""))
    above_ma20 = str(row.get("above_ma20", "")).strip()
    risk_level = row.get("risk_level", decision.get("risk_level", ""))
    if signal == "偏多" and above_ma20 == "是":
        return f"模型偏多且站上20日均线，可按最终决策小仓观察；仍需检查{risk_level}。"
    if signal == "偏多":
        return "模型偏多但尚未完全站稳20日均线，优先等待量价确认或回踩不破。"
    return "模型未形成偏多确认，仅保留观察，不作为新增偏多依据。"


def _invalidation_condition(row: dict[str, object]) -> str:
    close = row.get("close")
    ma20 = row.get("ma20")
    ma60 = row.get("ma60")
    volatility = row.get("volatility_20")
    pieces = []
    if pd.notna(ma20):
        pieces.append(f"无法收复或再次跌破20日均线({_fmt_num(ma20)})")
    if pd.notna(ma60):
        pieces.append(f"跌向60日均线({_fmt_num(ma60)})且量能未修复")
    if pd.notna(close) and pd.notna(volatility):
        risk_band = max(0.03, min(0.10, float(volatility) * 1.5))
        observe_line = float(close) * (1 - risk_band)
        pieces.append(f"短线回撤超过约{risk_band * 100:.1f}%或接近观察价{observe_line:.2f}")
    if not pieces:
        return "若模型转谨慎、资金背离或风险标签恶化，则视为观察失效。"
    return "；".join(pieces) + "，需降级为观察或复盘。"


def _risk_controls(row: dict[str, object], decision: dict[str, object]) -> str:
    cap = decision.get("position_cap", row.get("position_cap", 0))
    risk = row.get("risk_level", decision.get("risk_level", ""))
    technical = row.get("technical_state", decision.get("technical_state", ""))
    return f"仓位上限参考{_fmt_pct(cap)}；风险标签{risk}；技术状态{technical}；单票不因主题共振突破仓位上限。"


def build_focus_stock_playbook(
    *,
    output_path: str | Path,
    watchlist_path: str | Path,
    final_decisions_path: str | Path,
    prediction_confidence_path: str | Path,
    signal_explanations_path: str | Path,
    policy_matrix_path: str | Path | None = None,
    market_context_path: str | Path | None = None,
) -> pd.DataFrame:
    watchlist = _read_csv(watchlist_path)
    decisions = _read_csv(final_decisions_path)
    confidence = _read_csv(prediction_confidence_path)
    explanations = _read_csv(signal_explanations_path)
    policy_matrix = _read_csv(policy_matrix_path)
    market_context = _read_csv(market_context_path)

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows: list[dict[str, object]] = []
    if watchlist.empty:
        frame = pd.DataFrame()
    else:
        working = watchlist.copy()
        working["symbol"] = working["symbol"].map(_normalize_symbol)
        for _, item in working.iterrows():
            symbol = _normalize_symbol(item.get("symbol"))
            base = item.to_dict()
            decision = _merge_row(decisions, symbol, module_key="watchlist")
            conf = _merge_row(confidence, symbol, module_key="watchlist")
            policy_theme = str(base.get("policy_theme", ""))
            position_cap = decision.get("position_cap", conf.get("position_cap", 0.0))
            prob_up = decision.get("prob_up", base.get("prob_up", conf.get("current_prob_up", "")))
            threshold = decision.get("threshold", base.get("threshold", conf.get("threshold", "")))
            rows.append(
                {
                    "generated_at": generated_at,
                    "as_of": base.get("date", decision.get("date", conf.get("date", ""))),
                    "symbol": symbol,
                    "stock_name": base.get("stock_name", decision.get("entity_name", "")),
                    "close": base.get("close", decision.get("close", "")),
                    "prob_up": prob_up,
                    "threshold": threshold,
                    "prob_edge": float(prob_up) - float(threshold) if pd.notna(prob_up) and pd.notna(threshold) else "",
                    "final_decision": decision.get("final_decision", base.get("signal_text", "")),
                    "recommended_action": decision.get("recommended_action", ""),
                    "position_cap": position_cap,
                    "confidence_grade": conf.get("confidence_grade", ""),
                    "empirical_up_rate": conf.get("empirical_up_rate", ""),
                    "empirical_ci_low": conf.get("empirical_ci_low", ""),
                    "empirical_ci_high": conf.get("empirical_ci_high", ""),
                    "technical_state": base.get("technical_state", ""),
                    "risk_level": base.get("risk_level", ""),
                    "above_ma20": base.get("above_ma20", ""),
                    "above_ma60": base.get("above_ma60", ""),
                    "ma20": base.get("ma20", ""),
                    "ma60": base.get("ma60", ""),
                    "distance_ma20": base.get("distance_ma20", ""),
                    "distance_ma60": base.get("distance_ma60", ""),
                    "drawdown_20d": base.get("drawdown_20d", ""),
                    "volatility_20": base.get("volatility_20", ""),
                    "volume_ratio_5_20": base.get("volume_ratio_5_20", ""),
                    "sector_theme": base.get("sector_theme", ""),
                    "policy_theme": policy_theme,
                    "policy_international_context": _policy_context(policy_matrix, policy_theme),
                    "international_context": _international_text(market_context),
                    "top_positive_factors": _top_factor_text(explanations, symbol, positive=True),
                    "top_negative_factors": _top_factor_text(explanations, symbol, positive=False),
                    "entry_condition": _entry_condition(base, decision),
                    "invalidation_condition": _invalidation_condition(base),
                    "risk_controls": _risk_controls(base, decision),
                    "review_trigger": "模型转谨慎、跌破观察线、成交放大但价格不跟随、政策/国际矩阵降级，任一触发都需要复盘。",
                    "source_files": "watchlist_stock_focus.csv;final_signal_decisions.csv;prediction_confidence_intervals.csv;latest_signal_explanations.csv;policy_international_matrix.csv",
                    "note": "本表是量化复盘与风控剧本，不构成投资建议。",
                }
            )
        frame = pd.DataFrame(rows)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    return frame
