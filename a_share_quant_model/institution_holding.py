from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


INSTITUTION_PROFILES = (
    (
        "AI产业链机构",
        (
            "AI",
            "人工智能",
            "大模型",
            "芯片",
            "半导体",
            "算力",
            "机器学习",
            "数据中心",
            "软件",
            "算法",
            "算力",
        ),
    ),
    (
        "通信/半导体基金",
        (
            "通信",
            "5G",
            "宽带",
            "网络",
            "芯片",
            "算力",
            "电子",
            "光学",
            "设备",
        ),
    ),
    (
        "新能源与储能机构",
        ("新能源", "储能", "风电", "光伏", "锂", "电池", "电力", "新能源", "充电", "碳"),
    ),
    (
        "军工/航天航天",
        ("军工", "航天", "航空", "防务", "卫星", "航运", "轨道", "导弹"),
    ),
    (
        "传统制造及高端制造机构",
        ("制造", "机械", "工业", "装备", "重工", "汽车", "船舶", "工程", "制造"),
    ),
    (
        "医药与健康机构",
        ("医药", "医疗", "生物", "诊断", "创新药", "疫苗", "医疗器械", "健康"),
    ),
)

PROFILE_FALLBACK = "策略混合机构"
PRICE_FALLBACK = 0.0
PCT_SCALE = 100.0


def _read_csv(path: str | Path | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    file_path = Path(path)
    if not file_path.exists():
        return pd.DataFrame()
    return pd.read_csv(file_path)


def _safe_float(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _normalize_symbol(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).split(".")[0].strip().zfill(6)


def _collect_text(*values: object) -> str:
    return " ".join(str(v) for v in values if pd.notna(v) and str(v).strip())


def _infer_institution_profiles(
    *,
    stock_name: object,
    sector_theme: object,
    policy_theme: object,
    risk_level: object,
    industry_name: object | None = None,
    sector: object | None = None,
) -> list[str]:
    candidate_text = _collect_text(stock_name, industry_name, sector, sector_theme, policy_theme, risk_level).lower()
    result: list[str] = []
    for profile_name, keywords in INSTITUTION_PROFILES:
        if any(keyword.lower() in candidate_text for keyword in keywords):
            if profile_name not in result:
                result.append(profile_name)
    if not result:
        result.append(PROFILE_FALLBACK)
    return result


def _merge_watchlist_decision(watchlist: pd.DataFrame, decisions: pd.DataFrame) -> dict[str, dict[str, object]]:
    if watchlist.empty or decisions.empty or "symbol" not in watchlist.columns or "symbol" not in decisions.columns:
        return {}
    merged = watchlist.copy()
    merged["symbol"] = merged["symbol"].map(_normalize_symbol)
    decisions_work = decisions.copy()
    decisions_work["symbol"] = decisions_work["symbol"].map(_normalize_symbol)
    if "module_key" in decisions_work.columns:
        decisions_work = decisions_work.loc[decisions_work["module_key"] == "watchlist"]
    decisions_work = decisions_work.set_index("symbol", drop=False)
    return {
        symbol: decisions_work.loc[symbol].to_dict()
        if symbol in decisions_work.index
        else {}
        for symbol in merged["symbol"]
    }


def _trend_label(group: pd.DataFrame) -> str:
    if group.empty:
        return "中性观察"

    tradable_series = group["position_cap"].map(_safe_float) if "position_cap" in group.columns else pd.Series(dtype=float)
    tradable_ratio = float((tradable_series > PRICE_FALLBACK).mean()) if not tradable_series.empty else 0.0

    avg_20d = group["return_20d"].map(_safe_float).mean()
    avg_20d = 0.0 if pd.isna(avg_20d) else avg_20d
    prob = group["prob_up"].map(_safe_float)
    bullish_ratio = float((prob >= 0.5).mean()) if not prob.empty else 0.0

    if avg_20d > 0.03 and tradable_ratio >= 0.45 and bullish_ratio >= 0.55:
        return "机构偏积极"
    if avg_20d < -0.03 and tradable_ratio <= 0.35 and bullish_ratio <= 0.35:
        return "机构偏保守"
    if tradable_ratio <= 0.2:
        return "机构偏观望"
    if avg_20d >= 0 and bullish_ratio >= 0.5:
        return "偏向上升"
    if avg_20d < 0 and bullish_ratio < 0.5:
        return "偏向下行"
    return "震荡中性"


def _trend_label_text(record: pd.Series) -> str:
    ret_20d = _safe_float(record.get("return_20d"))
    ret_60d = _safe_float(record.get("return_60d"))
    prob_up = _safe_float(record.get("prob_up"))
    final_decision = str(record.get("final_decision", "") or "")
    if pd.isna(ret_20d):
        ret_20d = 0.0
    if pd.isna(ret_60d):
        ret_60d = 0.0
    if pd.isna(prob_up):
        prob_up = 0.0

    if ret_20d >= 0.02 and prob_up >= 0.55:
        return "近20日上行可延续"
    if ret_20d <= -0.02 and prob_up <= 0.45:
        return "近20日下行偏弱"
    if "减" in final_decision or "卖" in final_decision:
        return "需警惕回撤"
    if ret_60d > 0.03:
        return "中长期稳步上行"
    if ret_60d < -0.03:
        return "中长期承压"
    return "中性"


def build_institution_holding_profiles(
    *,
    watchlist_path: str | Path,
    final_decisions_path: str | Path | None = None,
    output_summary_path: str | Path,
    output_detail_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    watchlist = _read_csv(watchlist_path)
    decisions = _read_csv(final_decisions_path)
    decision_lookup = _merge_watchlist_decision(watchlist, decisions) if not watchlist.empty else {}

    as_of = watchlist["date"].max() if "date" in watchlist.columns and not watchlist.empty else datetime.now().strftime("%Y-%m-%d")
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    detail_rows: list[dict[str, object]] = []
    grouped_rows: dict[str, list[dict[str, object]]] = {}

    for _, row in watchlist.iterrows():
        symbol = _normalize_symbol(row.get("symbol"))
        decision = decision_lookup.get(symbol, {})

        stock_name = str(row.get("stock_name", row.get("symbol", symbol)))
        profiles = _infer_institution_profiles(
            stock_name=row.get("stock_name"),
            sector_theme=row.get("sector_theme"),
            policy_theme=row.get("policy_theme"),
            risk_level=row.get("risk_level"),
            industry_name=row.get("industry_name"),
            sector=row.get("sector"),
        )
        pos_cap = _safe_float(decision.get("position_cap", row.get("position_cap", 0.0)))
        prob_up = _safe_float(decision.get("prob_up", row.get("prob_up", float("nan"))))
        ret_5d = _safe_float(row.get("return_5d"))
        ret_20d = _safe_float(row.get("return_20d"))
        ret_60d = _safe_float(row.get("return_60d"))
        final_decision = str(decision.get("final_decision", row.get("signal_text", ""))).strip()
        trend_tag = _trend_label_text(
            pd.Series(
                {
                    "return_20d": ret_20d,
                    "return_60d": ret_60d,
                    "prob_up": prob_up,
                    "final_decision": final_decision,
                }
            )
        )

        row_dict = {
            "as_of": as_of,
            "generated_at": generated_at,
            "symbol": symbol,
            "stock_name": stock_name,
            "institution_profiles": " | ".join(profiles),
            "primary_institution_profile": profiles[0],
            "position_cap": pos_cap,
            "prob_up": prob_up,
            "close": _safe_float(row.get("close")),
            "pct_change": _safe_float(row.get("pct_change")),
            "return_5d": ret_5d,
            "return_20d": ret_20d,
            "return_60d": ret_60d,
            "final_decision": final_decision,
            "risk_level": row.get("risk_level", ""),
            "technical_state": row.get("technical_state", ""),
            "trend_hint": trend_tag,
        }
        detail_rows.append(row_dict)

        for profile in profiles:
            grouped_rows.setdefault(profile, []).append(row_dict)

    if detail_rows:
        detail = pd.DataFrame(detail_rows)
    else:
        detail = pd.DataFrame()

    summary_rows: list[dict[str, object]] = []
    for profile, items in grouped_rows.items():
        profile_frame = pd.DataFrame(items)
        profile_frame["position_cap"] = profile_frame["position_cap"].map(_safe_float)
        profile_frame["prob_up"] = profile_frame["prob_up"].map(_safe_float)
        profile_frame["return_20d"] = profile_frame["return_20d"].map(_safe_float)
        profile_frame["return_60d"] = profile_frame["return_60d"].map(_safe_float)
        profile_frame["pct_change"] = profile_frame["pct_change"].map(_safe_float)

        tradable_count = int((profile_frame["position_cap"] > PRICE_FALLBACK).sum())
        total_count = int(len(profile_frame))
        blocked_count = int(total_count - tradable_count)
        avg_cap = float(profile_frame["position_cap"].mean()) if total_count else 0.0
        max_cap = float(profile_frame["position_cap"].max()) if total_count else 0.0
        avg_prob = float(profile_frame["prob_up"].mean()) if total_count else 0.0
        avg_pct = float(profile_frame["pct_change"].mean()) if total_count else 0.0
        avg_20d = float(profile_frame["return_20d"].mean()) if total_count else 0.0
        avg_60d = float(profile_frame["return_60d"].mean()) if total_count else 0.0
        top_stocks = profile_frame.sort_values("prob_up", ascending=False)["stock_name"].head(6).tolist()
        blocked_tickers = profile_frame.loc[profile_frame["position_cap"] <= 0.0, "stock_name"].tolist()
        trend = _trend_label(profile_frame)

        summary_rows.append(
            {
                "as_of": as_of,
                "generated_at": generated_at,
                "institution_profile": profile,
                "stock_count": total_count,
                "tradable_stock_count": tradable_count,
                "blocked_stock_count": blocked_count,
                "avg_pct_change": avg_pct,
                "avg_return_5d": float(profile_frame["return_5d"].map(_safe_float).mean()) if "return_5d" in profile_frame.columns else float("nan"),
                "avg_return_20d": avg_20d,
                "avg_return_60d": avg_60d,
                "avg_prob_up": avg_prob,
                "max_position_cap": max_cap,
                "avg_position_cap": avg_cap,
                "tradable_ratio": tradable_count / total_count if total_count else 0.0,
                "trend_bias": trend,
                "top_stocks": " | ".join(top_stocks),
                "blocked_tickers": " | ".join(blocked_tickers),
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values("stock_count", ascending=False) if summary_rows else pd.DataFrame()
    output = Path(output_summary_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False, encoding="utf-8-sig")
    if output_detail_path is not None:
        detail_path = Path(output_detail_path)
        detail_path.parent.mkdir(parents=True, exist_ok=True)
        detail.to_csv(detail_path, index=False, encoding="utf-8-sig")
    return summary, detail


def build_trade_gate_summary(
    *,
    final_decisions_path: str | Path,
    reliability_alerts_path: str | Path | None = None,
    output_path: str | Path,
) -> pd.DataFrame:
    final_decisions = _read_csv(final_decisions_path)
    reliability_alerts = _read_csv(reliability_alerts_path)

    alert_lookup: dict[str, dict[str, object]] = {}
    for _, row in reliability_alerts.iterrows() if not reliability_alerts.empty else []:
        module_key = str(row.get("module_key", row.get("module_name", "")))
        alert_lookup[module_key] = {
            "alert_score": _safe_float(row.get("alert_score")),
            "alert_level": str(row.get("alert_level", "")).strip(),
            "recommended_action": str(row.get("recommended_action", "")).strip(),
        }

    rows: list[dict[str, object]] = []
    for module_key in ("index", "industry", "watchlist"):
        module_frame = (
            final_decisions.loc[final_decisions["module_key"] == module_key].copy()
            if (not final_decisions.empty and "module_key" in final_decisions.columns)
            else pd.DataFrame()
        )
        if module_frame.empty:
            continue

        module_name = str(module_frame["module_name"].iloc[0]) if "module_name" in module_frame.columns else module_key
        alert = alert_lookup.get(module_key, {})
        module_frame["position_cap"] = module_frame["position_cap"].map(_safe_float)
        module_frame["prob_edge"] = module_frame["prob_edge"].map(_safe_float)
        module_frame["prob_up"] = module_frame["prob_up"].map(_safe_float)

        tradable = int((module_frame["position_cap"] > PRICE_FALLBACK).sum())
        blocked = int(len(module_frame) - tradable)
        tradable_ratio = tradable / len(module_frame) if len(module_frame) else 0.0
        alert_score = alert.get("alert_score", float("nan"))
        alert_level = str(alert.get("alert_level", "中性"))
        action = str(alert.get("recommended_action", ""))
        avg_prob_edge = module_frame["prob_edge"].mean()
        max_cap = module_frame["position_cap"].max()
        avg_cap = module_frame["position_cap"].mean()
        avg_prob = module_frame["prob_up"].mean()
        current_market_regime = str(module_frame["current_market_regime"].dropna().iloc[0]) if "current_market_regime" in module_frame.columns and module_frame["current_market_regime"].dropna().size else ""
        module_regime_gate = str(module_frame["regime_gate"].dropna().iloc[0]) if "regime_gate" in module_frame.columns and module_frame["regime_gate"].dropna().size else ""
        if "regime_position_multiplier" in module_frame.columns:
            module_frame["regime_position_multiplier"] = module_frame["regime_position_multiplier"].map(_safe_float)
            avg_regime_multiplier = module_frame["regime_position_multiplier"].mean()
        else:
            avg_regime_multiplier = float("nan")
        if "regime_threshold_delta" in module_frame.columns:
            module_frame["regime_threshold_delta"] = module_frame["regime_threshold_delta"].map(_safe_float)
            avg_regime_threshold_delta = module_frame["regime_threshold_delta"].mean()
        else:
            avg_regime_threshold_delta = float("nan")
        signal_summary = _safe_float(module_frame["prob_edge"].mean())
        signal_summary = signal_summary if pd.notna(signal_summary) else 0.0

        if pd.notna(alert_score) and alert_score >= 70.0:
            gate = "强控交易"
            reason = f"警戒值较高（{alert_level or '高风险'}），建议优先降低仓位与回撤观察。"
        elif tradable_ratio >= 0.6 and avg_cap >= 0.08 and signal_summary >= 0.0:
            gate = "可偏积极交易"
            reason = "持仓结构偏好，信号较稳，建议分批布局。"
        elif tradable_ratio >= 0.35:
            gate = "谨慎交易"
            reason = "可交易标的占比中等，仓位建议控制在2-4成以内。"
        else:
            gate = "以观察为主"
            reason = "可交易标的偏少，建议以观察、回测补充信号质量后再加仓。"
        if module_regime_gate:
            multiplier_text = f"{avg_regime_multiplier:.2f}" if pd.notna(avg_regime_multiplier) else "n/a"
            threshold_text = f"{avg_regime_threshold_delta:.3f}" if pd.notna(avg_regime_threshold_delta) else "n/a"
            reason = f"{reason} Regime gate={module_regime_gate}, current={current_market_regime or 'unknown'}, multiplier={multiplier_text}, threshold_delta={threshold_text}."

        rows.append(
            {
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "module_key": module_key,
                "module_name": module_name,
                "module_rows": int(len(module_frame)),
                "tradable_count": tradable,
                "blocked_count": blocked,
                "tradable_ratio": tradable_ratio,
                "avg_prob_up": avg_prob,
                "avg_prob_edge": avg_prob_edge,
                "max_position_cap": max_cap,
                "avg_position_cap": avg_cap,
                "alert_score": alert_score,
                "alert_level": alert_level,
                "recommended_action": action,
                "current_market_regime": current_market_regime,
                "regime_gate": module_regime_gate,
                "avg_regime_multiplier": avg_regime_multiplier,
                "avg_regime_threshold_delta": avg_regime_threshold_delta,
                "trade_gate": gate,
                "trade_gate_note": reason,
            }
        )

    result = pd.DataFrame(rows)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
