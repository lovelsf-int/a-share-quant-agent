from __future__ import annotations

from pathlib import Path

import pandas as pd


def _as_float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _reliability_lookup(reliability_alerts: pd.DataFrame | None) -> dict[str, dict[str, object]]:
    if reliability_alerts is None or reliability_alerts.empty or "module_key" not in reliability_alerts.columns:
        return {}
    lookup: dict[str, dict[str, object]] = {}
    for _, row in reliability_alerts.iterrows():
        lookup[str(row.get("module_key", ""))] = row.to_dict()
    return lookup

def _regime_lookup(regime_gate: pd.DataFrame | None) -> dict[str, dict[str, object]]:
    if regime_gate is None or regime_gate.empty or "module_key" not in regime_gate.columns:
        return {}
    lookup: dict[str, dict[str, object]] = {}
    for _, row in regime_gate.iterrows():
        lookup[str(row.get("module_key", ""))] = row.to_dict()
    return lookup



_EXTERNAL_RISK_KEYWORDS = (
    "\u534a\u5bfc\u4f53",
    "\u82af\u7247",
    "\u5b58\u50a8",
    "CPO",
    "HBM",
    "PCB",
    "\u5149\u6a21\u5757",
    "\u5149\u901a\u4fe1",
    "\u7b97\u529b",
    "\u5148\u8fdb\u5c01\u88c5",
    "AI\u82af\u7247",
    "\u79d1\u521b",
    "\u9ad8\u5f39\u6027",
    "semiconductor",
    "chip",
    "memory",
    "optical",
    "high-beta",
)

_EXTERNAL_RISK_SYMBOLS = {"000988", "300604", "300223"}


def _overnight_external_risk_state(overnight_market_signal: pd.DataFrame | None) -> dict[str, object]:
    if overnight_market_signal is None or overnight_market_signal.empty:
        return {
            "external_risk_level": "",
            "external_risk_score": 0.0,
            "suggested_gate_action": "no_overnight_signal",
            "affected_themes": "",
            "evidence": "",
        }
    row = overnight_market_signal.iloc[0]
    score = _as_float(row.get("external_risk_score"), 0.0)
    if pd.isna(score):
        score = 0.0
    return {
        "external_risk_level": str(row.get("external_risk_level", "") or ""),
        "external_risk_score": float(score),
        "suggested_gate_action": str(row.get("suggested_gate_action", "") or ""),
        "affected_themes": str(row.get("affected_themes", "") or ""),
        "evidence": str(row.get("evidence", "") or ""),
    }


def _normalized_symbol(value: object) -> str:
    text = str(value or "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else text


def _external_risk_sensitive(row: pd.Series, module_key: str) -> bool:
    if module_key == "index":
        return False
    symbol = _normalized_symbol(row.get("symbol", ""))
    if symbol in _EXTERNAL_RISK_SYMBOLS:
        return True
    haystack = " ".join(
        str(row.get(column, "") or "")
        for column in (
            "entity_name",
            "stock_name",
            "industry_name",
            "sector_theme",
            "policy_theme",
            "focus_view",
            "risk_note",
            "technical_state",
            "risk_level",
        )
    )
    haystack_lower = haystack.lower()
    return any(keyword.lower() in haystack_lower for keyword in _EXTERNAL_RISK_KEYWORDS)


def _overnight_gate_adjustment(
    row: pd.Series,
    *,
    module_key: str,
    overnight_state: dict[str, object],
) -> tuple[bool, float, float, float, str, str, float, str]:
    score = _as_float(overnight_state.get("external_risk_score"), 0.0)
    if pd.isna(score):
        score = 0.0
    level = str(overnight_state.get("external_risk_level", "") or "")
    action = str(overnight_state.get("suggested_gate_action", "") or "")
    evidence = str(overnight_state.get("evidence", "") or "")
    sensitive = _external_risk_sensitive(row, module_key)
    if not sensitive or score < 60:
        return sensitive, 0.0, 1.0, 1.0, "keep", level, float(score), evidence
    if score >= 80 or level == "high_external_risk":
        return sensitive, 0.03, 0.50, 0.05, action or "tighten_external_risk_gate", level, float(score), evidence
    return sensitive, 0.015, 0.75, 0.10, action or "watch_external_risk_gate", level, float(score), evidence

def _normalized_date(value: object) -> pd.Timestamp | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).normalize()


def _latest_reference_date(*frames: pd.DataFrame | None) -> pd.Timestamp | None:
    dates: list[pd.Timestamp] = []
    for frame in frames:
        if frame is None or frame.empty or "date" not in frame.columns:
            continue
        for value in frame["date"].dropna():
            date = _normalized_date(value)
            if date is not None:
                dates.append(date)
    return max(dates) if dates else None


def _freshness_gate_for_row(row: pd.Series, reference_date: pd.Timestamp | None) -> tuple[str, str, float, str]:
    source_date = _normalized_date(row.get("date"))
    source_text = str(source_date.date()) if source_date is not None else ""
    reference_text = str(reference_date.date()) if reference_date is not None else ""
    if reference_date is None:
        return source_text, reference_text, float("nan"), "unknown_reference"
    if source_date is None:
        return source_text, reference_text, float("nan"), "unknown_source_date"
    lag_days = int((reference_date - source_date).days)
    if lag_days <= 0:
        return source_text, reference_text, 0.0, "current"
    if lag_days == 1:
        return source_text, reference_text, float(lag_days), "stale_1d_block"
    return source_text, reference_text, float(lag_days), "stale_block"


def _apply_regime_adjustment(
    module_key: str,
    regime_lookup: dict[str, dict[str, object]] | None,
    cap: float,
) -> tuple[float, str, float, str, str]:
    gate_row = (regime_lookup or {}).get(module_key, {})
    regime_gate = str(gate_row.get("regime_gate", "") or "")
    current_regime = str(gate_row.get("combined_regime", "") or "")
    regime_note = str(gate_row.get("regime_note", "") or "")
    multiplier = _as_float(gate_row.get("position_multiplier"), 1.0)
    if pd.isna(multiplier):
        multiplier = 1.0
    multiplier = max(0.0, min(float(multiplier), 1.0))
    adjusted = cap
    if pd.notna(cap) and cap > 0:
        adjusted = min(cap, cap * multiplier)
    return adjusted, regime_gate, multiplier, current_regime, regime_note


def _apply_regime_threshold(
    module_key: str,
    regime_lookup: dict[str, dict[str, object]] | None,
    *,
    threshold: float,
    prob: float,
    raw_signal: int,
) -> tuple[float, float, str, str, int, float]:
    gate_row = (regime_lookup or {}).get(module_key, {})
    delta = _as_float(gate_row.get("threshold_delta"), 0.0)
    if pd.isna(delta):
        delta = 0.0
    delta = max(-0.03, min(float(delta), 0.10))
    action = str(gate_row.get("threshold_action", "keep") or "keep")
    note = str(gate_row.get("threshold_note", "") or "")
    if pd.isna(threshold):
        threshold = 0.5
    adjusted_threshold = max(0.01, min(float(threshold) + delta, 0.95))
    if pd.isna(prob):
        adjusted_signal = raw_signal
        adjusted_edge = float("nan")
    else:
        adjusted_signal = int(float(prob) >= adjusted_threshold)
        adjusted_edge = float(prob) - adjusted_threshold
    return adjusted_threshold, delta, action, note, adjusted_signal, adjusted_edge
def _base_position_cap(alert_level: str, signal: int, prob_edge: float) -> tuple[str, str, float, str]:
    if alert_level == "暂停":
        return "暂停", "暂停新增偏多，仅保留观察和风控复核。", 0.0, "可靠性预警处于暂停级别"
    if alert_level == "预警":
        if signal == 1:
            return "降级偏多", "只允许极小仓试探，等待预警解除。", 0.05, "可靠性预警处于预警级别"
        return "规避", "不做新增偏多，等待信号和可靠性同步修复。", 0.0, "可靠性预警处于预警级别且模型未转多"
    if alert_level == "观察":
        if signal == 1 and prob_edge >= 0:
            cap = 0.10 if prob_edge < 0.03 else 0.15
            return "小仓观察", "可作为小仓观察信号，必须配合止损。", cap, "可靠性预警处于观察级别"
        return "观察", "仅观察，不作为新增偏多依据。", 0.0, "可靠性预警处于观察级别且模型未转多"

    if signal == 1:
        if prob_edge >= 0.06:
            return "偏多", "可正常参考，但仍需分批和止损。", 0.30, "可靠性未触发明显预警且概率优势较高"
        if prob_edge >= 0.03:
            return "轻仓偏多", "可轻仓参考，等待更多确认。", 0.20, "可靠性未触发明显预警且概率优势中等"
        return "谨慎偏多", "概率优势有限，只适合作为观察线索。", 0.10, "可靠性未触发明显预警但概率优势有限"
    return "谨慎", "不做新增偏多，等待信号转强。", 0.0, "模型信号未转多"


def _risk_adjustment(row: pd.Series, cap: float) -> tuple[float, str]:
    risk = str(row.get("risk_level", ""))
    technical_state = str(row.get("technical_state", ""))
    notes: list[str] = []
    adjusted = cap
    if risk in {"高位拥挤风险", "高波动风险"}:
        adjusted = min(adjusted, 0.05)
        notes.append(f"个股风险标签为{risk}")
    elif risk == "趋势修复不足":
        adjusted = min(adjusted, 0.0 if cap == 0 else 0.08)
        notes.append("趋势修复不足")
    if "谨慎" in technical_state and adjusted > 0:
        adjusted = min(adjusted, 0.05)
        notes.append(f"技术状态为{technical_state}")
    return adjusted, "；".join(notes)


def _decision_rows(
    frame: pd.DataFrame,
    *,
    module_key: str,
    module_name: str,
    entity_col: str,
    reliability: dict[str, dict[str, object]],
    regime_gate: dict[str, dict[str, object]] | None = None,
    overnight_state: dict[str, object] | None = None,
    freshness_reference_date: pd.Timestamp | None = None,
    limit: int | None = None,
) -> list[dict[str, object]]:
    if frame is None or frame.empty:
        return []

    alert = reliability.get(module_key, {})
    alert_level = str(alert.get("alert_level", "正常") or "正常")
    alert_score = _as_float(alert.get("alert_score"), 0.0)
    health_score = _as_float(alert.get("health_score"))
    evidence = str(alert.get("evidence", ""))
    model_type = str(alert.get("model_type", ""))

    rows: list[dict[str, object]] = []
    data = frame.copy()
    if limit is not None:
        data = data.head(limit)
    for _, row in data.iterrows():
        prob = _as_float(row.get("prob_up"))
        raw_prob = _as_float(row.get("raw_prob_up"), prob)
        raw_threshold = _as_float(row.get("threshold"), 0.5)
        raw_signal = int(_as_float(row.get("signal"), 1.0 if str(row.get("signal_text", "")) == "偏多" else 0.0))
        raw_prob_edge = prob - raw_threshold if pd.notna(prob) and pd.notna(raw_threshold) else float("nan")
        threshold, threshold_delta, threshold_action, threshold_note, signal, prob_edge = _apply_regime_threshold(
            module_key,
            regime_gate,
            threshold=raw_threshold,
            prob=prob,
            raw_signal=raw_signal,
        )
        threshold_before_overnight = threshold
        prob_edge_before_overnight = prob_edge
        (
            overnight_sensitive,
            overnight_threshold_delta,
            overnight_multiplier,
            overnight_cap_ceiling,
            overnight_gate_action,
            overnight_level,
            overnight_score,
            overnight_gate_evidence,
        ) = _overnight_gate_adjustment(row, module_key=module_key, overnight_state=overnight_state or {})
        if overnight_sensitive and overnight_threshold_delta:
            threshold = max(0.01, min(float(threshold) + overnight_threshold_delta, 0.95))
            if pd.notna(prob):
                signal = int(float(prob) >= threshold)
                prob_edge = float(prob) - threshold
        overnight_gate_note = ""
        if overnight_sensitive and overnight_score >= 60:
            overnight_gate_note = f"Overnight external risk {overnight_level} score {overnight_score:.0f}; {overnight_gate_evidence}"
        signal_text = "偏多" if signal == 1 else "谨慎"
        decision, action, cap, reason = _base_position_cap(alert_level, signal, prob_edge)
        cap, risk_note = _risk_adjustment(row, cap)
        cap, regime_gate_name, regime_multiplier, current_regime, regime_note = _apply_regime_adjustment(
            module_key,
            regime_gate,
            cap,
        )

        cap_before_overnight = cap
        if overnight_sensitive and cap > 0 and overnight_multiplier < 1.0:
            cap = min(cap * overnight_multiplier, overnight_cap_ceiling)

        freshness_source_date, freshness_reference_text, freshness_lag_days, freshness_gate = _freshness_gate_for_row(row, freshness_reference_date)
        position_cap_before_freshness = cap
        freshness_note = ""
        if freshness_gate in {"stale_1d_block", "stale_block", "unknown_source_date"}:
            cap = 0.0
            decision = "数据滞后观察"
            action = "数据滞后，等待源数据追平后再判断。"
            freshness_note = f"Source date {freshness_source_date or 'unknown'} lags reference date {freshness_reference_text or 'unknown'}; block new exposure."

        reasons = [reason]
        if evidence:
            reasons.append(f"可靠性证据：{evidence}")
        if risk_note:
            reasons.append(risk_note)
        if regime_note:
            reasons.append(f"Market regime gate: {regime_note}")
        if threshold_note:
            reasons.append(f"Regime threshold adjustment: {threshold_note}")
        if overnight_gate_note:
            reasons.append(f"Overnight external risk gate: {overnight_gate_note}")
        if freshness_note:
            reasons.append(f"Data freshness gate: {freshness_note}")
        if pd.notna(prob_edge):
            reasons.append(f"校准概率相对阈值差 {prob_edge:.4f}")

        rows.append(
            {
                "date": row.get("date", ""),
                "module_key": module_key,
                "module_name": module_name,
                "model_type": model_type,
                "symbol": str(row.get("symbol", "")),
                "entity_name": row.get(entity_col, row.get("name", row.get("symbol", ""))),
                "close": row.get("close", float("nan")),
                "prob_up": prob,
                "raw_prob_up": raw_prob,
                "raw_threshold_before_regime": raw_threshold,
                "threshold": threshold,
                "regime_threshold_delta": threshold_delta,
                "regime_threshold_action": threshold_action,
                "threshold_before_overnight": threshold_before_overnight,
                "overnight_threshold_delta": overnight_threshold_delta,
                "overnight_gate_action": overnight_gate_action,
                "raw_prob_edge_before_regime": raw_prob_edge,
                "prob_edge_before_overnight": prob_edge_before_overnight,
                "prob_edge": prob_edge,
                "raw_model_signal": raw_signal,
                "model_signal": signal,
                "model_signal_text": signal_text,
                "alert_level": alert_level,
                "alert_score": alert_score,
                "health_score": health_score,
                "final_decision": decision,
                "recommended_action": action,
                "position_cap": cap,
                "freshness_source_date": freshness_source_date,
                "freshness_reference_date": freshness_reference_text,
                "freshness_lag_days": freshness_lag_days,
                "freshness_gate": freshness_gate,
                "position_cap_before_freshness": position_cap_before_freshness,
                "freshness_note": freshness_note,
                "risk_level": row.get("risk_level", ""),
                "technical_state": row.get("technical_state", ""),
                "current_market_regime": current_regime,
                "regime_gate": regime_gate_name,
                "regime_position_multiplier": regime_multiplier,
                "overnight_external_risk_level": overnight_level,
                "overnight_external_risk_score": overnight_score,
                "overnight_risk_sensitive": overnight_sensitive,
                "position_cap_before_overnight": cap_before_overnight,
                "overnight_position_multiplier": overnight_multiplier,
                "overnight_position_cap_ceiling": overnight_cap_ceiling,
                "overnight_gate_note": overnight_gate_note,
                "regime_note": regime_note,
                "decision_reason": "；".join(reasons),
            }
        )
    return rows


def build_final_signal_decisions(
    *,
    index_latest: pd.DataFrame | None,
    industry_latest: pd.DataFrame | None,
    watchlist_focus: pd.DataFrame | None,
    reliability_alerts: pd.DataFrame | None,
    regime_gate: pd.DataFrame | None = None,
    overnight_market_signal: pd.DataFrame | None = None,
    freshness_reference_date: pd.Timestamp | str | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Combine predictions and reliability gates into final action decisions."""

    reliability = _reliability_lookup(reliability_alerts)
    regime = _regime_lookup(regime_gate)
    overnight_state = _overnight_external_risk_state(overnight_market_signal)
    reference_date = _normalized_date(freshness_reference_date) if freshness_reference_date is not None else _latest_reference_date(index_latest, industry_latest, watchlist_focus)
    rows: list[dict[str, object]] = []
    rows.extend(
        _decision_rows(
            index_latest,
            module_key="index",
            module_name="宽基指数",
            entity_col="index_name",
            reliability=reliability,
            regime_gate=regime,
            overnight_state=overnight_state,
            freshness_reference_date=reference_date,
        )
    )
    rows.extend(
        _decision_rows(
            industry_latest.sort_values("prob_up", ascending=False) if industry_latest is not None and not industry_latest.empty else industry_latest,
            module_key="industry",
            module_name="行业趋势",
            entity_col="industry_name",
            reliability=reliability,
            regime_gate=regime,
            overnight_state=overnight_state,
            freshness_reference_date=reference_date,
            limit=20,
        )
    )
    rows.extend(
        _decision_rows(
            watchlist_focus,
            module_key="watchlist",
            module_name="重点股票",
            entity_col="stock_name",
            reliability=reliability,
            regime_gate=regime,
            overnight_state=overnight_state,
            freshness_reference_date=reference_date,
        )
    )

    result = pd.DataFrame(rows)
    if not result.empty:
        module_order = {"watchlist": 0, "index": 1, "industry": 2}
        decision_order = {
            "偏多": 0,
            "轻仓偏多": 1,
            "小仓观察": 2,
            "谨慎偏多": 3,
            "观察": 4,
            "数据滞后观察": 5,
            "规避": 6,
            "暂停": 7,
            "降级偏多": 8,
            "谨慎": 9,
        }
        result["_module_order"] = result["module_key"].map(module_order).fillna(9)
        result["_decision_order"] = result["final_decision"].map(decision_order).fillna(9)
        result = result.sort_values(
            ["_module_order", "_decision_order", "position_cap", "alert_score", "prob_edge"],
            ascending=[True, True, False, False, False],
        ).drop(columns=["_module_order", "_decision_order"]).reset_index(drop=True)

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
