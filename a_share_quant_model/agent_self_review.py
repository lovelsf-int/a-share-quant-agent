from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


DIRECT_FRESHNESS_ARTIFACT_MODULES = {
    "watchlist_stock_focus.csv": "watchlist",
    "watchlist_stock_predictions_latest.csv": "watchlist",
    "watchlist_morning_plan.csv": "watchlist",
    "a_share_index_predictions_latest.csv": "index",
    "industry_predictions_latest.csv": "industry",
}

MODULE_LABELS = {
    "watchlist": "重点股票",
    "industry": "行业趋势",
    "index": "宽基指数",
}


def _read_frame(value: pd.DataFrame | str | Path | None) -> pd.DataFrame:
    if value is None:
        return pd.DataFrame()
    if isinstance(value, pd.DataFrame):
        return value.copy()
    path = Path(value)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig")


def _float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _boolish(value: object) -> bool:
    return str(value or "").strip().lower() in {"true", "1", "yes", "y"}


def _metric_map(frame: pd.DataFrame) -> dict[str, object]:
    if frame.empty:
        return {}
    if {"metric", "value"}.issubset(frame.columns):
        return {str(row["metric"]): row["value"] for _, row in frame.iterrows()}
    if len(frame) == 1:
        return frame.iloc[0].to_dict()
    return {}


def _stale_freshness(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "freshness_level" not in frame.columns:
        return pd.DataFrame()
    stale = frame.loc[frame["freshness_level"].astype(str).isin({"missing", "unknown_date", "stale", "stale_1d"})].copy()
    if "blocks_prediction" in stale.columns:
        stale = stale.loc[stale["blocks_prediction"].map(_boolish)].copy()
    return stale


def _freshness_blocker_group_count(frame: pd.DataFrame) -> int:
    stale = _stale_freshness(frame)
    if stale.empty:
        return 0
    group_cols = [
        column
        for column in ("artifact_name", "module_key", "source_date", "reference_date", "freshness_level")
        if column in stale.columns
    ]
    if not group_cols:
        return int(len(stale))
    return int(len(stale[group_cols].drop_duplicates()))


def _direct_module_freshness_counts(frame: pd.DataFrame) -> dict[str, int]:
    stale = _stale_freshness(frame)
    if stale.empty or "artifact_name" not in stale.columns:
        return {}
    direct = stale.copy()
    direct["_direct_module"] = direct["artifact_name"].map(DIRECT_FRESHNESS_ARTIFACT_MODULES)
    direct = direct.loc[direct["_direct_module"].notna()].copy()
    if direct.empty:
        return {}
    group_cols = [
        column
        for column in ("_direct_module", "artifact_name", "source_date", "reference_date", "freshness_level")
        if column in direct.columns
    ]
    grouped = direct[group_cols].drop_duplicates()
    return {str(key): int(value) for key, value in grouped["_direct_module"].value_counts().to_dict().items()}


def _latest_date_text(*frames: pd.DataFrame) -> str:
    dates: list[pd.Timestamp] = []
    for frame in frames:
        if frame.empty:
            continue
        for column in ("quote_time", "market_date", "date", "as_of", "source_date", "context_date"):
            if column not in frame.columns:
                continue
            parsed = pd.to_datetime(frame[column], errors="coerce")
            dates.extend(pd.Timestamp(value).normalize() for value in parsed.dropna().tolist())
            break
    return str(max(dates).date()) if dates else ""


def _add_row(
    rows: list[dict[str, object]],
    *,
    generated_at: str,
    review_date: str,
    review_type: str,
    priority: str,
    subject: str,
    status: str,
    priority_score: float,
    evidence: str,
    failure_or_risk: str,
    tomorrow_action: str,
    source_files: str,
) -> None:
    rows.append(
        {
            "generated_at": generated_at,
            "review_date": review_date,
            "review_type": review_type,
            "priority": priority,
            "subject": subject,
            "status": status,
            "priority_score": round(float(priority_score), 2),
            "evidence": evidence,
            "failure_or_risk": failure_or_risk,
            "tomorrow_action": tomorrow_action,
            "source_files": source_files,
        }
    )


def build_agent_daily_self_review(
    *,
    output_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    final_decisions: pd.DataFrame | str | Path | None = None,
    data_health: pd.DataFrame | str | Path | None = None,
    data_freshness_audit: pd.DataFrame | str | Path | None = None,
    reliability_alerts: pd.DataFrame | str | Path | None = None,
    model_health: pd.DataFrame | str | Path | None = None,
    trade_gate_summary: pd.DataFrame | str | Path | None = None,
    market_volume_signal: pd.DataFrame | str | Path | None = None,
    live_scorecard: pd.DataFrame | str | Path | None = None,
    watchlist_intraday_action: pd.DataFrame | str | Path | None = None,
    watchlist_opening_execution: pd.DataFrame | str | Path | None = None,
    watchlist_execution_scorecard: pd.DataFrame | str | Path | None = None,
    watchlist_execution_intraday_review: pd.DataFrame | str | Path | None = None,
    watchlist_profit_rank: pd.DataFrame | str | Path | None = None,
    prediction_confidence: pd.DataFrame | str | Path | None = None,
    market_regime_trade_gate: pd.DataFrame | str | Path | None = None,
    calibration_method_comparison: pd.DataFrame | str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Build a compact self-review of what to trust, downweight, and re-check next run."""

    base = Path(output_dir) if output_dir is not None else None
    final = _read_frame(final_decisions if final_decisions is not None else (base / "final_signal_decisions.csv" if base else None))
    health = _read_frame(data_health if data_health is not None else (base / "data_health.csv" if base else None))
    freshness = _read_frame(data_freshness_audit if data_freshness_audit is not None else (base / "data_freshness_audit.csv" if base else None))
    alerts = _read_frame(reliability_alerts if reliability_alerts is not None else (base / "prediction_reliability_alerts.csv" if base else None))
    model = _read_frame(model_health if model_health is not None else (base / "model_health.csv" if base else None))
    trade_gate = _read_frame(trade_gate_summary if trade_gate_summary is not None else (base / "prediction_trade_gate.csv" if base else None))
    volume = _read_frame(market_volume_signal if market_volume_signal is not None else (base / "market_volume_signal.csv" if base else None))
    live = _read_frame(live_scorecard if live_scorecard is not None else (base / "live_prediction_scorecard.csv" if base else None))
    intraday = _read_frame(watchlist_intraday_action if watchlist_intraday_action is not None else (base / "watchlist_intraday_action.csv" if base else None))
    opening = _read_frame(watchlist_opening_execution if watchlist_opening_execution is not None else (base / "watchlist_opening_execution.csv" if base else None))
    execution = _read_frame(watchlist_execution_scorecard if watchlist_execution_scorecard is not None else (base / "watchlist_execution_scorecard.csv" if base else None))
    intraday_execution = _read_frame(watchlist_execution_intraday_review if watchlist_execution_intraday_review is not None else (base / "watchlist_execution_intraday_review.csv" if base else None))
    rank = _read_frame(watchlist_profit_rank if watchlist_profit_rank is not None else (base / "watchlist_profit_rank.csv" if base else None))
    confidence = _read_frame(prediction_confidence if prediction_confidence is not None else (base / "prediction_confidence_intervals.csv" if base else None))
    regime = _read_frame(market_regime_trade_gate if market_regime_trade_gate is not None else (base / "market_regime_trade_gate.csv" if base else None))
    calibration = _read_frame(calibration_method_comparison if calibration_method_comparison is not None else (base / "probability_calibration_method_comparison.csv" if base else None))

    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    review_date = _latest_date_text(intraday, volume, final, freshness) or generated.split(" ")[0]
    rows: list[dict[str, object]] = []

    data_blockers = int(health["blocks_prediction"].map(_boolish).sum()) if "blocks_prediction" in health.columns else 0
    freshness_blockers = _freshness_blocker_group_count(freshness)
    actionable_count = int((_read_numeric(final, "position_cap").fillna(0.0) > 0).sum()) if not final.empty else 0
    max_alert = float(_read_numeric(alerts, "alert_score").max()) if "alert_score" in alerts.columns and not alerts.empty else 0.0
    min_health = float(_read_numeric(model, "health_score").min()) if "health_score" in model.columns and not model.empty else 100.0
    overall_score = max(0.0, min(100.0, 100.0 - data_blockers * 30.0 - freshness_blockers * 20.0 - max(0.0, max_alert - 50.0) * 0.6 - max(0.0, 65.0 - min_health) * 0.4 - (12.0 if actionable_count == 0 else 0.0)))
    if data_blockers or overall_score < 45:
        overall_status = "risk_control_mode"
        overall_action = "只做风险控制和复盘，不把新增偏多信号作为执行依据。"
    elif overall_score < 70:
        overall_status = "restricted_observe"
        overall_action = "仅允许小仓观察，新增仓位必须同时满足实时量能、模型边际和风控门禁。"
    else:
        overall_status = "usable_with_gates"
        overall_action = "可以参考，但仍按仓位上限和失效条件执行。"
    _add_row(
        rows,
        generated_at=generated,
        review_date=review_date,
        review_type="agent_usability",
        priority="P0",
        subject="Agent 今日可用性",
        status=overall_status,
        priority_score=overall_score,
        evidence=f"data_blockers={data_blockers}; freshness_blockers={freshness_blockers}; actionable={actionable_count}; max_alert={max_alert:.0f}; min_health={min_health:.0f}",
        failure_or_risk="系统级分数低时，方向预测即使偏多也容易被数据、校准或实盘表现拖累。",
        tomorrow_action=overall_action,
        source_files="data_health.csv;data_freshness_audit.csv;prediction_reliability_alerts.csv;model_health.csv;final_signal_decisions.csv",
    )

    if not freshness.empty:
        stale = freshness.loc[freshness["freshness_level"].astype(str).isin({"missing", "unknown_date", "stale", "stale_1d"})].copy() if "freshness_level" in freshness.columns else pd.DataFrame()
        status = "current" if stale.empty else "has_stale_inputs"
        _add_row(
            rows,
            generated_at=generated,
            review_date=review_date,
            review_type="data_freshness",
            priority="P0" if not stale.empty else "P1",
            subject="数据新鲜度口径",
            status=status,
            priority_score=95.0 if stale.empty else 90.0,
            evidence=f"checked_rows={len(freshness)}; stale_or_missing={len(stale)}",
            failure_or_risk="" if stale.empty else "存在缺失或滞后输入，相关模块需要降权。",
            tomorrow_action="开盘前先看 live/daily/context 三类口径是否都为 current。",
            source_files="data_freshness_audit.csv",
        )

    direct_freshness_blocks = _direct_module_freshness_counts(freshness)
    module_keys: set[str] = set(DIRECT_FRESHNESS_ARTIFACT_MODULES.values())
    for frame in (model, trade_gate, alerts):
        if not frame.empty and "module_key" in frame.columns:
            module_keys.update(str(value) for value in frame["module_key"].dropna().tolist())
    model_by_key = {
        str(row.get("module_key")): row
        for _, row in model.iterrows()
        if pd.notna(row.get("module_key"))
    } if not model.empty and "module_key" in model.columns else {}
    trade_by_key = {
        str(row.get("module_key")): row
        for _, row in trade_gate.iterrows()
        if pd.notna(row.get("module_key"))
    } if not trade_gate.empty and "module_key" in trade_gate.columns else {}
    alert_by_key = {
        str(row.get("module_key")): row
        for _, row in alerts.iterrows()
        if pd.notna(row.get("module_key"))
    } if not alerts.empty and "module_key" in alerts.columns else {}
    for module_key in sorted(module_keys, key=lambda key: {"watchlist": 0, "index": 1, "industry": 2}.get(key, 9)):
        if module_key not in MODULE_LABELS and module_key not in model_by_key and module_key not in trade_by_key and module_key not in alert_by_key:
            continue
        model_row = model_by_key.get(module_key)
        trade_row = trade_by_key.get(module_key)
        alert_row = alert_by_key.get(module_key)
        module_name = MODULE_LABELS.get(module_key)
        if not module_name and model_row is not None:
            module_name = str(model_row.get("module_name", module_key) or module_key)
        if not module_name and trade_row is not None:
            module_name = str(trade_row.get("module_name", module_key) or module_key)
        if not module_name and alert_row is not None:
            module_name = str(alert_row.get("module_name", module_key) or module_key)
        module_name = module_name or module_key
        direct_blocks = int(direct_freshness_blocks.get(module_key, 0))
        blocked_count = _float(trade_row.get("blocked_count"), 0.0) if trade_row is not None else 0.0
        alert_score = _float(alert_row.get("alert_score"), 0.0) if alert_row is not None else 0.0
        permission = str(model_row.get("signal_permission", "") or "") if model_row is not None else ""
        health_score = _float(model_row.get("health_score"), float("nan")) if model_row is not None else float("nan")
        if direct_blocks > 0:
            status = "freshness_downweighted"
            priority = "P1"
            score = 88.0
            risk = "该模块直接输入存在滞后，信号只能降权参考。"
            action = "等待该模块数据源追上参考日期后再恢复正常权限。"
        elif alert_score >= 70 or blocked_count > 0 or permission in {"cautious", "blocked", "pause"}:
            status = "risk_control_only"
            priority = "P1"
            score = max(70.0, alert_score)
            risk = "模型可靠性或交易门禁不支持新增执行。"
            action = "仅保留观察和风险复核，不把该模块信号用于放大仓位。"
        elif permission == "normal":
            status = "usable_with_gates"
            priority = "P2"
            score = 74.0
            risk = ""
            action = "可参考，但仍按仓位上限、量能确认和失效条件执行。"
        else:
            status = "selective_observe"
            priority = "P2"
            score = 66.0
            risk = "模块未达到强信号权限，适合作为旁证而非主执行依据。"
            action = "需要与量能、价格位置和实盘回填一起确认。"
        _add_row(
            rows,
            generated_at=generated,
            review_date=review_date,
            review_type="module_usability",
            priority=priority,
            subject=module_name,
            status=status,
            priority_score=score,
            evidence=f"module_key={module_key}; direct_freshness_blocks={direct_blocks}; blocked_count={blocked_count:.0f}; alert_score={alert_score:.0f}; permission={permission or '-'}; health_score={health_score:.0f}" if pd.notna(health_score) else f"module_key={module_key}; direct_freshness_blocks={direct_blocks}; blocked_count={blocked_count:.0f}; alert_score={alert_score:.0f}; permission={permission or '-'}",
            failure_or_risk=risk,
            tomorrow_action=action,
            source_files="data_freshness_audit.csv;model_health.csv;prediction_trade_gate.csv;prediction_reliability_alerts.csv",
        )

    volume_metrics = _metric_map(volume)
    if volume_metrics:
        vs_prev = _float(volume_metrics.get("projected_vs_previous_pct"))
        vs_5 = _float(volume_metrics.get("projected_vs_last5_pct"))
        signal = str(volume_metrics.get("signal_text", volume_metrics.get("signal", "unknown")) or "unknown")
        if pd.notna(vs_prev) and vs_prev >= 0.05 and pd.notna(vs_5) and vs_5 >= 0.0:
            status = "funding_confirmed"
            risk = ""
        elif pd.notna(vs_prev) and vs_prev < -0.05:
            status = "volume_not_confirmed"
            risk = "缩量环境下，反弹更容易变成技术修复而非趋势确认。"
        else:
            status = "neutral_volume"
            risk = "量能没有给出强确认，仓位不宜放大。"
        _add_row(
            rows,
            generated_at=generated,
            review_date=review_date,
            review_type="market_volume",
            priority="P1",
            subject="市场量能确认",
            status=status,
            priority_score=82.0,
            evidence=f"{signal}; vs_previous={vs_prev:.2%}; vs_last5={vs_5:.2%}",
            failure_or_risk=risk,
            tomorrow_action="若量能继续低于昨日或5日均量，优先保守处理个股反弹。",
            source_files="market_volume_signal.csv",
        )

    if not alerts.empty:
        alert_rows = alerts.copy()
        if "alert_score" in alert_rows.columns:
            alert_rows["_score"] = _read_numeric(alert_rows, "alert_score").fillna(0.0)
            alert_rows = alert_rows.sort_values("_score", ascending=False)
        for _, row in alert_rows.head(6).iterrows():
            score = _float(row.get("alert_score"), 0.0)
            level = str(row.get("alert_level", "") or "")
            module = str(row.get("module_name", row.get("module_key", "module")) or "module")
            status = "downweight" if score >= 70 or level in {"暂停", "预警"} else "watch"
            _add_row(
                rows,
                generated_at=generated,
                review_date=review_date,
                review_type="module_reliability",
                priority="P1" if status == "downweight" else "P2",
                subject=module,
                status=status,
                priority_score=score,
                evidence=str(row.get("evidence", row.get("recommended_action", "")) or ""),
                failure_or_risk=f"可靠性预警={level}; alert_score={score:.0f}",
                tomorrow_action=str(row.get("recommended_action", "保持观察，等待可靠性修复。") or "保持观察，等待可靠性修复。"),
                source_files="prediction_reliability_alerts.csv;model_health.csv;live_prediction_scorecard.csv",
            )

    if not intraday.empty:
        action_rows = intraday.copy()
        if "urgency_score" in action_rows.columns:
            action_rows["_urgency"] = _read_numeric(action_rows, "urgency_score").fillna(0.0)
            action_rows = action_rows.sort_values("_urgency", ascending=False)
        for _, row in action_rows.head(6).iterrows():
            stock = str(row.get("stock_name", row.get("symbol", "")) or "")
            action = str(row.get("intraday_action", "") or "")
            pct = _float(row.get("intraday_pct_change"))
            urgency = _float(row.get("urgency_score"), 50.0)
            priority = "P0" if urgency >= 90 else ("P1" if urgency >= 75 else "P2")
            _add_row(
                rows,
                generated_at=generated,
                review_date=review_date,
                review_type="watchlist_intraday",
                priority=priority,
                subject=stock,
                status=action or "observe",
                priority_score=urgency,
                evidence=f"today={pct:.2f}%; price_zone={row.get('price_zone', '')}; final_decision={row.get('final_decision', '')}; position_cap={row.get('position_cap', '')}",
                failure_or_risk=str(row.get("action_rationale", "") or ""),
                tomorrow_action="盘前沿用 defense/reclaim/pressure 三线，不用单日涨跌替代风控。",
                source_files="watchlist_intraday_action.csv;watchlist_morning_plan.csv;final_signal_decisions.csv",
            )

    if not opening.empty:
        opening_rows = opening.copy()
        if "urgency_score" in opening_rows.columns:
            opening_rows["_urgency"] = _read_numeric(opening_rows, "urgency_score").fillna(0.0)
            opening_rows = opening_rows.sort_values("_urgency", ascending=False)
        for _, row in opening_rows.head(6).iterrows():
            stock = str(row.get("stock_name", row.get("symbol", "")) or "")
            action = str(row.get("opening_action", "") or "")
            gap = _float(row.get("gap_pct"))
            urgency = _float(row.get("urgency_score"), 50.0)
            priority = "P0" if urgency >= 90 else ("P1" if urgency >= 75 else "P2")
            _add_row(
                rows,
                generated_at=generated,
                review_date=review_date,
                review_type="watchlist_opening_execution",
                priority=priority,
                subject=stock,
                status=action or "observe",
                priority_score=urgency,
                evidence=f"gap={gap:.2%}; scenario={row.get('opening_scenario', '')}; open_zone={row.get('opening_price_zone', '')}; permission={row.get('execution_permission', '')}; allow_new={row.get('allow_new_position', '')}",
                failure_or_risk=str(row.get("action_rationale", "") or ""),
                tomorrow_action="开盘先看缺口、防守位和修复位，不把昨收模型直接升级成今日买卖信号。",
                source_files="watchlist_opening_execution.csv;session_signal_gate.csv;watchlist_morning_plan.csv",
            )

    if not final.empty:
        final_rows = final.copy()
        final_rows["_cap"] = _read_numeric(final_rows, "position_cap").fillna(0.0)
        final_rows["_edge"] = _read_numeric(final_rows, "prob_edge").fillna(0.0)
        module_key = final_rows["module_key"].astype(str) if "module_key" in final_rows.columns else pd.Series("", index=final_rows.index)
        blocked = final_rows.loc[(final_rows["_cap"] <= 0) & module_key.eq("watchlist")].copy()
        if blocked.empty:
            blocked = final_rows.loc[final_rows["_cap"] <= 0].copy()
        for _, row in blocked.sort_values("_edge").head(8).iterrows():
            subject = str(row.get("entity_name", "") or "")
            _add_row(
                rows,
                generated_at=generated,
                review_date=review_date,
                review_type="tomorrow_downweight",
                priority="P1",
                subject=subject,
                status=str(row.get("final_decision", "downweight") or "downweight"),
                priority_score=75.0 + abs(min(_float(row.get("prob_edge"), 0.0), 0.0)) * 100.0,
                evidence=f"prob_up={_float(row.get('prob_up')):.2%}; threshold={_float(row.get('threshold')):.2%}; edge={_float(row.get('prob_edge')):.2%}; cap={_float(row.get('position_cap'), 0.0):.2%}",
                failure_or_risk=str(row.get("decision_reason", "") or "最终门禁没有给出可执行仓位。"),
                tomorrow_action="除非模型边际转正且实时价格收复关键位，否则继续降权或只观察。",
                source_files="final_signal_decisions.csv;prediction_confidence_intervals.csv;latest_signal_explanations.csv",
            )

    if not live.empty:
        live_rows = live.copy()
        if "window" in live_rows.columns:
            preferred = live_rows.loc[live_rows["window"].astype(str).isin(["recent_20d", "recent_60d"])]
            if not preferred.empty:
                live_rows = preferred
        for _, row in live_rows.head(4).iterrows():
            module = str(row.get("module_name", row.get("module_key", "live")) or "live")
            acc = _float(row.get("accuracy"))
            ret = _float(row.get("signal_total_return"))
            status = "working" if (pd.notna(acc) and acc >= 0.52) or (pd.notna(ret) and ret > 0) else "needs_more_evidence"
            _add_row(
                rows,
                generated_at=generated,
                review_date=review_date,
                review_type="live_learning",
                priority="P2",
                subject=module,
                status=status,
                priority_score=60.0 + max(0.0, (acc - 0.5) * 100.0) if pd.notna(acc) else 55.0,
                evidence=f"window={row.get('window', '')}; settled={row.get('settled_records', '')}; accuracy={acc:.2%}; signal_return={ret:.2%}",
                failure_or_risk="实盘样本不足或命中率未明显超过随机时，不能放大信号权重。",
                tomorrow_action="继续写入 ledger，等样本扩大后再提高/降低模块权重。",
                source_files="live_prediction_scorecard.csv;live_prediction_ledger.csv",
            )

    if not intraday_execution.empty:
        labels = intraday_execution.get("same_day_learning_label", pd.Series(dtype=str)).astype(str)
        records = int(len(intraday_execution))
        risk_validated = int(labels.eq("risk_control_validated").sum())
        possible_missed = int(labels.eq("possible_missed_rebound").sum())
        position_worked = int(labels.eq("same_day_position_worked").sum())
        same_day_return = _read_numeric(intraday_execution, "same_day_return")
        low_return = _read_numeric(intraday_execution, "intraday_low_return_from_reference")
        avg_same_day = float(same_day_return.mean()) if not same_day_return.dropna().empty else float("nan")
        worst_low = float(low_return.min()) if not low_return.dropna().empty else float("nan")
        reference_sources = []
        if "reference_price_source" in intraday_execution.columns:
            reference_sources = sorted(set(intraday_execution["reference_price_source"].dropna().astype(str).tolist()))
        if possible_missed > 0:
            priority = "P1"
            status = "possible_missed_rebound"
            score = 84.0
            risk = "当日反馈显示防守未破且出现强修复，观察/不新增规则可能过紧。"
            action = "明日复盘该类标的的收复位、量能确认和小仓条件，避免机械性错过反弹。"
        elif risk_validated > 0:
            priority = "P2"
            status = "same_day_risk_control_validated"
            score = 72.0
            risk = ""
            action = "保留风险优先规则，但继续用 1/3/5 日正式回填确认是否真的改善收益。"
        elif position_worked > 0:
            priority = "P2"
            status = "same_day_position_worked"
            score = 68.0
            risk = ""
            action = "记录小仓条件有效样本，等待后验收益回填后再提高权重。"
        else:
            priority = "P3"
            status = "neutral_intraday"
            score = 52.0
            risk = "当日反馈尚未证明执行规则优劣。"
            action = "继续观察，不因单日中性结果调整执行规则。"
        _add_row(
            rows,
            generated_at=generated,
            review_date=review_date,
            review_type="watchlist_intraday_execution_learning",
            priority=priority,
            subject="重点股当日执行反馈",
            status=status,
            priority_score=score,
            evidence=(
                f"records={records}; risk_control_validated={risk_validated}; possible_missed={possible_missed}; "
                f"position_worked={position_worked}; avg_same_day={avg_same_day:.2%}; worst_low={worst_low:.2%}; "
                f"reference={','.join(reference_sources) if reference_sources else '-'}"
            ),
            failure_or_risk=risk,
            tomorrow_action=action,
            source_files="watchlist_execution_intraday_review.csv;watchlist_opening_execution.csv;watchlist_intraday_snapshot.csv",
        )

    if not execution.empty:
        execution_rows = execution.copy()
        if "settled_records" in execution_rows.columns:
            execution_rows["_settled"] = _read_numeric(execution_rows, "settled_records").fillna(0.0)
            execution_rows = execution_rows.sort_values(["_settled", "action_code"], ascending=[False, True])
        for _, row in execution_rows.head(6).iterrows():
            action_code = str(row.get("action_code", "") or "unknown_action")
            records = int(_float(row.get("records"), 0.0))
            settled = int(_float(row.get("settled_records"), 0.0))
            pending = int(_float(row.get("pending_records"), 0.0))
            avoided_loss = int(_float(row.get("avoided_loss_count"), 0.0))
            missed_rebound = int(_float(row.get("missed_rebound_count"), 0.0))
            help_rate = _float(row.get("risk_control_help_rate"), 0.0)
            missed_rate = _float(row.get("missed_rebound_rate"), 0.0)
            avg_1d = _float(row.get("avg_return_1d"))
            avg_3d = _float(row.get("avg_return_3d"))
            if settled <= 0:
                priority = "P3"
                status = "pending_learning"
                score = 40.0
                risk = "执行建议还没有足够后验收益，暂时不能证明早盘动作有效。"
                action = "继续回填 1/3/5 日收益，未回填前不因单日体验调整规则。"
            elif missed_rebound >= 2 and missed_rate >= 0.35:
                priority = "P1"
                status = "missed_rebound_warning"
                score = 86.0
                risk = "执行建议多次错过反弹，需要复查 no-new/observe 条件是否过紧。"
                action = "明日复盘这类动作的收复位、量能确认和仓位上限，避免机械性错过反弹。"
            elif avoided_loss >= 2 and help_rate >= 0.50:
                priority = "P2"
                status = "risk_control_helpful"
                score = 72.0
                risk = ""
                action = "保留当前风险优先规则，继续等待更多样本确认。"
            else:
                priority = "P2"
                status = "neutral_watch"
                score = 62.0
                risk = "执行建议已有回填，但还没有形成明确正负证据。"
                action = "继续按动作类型拆分回填，不提前放大或削弱执行规则。"
            _add_row(
                rows,
                generated_at=generated,
                review_date=review_date,
                review_type="watchlist_execution_learning",
                priority=priority,
                subject=action_code,
                status=status,
                priority_score=score,
                evidence=f"records={records}; settled={settled}; pending={pending}; avoided_loss={avoided_loss}; missed_rebound={missed_rebound}; risk_control_help_rate={help_rate:.2%}; missed_rebound_rate={missed_rate:.2%}; avg_1d={avg_1d:.2%}; avg_3d={avg_3d:.2%}",
                failure_or_risk=risk,
                tomorrow_action=action,
                source_files="watchlist_execution_scorecard.csv;watchlist_execution_ledger.csv;watchlist_opening_execution.csv",
            )

    if not calibration.empty:
        best = calibration.copy()
        if "is_best_method" in best.columns:
            candidate = best.loc[best["is_best_method"].astype(str).str.lower().isin({"true", "1"})]
            if not candidate.empty:
                best = candidate
        for _, row in best.head(3).iterrows():
            module = str(row.get("module_name", row.get("module_key", "calibration")) or "calibration")
            ece = _float(row.get("ece"))
            passes = _boolish(row.get("passes_promotion_guard"))
            _add_row(
                rows,
                generated_at=generated,
                review_date=review_date,
                review_type="calibration",
                priority="P2",
                subject=module,
                status="passes_guard" if passes else "hold_promotion",
                priority_score=70.0 if passes else 64.0,
                evidence=f"method={row.get('method', '')}; ece={ece:.4f}; status={row.get('module_promotion_status', '')}",
                failure_or_risk="" if passes else "校准误差未过晋级线时，不提升模块权限。",
                tomorrow_action="继续比较 raw/capped isotonic/Platt/temperature，未达标模块维持 watch。",
                source_files="probability_calibration_method_comparison.csv;probability_calibration_summary.csv",
            )

    result = pd.DataFrame(rows)
    if result.empty:
        result = pd.DataFrame(
            [
                {
                    "generated_at": generated,
                    "review_date": review_date,
                    "review_type": "agent_usability",
                    "priority": "P0",
                    "subject": "Agent 今日可用性",
                    "status": "missing_inputs",
                    "priority_score": 0.0,
                    "evidence": "self-review inputs were empty",
                    "failure_or_risk": "缺少核心治理产物，不能确认预测可用性。",
                    "tomorrow_action": "先刷新系统并检查数据健康。",
                    "source_files": "",
                }
            ]
        )
    priority_rank = {"P0": 0, "P1": 1, "P2": 2, "P3": 3}
    type_rank = {
        "agent_usability": 0,
        "data_freshness": 1,
        "module_usability": 2,
        "market_volume": 3,
        "module_reliability": 4,
        "watchlist_opening_execution": 5,
        "watchlist_intraday": 6,
        "watchlist_intraday_execution_learning": 7,
        "watchlist_execution_learning": 8,
        "tomorrow_downweight": 9,
        "live_learning": 10,
        "calibration": 11,
    }
    result["_rank"] = result["priority"].map(priority_rank).fillna(9)
    result["_type_rank"] = result["review_type"].map(type_rank).fillna(9)
    result = result.sort_values(["_rank", "_type_rank", "priority_score"], ascending=[True, True, False]).drop(columns=["_rank", "_type_rank"]).reset_index(drop=True)
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result


def _read_numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if frame.empty or column not in frame.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")
