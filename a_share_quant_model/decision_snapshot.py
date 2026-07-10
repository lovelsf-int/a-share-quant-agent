from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd


SNAPSHOT_COLUMNS = [
    "generated_at",
    "as_of",
    "section",
    "priority",
    "item",
    "symbol",
    "stance",
    "action",
    "priority_score",
    "prob_up",
    "confidence",
    "evidence",
    "risk_note",
    "source_files",
]


@dataclass(frozen=True)
class DailyDecisionSnapshotArtifacts:
    path: Path
    frame: pd.DataFrame


def _read_csv(path: str | Path | None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    file = Path(path)
    if not file.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(file, dtype={"symbol": str})
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _symbol(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if "." in text and text.replace(".", "", 1).isdigit():
        text = text.split(".", 1)[0]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else text


def _fmt_pct(value: object, digits: int = 2) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value) * 100:.{digits}f}%"


def _score(value: object, default: float = 0.0) -> float:
    if pd.isna(value):
        return default
    return float(value)


def _top_explanation(explanations: pd.DataFrame, *, module_key: str, entity_name: str, limit: int = 3) -> str:
    if explanations.empty:
        return ""
    frame = explanations.loc[
        (explanations.get("module_key", "") == module_key)
        & (explanations.get("entity_name", "").astype(str) == str(entity_name))
    ].copy()
    if frame.empty:
        return ""
    frame = frame.sort_values("feature_rank").head(limit)
    parts = []
    for _, row in frame.iterrows():
        contribution = _fmt_pct(row.get("contribution", 0.0))
        parts.append(
            "{feature}{direction}{value}".format(
                feature=row.get("feature_label", row.get("feature_name", "")),
                direction="推高" if row.get("contribution_direction", "") == "推高上涨概率" else "压低",
                value=contribution,
            )
        )
    return "；".join(parts)


def _confidence_lookup(confidence: pd.DataFrame, *, module_key: str, entity_name: str) -> dict[str, object]:
    if confidence.empty:
        return {}
    frame = confidence.loc[
        (confidence.get("module_key", "") == module_key)
        & (confidence.get("entity_name", "").astype(str) == str(entity_name))
    ]
    if frame.empty:
        return {}
    return frame.iloc[0].to_dict()


def _rank_lookup(rank: pd.DataFrame) -> tuple[dict[str, dict[str, object]], dict[str, dict[str, object]]]:
    if rank.empty:
        return {}, {}
    data = rank.copy()
    if "symbol" in data.columns:
        data["_symbol"] = data["symbol"].map(_symbol)
        by_symbol = {str(row["_symbol"]): row.to_dict() for _, row in data.iterrows() if row.get("_symbol", "")}
    else:
        by_symbol = {}
    name_col = "stock_name" if "stock_name" in data.columns else "entity_name" if "entity_name" in data.columns else ""
    by_name = {str(row[name_col]): row.to_dict() for _, row in data.iterrows()} if name_col else {}
    return by_symbol, by_name


def _rank_adjusted_watchlist_fields(row: pd.Series, rank_row: dict[str, object]) -> dict[str, object]:
    if not rank_row:
        return {
            "action": row.get("recommended_action", ""),
            "priority_score": _score(row.get("position_cap")) * 100.0 + _score(row.get("prob_edge")) * 100.0,
            "evidence_suffix": "",
            "risk_suffix": "",
            "source_suffix": "",
        }
    action_label = str(rank_row.get("action_label", "") or "")
    rank_label = str(rank_row.get("rank_label", "") or "")
    execution_label = str(rank_row.get("execution_feedback_label", "") or "")
    execution_note = str(rank_row.get("execution_feedback_note", "") or "")
    execution_adjustment = _score(rank_row.get("execution_feedback_adjustment"), 0.0)
    score = _score(rank_row.get("risk_adjusted_score"), 0.0)
    action = action_label or row.get("recommended_action", "")
    evidence_parts = [f"盈利排序分 {score:.2f}"]
    if execution_label:
        evidence_parts.append(f"执行反馈 {execution_label}")
    if execution_adjustment:
        evidence_parts.append(f"执行调整 {execution_adjustment:.2f}")
    risk_parts = []
    if rank_label:
        risk_parts.append(rank_label)
    if execution_note:
        risk_parts.append(execution_note)
    if execution_adjustment < 0:
        action = f"{action}；执行反馈降级，等待收复确认且不新增。"
    return {
        "action": action,
        "priority_score": score,
        "evidence_suffix": "；" + "；".join(evidence_parts),
        "risk_suffix": "；" + "；".join(risk_parts) if risk_parts else "",
        "source_suffix": ";watchlist_profit_rank.csv",
    }


def _append_market_overview(rows: list[dict[str, object]], *, generated_at: str, latest: pd.DataFrame, data_health: pd.DataFrame, alerts: pd.DataFrame, context: pd.DataFrame) -> None:
    as_of = str(latest["date"].max()) if not latest.empty and "date" in latest.columns else ""
    blockers = 0
    if not data_health.empty and "blocks_prediction" in data_health.columns:
        blockers = int(data_health["blocks_prediction"].astype(bool).sum())
    avg_prob = float(latest["prob_up"].mean()) if not latest.empty and "prob_up" in latest.columns else float("nan")
    cautious_count = int((latest.get("signal", pd.Series(dtype=int)) == 0).sum()) if not latest.empty else 0
    max_alert = int(float(alerts["alert_score"].max())) if not alerts.empty and "alert_score" in alerts.columns else 0
    context_views = "；".join(
        f"{row.get('context_name', '')}:{row.get('view', '')}" for _, row in context.head(4).iterrows()
    ) if not context.empty else "暂无国际联动快照"
    rows.append(
        {
            "generated_at": generated_at,
            "as_of": as_of,
            "section": "全局总览",
            "priority": "P0" if blockers else "P1",
            "item": "系统可用性与市场基调",
            "stance": "可参考" if blockers == 0 else "先修复数据",
            "action": "先看数据健康、最终决策和置信区间，再看个股/板块机会。",
            "priority_score": max_alert,
            "prob_up": avg_prob,
            "confidence": "数据健康正常" if blockers == 0 else f"{blockers} 个阻断项",
            "evidence": f"宽基平均上涨概率 {_fmt_pct(avg_prob)}，谨慎信号 {cautious_count}/4，最高可靠性预警分 {max_alert}。",
            "risk_note": f"国际联动：{context_views}",
            "source_files": "a_share_index_predictions_latest.csv;data_health.csv;prediction_reliability_alerts.csv;international_context_latest.csv",
        }
    )


def _append_watchlist(
    rows: list[dict[str, object]],
    *,
    generated_at: str,
    decisions: pd.DataFrame,
    confidence: pd.DataFrame,
    explanations: pd.DataFrame,
    profit_rank: pd.DataFrame | None = None,
) -> None:
    frame = decisions.loc[decisions.get("module_key", "") == "watchlist"].copy() if not decisions.empty else pd.DataFrame()
    if frame.empty:
        return
    rank_by_symbol, rank_by_name = _rank_lookup(profit_rank if profit_rank is not None else pd.DataFrame())
    frame = frame.sort_values(["position_cap", "prob_edge"], ascending=[False, False])
    for _, row in frame.iterrows():
        entity = str(row.get("entity_name", row.get("symbol", "")))
        symbol = _symbol(row.get("symbol", ""))
        rank_row = rank_by_symbol.get(symbol) or rank_by_name.get(entity) or {}
        rank_fields = _rank_adjusted_watchlist_fields(row, rank_row)
        conf = _confidence_lookup(confidence, module_key="watchlist", entity_name=entity)
        explanation = _top_explanation(explanations, module_key="watchlist", entity_name=entity)
        final_decision = row.get("final_decision", "")
        priority = "P0" if final_decision in {"偏多", "轻仓偏多", "小仓观察"} else "P1"
        rows.append(
            {
                "generated_at": generated_at,
                "as_of": row.get("date", ""),
                "section": "重点股票",
                "priority": priority,
                "item": entity,
                "symbol": symbol,
                "stance": final_decision,
                "action": rank_fields["action"],
                "priority_score": rank_fields["priority_score"],
                "prob_up": row.get("prob_up", float("nan")),
                "confidence": "{grade}；历史同区间上涨率 {rate}".format(
                    grade=conf.get("confidence_grade", ""),
                    rate=_fmt_pct(conf.get("empirical_up_rate", float("nan"))) if conf else "-",
                ),
                "evidence": f"{explanation or row.get('decision_reason', '')}{rank_fields['evidence_suffix']}",
                "risk_note": f"{row.get('risk_level', '') or row.get('technical_state', '')}{rank_fields['risk_suffix']}",
                "source_files": f"final_signal_decisions.csv;prediction_confidence_intervals.csv;latest_signal_explanations.csv{rank_fields['source_suffix']}",
            }
        )


def _append_sector_rows(
    rows: list[dict[str, object]],
    *,
    generated_at: str,
    frame: pd.DataFrame,
    section: str,
    score_col: str,
    stance: str,
    action: str,
    source: str,
    limit: int = 5,
) -> None:
    if frame.empty:
        return
    ranked = frame.sort_values(score_col, ascending=False).head(limit) if score_col in frame.columns else frame.head(limit)
    for _, row in ranked.iterrows():
        model_text = ""
        if "model_prob_up" in row and pd.notna(row.get("model_prob_up")):
            model_text = f"；行业模型概率 {_fmt_pct(row.get('model_prob_up'))}，信号 {row.get('model_signal_text', '')}"
        leader = row.get("leader", "")
        rows.append(
            {
                "generated_at": generated_at,
                "as_of": "",
                "section": section,
                "priority": "P1",
                "item": row.get("name", ""),
                "stance": stance,
                "action": action,
                "priority_score": _score(row.get(score_col)),
                "prob_up": row.get("model_prob_up", float("nan")),
                "confidence": row.get("view", row.get("risk_reason", "")),
                "evidence": f"分数 {_score(row.get(score_col)):.4f}；涨跌幅 {row.get('pct_change', '-') }%；净流入 {row.get('net_inflow', '-') }；领涨 {leader}{model_text}",
                "risk_note": row.get("policy_theme", row.get("risk_reason", "")),
                "source_files": source,
            }
        )


def _append_model_governance(rows: list[dict[str, object]], *, generated_at: str, health: pd.DataFrame, alerts: pd.DataFrame) -> None:
    if health.empty and alerts.empty:
        return
    merged = health.copy()
    if not alerts.empty:
        keep = ["module_key", "alert_score", "alert_level", "recommended_action", "evidence"]
        merged = merged.merge(alerts[[col for col in keep if col in alerts.columns]], on="module_key", how="left") if not merged.empty else alerts
    for _, row in merged.iterrows():
        rows.append(
            {
                "generated_at": generated_at,
                "as_of": "",
                "section": "模型治理",
                "priority": "P0" if row.get("alert_level", "") in {"暂停", "预警"} else "P2",
                "item": row.get("module_name", row.get("module_key", "")),
                "stance": row.get("health_level", ""),
                "action": row.get("recommended_action", row.get("signal_permission", "")),
                "priority_score": _score(row.get("alert_score", 0.0)),
                "prob_up": float("nan"),
                "confidence": f"健康分 {row.get('health_score', '-')}",
                "evidence": row.get("evidence", row.get("reason", "")),
                "risk_note": row.get("reason", ""),
                "source_files": "model_health.csv;prediction_reliability_alerts.csv",
            }
        )


def build_daily_decision_snapshot(
    *,
    latest_predictions_path: str | Path,
    final_decisions_path: str | Path,
    prediction_confidence_path: str | Path,
    signal_explanations_path: str | Path,
    industry_rebound_path: str | Path,
    concept_rebound_path: str | Path,
    industry_risk_path: str | Path,
    concept_risk_path: str | Path,
    data_health_path: str | Path,
    model_health_path: str | Path,
    reliability_alerts_path: str | Path,
    market_context_path: str | Path,
    output_path: str | Path,
    watchlist_profit_rank_path: str | Path | None = None,
    generated_at: datetime | None = None,
) -> DailyDecisionSnapshotArtifacts:
    """Build a compact, human-readable decision snapshot for the local dashboard."""

    generated = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    latest = _read_csv(latest_predictions_path)
    decisions = _read_csv(final_decisions_path)
    confidence = _read_csv(prediction_confidence_path)
    explanations = _read_csv(signal_explanations_path)
    industry_rebound = _read_csv(industry_rebound_path)
    concept_rebound = _read_csv(concept_rebound_path)
    industry_risk = _read_csv(industry_risk_path)
    concept_risk = _read_csv(concept_risk_path)
    data_health = _read_csv(data_health_path)
    model_health = _read_csv(model_health_path)
    alerts = _read_csv(reliability_alerts_path)
    market_context = _read_csv(market_context_path)
    watchlist_profit_rank = _read_csv(watchlist_profit_rank_path)

    rows: list[dict[str, object]] = []
    _append_market_overview(rows, generated_at=generated, latest=latest, data_health=data_health, alerts=alerts, context=market_context)
    _append_watchlist(
        rows,
        generated_at=generated,
        decisions=decisions,
        confidence=confidence,
        explanations=explanations,
        profit_rank=watchlist_profit_rank,
    )
    _append_sector_rows(
        rows,
        generated_at=generated,
        frame=industry_rebound,
        section="行业反弹候选",
        score_col="rebound_score",
        stance="观察反弹",
        action="只在资金延续且模型/价格确认时考虑，避免追高。",
        source="sector_industry_rebound_candidates.csv",
    )
    _append_sector_rows(
        rows,
        generated_at=generated,
        frame=concept_rebound,
        section="概念反弹候选",
        score_col="rebound_score",
        stance="观察反弹",
        action="偏主题弹性，优先等待量价继续确认。",
        source="sector_concept_rebound_candidates.csv",
    )
    _append_sector_rows(
        rows,
        generated_at=generated,
        frame=industry_risk,
        section="行业高位风险",
        score_col="risk_score",
        stance="风险提示",
        action="避免追高，若已持有需关注领涨股回落和资金流出。",
        source="sector_industry_high_risk.csv",
    )
    _append_sector_rows(
        rows,
        generated_at=generated,
        frame=concept_risk,
        section="概念高位风险",
        score_col="risk_score",
        stance="风险提示",
        action="题材拥挤时以降仓或观察为主。",
        source="sector_concept_high_risk.csv",
    )
    _append_model_governance(rows, generated_at=generated, health=model_health, alerts=alerts)

    result = pd.DataFrame(rows, columns=SNAPSHOT_COLUMNS)
    if not result.empty:
        priority_order = {"P0": 0, "P1": 1, "P2": 2}
        section_order = {
            "全局总览": 0,
            "重点股票": 1,
            "行业反弹候选": 2,
            "概念反弹候选": 3,
            "行业高位风险": 4,
            "概念高位风险": 5,
            "模型治理": 6,
        }
        result["_priority_order"] = result["priority"].map(priority_order).fillna(9)
        result["_section_order"] = result["section"].map(section_order).fillna(9)
        result = result.sort_values(
            ["_priority_order", "_section_order", "priority_score"],
            ascending=[True, True, False],
        ).drop(columns=["_priority_order", "_section_order"]).reset_index(drop=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return DailyDecisionSnapshotArtifacts(path=output, frame=result)
