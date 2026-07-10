from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


POLICY_REFERENCES = [
    "中国政府网《Report on the Work of the Government》更新于 2026-03-13，涵盖扩大内需、智能经济、核心技术突破等年度重点。https://english.www.gov.cn/news/202603/13/content_WS69b4b130c6d00ca5f9a09dfc.html",
    "中国人民银行货币政策委员会 2026 年第一季度例会（2026-03-31）：强调继续实施适度宽松货币政策、保持流动性充裕并加大对科技创新和扩大内需的支持。https://www.pbc.gov.cn/goutongjiaoliu/113456/113469/2026033115531475919/index.html",
    "IMF《World Economic Outlook, April 2026》：全球经济在中东冲突背景下面临增长放缓和通胀抬升压力。https://www.imf.org/en/publications/weo/issues/2026/04/14/world-economic-outlook-april-2026",
    "美联储货币政策页：截至 2026-06-10，下一次 FOMC 会议安排为 2026-06-16 至 2026-06-17。https://www.federalreserve.gov/monetarypolicy.htm",
    "EIA《Short-Term Energy Outlook: Global oil markets》发布于 2026-06-09，预计全球库存下降期间 Brent 原油价格在 2026 年 6 月和 7 月维持高位。https://www.eia.gov/outlooks/steo/report/global_oil.php",
]


def _fmt_prob(value: float) -> str:
    return f"{value * 100:.2f}%"


def _section_table(frame: pd.DataFrame, cols: list[str], limit: int = 8) -> str:
    out = []
    for _, row in frame.head(limit).iterrows():
        parts = []
        for col in cols:
            value = row.get(col, "")
            if col in {"prob_up", "raw_prob_up", "calibrated_prob_up", "calibration_delta", "model_prob_up"} and pd.notna(value):
                value = _fmt_prob(float(value))
            elif col in {"pct_change", "leader_pct_change"} and pd.notna(value):
                value = f"{float(value):.2f}%"
            elif col in {"return_5d", "return_20d", "return_60d", "drawdown_60d"} and pd.notna(value):
                value = f"{float(value) * 100:.2f}%"
            elif col in {"net_inflow", "rebound_score", "risk_score", "amount_billion", "turnover", "close"} and pd.notna(value):
                value = f"{float(value):.2f}"
            parts.append(str(value))
        out.append(" | ".join(parts))
    return "\n".join(out)


def _validation_text(summary: pd.DataFrame | None) -> str:
    if summary is None or summary.empty:
        return "尚未运行走步验证。"

    mean_row = summary.loc[summary["stat"] == "mean"]
    median_row = summary.loc[summary["stat"] == "median"]
    parts = []
    if not mean_row.empty:
        row = mean_row.iloc[0]
        parts.append(
            "平均指标："
            f"折数 {int(row.get('folds', 0))}，"
            f"准确率 {row.get('accuracy', float('nan')):.4f}，"
            f"AUC {row.get('auc', float('nan')):.4f}，"
            f"Sharpe {row.get('strategy_sharpe', float('nan')):.4f}，"
            f"最大回撤 {row.get('strategy_max_drawdown', float('nan')):.4f}。"
        )
    if not median_row.empty:
        row = median_row.iloc[0]
        parts.append(
            "中位指标："
            f"阈值 {row.get('selected_threshold_median', 0.5):.2f}，"
            f"准确率 {row.get('accuracy', float('nan')):.4f}，"
            f"AUC {row.get('auc', float('nan')):.4f}。"
        )
    return "\n".join(parts)


def _monitor_text(summary: pd.DataFrame | None) -> str:
    if summary is None or summary.empty:
        return "尚未生成样本外信号监控摘要。"

    preferred = summary.loc[summary["window"] == "recent_20d"].copy()
    if preferred.empty:
        preferred = summary.loc[summary["window"] == "recent_60d"].copy()
    if preferred.empty:
        preferred = summary.loc[summary["window"] == "overall"].copy()

    lines = []
    for _, row in preferred.iterrows():
        lines.append(
            f"{row['module_name']}({row['model_type']}): "
            f"窗口 {row['window']}，样本 {int(row['samples'])}，"
            f"准确率 {row['accuracy']:.4f}，AUC {row['auc']:.4f}，"
            f"覆盖率 {row['coverage']:.4f}，信号命中率 {row['signal_hit_rate']:.4f}，"
            f"信号总收益 {row['signal_total_return'] * 100:.2f}%"
        )
    return "\n".join(lines)


def _live_scorecard_text(scorecard: pd.DataFrame | None, pending: pd.DataFrame | None) -> str:
    if scorecard is None or scorecard.empty:
        return "真实运行预测台账尚未初始化。"

    overall = scorecard.loc[scorecard["window"] == "overall"].copy()
    lines = []
    for _, row in overall.iterrows():
        pending_records = int(row.get("pending_records", 0))
        settled_records = int(row.get("settled_records", 0))
        if settled_records > 0:
            lines.append(
                f"{row['module_name']}({row['model_type']}): "
                f"累计记录 {int(row['total_records'])}，已回填 {settled_records}，待回填 {pending_records}，"
                f"准确率 {row['accuracy']:.4f}，AUC {row['auc']:.4f}，"
                f"信号总收益 {row['signal_total_return'] * 100:.2f}%"
            )
        else:
            lines.append(
                f"{row['module_name']}({row['model_type']}): "
                f"累计记录 {int(row['total_records'])}，已回填 0，待回填 {pending_records}，"
                "当前处于台账初始化阶段，等待下一交易日自动结算。"
            )

    if pending is not None and not pending.empty:
        latest_date = pd.to_datetime(pending["prediction_date"]).max().date().isoformat()
        lines.append(f"最新待回填预测日期：{latest_date}，待回填记录 {len(pending)} 条。")

    return "\n".join(lines)


def _market_context_text(snapshot: pd.DataFrame | None) -> str:
    if snapshot is None or snapshot.empty:
        return "暂未生成国际市场联动上下文。"

    lines = []
    for _, row in snapshot.iterrows():
        lines.append(
            "{name}: 1日 {ret1}，5日 {ret5}，20日 {ret20}，20日波动 {vol}，判断 {view}".format(
                name=row.get("context_name", "国际指标"),
                ret1=_fmt_prob(float(row.get("return_1d", 0.0))) if pd.notna(row.get("return_1d")) else "-",
                ret5=_fmt_prob(float(row.get("return_5d", 0.0))) if pd.notna(row.get("return_5d")) else "-",
                ret20=_fmt_prob(float(row.get("return_20d", 0.0))) if pd.notna(row.get("return_20d")) else "-",
                vol=_fmt_prob(float(row.get("vol_20d", 0.0))) if pd.notna(row.get("vol_20d")) else "-",
                view=row.get("view", "未标注"),
            )
        )
    return "\n".join(lines)


def _policy_matrix_text(matrix: pd.DataFrame | None, *, limit: int = 12, bullet: bool = False) -> str:
    if matrix is None or matrix.empty:
        return "暂未生成政策/国际综合研判矩阵。"

    rows = []
    display = matrix.head(limit)
    for _, row in display.iterrows():
        if bullet:
            rows.append(
                "- {priority}｜{layer}-{item}：{stance}；主题 {theme}；建议 {action}".format(
                    priority=row.get("priority", ""),
                    layer=row.get("layer", ""),
                    item=row.get("item", ""),
                    stance=row.get("stance", ""),
                    theme=row.get("theme", ""),
                    action=row.get("action", ""),
                )
            )
        else:
            rows.append(
                "{layer} | {theme} | {item} | {stance} | {priority} | {score} | {evidence} | {action}".format(
                    layer=row.get("layer", ""),
                    theme=row.get("theme", ""),
                    item=row.get("item", ""),
                    stance=row.get("stance", ""),
                    priority=row.get("priority", ""),
                    score=f"{float(row.get('score', 0.0)):.2f}" if pd.notna(row.get("score")) else "",
                    evidence=row.get("market_evidence", ""),
                    action=row.get("action", ""),
                )
            )
    return "\n".join(rows)


def _focus_playbook_text(playbook: pd.DataFrame | None, *, limit: int = 6, bullet: bool = False) -> str:
    if playbook is None or playbook.empty:
        return "暂未生成重点股票操作剧本。"

    rows = []
    for _, row in playbook.head(limit).iterrows():
        if bullet:
            rows.append(
                "- {name}：{decision}，仓位上限 {cap}；观察条件：{entry}；失效条件：{invalid}".format(
                    name=row.get("stock_name", row.get("symbol", "")),
                    decision=row.get("final_decision", ""),
                    cap=_fmt_prob(float(row.get("position_cap", 0.0))) if pd.notna(row.get("position_cap")) else "-",
                    entry=row.get("entry_condition", ""),
                    invalid=row.get("invalidation_condition", ""),
                )
            )
        else:
            rows.append(
                "{name} | {decision} | 概率 {prob} | 仓位上限 {cap} | 观察条件：{entry} | 失效条件：{invalid} | 风控：{risk}".format(
                    name=row.get("stock_name", row.get("symbol", "")),
                    decision=row.get("final_decision", ""),
                    prob=_fmt_prob(float(row.get("prob_up", 0.0))) if pd.notna(row.get("prob_up")) else "-",
                    cap=_fmt_prob(float(row.get("position_cap", 0.0))) if pd.notna(row.get("position_cap")) else "-",
                    entry=row.get("entry_condition", ""),
                    invalid=row.get("invalidation_condition", ""),
                    risk=row.get("risk_controls", ""),
                )
            )
    return "\n".join(rows)


def _focus_playbook_summary(playbook: pd.DataFrame | None, *, limit: int = 6, bullet: bool = False) -> str:
    if playbook is None or playbook.empty:
        return "- 暂未生成重点股票操作剧本。" if bullet else "暂未生成重点股票操作剧本。"

    rows = []
    for _, row in playbook.head(limit).iterrows():
        cap = _fmt_prob(float(row.get("position_cap", 0.0))) if pd.notna(row.get("position_cap")) else "-"
        prob = _fmt_prob(float(row.get("prob_up", 0.0))) if pd.notna(row.get("prob_up")) else "-"
        name = row.get("stock_name", row.get("symbol", ""))
        decision = row.get("final_decision", "")
        entry = row.get("entry_condition", "")
        invalid = row.get("invalidation_condition", "")
        risk = row.get("risk_controls", "")
        positive = row.get("top_positive_factors", "")
        negative = row.get("top_negative_factors", "")
        if bullet:
            rows.append(
                f"- {name}: {decision}, 概率 {prob}, 仓位上限 {cap}; 观察条件: {entry}; 失效条件: {invalid}"
            )
        else:
            rows.append(
                f"{name} | {decision} | 概率 {prob} | 仓位上限 {cap} | 观察条件: {entry} | 失效条件: {invalid} | 风控: {risk} | 推高因子: {positive} | 压低因子: {negative}"
            )
    return "\n".join(rows)


def _model_health_text(health: pd.DataFrame | None) -> str:
    if health is None or health.empty:
        return "暂未生成模型健康度门禁。"

    lines = []
    for _, row in health.iterrows():
        score = row.get("health_score", "")
        try:
            score = int(float(score))
        except (TypeError, ValueError):
            pass
        lines.append(
            "{module}({model}): 健康分 {score}，状态 {level}，信号权限 {permission}，原因：{reason}".format(
                module=row.get("module_name", ""),
                model=row.get("model_type", ""),
                score=score,
                level=row.get("health_level", ""),
                permission=row.get("signal_permission", ""),
                reason=row.get("reason", "暂无明显异常"),
            )
        )
    return "\n".join(lines)


def _reliability_alert_text(alerts: pd.DataFrame | None) -> str:
    if alerts is None or alerts.empty:
        return "暂未生成预测可靠性预警。"

    lines = []
    for _, row in alerts.iterrows():
        lines.append(
            "{module}({model}): 预警分 {score}，级别 {level}，建议：{action}；证据：{evidence}".format(
                module=row.get("module_name", ""),
                model=row.get("model_type", ""),
                score=int(float(row.get("alert_score", 0))) if pd.notna(row.get("alert_score")) else 0,
                level=row.get("alert_level", ""),
                action=row.get("recommended_action", ""),
                evidence=row.get("evidence", ""),
            )
        )
    return "\n".join(lines)


def _final_decision_text(decisions: pd.DataFrame | None) -> str:
    if decisions is None or decisions.empty:
        return "暂未生成最终信号决策。"

    lines = []
    for _, row in decisions.head(18).iterrows():
        cap = _fmt_prob(float(row.get("position_cap", 0.0))) if pd.notna(row.get("position_cap")) else "-"
        edge = _fmt_prob(float(row.get("prob_edge", 0.0))) if pd.notna(row.get("prob_edge")) else "-"
        lines.append(
            "{module}-{entity}: 决策 {decision}，仓位上限 {cap}，概率优势 {edge}，建议：{action}".format(
                module=row.get("module_name", ""),
                entity=row.get("entity_name", row.get("symbol", "")),
                decision=row.get("final_decision", ""),
                cap=cap,
                edge=edge,
                action=row.get("recommended_action", ""),
            )
        )
    return "\n".join(lines)


def _prediction_confidence_text(confidence: pd.DataFrame | None) -> str:
    if confidence is None or confidence.empty:
        return "暂未生成预测置信区间。"

    lines = []
    for _, row in confidence.head(18).iterrows():
        current = _fmt_prob(float(row.get("current_prob_up", 0.0))) if pd.notna(row.get("current_prob_up")) else "-"
        empirical = _fmt_prob(float(row.get("empirical_up_rate", 0.0))) if pd.notna(row.get("empirical_up_rate")) else "-"
        ci_low = _fmt_prob(float(row.get("empirical_ci_low", 0.0))) if pd.notna(row.get("empirical_ci_low")) else "-"
        ci_high = _fmt_prob(float(row.get("empirical_ci_high", 0.0))) if pd.notna(row.get("empirical_ci_high")) else "-"
        samples = int(float(row.get("bin_samples", 0))) if pd.notna(row.get("bin_samples")) else 0
        lines.append(
            "{module}-{entity}: 当前校准概率 {current}，历史同概率区间真实上涨率 {empirical}，95%区间 {low} 至 {high}，样本 {samples}，可信度 {grade}；{note}".format(
                module=row.get("module_name", ""),
                entity=row.get("entity_name", row.get("symbol", "")),
                current=current,
                empirical=empirical,
                low=ci_low,
                high=ci_high,
                samples=samples,
                grade=row.get("confidence_grade", ""),
                note=row.get("confidence_note", ""),
            )
        )
    return "\n".join(lines)


def _decision_snapshot_text(snapshot: pd.DataFrame | None, *, limit: int = 18) -> str:
    if snapshot is None or snapshot.empty:
        return "暂未生成每日决策摘要。"

    lines = []
    for _, row in snapshot.head(limit).iterrows():
        prob = _fmt_prob(float(row.get("prob_up", 0.0))) if pd.notna(row.get("prob_up")) else "-"
        lines.append(
            "{priority}｜{section}-{item}: {stance}；动作：{action}；概率 {prob}；证据：{evidence}".format(
                priority=row.get("priority", ""),
                section=row.get("section", ""),
                item=row.get("item", ""),
                stance=row.get("stance", ""),
                action=row.get("action", ""),
                prob=prob,
                evidence=row.get("evidence", ""),
            )
        )
    return "\n".join(lines)


def _feature_importance_text(feature_importance: pd.DataFrame | None) -> str:
    if feature_importance is None or feature_importance.empty:
        return "暂未生成模型特征重要性解释。"

    lines = []
    for _, row in feature_importance.head(18).iterrows():
        importance = _fmt_prob(float(row.get("importance", 0.0))) if pd.notna(row.get("importance")) else "-"
        lines.append(
            "{module}({model}) #{rank}: {feature}，类别 {group}，敏感度 {importance}，因子升高时{direction}".format(
                module=row.get("module_name", ""),
                model=row.get("model_type", ""),
                rank=int(float(row.get("feature_rank", 0))) if pd.notna(row.get("feature_rank")) else 0,
                feature=row.get("feature_label", row.get("feature_name", "")),
                group=row.get("feature_group", ""),
                importance=importance,
                direction=row.get("direction_if_feature_rises", ""),
            )
        )
    return "\n".join(lines)


def _signal_explanations_text(signal_explanations: pd.DataFrame | None) -> str:
    if signal_explanations is None or signal_explanations.empty:
        return "暂未生成最新信号解释。"

    frame = signal_explanations.copy()
    if "module_key" in frame.columns:
        order = {"watchlist": 0, "index": 1, "industry": 2}
        frame["_module_order"] = frame["module_key"].map(order).fillna(9)
        frame = frame.sort_values(["_module_order", "entity_name", "feature_rank"]).drop(columns=["_module_order"])

    lines = []
    for _, row in frame.head(24).iterrows():
        contribution = _fmt_prob(float(row.get("contribution", 0.0))) if pd.notna(row.get("contribution")) else "-"
        lines.append(
            "{module}-{entity} #{rank}: {feature} {direction}，近似影响 {contribution}；{note}".format(
                module=row.get("module_name", ""),
                entity=row.get("entity_name", row.get("symbol", "")),
                rank=int(float(row.get("feature_rank", 0))) if pd.notna(row.get("feature_rank")) else 0,
                feature=row.get("feature_label", row.get("feature_name", "")),
                direction=row.get("contribution_direction", ""),
                contribution=contribution,
                note=row.get("explanation_note", ""),
            )
        )
    return "\n".join(lines)


def _data_health_text(health: pd.DataFrame | None) -> str:
    if health is None or health.empty:
        return "暂未生成数据健康门禁。"

    if "blocks_prediction" in health.columns:
        blockers = health.loc[health["blocks_prediction"].astype(bool)].copy()
    else:
        blockers = pd.DataFrame()
    if blockers.empty:
        levels = health["health_level"].value_counts().to_dict() if "health_level" in health.columns else {}
        if levels:
            return "核心数据健康门禁未发现阻断项。状态分布：" + "，".join(f"{key} {value} 项" for key, value in levels.items())
        return "核心数据健康门禁未发现阻断项。"

    lines = []
    for _, row in blockers.head(12).iterrows():
        days = row.get("days_since_latest", "")
        if pd.notna(days) and days != "":
            try:
                days = int(float(days))
            except (TypeError, ValueError):
                pass
        lines.append(
            "{name}: 状态 {level}，行数 {rows}，最新日期 {date}，距今 {days} 天；问题：{issue}；建议：{action}".format(
                name=row.get("artifact_name", row.get("filename", "")),
                level=row.get("health_level", ""),
                rows=int(float(row.get("row_count", 0))) if pd.notna(row.get("row_count")) else 0,
                date=row.get("latest_date", "") or row.get("file_modified_at", ""),
                days=days,
                issue=row.get("issue", ""),
                action=row.get("recommended_action", ""),
            )
        )
    return "\n".join(lines)


def _calibration_text(summary: pd.DataFrame | None) -> str:
    if summary is None or summary.empty:
        return "暂未生成概率校准诊断。"

    lines = []
    for _, row in summary.iterrows():
        lines.append(
            "{module}({model}): 校准等级 {level}，ECE {ece:.4f}，Brier {brier:.4f}，平均概率 {prob}，真实上涨率 {realized}，说明：{note}".format(
                module=row.get("module_name", ""),
                model=row.get("model_type", ""),
                level=row.get("calibration_level", ""),
                ece=float(row.get("ece", float("nan"))),
                brier=float(row.get("brier_score", float("nan"))),
                prob=_fmt_prob(float(row.get("prob_mean", 0.0))) if pd.notna(row.get("prob_mean")) else "-",
                realized=_fmt_prob(float(row.get("realized_up_rate", 0.0))) if pd.notna(row.get("realized_up_rate")) else "-",
                note=row.get("calibration_note", ""),
            )
        )
    return "\n".join(lines)


def _calibration_application_text(summary: pd.DataFrame | None) -> str:
    if summary is None or summary.empty:
        return "暂未生成校准后概率应用记录。"

    lines = []
    for _, row in summary.iterrows():
        lines.append(
            "{module}({model}): 方法 {method}，校准样本 {samples}，原始均值 {raw}，校准均值 {calibrated}，平均调整 {delta}，信号变化 {changes}，说明：{reason}".format(
                module=row.get("module_name", ""),
                model=row.get("model_type", ""),
                method=row.get("method", ""),
                samples=int(float(row.get("validation_samples", 0))) if pd.notna(row.get("validation_samples")) else 0,
                raw=_fmt_prob(float(row.get("raw_prob_mean", 0.0))) if pd.notna(row.get("raw_prob_mean")) else "-",
                calibrated=_fmt_prob(float(row.get("calibrated_prob_mean", 0.0))) if pd.notna(row.get("calibrated_prob_mean")) else "-",
                delta=_fmt_prob(float(row.get("mean_abs_delta", 0.0))) if pd.notna(row.get("mean_abs_delta")) else "-",
                changes=int(float(row.get("signal_changes", 0))) if pd.notna(row.get("signal_changes")) else 0,
                reason=row.get("reason", ""),
            )
        )
    return "\n".join(lines)


def build_text_report(
    *,
    output_path: str | Path,
    latest_predictions_path: str | Path,
    industry_candidates_path: str | Path,
    concept_candidates_path: str | Path,
    high_risk_industries_path: str | Path,
    high_risk_concepts_path: str | Path,
    validation_summary_path: str | Path | None = None,
    watchlist_path: str | Path | None = None,
    industry_model_path: str | Path | None = None,
    market_context_path: str | Path | None = None,
    monitor_summary_path: str | Path | None = None,
    model_health_path: str | Path | None = None,
    reliability_alerts_path: str | Path | None = None,
    final_decisions_path: str | Path | None = None,
    prediction_confidence_path: str | Path | None = None,
    feature_importance_path: str | Path | None = None,
    signal_explanations_path: str | Path | None = None,
    decision_snapshot_path: str | Path | None = None,
    policy_matrix_path: str | Path | None = None,
    focus_playbook_path: str | Path | None = None,
    data_health_path: str | Path | None = None,
    calibration_summary_path: str | Path | None = None,
    calibration_application_path: str | Path | None = None,
    live_scorecard_path: str | Path | None = None,
    live_pending_path: str | Path | None = None,
    trade_gate_summary_path: str | Path | None = None,
    institution_summary_path: str | Path | None = None,
    institution_detail_path: str | Path | None = None,
) -> Path:
    latest = pd.read_csv(latest_predictions_path)
    industry = pd.read_csv(industry_candidates_path)
    concept = pd.read_csv(concept_candidates_path)
    risk_industry = pd.read_csv(high_risk_industries_path)
    risk_concept = pd.read_csv(high_risk_concepts_path)

    validation_summary = pd.read_csv(validation_summary_path) if validation_summary_path and Path(validation_summary_path).exists() else None
    watchlist = pd.read_csv(watchlist_path) if watchlist_path and Path(watchlist_path).exists() else None
    industry_model = pd.read_csv(industry_model_path) if industry_model_path and Path(industry_model_path).exists() else None
    market_context = pd.read_csv(market_context_path) if market_context_path and Path(market_context_path).exists() else None
    monitor_summary = pd.read_csv(monitor_summary_path) if monitor_summary_path and Path(monitor_summary_path).exists() else None
    model_health = pd.read_csv(model_health_path) if model_health_path and Path(model_health_path).exists() else None
    reliability_alerts = pd.read_csv(reliability_alerts_path) if reliability_alerts_path and Path(reliability_alerts_path).exists() else None
    final_decisions = pd.read_csv(final_decisions_path) if final_decisions_path and Path(final_decisions_path).exists() else None
    prediction_confidence = pd.read_csv(prediction_confidence_path) if prediction_confidence_path and Path(prediction_confidence_path).exists() else None
    feature_importance = pd.read_csv(feature_importance_path) if feature_importance_path and Path(feature_importance_path).exists() else None
    signal_explanations = pd.read_csv(signal_explanations_path) if signal_explanations_path and Path(signal_explanations_path).exists() else None
    decision_snapshot = pd.read_csv(decision_snapshot_path) if decision_snapshot_path and Path(decision_snapshot_path).exists() else None
    policy_matrix = pd.read_csv(policy_matrix_path) if policy_matrix_path and Path(policy_matrix_path).exists() else None
    focus_playbook = pd.read_csv(focus_playbook_path) if focus_playbook_path and Path(focus_playbook_path).exists() else None
    calibration_summary = pd.read_csv(calibration_summary_path) if calibration_summary_path and Path(calibration_summary_path).exists() else None
    calibration_application = pd.read_csv(calibration_application_path) if calibration_application_path and Path(calibration_application_path).exists() else None
    live_scorecard = pd.read_csv(live_scorecard_path) if live_scorecard_path and Path(live_scorecard_path).exists() else None
    live_pending = pd.read_csv(live_pending_path) if live_pending_path and Path(live_pending_path).exists() else None
    data_health = pd.read_csv(data_health_path) if data_health_path and Path(data_health_path).exists() else None
    trade_gate_summary = pd.read_csv(trade_gate_summary_path) if trade_gate_summary_path and Path(trade_gate_summary_path).exists() else None
    institution_summary = pd.read_csv(institution_summary_path) if institution_summary_path and Path(institution_summary_path).exists() else None
    institution_detail = pd.read_csv(institution_detail_path) if institution_detail_path and Path(institution_detail_path).exists() else None

    as_of = latest["date"].max()
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    avg_prob = float(latest["prob_up"].mean())
    market_tone = "偏谨慎" if avg_prob < 0.5 else "偏积极"
    bullish_index_count = int((latest["signal"] == 1).sum())

    if bullish_index_count >= 3:
        index_short_term_advice = "宽基整体偏多，但仍要防止分化和短线追高，尤其对尚未确认的指数保持节奏。"
    elif bullish_index_count == 2:
        index_short_term_advice = "宽基分化明显，适合控制节奏，优先跟随确认度更高的指数和板块。"
    else:
        index_short_term_advice = "宽基仍偏谨慎，避免指数层面盲目追高，更多从结构性机会切入。"

    index_lines = []
    for _, row in latest.iterrows():
        index_name = row.get("index_name", row["symbol"])
        signal_text = row.get("signal_text", "中性")
        raw_note = ""
        if "raw_prob_up" in row and pd.notna(row.get("raw_prob_up")):
            raw_note = f"（原始 {_fmt_prob(float(row['raw_prob_up']))}）"
        index_lines.append(
            f"{index_name}({row['symbol']}): 收盘 {row['close']:.2f}，"
            f"校准上涨概率 {_fmt_prob(row['prob_up'])}{raw_note}，信号 {signal_text}"
        )

    industry_model_text = "暂未生成行业趋势模型结果。"
    if industry_model is not None and not industry_model.empty:
        top_industry = industry_model.sort_values("prob_up", ascending=False).reset_index(drop=True)
        bullish_count = int((industry_model["signal"] == 1).sum())
        industry_model_text = (
            f"行业平均上涨概率 {_fmt_prob(float(industry_model['prob_up'].mean()))}，"
            f"偏多行业数量 {bullish_count}。\n"
            "行业前列：\n"
            + _section_table(top_industry, ["industry_name", "close", "prob_up", "raw_prob_up", "calibration_delta", "signal_text"], limit=12)
        )

    watchlist_text = "暂未生成重点关注股票表。"
    if watchlist is not None and not watchlist.empty:
        watchlist_text = _section_table(
            watchlist,
            [
                "stock_name",
                "close",
                "pct_change",
                "prob_up",
                "raw_prob_up",
                "calibration_delta",
                "signal_text",
                "technical_state",
                "risk_level",
                "turnover",
                "amount_billion",
                "return_5d",
                "return_20d",
                "return_60d",
                "risk_note",
                "focus_view",
            ],
            limit=8,
        )

    trade_gate_text = "暂未生成交易门禁汇总。"
    if trade_gate_summary is not None and not trade_gate_summary.empty:
        trade_gate_text = _section_table(
            trade_gate_summary,
            [
                "module_name",
                "trade_gate",
                "tradable_ratio",
                "tradable_count",
                "blocked_count",
                "avg_prob_up",
                "avg_prob_edge",
                "alert_level",
                "alert_score",
                "recommended_action",
                "trade_gate_note",
            ],
            limit=12,
        )

    institution_summary_text = "暂未生成机构画像汇总。"
    if institution_summary is not None and not institution_summary.empty:
        institution_summary_text = _section_table(
            institution_summary,
            [
                "institution_profile",
                "stock_count",
                "tradable_stock_count",
                "blocked_stock_count",
                "tradable_ratio",
                "avg_pct_change",
                "avg_return_20d",
                "avg_return_60d",
                "avg_prob_up",
                "trend_bias",
                "top_stocks",
                "blocked_tickers",
            ],
            limit=12,
        )

    institution_detail_text = "暂未生成机构持仓明细。"
    if institution_detail is not None and not institution_detail.empty:
        institution_detail_text = _section_table(
            institution_detail,
            [
                "stock_name",
                "institution_profiles",
                "primary_institution_profile",
                "position_cap",
                "prob_up",
                "return_5d",
                "return_20d",
                "return_60d",
                "trend_hint",
                "final_decision",
                "risk_level",
                "technical_state",
            ],
            limit=15,
        )

    report = f"""A股趋势预测与板块机会报告
生成时间：{generated_at}
数据截至：{as_of}

一、模型结论
当前宽基指数平均上涨概率为 {_fmt_prob(avg_prob)}，短线基调：{market_tone}。
宽基走步验证：
{_validation_text(validation_summary)}

数据健康门禁：
{_data_health_text(data_health)}

每日决策摘要：
{_decision_snapshot_text(decision_snapshot)}

宽基预测：
{chr(10).join(index_lines)}

最终信号决策
{_final_decision_text(final_decisions)}

预测置信区间
{_prediction_confidence_text(prediction_confidence)}

模型特征重要性
{_feature_importance_text(feature_importance)}

最新信号解释
{_signal_explanations_text(signal_explanations)}

二、行业趋势模型
{industry_model_text}

三、样本外信号监控
{_monitor_text(monitor_summary)}

模型健康度门禁
{_model_health_text(model_health)}

四、预测可靠性预警
{_reliability_alert_text(reliability_alerts)}

五、概率校准诊断
{_calibration_text(calibration_summary)}

校准后概率应用记录
{_calibration_application_text(calibration_application)}

六、真实运行预测台账
{_live_scorecard_text(live_scorecard, live_pending)}

七、反弹概率较高的方向
行业候选：
{_section_table(industry, ["name", "pct_change", "net_inflow", "model_prob_up", "model_signal_text", "leader", "rebound_score", "policy_theme", "view"])}

概念候选：
{_section_table(concept, ["name", "pct_change", "net_inflow", "leader", "rebound_score", "policy_theme", "view"])}

八、高位或拥挤风险方向
行业风险：
{_section_table(risk_industry, ["name", "pct_change", "net_inflow", "model_prob_up", "model_signal_text", "leader", "leader_pct_change", "risk_score", "risk_reason"])}

概念风险：
{_section_table(risk_concept, ["name", "pct_change", "net_inflow", "leader", "leader_pct_change", "risk_score", "risk_reason"])}

九、交易门禁与机构画像
交易门禁汇总：
{trade_gate_text}

机构画像汇总：
{institution_summary_text}

机构持仓明细：
{institution_detail_text}

十、重点关注股票池
字段顺序：股票 | 收盘 | 当日涨跌 | 校准上涨概率 | 原始概率 | 校准调整 | 模型信号 | 技术状态 | 风险标签 | 换手率 | 成交额/亿 | 5日收益 | 20日收益 | 60日收益 | 风险说明 | 关注逻辑
{watchlist_text}

重点股票操作剧本
{_focus_playbook_summary(focus_playbook)}

十一、政策与国际环境判断
国内政策仍偏托底和结构性支持：适度宽松货币政策、扩大内需、科技创新和新质生产力是主要支撑。结合资金流和行业趋势模型，半导体、先进封装、存储芯片、通信设备、AI终端、机器人、储能和固态电池更容易获得政策叙事与资金共振。
国际市场联动快照：
{_market_context_text(market_context)}
政策/国际综合研判矩阵：
{_policy_matrix_text(policy_matrix)}
重点股模块已经把上述国际联动上下文并入样本外验证与正式预测；当前验证结果显示，它对重点股票池的短线判断需要继续滚动验证；对宽基指数并非稳定增益，因此本系统只在重点股模块启用。

十二、操作建议
1. 宽基短线：{index_short_term_advice}
2. 行业优先级：优先看资金净流入与行业趋势模型共振的板块，而不是只看当天涨幅。
3. 重点股票：半导体/AI链标的弹性更大但波动更高，所有重点股都不适合脱离风控重仓追高。
4. 风控：单一方向不宜重仓，建议使用分批、止损、仓位上限；模型不是投资建议，需结合个人风险承受能力。

十三、数据说明
宽基指数数据来自 AKShare 的新浪指数历史接口；行业指数数据来自 AKShare 的同花顺行业指数接口；行业/概念资金流来自 AKShare 可用接口。东方财富 push2 系列接口在当前网络环境中出现 ProxyError，因此本报告优先使用更稳定的替代接口。

十四、项目文档
本次交付目录同时包含 `DELIVERY_NOTE.md`、`项目说明文档.md`、`PROJECT_GUIDE.md`、`SYSTEM_DOCUMENTATION.md` 和 `README.md`，便于查看项目说明、运行方式和交付入口。

参考来源：
{chr(10).join("- " + ref for ref in POLICY_REFERENCES)}
"""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    return output


def build_email_digest(
    *,
    subject_output_path: str | Path,
    body_output_path: str | Path,
    latest_predictions_path: str | Path,
    industry_candidates_path: str | Path,
    concept_candidates_path: str | Path,
    high_risk_industries_path: str | Path,
    high_risk_concepts_path: str | Path,
    watchlist_path: str | Path | None = None,
    market_context_path: str | Path | None = None,
    reliability_alerts_path: str | Path | None = None,
    final_decisions_path: str | Path | None = None,
    prediction_confidence_path: str | Path | None = None,
    feature_importance_path: str | Path | None = None,
    signal_explanations_path: str | Path | None = None,
    decision_snapshot_path: str | Path | None = None,
    policy_matrix_path: str | Path | None = None,
    focus_playbook_path: str | Path | None = None,
    data_health_path: str | Path | None = None,
    trade_gate_summary_path: str | Path | None = None,
    institution_summary_path: str | Path | None = None,
    institution_detail_path: str | Path | None = None,
) -> tuple[Path, Path]:
    latest = pd.read_csv(latest_predictions_path)
    industry = pd.read_csv(industry_candidates_path)
    concept = pd.read_csv(concept_candidates_path)
    risk_industry = pd.read_csv(high_risk_industries_path)
    risk_concept = pd.read_csv(high_risk_concepts_path)
    watchlist = pd.read_csv(watchlist_path) if watchlist_path and Path(watchlist_path).exists() else None
    market_context = pd.read_csv(market_context_path) if market_context_path and Path(market_context_path).exists() else None
    reliability_alerts = pd.read_csv(reliability_alerts_path) if reliability_alerts_path and Path(reliability_alerts_path).exists() else None
    final_decisions = pd.read_csv(final_decisions_path) if final_decisions_path and Path(final_decisions_path).exists() else None
    prediction_confidence = pd.read_csv(prediction_confidence_path) if prediction_confidence_path and Path(prediction_confidence_path).exists() else None
    feature_importance = pd.read_csv(feature_importance_path) if feature_importance_path and Path(feature_importance_path).exists() else None
    signal_explanations = pd.read_csv(signal_explanations_path) if signal_explanations_path and Path(signal_explanations_path).exists() else None
    decision_snapshot = pd.read_csv(decision_snapshot_path) if decision_snapshot_path and Path(decision_snapshot_path).exists() else None
    policy_matrix = pd.read_csv(policy_matrix_path) if policy_matrix_path and Path(policy_matrix_path).exists() else None
    focus_playbook = pd.read_csv(focus_playbook_path) if focus_playbook_path and Path(focus_playbook_path).exists() else None
    data_health = pd.read_csv(data_health_path) if data_health_path and Path(data_health_path).exists() else None
    trade_gate_summary = pd.read_csv(trade_gate_summary_path) if trade_gate_summary_path and Path(trade_gate_summary_path).exists() else None
    institution_summary = pd.read_csv(institution_summary_path) if institution_summary_path and Path(institution_summary_path).exists() else None
    institution_detail = pd.read_csv(institution_detail_path) if institution_detail_path and Path(institution_detail_path).exists() else None

    as_of = str(latest["date"].max())
    avg_prob = float(latest["prob_up"].mean())
    market_tone = "偏谨慎" if avg_prob < 0.5 else "偏积极"

    index_lines = []
    for _, row in latest.iterrows():
        index_name = row.get("index_name", row["symbol"])
        signal_text = row.get("signal_text", "中性")
        index_lines.append(
            f"- {index_name}：校准上涨概率 {_fmt_prob(float(row['prob_up']))}，信号 {signal_text}"
        )

    watchlist_lines = ["- 暂无重点股票结果"]
    if watchlist is not None and not watchlist.empty:
        watchlist_lines = []
        for _, row in watchlist.head(6).iterrows():
            watchlist_lines.append(
                "- {name}：校准上涨概率 {prob}，信号 {signal}，技术状态 {state}，风险标签 {risk}".format(
                    name=row.get("stock_name", row.get("symbol", "")),
                    prob=_fmt_prob(float(row.get("prob_up", 0.0))),
                    signal=row.get("signal_text", "中性"),
                    state=row.get("technical_state", "未标注"),
                    risk=row.get("risk_level", "未标注"),
                )
            )

    trade_gate_lines = ["- 暂未生成交易门禁汇总"]
    if trade_gate_summary is not None and not trade_gate_summary.empty:
        trade_gate_lines = []
        for _, row in trade_gate_summary.head(8).iterrows():
            trade_gate_lines.append(
                "- {module}：门禁 {gate}，可交易占比 {_tradable}，可交易标的 {tradable_count}，受限标的 {blocked_count}，"
                "平均概率 {_prob}，告警等级 {alert_level}，建议 {action}".format(
                    module=row.get("module_name", ""),
                    gate=row.get("trade_gate", ""),
                    _tradable=_fmt_prob(float(row.get("tradable_ratio", 0.0))),
                    tradable_count=int(float(row.get("tradable_count", 0))) if pd.notna(row.get("tradable_count")) else 0,
                    blocked_count=int(float(row.get("blocked_count", 0))) if pd.notna(row.get("blocked_count")) else 0,
                    _prob=_fmt_prob(float(row.get("avg_prob_up", 0.0))),
                    alert_level=row.get("alert_level", "未标注"),
                    action=row.get("recommended_action", "待观察"),
                )
            )

    institution_summary_lines = ["- 暂未生成机构画像汇总"]
    if institution_summary is not None and not institution_summary.empty:
        institution_summary_lines = []
        for _, row in institution_summary.head(8).iterrows():
            institution_summary_lines.append(
                "- {profile}：覆盖标的 {stock_count}，可交易 {tradable_count}，受限 {blocked_count}，可交易占比 {_tradable}，"
                "趋势偏向 {trend}，代表标的 {top_stocks}，告警上限 {avg_position}".format(
                    profile=row.get("institution_profile", ""),
                    stock_count=int(float(row.get("stock_count", 0))) if pd.notna(row.get("stock_count")) else 0,
                    tradable_count=int(float(row.get("tradable_stock_count", 0))) if pd.notna(row.get("tradable_stock_count")) else 0,
                    blocked_count=int(float(row.get("blocked_stock_count", 0))) if pd.notna(row.get("blocked_stock_count")) else 0,
                    _tradable=_fmt_prob(float(row.get("tradable_ratio", 0.0))),
                    trend=row.get("trend_bias", "未标注"),
                    top_stocks=row.get("top_stocks", ""),
                    avg_position=_fmt_prob(float(row.get("avg_position_cap", 0.0))),
                )
            )

    institution_detail_lines = ["- 暂未生成机构持仓明细"]
    if institution_detail is not None and not institution_detail.empty:
        institution_detail_lines = []
        for _, row in institution_detail.head(8).iterrows():
            institution_detail_lines.append(
                "- {stock}：机构画像 {profiles}，主画像 {primary}，仓位上限 {_cap}，上行概率 {_prob}，"
                "趋势标签 {trend}，技术状态 {technical}，交易决议 {decision}".format(
                    stock=row.get("stock_name", ""),
                    profiles=row.get("institution_profiles", ""),
                    primary=row.get("primary_institution_profile", ""),
                    _cap=_fmt_prob(float(row.get("position_cap", 0.0))),
                    _prob=_fmt_prob(float(row.get("prob_up", 0.0))),
                    trend=row.get("trend_hint", "未标注"),
                    technical=row.get("technical_state", "未标注"),
                    decision=row.get("final_decision", "暂缓"),
                )
            )

    market_context_lines = ["- 暂未生成国际联动上下文"]
    if market_context is not None and not market_context.empty:
        market_context_lines = []
        for _, row in market_context.iterrows():
            market_context_lines.append(
                "- {name}：1日 {ret1}，5日 {ret5}，20日 {ret20}，判断 {view}".format(
                    name=row.get("context_name", "国际指标"),
                    ret1=_fmt_prob(float(row.get("return_1d", 0.0))) if pd.notna(row.get("return_1d")) else "-",
                    ret5=_fmt_prob(float(row.get("return_5d", 0.0))) if pd.notna(row.get("return_5d")) else "-",
                    ret20=_fmt_prob(float(row.get("return_20d", 0.0))) if pd.notna(row.get("return_20d")) else "-",
                    view=row.get("view", "未标注"),
                )
            )

    reliability_lines = ["- 暂未生成可靠性预警"]
    if reliability_alerts is not None and not reliability_alerts.empty:
        reliability_lines = []
        for _, row in reliability_alerts.iterrows():
            reliability_lines.append(
                "- {module}：{level}，预警分 {score}，建议 {action}".format(
                    module=row.get("module_name", ""),
                    level=row.get("alert_level", ""),
                    score=int(float(row.get("alert_score", 0))) if pd.notna(row.get("alert_score")) else 0,
                    action=row.get("recommended_action", ""),
                )
            )

    decision_lines = ["- 暂未生成最终信号决策"]
    if final_decisions is not None and not final_decisions.empty:
        decision_lines = []
        for _, row in final_decisions.head(8).iterrows():
            decision_lines.append(
                "- {module}-{entity}：{decision}，仓位上限 {cap}，建议 {action}".format(
                    module=row.get("module_name", ""),
                    entity=row.get("entity_name", row.get("symbol", "")),
                    decision=row.get("final_decision", ""),
                    cap=_fmt_prob(float(row.get("position_cap", 0.0))) if pd.notna(row.get("position_cap")) else "-",
                    action=row.get("recommended_action", ""),
                )
            )

    confidence_lines = ["- 暂未生成预测置信区间"]
    if prediction_confidence is not None and not prediction_confidence.empty:
        confidence_lines = []
        for _, row in prediction_confidence.head(8).iterrows():
            current = _fmt_prob(float(row.get("current_prob_up", 0.0))) if pd.notna(row.get("current_prob_up")) else "-"
            empirical = _fmt_prob(float(row.get("empirical_up_rate", 0.0))) if pd.notna(row.get("empirical_up_rate")) else "-"
            ci_low = _fmt_prob(float(row.get("empirical_ci_low", 0.0))) if pd.notna(row.get("empirical_ci_low")) else "-"
            ci_high = _fmt_prob(float(row.get("empirical_ci_high", 0.0))) if pd.notna(row.get("empirical_ci_high")) else "-"
            samples = int(float(row.get("bin_samples", 0))) if pd.notna(row.get("bin_samples")) else 0
            confidence_lines.append(
                "- {module}-{entity}：当前 {current}，历史同区间 {empirical}，95%区间 {low}-{high}，样本 {samples}，可信度 {grade}".format(
                    module=row.get("module_name", ""),
                    entity=row.get("entity_name", row.get("symbol", "")),
                    current=current,
                    empirical=empirical,
                    low=ci_low,
                    high=ci_high,
                    samples=samples,
                    grade=row.get("confidence_grade", ""),
                )
            )

    explanation_lines = ["- 暂未生成最新信号解释"]
    if signal_explanations is not None and not signal_explanations.empty:
        explanation_frame = signal_explanations.copy()
        if "module_key" in explanation_frame.columns:
            order = {"watchlist": 0, "index": 1, "industry": 2}
            explanation_frame["_module_order"] = explanation_frame["module_key"].map(order).fillna(9)
            explanation_frame = explanation_frame.sort_values(["_module_order", "entity_name", "feature_rank"]).drop(columns=["_module_order"])
        explanation_lines = []
        for _, row in explanation_frame.head(10).iterrows():
            explanation_lines.append(
                "- {module}-{entity}：{feature} {direction}，影响 {contribution}。".format(
                    module=row.get("module_name", ""),
                    entity=row.get("entity_name", row.get("symbol", "")),
                    feature=row.get("feature_label", row.get("feature_name", "")),
                    direction=row.get("contribution_direction", ""),
                    contribution=_fmt_prob(float(row.get("contribution", 0.0))) if pd.notna(row.get("contribution")) else "-",
                )
            )

    importance_lines = ["- 暂未生成模型特征重要性"]
    if feature_importance is not None and not feature_importance.empty:
        importance_lines = []
        for _, row in feature_importance.head(8).iterrows():
            importance_lines.append(
                "- {module}({model})：#{rank} {feature}，敏感度 {importance}。".format(
                    module=row.get("module_name", ""),
                    model=row.get("model_type", ""),
                    rank=int(float(row.get("feature_rank", 0))) if pd.notna(row.get("feature_rank")) else 0,
                    feature=row.get("feature_label", row.get("feature_name", "")),
                    importance=_fmt_prob(float(row.get("importance", 0.0))) if pd.notna(row.get("importance")) else "-",
                )
            )

    decision_snapshot_lines = ["- 暂未生成每日决策摘要"]
    if decision_snapshot is not None and not decision_snapshot.empty:
        decision_snapshot_lines = []
        for _, row in decision_snapshot.head(10).iterrows():
            decision_snapshot_lines.append(
                "- {priority}｜{section}-{item}：{stance}；{action}".format(
                    priority=row.get("priority", ""),
                    section=row.get("section", ""),
                    item=row.get("item", ""),
                    stance=row.get("stance", ""),
                    action=row.get("action", ""),
                )
            )

    data_health_lines = ["- 暂未生成数据健康门禁"]
    if data_health is not None and not data_health.empty:
        blockers = data_health.loc[data_health["blocks_prediction"].astype(bool)].copy() if "blocks_prediction" in data_health.columns else pd.DataFrame()
        if blockers.empty:
            data_health_lines = ["- 核心数据健康门禁未发现阻断项，可继续查看模型信号。"]
        else:
            data_health_lines = []
            for _, row in blockers.head(8).iterrows():
                data_health_lines.append(
                    "- {name}：{level}，最新日期 {date}，问题 {issue}，建议 {action}".format(
                        name=row.get("artifact_name", row.get("filename", "")),
                        level=row.get("health_level", ""),
                        date=row.get("latest_date", "") or row.get("file_modified_at", ""),
                        issue=row.get("issue", ""),
                        action=row.get("recommended_action", ""),
                    )
                )

    rebound_industry_lines = []
    for _, row in industry.head(5).iterrows():
        rebound_industry_lines.append(
            "- {name}：反弹分数 {score:.2f}，政策主题 {theme}，判断 {view}".format(
                name=row.get("name", ""),
                score=float(row.get("rebound_score", 0.0)),
                theme=row.get("policy_theme", "未标注"),
                view=row.get("view", "未标注"),
            )
        )

    rebound_concept_lines = []
    for _, row in concept.head(5).iterrows():
        rebound_concept_lines.append(
            "- {name}：反弹分数 {score:.2f}，政策主题 {theme}，判断 {view}".format(
                name=row.get("name", ""),
                score=float(row.get("rebound_score", 0.0)),
                theme=row.get("policy_theme", "未标注"),
                view=row.get("view", "未标注"),
            )
        )

    risk_industry_lines = []
    for _, row in risk_industry.head(5).iterrows():
        risk_industry_lines.append(
            "- {name}：风险分数 {score:.2f}，原因 {reason}".format(
                name=row.get("name", ""),
                score=float(row.get("risk_score", 0.0)),
                reason=row.get("risk_reason", "未标注"),
            )
        )

    risk_concept_lines = []
    for _, row in risk_concept.head(5).iterrows():
        risk_concept_lines.append(
            "- {name}：风险分数 {score:.2f}，原因 {reason}".format(
                name=row.get("name", ""),
                score=float(row.get("risk_score", 0.0)),
                reason=row.get("risk_reason", "未标注"),
            )
        )

    focus_playbook_lines = _focus_playbook_summary(focus_playbook, limit=4, bullet=True)

    subject = f"A股预测简报 {as_of} | {market_tone} | 重点股池跟踪"
    body = f"""# A股预测邮件摘要

数据日期：`{as_of}`

## 一、市场结论

- 当前宽基整体判断：`{market_tone}`
- 宽基平均上涨概率：`{_fmt_prob(avg_prob)}`

## 二、数据健康门禁

{chr(10).join(data_health_lines)}

## 三、每日决策摘要

{chr(10).join(decision_snapshot_lines)}

## 四、宽基指数信号

{chr(10).join(index_lines)}

## 五、重点股票跟踪

{chr(10).join(watchlist_lines)}

## 六、重点股票操作剧本

{focus_playbook_lines}

## 七、交易门禁与机构画像

- 交易门禁：
{chr(10).join(trade_gate_lines)}

- 机构画像汇总：
{chr(10).join(institution_summary_lines)}

- 机构持仓明细：
{chr(10).join(institution_detail_lines)}

## 八、国际联动

{chr(10).join(market_context_lines)}

## 九、可靠性预警

{chr(10).join(reliability_lines)}

## 十、最终信号决策

{chr(10).join(decision_lines)}

### 预测置信区间

{chr(10).join(confidence_lines)}

### 最新信号解释

{chr(10).join(explanation_lines)}

### 模型特征重要性

{chr(10).join(importance_lines)}

## 十一、板块反弹方向

### 行业候选

{chr(10).join(rebound_industry_lines) if rebound_industry_lines else "- 暂无结果"}

### 概念候选

{chr(10).join(rebound_concept_lines) if rebound_concept_lines else "- 暂无结果"}

## 十二、高位风险方向

### 行业风险

{chr(10).join(risk_industry_lines) if risk_industry_lines else "- 暂无结果"}

### 概念风险

{chr(10).join(risk_concept_lines) if risk_concept_lines else "- 暂无结果"}

## 十三、政策与国际环境摘要

- 国内政策仍偏向托底内需、科技创新、新质生产力、人工智能和高端制造。
- 国际联动上下文已经并入重点股模块，扩展后的重点股票池将继续滚动验证增益。
- 因此更适合重视结构性机会，而不是单纯追指数。

### 政策/国际综合研判矩阵

{_policy_matrix_text(policy_matrix, limit=8, bullet=True)}

## 十四、附件说明

- 完整报告：`a_share_trend_report.txt`
- 本地页面：`dashboard.html`
- 本地控制台：`http://127.0.0.1:8787/`
- 本地体检脚本：`check_a_share_system.ps1`
- 交易门禁汇总：`prediction_trade_gate.csv`
- 机构画像汇总：`institution_holding_summary.csv`
- 机构持仓明细：`institution_holding_detail.csv`
- 数据健康门禁：`data_health.csv`
- 每日决策摘要：`daily_decision_snapshot.csv`
- 政策/国际综合研判：`policy_international_matrix.csv`
- 重点股票操作剧本：`focus_stock_playbook.csv`
- 可靠性预警：`prediction_reliability_alerts.csv`
- 最终决策：`final_signal_decisions.csv`
- 预测置信区间：`prediction_confidence_intervals.csv`
- 模型特征重要性：`model_feature_importance.csv`
- 最新信号解释：`latest_signal_explanations.csv`
- 完整交付包：`a_share_prediction_package.zip`

风险提示：以上内容是量化概率信号与风控参考，不构成投资建议。
"""

    subject_path = Path(subject_output_path)
    body_path = Path(body_output_path)
    subject_path.parent.mkdir(parents=True, exist_ok=True)
    body_path.parent.mkdir(parents=True, exist_ok=True)
    subject_path.write_text(subject, encoding="utf-8")
    body_path.write_text(body, encoding="utf-8")
    return subject_path, body_path
