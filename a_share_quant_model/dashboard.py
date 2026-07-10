from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import pandas as pd


INDEX_NAMES = {
    "sh000001": "上证指数",
    "sh000300": "沪深300",
    "sz399001": "深证成指",
    "sz399006": "创业板指",
}


def _fmt_pct(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):.{digits}f}%"


def _fmt_num(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{float(value):,.{digits}f}"


def _table(frame: pd.DataFrame, columns: list[tuple[str, str]], limit: int = 12) -> str:
    rows = []
    for _, row in frame.head(limit).iterrows():
        cells = []
        for key, _ in columns:
            value = row.get(key, "")
            if key in {
                "prob_up",
                "raw_prob_up",
                "calibrated_prob_up",
                "model_prob_up",
                "avg_prob_up",
                "avg_prob_edge",
                "prob_mean",
                "raw_prob_mean",
                "calibrated_prob_mean",
                "realized_up_rate",
                "confidence_coverage",
                "calibration_delta",
                "position_cap",
                "avg_position_cap",
                "max_position_cap",
                "mean_abs_delta",
                "max_abs_delta",
                "raw_threshold_mean",
                "calibrated_threshold_mean",
                "prob_edge",
                "model_edge",
                "current_prob_up",
                "bin_avg_prob_up",
                "empirical_up_rate",
                "empirical_ci_low",
                "empirical_ci_high",
                "empirical_ci_width",
                "current_vs_empirical_gap",
                "importance",
                "signed_sensitivity",
                "prob_at_mean",
                "prob_if_feature_plus_1sd",
                "prob_if_feature_minus_1sd",
                "contribution",
                "contribution_strength",
            } and pd.notna(value):
                value = _fmt_pct(float(value) * 100.0)
            elif key in {"pct_change", "leader_pct_change"}:
                value = _fmt_pct(value)
            elif key in {
                "avg_pct_change",
                "avg_return_5d",
                "avg_return_20d",
                "avg_return_60d",
                "tradable_ratio",
                "avg_position_cap",
                "max_position_cap",
                "return_3d",
                "return_5d",
                "return_20d",
                "return_60d",
                "return_1d",
                "distance_ma20",
                "distance_ma60",
                "drawdown_20d",
                "drawdown_60d",
                "vol_20d",
                "volatility_20",
                "avg_future_return",
                "avg_signal_return",
                "signal_total_return",
                "signal_annualized_return",
                "signal_max_drawdown",
            } and pd.notna(value):
                value = _fmt_pct(float(value) * 100.0)
            elif key in {
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "brier_score",
                "ece",
                "mce",
                "prob_std",
                "auc",
                "coverage",
                "signal_hit_rate",
                "bullish_ratio",
                "rolling20_accuracy",
                "rolling20_avg_signal_return",
                "signal_hit_rate",
                "strategy_sharpe",
                "strategy_max_drawdown",
                "signal_sharpe",
                "live_accuracy",
                "live_signal_hit_rate",
                "live_signal_total_return",
                "recent_20d_balanced_accuracy",
                "recent_20d_signal_sharpe",
                "recent_20d_signal_total_return",
            }:
                value = _fmt_num(value, 4)
            elif key in {"selected_threshold_median"}:
                value = _fmt_num(value, 2)
            elif key in {"folds", "samples", "unique_dates", "unique_symbols", "total_records", "pending_records", "settled_records", "prediction_dates", "health_score", "alert_score", "live_settled_records", "recent_20d_samples", "validation_samples", "prediction_rows", "signal_changes", "bin_samples", "row_count", "min_rows", "days_since_latest", "feature_rank"} and pd.notna(value):
                value = int(value)
            elif key in {"modified_age_hours", "latest_feature_value", "standardized_value", "native_importance"} and pd.notna(value):
                value = _fmt_num(value, 2)
            elif key in {
                "net_inflow",
                "rebound_score",
                "risk_score",
                "close",
                "threshold",
                "model_threshold",
                "turnover",
                "amount_billion",
                "volume_ratio_5_20",
                "priority_score",
                "risk_adjusted_score",
                "edge_score",
                "validation_score",
                "confidence_score",
                "technical_score",
                "live_score",
                "crowding_score",
            }:
                value = _fmt_num(value, 4 if key.endswith("score") else 2)
            cells.append(f"<td>{html.escape(str(value))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    header = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _documentation_cards(base_dir: Path) -> str:
    items = [
        ("DELIVERY_NOTE.md", "交付说明", "查看本次交付入口、关键文件和使用提醒。"),
        ("a_share_email_summary.md", "邮件摘要", "直接查看可发送的邮件正文摘要。"),
        ("a_share_email_subject.txt", "邮件主题", "查看当前邮件发送建议主题。"),
        ("项目说明文档.md", "项目说明", "优先查看这份中文项目说明文档。"),
        ("项目文档记录.md", "文档记录", "确认项目说明文档已写入本次交付记录。"),
        ("PROJECT_GUIDE.md", "项目导览", "快速理解系统目标、结构和常用命令。"),
        ("SYSTEM_DOCUMENTATION.md", "完整说明", "查看正式项目说明文档和设计边界。"),
        ("MODEL_ACCURACY_NOTES.md", "模型准确性", "查看近期样本加权、健康门禁和概率校准记录。"),
        ("README.md", "快速上手", "快速找到刷新命令和核心产物。"),
        ("start_a_share_system.ps1", "一键启动", "Windows 下直接启动本地控制台服务。"),
        ("run_a_share_refresh.ps1", "手动刷新", "手动执行一次系统刷新，并写入定时刷新日志。"),
        ("install_a_share_daily_task.ps1", "安装定时任务", "安装 Windows 每日自动刷新任务。"),
        ("uninstall_a_share_daily_task.ps1", "卸载定时任务", "移除 Windows 每日自动刷新任务。"),
        ("system_manifest.json", "运行清单", "查看本次刷新生成的清单和摘要。"),
        ("data_health.csv", "数据健康", "查看核心行情、预测和治理产物是否缺失、过期或行数异常。"),
        ("model_selection_scorecard.csv", "选型评分卡", "查看候选模型最近样本外表现和最终选型。"),
        ("model_health.csv", "模型健康度", "查看各模块信号可信度和健康门禁结果。"),
        ("market_regime_validation.csv", "Market Regime Validation", "Out-of-sample signal behavior by trend, volatility, and liquidity regime."),
        ("market_regime_daily.csv", "Market Regime Daily", "Daily market trend, volatility, and liquidity labels."),
        ("market_regime_trade_gate.csv", "Market Regime Trade Gate", "Current regime multiplier used by final signal decisions."),
        ("market_regime_threshold_delta_lookup.csv", "Market Regime Threshold Lookup", "Walk-forward threshold delta candidates selected by module and regime."),
        ("market_regime_threshold_stability.csv", "Market Regime Threshold Stability", "Rolling-window stability checks before promoting learned threshold deltas."),
        ("prediction_reliability_alerts.csv", "可靠性预警", "查看哪些模型需要降级、观察或暂停信号。"),
        ("final_signal_decisions.csv", "最终决策", "查看经过可靠性门控后的最终信号和仓位上限。"),
        ("prediction_confidence_intervals.csv", "预测置信区间", "查看当前信号在历史同概率区间里的真实上涨率和置信边界。"),
        ("daily_decision_snapshot.csv", "每日决策摘要", "先看这一张表，快速了解重点股票、板块机会、风险和模型治理结论。"),
        ("policy_international_matrix.csv", "政策/国际矩阵", "查看政策主题、国际联动、板块证据和风险动作建议的综合表。"),
        ("focus_stock_playbook.csv", "重点股票操作剧本", "查看重点股票池的观察条件、失效条件、仓位上限和风控剧本。"),
        ("watchlist_profit_rank.csv", "重点股盈利排序", "按模型优势、验证成绩、置信度、实盘台账和拥挤风险比较重点股票池。"),
        ("watchlist_sector_confirmation.csv", "Watchlist Sector Confirmation", "Cross-check watchlist signals against industry/concept fund flow."),
        ("watchlist_reversal_setup.csv", "Watchlist Reversal Setup", "Historical analog odds for next-day rebound or continuation after large moves."),
        ("watchlist_morning_plan.csv", "Watchlist Morning Plan", "Scenario-based next-session open plan with defense/reclaim/pressure levels."),
        ("watchlist_tomorrow_feedback_gate.csv", "Watchlist Tomorrow Feedback Gate", "Next-session execution feedback gate that can block or cap new positions."),
        ("watchlist_composite_confirmation_gate.csv", "Watchlist Composite Confirmation Gate", "Combines tomorrow feedback, overnight US risk, and market volume before allowing signal upgrades."),
        ("watchlist_live_confirmation_gate.csv", "Watchlist Live Confirmation Gate", "Final intraday executable confirmation after session, live quote, composite gate, and sizing checks."),
        ("watchlist_live_gate_ledger.csv", "Watchlist Live Gate Ledger", "Outcome-learning ledger for final live gate decisions and 1/3/5 day returns."),
        ("watchlist_live_gate_scorecard.csv", "Watchlist Live Gate Scorecard", "Aggregates whether final live gate risk control avoided losses, missed rebounds, or confirmed gains."),
        ("watchlist_opening_execution.csv", "重点股开盘执行检查", "把开盘缺口、防守/修复/压力位和日期口径合成早盘执行动作。"),
        ("watchlist_position_sizing.csv", "重点股风险预算仓位", "按单笔风险预算、防守位距离和模型仓位上限计算新增仓位百分比。"),
        ("watchlist_execution_ledger.csv", "重点股执行建议台账", "记录每天早盘动作、是否允许新增、仓位建议和后续收益回填。"),
        ("watchlist_execution_scorecard.csv", "重点股执行建议评分", "按动作类型统计避险有效、错过反弹和后续收益表现。"),
        ("watchlist_move_attribution.csv", "重点股异动归因", "按价格波动、量能异常、拥挤风险、模型解释和市场上下文解释重点股当日异动。"),
        ("watchlist_event_evidence.csv", "重点股事件证据", "查看重点股近期公告、新闻、事件标签和相关性评分。"),
        ("watchlist_event_impact.csv", "重点股事件影响", "回填事件后 1/3/5 个交易日收益，验证公告/新闻是否有后续价格影响。"),
        ("session_signal_gate.csv", "盘前/盘中口径门禁", "查看日线模型日期、实时观察日期和当前执行口径，避免把昨收模型误当成今日信号。"),
        ("agent_daily_self_review.csv", "Agent 自审", "查看今天系统可用性、失败点、明日降权项和重点股风险动作。"),
        ("model_feature_importance.csv", "模型特征重要性", "查看各模型对技术、量能、国际联动等因子的整体敏感度。"),
        ("latest_signal_explanations.csv", "最新信号解释", "查看每个最新预测被哪些因子推高或压低。"),
        ("probability_calibration_summary.csv", "概率校准", "查看上涨概率与真实上涨频率的校准偏差。"),
        ("probability_calibration_application.csv", "校准应用", "查看原始概率被校准映射调整了多少。"),
        ("probability_calibration_bins.csv", "校准分箱", "查看不同概率区间的真实上涨频率。"),
        ("index_symbol_model_selection.csv", "宽基选型", "查看四个宽基指数的分指数模型选择结果。"),
        ("watchlist_symbol_model_selection.csv", "重点股选型", "查看重点股票池的专属模型选择记录。"),
        ("international_context_latest.csv", "国际联动", "查看港股、国企指数和费城半导体的最新联动判断。"),
        ("overnight_us_market_signal.csv", "Overnight US Market Signal", "Compress overseas semiconductor and risk appetite moves into a tech-growth gate reference."),
        ("overnight_us_signal_scorecard.csv", "Overnight US Signal Learning", "Scores whether overnight US risk references recently helped or over-tightened watchlist gates."),
        ("international_market_context.csv", "国际上下文明细", "查看重点股模块使用的国际市场上下文序列。"),
        ("a_share_prediction_package.zip", "交付压缩包", "直接获取完整打包结果。"),
    ]
    items += [
        ("prediction_trade_gate.csv", "交易门禁汇总", "交易门禁汇总，用于查看指数/行业/个股是否可执行。"),
        ("institution_holding_summary.csv", "机构画像汇总", "按机构画像聚合的持仓偏好与可交易结构。"),
        ("institution_holding_detail.csv", "机构持仓明细", "按标的展示机构画像匹配、趋势和决策明细。"),
    ]

    cards = []
    for filename, title, desc in items:
        if not (base_dir / filename).exists():
            continue
        cards.append(
            "<a class='doc-card' href='{href}' target='_blank' rel='noopener'>"
            "<div class='doc-title'>{title}</div>"
            "<div class='doc-desc'>{desc}</div>"
            "<div class='doc-path'>{path}</div>"
            "</a>".format(
                href=html.escape(filename),
                title=html.escape(title),
                desc=html.escape(desc),
                path=html.escape(filename),
            )
        )
    if not cards:
        return ""
    return "<section><h2>交付与文档</h2><div class='docs'>" + "".join(cards) + "</div><p class='note'>页面、报告、项目说明文档、文档记录和压缩包已经放在同一目录，打开 dashboard 后就能直接顺着入口查看。</p></section>"


def build_dashboard(
    *,
    output_path: str | Path,
    latest_predictions_path: str | Path,
    industry_candidates_path: str | Path,
    concept_candidates_path: str | Path,
    high_risk_industries_path: str | Path,
    high_risk_concepts_path: str | Path,
    report_path: str | Path | None = None,
    validation_summary_path: str | Path | None = None,
    watchlist_path: str | Path | None = None,
    industry_model_path: str | Path | None = None,
    market_context_path: str | Path | None = None,
    overnight_market_signal_path: str | Path | None = None,
    overnight_signal_scorecard_path: str | Path | None = None,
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
    watchlist_profit_rank_path: str | Path | None = None,
    watchlist_sector_confirmation_path: str | Path | None = None,
    watchlist_reversal_setup_path: str | Path | None = None,
    watchlist_morning_plan_path: str | Path | None = None,
    watchlist_tomorrow_feedback_gate_path: str | Path | None = None,
    watchlist_composite_confirmation_gate_path: str | Path | None = None,
    watchlist_live_confirmation_gate_path: str | Path | None = None,
    watchlist_live_gate_ledger_path: str | Path | None = None,
    watchlist_live_gate_scorecard_path: str | Path | None = None,
    watchlist_opening_execution_path: str | Path | None = None,
    watchlist_position_sizing_path: str | Path | None = None,
    watchlist_execution_ledger_path: str | Path | None = None,
    watchlist_execution_scorecard_path: str | Path | None = None,
    watchlist_move_attribution_path: str | Path | None = None,
    watchlist_event_evidence_path: str | Path | None = None,
    watchlist_event_impact_path: str | Path | None = None,
    agent_self_review_path: str | Path | None = None,
    session_signal_gate_path: str | Path | None = None,
    market_regime_threshold_stability_path: str | Path | None = None,
    data_health_path: str | Path | None = None,
    calibration_summary_path: str | Path | None = None,
    calibration_application_path: str | Path | None = None,
    calibration_method_comparison_path: str | Path | None = None,
    monitor_daily_path: str | Path | None = None,
    live_scorecard_path: str | Path | None = None,
    live_pending_path: str | Path | None = None,
    trade_gate_summary_path: str | Path | None = None,
    institution_summary_path: str | Path | None = None,
    institution_detail_path: str | Path | None = None,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    latest = pd.read_csv(latest_predictions_path)
    latest["index_name"] = latest["symbol"].map(INDEX_NAMES).fillna(latest["symbol"])
    latest["signal_label"] = latest["signal"].map({1: "偏多", 0: "谨慎"}).fillna("中性")

    industry = pd.read_csv(industry_candidates_path)
    concept = pd.read_csv(concept_candidates_path)
    risk_industry = pd.read_csv(high_risk_industries_path)
    risk_concept = pd.read_csv(high_risk_concepts_path)

    validation_summary = pd.read_csv(validation_summary_path) if validation_summary_path and Path(validation_summary_path).exists() else None
    watchlist = pd.read_csv(watchlist_path) if watchlist_path and Path(watchlist_path).exists() else None
    industry_model = pd.read_csv(industry_model_path) if industry_model_path and Path(industry_model_path).exists() else None
    market_context = pd.read_csv(market_context_path) if market_context_path and Path(market_context_path).exists() else None
    overnight_market_signal = pd.read_csv(overnight_market_signal_path) if overnight_market_signal_path and Path(overnight_market_signal_path).exists() else None
    overnight_signal_scorecard = pd.read_csv(overnight_signal_scorecard_path) if overnight_signal_scorecard_path and Path(overnight_signal_scorecard_path).exists() else None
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
    watchlist_profit_rank = pd.read_csv(watchlist_profit_rank_path) if watchlist_profit_rank_path and Path(watchlist_profit_rank_path).exists() else None
    watchlist_sector_confirmation = pd.read_csv(watchlist_sector_confirmation_path) if watchlist_sector_confirmation_path and Path(watchlist_sector_confirmation_path).exists() else None
    watchlist_reversal_setup = pd.read_csv(watchlist_reversal_setup_path) if watchlist_reversal_setup_path and Path(watchlist_reversal_setup_path).exists() else None
    watchlist_morning_plan = pd.read_csv(watchlist_morning_plan_path) if watchlist_morning_plan_path and Path(watchlist_morning_plan_path).exists() else None
    watchlist_tomorrow_feedback_gate = pd.read_csv(watchlist_tomorrow_feedback_gate_path) if watchlist_tomorrow_feedback_gate_path and Path(watchlist_tomorrow_feedback_gate_path).exists() else None
    watchlist_composite_confirmation_gate = pd.read_csv(watchlist_composite_confirmation_gate_path) if watchlist_composite_confirmation_gate_path and Path(watchlist_composite_confirmation_gate_path).exists() else None
    watchlist_live_confirmation_gate = pd.read_csv(watchlist_live_confirmation_gate_path) if watchlist_live_confirmation_gate_path and Path(watchlist_live_confirmation_gate_path).exists() else None
    watchlist_live_gate_ledger = pd.read_csv(watchlist_live_gate_ledger_path) if watchlist_live_gate_ledger_path and Path(watchlist_live_gate_ledger_path).exists() else None
    watchlist_live_gate_scorecard = pd.read_csv(watchlist_live_gate_scorecard_path) if watchlist_live_gate_scorecard_path and Path(watchlist_live_gate_scorecard_path).exists() else None
    watchlist_opening_execution = pd.read_csv(watchlist_opening_execution_path) if watchlist_opening_execution_path and Path(watchlist_opening_execution_path).exists() else None
    watchlist_position_sizing = pd.read_csv(watchlist_position_sizing_path) if watchlist_position_sizing_path and Path(watchlist_position_sizing_path).exists() else None
    watchlist_execution_ledger = pd.read_csv(watchlist_execution_ledger_path) if watchlist_execution_ledger_path and Path(watchlist_execution_ledger_path).exists() else None
    watchlist_execution_scorecard = pd.read_csv(watchlist_execution_scorecard_path) if watchlist_execution_scorecard_path and Path(watchlist_execution_scorecard_path).exists() else None
    watchlist_move_attribution = pd.read_csv(watchlist_move_attribution_path) if watchlist_move_attribution_path and Path(watchlist_move_attribution_path).exists() else None
    watchlist_event_evidence = pd.read_csv(watchlist_event_evidence_path) if watchlist_event_evidence_path and Path(watchlist_event_evidence_path).exists() else None
    watchlist_event_impact = pd.read_csv(watchlist_event_impact_path) if watchlist_event_impact_path and Path(watchlist_event_impact_path).exists() else None
    agent_self_review = pd.read_csv(agent_self_review_path) if agent_self_review_path and Path(agent_self_review_path).exists() else None
    session_signal_gate = pd.read_csv(session_signal_gate_path) if session_signal_gate_path and Path(session_signal_gate_path).exists() else None
    market_regime_threshold_stability = pd.read_csv(market_regime_threshold_stability_path) if market_regime_threshold_stability_path and Path(market_regime_threshold_stability_path).exists() else None
    data_health = pd.read_csv(data_health_path) if data_health_path and Path(data_health_path).exists() else None
    calibration_summary = pd.read_csv(calibration_summary_path) if calibration_summary_path and Path(calibration_summary_path).exists() else None
    calibration_application = pd.read_csv(calibration_application_path) if calibration_application_path and Path(calibration_application_path).exists() else None
    calibration_method_comparison = pd.read_csv(calibration_method_comparison_path) if calibration_method_comparison_path and Path(calibration_method_comparison_path).exists() else None
    monitor_daily = pd.read_csv(monitor_daily_path) if monitor_daily_path and Path(monitor_daily_path).exists() else None
    live_scorecard = pd.read_csv(live_scorecard_path) if live_scorecard_path and Path(live_scorecard_path).exists() else None
    live_pending = pd.read_csv(live_pending_path) if live_pending_path and Path(live_pending_path).exists() else None
    trade_gate_summary = pd.read_csv(trade_gate_summary_path) if trade_gate_summary_path and Path(trade_gate_summary_path).exists() else None
    institution_summary = pd.read_csv(institution_summary_path) if institution_summary_path and Path(institution_summary_path).exists() else None
    institution_detail = pd.read_csv(institution_detail_path) if institution_detail_path and Path(institution_detail_path).exists() else None

    as_of = latest["date"].max()
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    avg_prob = latest["prob_up"].mean() * 100.0
    cautious_count = int((latest["signal"] == 0).sum())
    industry_bullish_count = int((industry_model["signal"] == 1).sum()) if industry_model is not None and not industry_model.empty else 0
    industry_avg_prob = float(industry_model["prob_up"].mean() * 100.0) if industry_model is not None and not industry_model.empty else 0.0
    watchlist_count = int(len(watchlist)) if watchlist is not None else 0
    watchlist_as_of = str(watchlist["date"].max()) if watchlist is not None and not watchlist.empty and "date" in watchlist.columns else "-"
    watchlist_avg_prob = (
        float(watchlist["prob_up"].mean() * 100.0)
        if watchlist is not None and not watchlist.empty and "prob_up" in watchlist.columns
        else 0.0
    )
    docs_html = _documentation_cards(output.parent)

    report_html = ""
    if report_path and Path(report_path).exists():
        text = Path(report_path).read_text(encoding="utf-8")
        report_html = "<section><h2>报告正文</h2><pre>" + html.escape(text) + "</pre></section>"

    trade_gate_summary_html = ""
    if trade_gate_summary is not None and not trade_gate_summary.empty:
        trade_gate_summary_html = f"""
    <section>
      <h2>交易门禁汇总</h2>
      {_table(
          trade_gate_summary,
          [
              ("module_name", "模块"),
              ("trade_gate", "门禁"),
              ("tradable_ratio", "可交易占比"),
              ("tradable_count", "可交易标的"),
              ("blocked_count", "受限标的"),
              ("avg_prob_up", "平均上行概率"),
              ("avg_prob_edge", "平均优势"),
              ("alert_level", "告警等级"),
              ("alert_score", "告警分"),
              ("recommended_action", "建议动作"),
              ("trade_gate_note", "说明"),
          ],
          12,
      )}
      <p class="note">按模块展示交易门禁状态、可交易比例和仓位建议，帮助快速判断是否可执行。</p>
    </section>"""

    institution_summary_html = ""
    if institution_summary is not None and not institution_summary.empty:
        institution_summary_html = f"""
    <section>
      <h2>机构画像汇总</h2>
      {_table(
          institution_summary,
          [
              ("institution_profile", "机构画像"),
              ("stock_count", "覆盖标的数"),
              ("tradable_stock_count", "可交易标的数"),
              ("blocked_stock_count", "受限标的数"),
              ("tradable_ratio", "可交易占比"),
              ("avg_pct_change", "均值涨跌幅"),
              ("avg_return_5d", "近5日收益"),
              ("avg_return_20d", "近20日收益"),
              ("avg_return_60d", "近60日收益"),
              ("avg_prob_up", "平均上行概率"),
              ("trend_bias", "趋势偏向"),
              ("top_stocks", "代表标的"),
              ("blocked_tickers", "受限标的"),
              ("avg_position_cap", "均值仓位上限"),
              ("max_position_cap", "最大仓位上限"),
          ],
          12,
      )}
      <p class="note">按机构画像聚合可交易结构与趋势偏向，用于识别资金偏好的主线和仓位约束。</p>
    </section>"""

    institution_detail_html = ""
    if institution_detail is not None and not institution_detail.empty:
        institution_detail_html = f"""
    <section>
      <h2>机构持仓明细</h2>
      {_table(
          institution_detail,
          [
              ("stock_name", "标的"),
              ("institution_profiles", "机构画像"),
              ("primary_institution_profile", "主画像"),
              ("position_cap", "仓位上限"),
              ("prob_up", "上行概率"),
              ("return_5d", "5日收益"),
              ("return_20d", "20日收益"),
              ("return_60d", "60日收益"),
              ("trend_hint", "趋势提示"),
              ("final_decision", "交易决议"),
              ("risk_level", "风险等级"),
              ("technical_state", "技术状态"),
          ],
          15,
      )}
      <p class="note">按标的展示画像标签、趋势标签与交易决议，便于跟踪机构关注链路。</p>
    </section>"""

    decision_snapshot_html = ""
    if decision_snapshot is not None and not decision_snapshot.empty:
        decision_snapshot_html = f"""
    <section>
      <h2>每日决策摘要</h2>
      {_table(decision_snapshot, [("section", "板块"), ("priority", "优先级"), ("item", "对象"), ("stance", "判断"), ("action", "建议动作"), ("priority_score", "分数"), ("prob_up", "上涨概率"), ("confidence", "可信度"), ("evidence", "证据"), ("risk_note", "风险/背景"), ("source_files", "来源")], 36)}
      <p class="note">这是把数据健康、最终决策、置信区间、模型解释、板块机会和高位风险压缩成的一页式入口；真正执行前仍应回看对应来源文件。</p>
    </section>"""

    agent_self_review_html = ""
    if agent_self_review is not None and not agent_self_review.empty:
        agent_self_review_html = f"""
    <section>
      <h2>Agent 每日自审</h2>
      {_table(agent_self_review, [("review_type", "类型"), ("priority", "优先级"), ("subject", "对象"), ("status", "状态"), ("priority_score", "分数"), ("evidence", "证据"), ("failure_or_risk", "失败/风险"), ("tomorrow_action", "明日动作"), ("source_files", "来源")], 24)}
      <p class="note">这张表把数据健康、实时行情、模型可靠性、校准、实盘台账和最终门禁压缩成每日自审；优先看 P0/P1 项。</p>
    </section>"""

    session_signal_gate_html = ""
    if session_signal_gate is not None and not session_signal_gate.empty:
        session_signal_gate_html = f"""
    <section>
      <h2>盘前/盘中信号口径门禁</h2>
      {_table(session_signal_gate, [("session_date", "会话日期"), ("session_phase", "交易时段"), ("daily_model_date", "日线模型日期"), ("live_reference_date", "实时参考日期"), ("daily_signal_scope", "日线口径"), ("current_day_live_available", "今日实时"), ("execution_mode", "执行口径"), ("blocks_current_day_confirmation", "阻断今日确认"), ("recommended_action", "建议动作"), ("evidence", "证据")], 4)}
      <p class="note">若日线模型仍是上一交易日，只能作为昨收基准；今日判断必须结合实时分时、量能和动作表。</p>
    </section>"""

    validation_html = ""
    if validation_summary is not None and not validation_summary.empty:
        validation_html = f"""
    <section>
      <h2>宽基走步验证</h2>
      {_table(validation_summary, [("stat", "统计"), ("folds", "折数"), ("accuracy", "准确率"), ("auc", "AUC"), ("strategy_sharpe", "Sharpe"), ("strategy_max_drawdown", "最大回撤"), ("selected_threshold_median", "中位阈值")], 8)}
      <p class="note">使用扩展窗口训练和未来窗口测试，并在训练期内部校准交易阈值。</p>
    </section>"""

    monitor_html = ""
    if monitor_summary is not None and not monitor_summary.empty:
        monitor_html = f"""
    <section>
      <h2>样本外信号监控</h2>
      {_table(monitor_summary, [("module_name", "模块"), ("model_type", "模型"), ("window", "窗口"), ("samples", "样本数"), ("accuracy", "准确率"), ("auc", "AUC"), ("coverage", "信号覆盖率"), ("signal_hit_rate", "信号命中率"), ("signal_sharpe", "信号Sharpe"), ("signal_total_return", "信号总收益")], 12)}
      <p class="note">这里展示的是选定模型在走步验证样本外预测上的持续表现，用来观察不同模块是否存在明显退化，而不是只看单次回测摘要。</p>
    </section>"""

    monitor_daily_html = ""
    if monitor_daily is not None and not monitor_daily.empty:
        monitor_daily_html = f"""
    <section>
      <h2>近期监控日历</h2>
      {_table(monitor_daily, [("date", "日期"), ("module_name", "模块"), ("samples", "样本数"), ("accuracy", "当日准确率"), ("bullish_ratio", "偏多占比"), ("avg_prob_up", "平均上涨概率"), ("avg_future_return", "平均未来收益"), ("avg_signal_return", "平均信号收益"), ("rolling20_accuracy", "20日滚动准确率"), ("rolling20_avg_signal_return", "20日滚动信号收益")], 18)}
      <p class="note">近期日历用于快速查看哪些交易日模型判断更稳，哪些阶段开始出现波动放大或命中率下滑。</p>
    </section>"""

    model_health_html = ""
    if model_health is not None and not model_health.empty:
        model_health_html = f"""
    <section>
      <h2>模型健康度</h2>
      {_table(model_health, [("module_name", "模块"), ("model_type", "模型"), ("health_score", "健康分"), ("health_level", "状态"), ("signal_permission", "信号权限"), ("recent_60d_balanced_accuracy", "近60日平衡准确率"), ("recent_20d_balanced_accuracy", "近20日平衡准确率"), ("recent_20d_auc", "近20日AUC"), ("recent_20d_signal_sharpe", "近20日Sharpe"), ("live_settled_records", "实盘已回填"), ("reason", "原因")], 12)}
      <p class="note">健康度结合样本外监控和真实运行台账，用于判断当前信号应正常参考、选择性参考、谨慎观察或降级处理。</p>
    </section>"""

    reliability_alerts_html = ""
    if reliability_alerts is not None and not reliability_alerts.empty:
        reliability_alerts_html = f"""
    <section>
      <h2>预测可靠性预警</h2>
      {_table(reliability_alerts, [("module_name", "模块"), ("model_type", "模型"), ("alert_score", "预警分"), ("alert_level", "级别"), ("recommended_action", "建议动作"), ("health_score", "健康分"), ("calibration_level", "校准等级"), ("live_settled_records", "实盘已回填"), ("live_accuracy", "实盘准确率"), ("evidence", "触发证据")], 12)}
      <p class="note">预警分综合模型健康度、概率校准、校准调整幅度和真实运行台账。级别越高，越应降低信号权重。</p>
    </section>"""

    data_health_html = ""
    if data_health is not None and not data_health.empty:
        data_health_html = f"""
    <section>
      <h2>数据健康门禁</h2>
      {_table(data_health, [("artifact_name", "产物"), ("category", "类别"), ("health_level", "状态"), ("health_score", "分数"), ("latest_date", "最新日期"), ("days_since_latest", "距今天数"), ("row_count", "行数"), ("min_rows", "最低行数"), ("blocks_prediction", "阻断"), ("issue", "问题"), ("recommended_action", "建议")], 18)}
      <p class="note">这张表检查核心行情、预测、校准和治理产物是否缺失、过期或行数异常。若出现阻断项，应先刷新数据，再解读模型信号。</p>
    </section>"""


    market_regime_threshold_stability_html = ""
    if market_regime_threshold_stability is not None and not market_regime_threshold_stability.empty:
        stability_display = market_regime_threshold_stability.copy()
        if "window" in stability_display.columns:
            summary = stability_display.loc[stability_display["window"].astype(str) == "summary"]
            if not summary.empty:
                stability_display = summary
        market_regime_threshold_stability_html = f"""
    <section>
      <h2>Market Regime Threshold Stability</h2>
      {_table(stability_display, [("module_key", "Module"), ("regime_dimension", "Regime Axis"), ("regime", "Regime"), ("threshold_delta", "Delta"), ("passed_windows", "Passed"), ("required_windows", "Required"), ("promotion_passed_windows", "Key Passed"), ("promotion_required_windows", "Key Required"), ("promotion_missing_windows", "Missing Key Windows"), ("stability_score", "Score"), ("promotion_status", "Status"), ("promotion_reason", "Reason")], 12)}
      <p class="note">Rolling 20/40/80 regime-window checks must agree before learned deltas can be promoted from guard-assisted to primary gate input.</p>
    </section>"""
    final_decisions_html = ""
    if final_decisions is not None and not final_decisions.empty:
        final_decisions_html = f"""
    <section>
      <h2>最终信号决策</h2>
      {_table(final_decisions, [("module_name", "模块"), ("entity_name", "标的"), ("prob_up", "校准概率"), ("threshold", "阈值"), ("prob_edge", "概率优势"), ("model_signal_text", "模型信号"), ("alert_level", "可靠性"), ("freshness_source_date", "数据日"), ("freshness_lag_days", "滞后天数"), ("freshness_gate", "新鲜度"), ("final_decision", "最终决策"), ("position_cap", "仓位上限"), ("recommended_action", "建议动作"), ("decision_reason", "原因")], 30)}
      <p class="note">最终决策不是新的预测模型，而是把模型信号、可靠性预警、概率校准和个股风险统一门控，避免在不该信的时候机械交易。</p>
    </section>"""

    prediction_confidence_html = ""
    if prediction_confidence is not None and not prediction_confidence.empty:
        prediction_confidence_html = f"""
    <section>
      <h2>预测置信区间</h2>
      {_table(prediction_confidence, [("module_name", "模块"), ("entity_name", "标的"), ("final_decision", "最终决策"), ("current_prob_up", "当前校准概率"), ("prob_bin", "历史概率区间"), ("bin_samples", "样本数"), ("empirical_up_rate", "历史上涨率"), ("empirical_ci_low", "95%下界"), ("empirical_ci_high", "95%上界"), ("current_vs_empirical_gap", "当前-历史"), ("confidence_grade", "可信度"), ("confidence_note", "说明")], 30)}
      <p class="note">这里把当前信号映射到历史同概率区间，并用 Wilson 区间估计真实上涨率边界；样本越多、区间越窄，概率读数越有参考价值。</p>
    </section>"""

    feature_importance_html = ""
    if feature_importance is not None and not feature_importance.empty:
        feature_importance_html = f"""
    <section>
      <h2>模型特征重要性</h2>
      {_table(feature_importance, [("module_name", "模块"), ("model_type", "模型"), ("selected_symbols", "覆盖标的"), ("feature_rank", "排名"), ("feature_label", "因子"), ("feature_group", "类别"), ("importance", "敏感度"), ("signed_sensitivity", "方向强度"), ("direction_if_feature_rises", "因子升高影响"), ("interpretation_note", "说明")], 36)}
      <p class="note">特征重要性使用单因子上下移动 1 个标准差的概率敏感度，适合判断模型主要在看什么；它不是因果结论，也不替代风险门控。</p>
    </section>"""

    signal_explanations_html = ""
    if signal_explanations is not None and not signal_explanations.empty:
        signal_display = signal_explanations.copy()
        if "module_key" in signal_display.columns:
            order = {"watchlist": 0, "index": 1, "industry": 2}
            signal_display["_module_order"] = signal_display["module_key"].map(order).fillna(9)
            signal_display = signal_display.sort_values(["_module_order", "entity_name", "feature_rank"]).drop(columns=["_module_order"])
        signal_explanations_html = f"""
    <section>
      <h2>最新信号解释</h2>
      {_table(signal_display, [("module_name", "模块"), ("entity_name", "标的"), ("prob_up", "上涨概率"), ("threshold", "阈值"), ("final_decision", "最终决策"), ("feature_rank", "排名"), ("feature_label", "关键因子"), ("feature_group", "类别"), ("standardized_value", "偏离均值/标准差"), ("signed_sensitivity", "模型敏感度"), ("contribution", "本次影响"), ("contribution_direction", "方向"), ("explanation_note", "解释")], 64)}
      <p class="note">这张表把当前特征值与模型敏感度相乘，给出本次信号的近似推拉项；重点股票会优先展示，便于先看重点股票池。</p>
    </section>"""

    calibration_html = ""
    if calibration_summary is not None and not calibration_summary.empty:
        calibration_html = f"""
    <section>
      <h2>概率校准诊断</h2>
      {_table(calibration_summary, [("module_name", "模块"), ("model_type", "模型"), ("samples", "样本数"), ("ece", "ECE"), ("mce", "最大偏差"), ("brier_score", "Brier"), ("prob_mean", "平均概率"), ("prob_std", "概率波动"), ("realized_up_rate", "真实上涨率"), ("confidence_coverage", "高置信覆盖"), ("calibration_level", "校准等级"), ("calibration_note", "说明")], 12)}
      <p class="note">ECE 越低说明概率越接近真实频率；Brier 越低说明概率预测误差越小。若概率波动过窄，即使 ECE 不高，也说明模型区分度有限。</p>
    </section>"""

    calibration_application_html = ""
    if calibration_application is not None and not calibration_application.empty:
        calibration_application_html = f"""
    <section>
      <h2>校准后概率应用记录</h2>
      {_table(calibration_application, [("module_name", "模块"), ("model_type", "模型"), ("method", "方法"), ("validation_samples", "校准样本"), ("prediction_rows", "预测行数"), ("raw_prob_mean", "原始均值"), ("calibrated_prob_mean", "校准均值"), ("mean_abs_delta", "平均调整"), ("max_abs_delta", "最大调整"), ("signal_changes", "信号变化"), ("reason", "说明")], 12)}
      <p class="note">系统会保留 raw_prob_up，并把展示用 prob_up 更新为经样本外验证拟合的校准概率；阈值也会使用同一映射同步调整。</p>
    </section>"""


    calibration_method_comparison_html = ""
    if calibration_method_comparison is not None and not calibration_method_comparison.empty:
        calibration_method_comparison_html = f"""
    <section>
      <h2>Calibration Method Compare</h2>
      {_table(calibration_method_comparison, [("module_name", "Module"), ("model_type", "Model"), ("method", "Method"), ("method_rank", "Rank"), ("evaluation_samples", "Samples"), ("ece", "ECE"), ("brier_score", "Brier"), ("log_loss", "LogLoss"), ("auc", "AUC"), ("ece_lift_vs_raw", "ECE Lift"), ("is_best_method", "Best"), ("passes_promotion_guard", "Pass"), ("recommended_action", "Action"), ("module_promotion_status", "Module Status")], 18)}
      <p class="note">Cross-fitted calibration comparison. Industry promotion requires the best method to beat raw probability and keep ECE at or below 0.06.</p>
    </section>"""

    live_scorecard_html = ""
    if live_scorecard is not None and not live_scorecard.empty:
        live_scorecard_html = f"""
    <section>
      <h2>真实运行预测台账</h2>
      {_table(live_scorecard, [("module_name", "模块"), ("model_type", "模型"), ("window", "窗口"), ("total_records", "累计记录"), ("pending_records", "待回填"), ("settled_records", "已回填"), ("prediction_dates", "预测日数"), ("accuracy", "准确率"), ("auc", "AUC"), ("coverage", "信号覆盖率"), ("signal_hit_rate", "信号命中率"), ("signal_total_return", "信号总收益"), ("signal_sharpe", "信号Sharpe")], 12)}
      <p class="note">这部分记录每次系统正式刷新时输出的最新预测，并在下一交易日数据到位后自动回填结果。它反映的是实际运行台账，而不是验证期样本。</p>
    </section>"""

    live_pending_html = ""
    if live_pending is not None and not live_pending.empty:
        live_pending_html = f"""
    <section>
      <h2>待回填预测</h2>
      {_table(live_pending, [("prediction_date", "预测日期"), ("module_name", "模块"), ("entity_name", "标的"), ("close", "预测时收盘"), ("prob_up", "上涨概率"), ("threshold", "阈值"), ("signal_text", "信号"), ("status", "状态")], 18)}
      <p class="note">这些记录会在下一交易日价格可获取后自动补齐 next_date、next_close 和 realized_return。</p>
    </section>"""

    watchlist_html = ""
    if watchlist is not None and not watchlist.empty:
        watchlist_html = f"""
    <section>
      <h2>重点关注股票</h2>
      {_table(watchlist, [("date", "日期"), ("stock_name", "股票"), ("close", "收盘"), ("pct_change", "当日涨跌"), ("prob_up", "校准上涨概率"), ("raw_prob_up", "原始概率"), ("calibration_delta", "校准调整"), ("threshold", "阈值"), ("signal_text", "模型信号"), ("technical_state", "技术状态"), ("risk_level", "风险标签"), ("turnover", "换手率"), ("amount_billion", "成交额/亿"), ("return_5d", "5日收益"), ("return_20d", "20日收益"), ("return_60d", "60日收益"), ("above_ma20", "站上20日线"), ("above_ma60", "站上60日线"), ("risk_note", "风险说明")], 8)}
      <p class="note">个股模块使用前复权日线训练短线方向模型，并叠加均线、回撤、换手率和成交额做风险解释。</p>
    </section>"""

    watchlist_profit_rank_html = ""
    if watchlist_profit_rank is not None and not watchlist_profit_rank.empty:
        watchlist_profit_rank_html = f"""
    <section>
      <h2>重点股盈利排序</h2>
      {_table(watchlist_profit_rank, [("rank", "Rank"), ("stock_name", "Stock"), ("risk_adjusted_score", "Risk Score"), ("rank_label", "Rank Label"), ("action_label", "Action"), ("prob_up", "Prob Up"), ("threshold", "Threshold"), ("model_edge", "Model Edge"), ("position_cap", "Position Cap"), ("validation_score", "Validation"), ("confidence_score", "Confidence"), ("bin_samples", "Bin Samples"), ("confidence_penalty", "Confidence Penalty"), ("empirical_ci_width", "CI Width"), ("current_vs_empirical_gap", "Prob Gap"), ("crowding_score", "Crowding"), ("execution_feedback_label", "Execution Feedback"), ("execution_feedback_adjustment", "Execution Adj"), ("execution_feedback_note", "Execution Note"), ("confidence_note", "Confidence Note"), ("risk_flags", "Risk Flags"), ("score_reason", "Score Reason")], 8)}
      <p class="note">排序分不是新的买卖模型，而是把最终门控、概率边际、验证成绩、置信区间、实盘台账和高位拥挤惩罚合并成一个持有/观察优先级。</p>
    </section>"""

    watchlist_sector_confirmation_html = ""
    if watchlist_sector_confirmation is not None and not watchlist_sector_confirmation.empty:
        watchlist_sector_confirmation_html = f"""
    <section>
      <h2>Watchlist Sector Confirmation</h2>
      {_table(watchlist_sector_confirmation, [("stock_name", "??"), ("confirmation_score", "???"), ("confirmation_label", "????"), ("funding_alignment", "????"), ("matched_industries", "????"), ("matched_concepts", "????"), ("industry_flow_view", "????"), ("concept_flow_view", "????"), ("divergence_flags", "????"), ("score_reason", "??")], 8)}
      <p class="note">Sector confirmation checks whether watchlist long signals have current industry/concept fund-flow support.</p>
    </section>"""

    watchlist_event_impact_html = ""
    if watchlist_event_impact is not None and not watchlist_event_impact.empty:
        watchlist_event_impact_html = f"""
    <section>
      <h2>重点股事件影响</h2>
      {_table(watchlist_event_impact, [("stock_name", "股票"), ("event_time", "事件时间"), ("event_title", "事件"), ("event_scope", "范围"), ("base_trade_date", "可交易日"), ("base_day_pct_change", "当日涨跌"), ("return_1d", "1D"), ("return_3d", "3D"), ("return_5d", "5D"), ("impact_status", "状态"), ("event_impact_score", "影响分"), ("impact_label", "影响标签")], 24)}
      <p class="note">事件影响表用事件后的实际交易日收益检验公告/新闻的跟随效果；pending 表示尚未走出足够交易日。</p>
    </section>"""

    watchlist_event_evidence_html = ""
    if watchlist_event_evidence is not None and not watchlist_event_evidence.empty:
        watchlist_event_evidence_html = f"""
    <section>
      <h2>重点股事件证据</h2>
      {_table(watchlist_event_evidence, [("stock_name", "股票"), ("event_time", "时间"), ("event_source", "来源"), ("event_type", "类型"), ("event_title", "标题"), ("event_tags", "标签"), ("sentiment_tag", "情绪"), ("relevance_score", "相关分"), ("publisher", "发布方"), ("url", "链接")], 24)}
      <p class="note">事件证据来自个股公告和个股新闻，用于异动归因的证据层，不单独构成交易建议。</p>
    </section>"""

    watchlist_reversal_setup_html = ""
    if watchlist_reversal_setup is not None and not watchlist_reversal_setup.empty:
        watchlist_reversal_setup_html = f"""
    <section>
      <h2>Watchlist Reversal Setup</h2>
      {_table(watchlist_reversal_setup, [("stock_name", "??"), ("move_setup", "??"), ("pct_change", "????"), ("historical_reversal_prob", "?????"), ("blended_next_day_up_prob", "?????"), ("expected_next_return", "??????"), ("evidence_grade", "??"), ("setup_label", "??"), ("action_label", "??"), ("key_levels", "???"), ("risk_note", "??"), ("analog_summary", "????")], 8)}
      <p class="note">This table uses historical analogs to estimate next-day rebound versus continuation after a large move.</p>
    </section>"""

    watchlist_morning_plan_html = ""
    if watchlist_morning_plan is not None and not watchlist_morning_plan.empty:
        watchlist_morning_plan_html = f"""
    <section>
      <h2>Watchlist Morning Plan</h2>
      {_table(watchlist_morning_plan, [("stock_name", "Stock"), ("morning_bias_score", "Bias"), ("morning_stance", "Stance"), ("primary_action", "Action"), ("position_cap", "Cap"), ("tomorrow_gate_action", "Gate"), ("tomorrow_required_confirmation", "Gate Confirm"), ("defense_level", "Defense"), ("reclaim_level", "Reclaim"), ("pressure_level", "Pressure"), ("confirmation_trigger", "Confirm"), ("risk_trigger", "Risk"), ("reason", "Reason")], 8)}
      <p class="note">Scenario-based open plan generated from model score, reversal analogs, sector confirmation, and recent price levels.</p>
    </section>"""

    watchlist_tomorrow_feedback_gate_html = ""
    if watchlist_tomorrow_feedback_gate is not None and not watchlist_tomorrow_feedback_gate.empty:
        watchlist_tomorrow_feedback_gate_html = f"""
    <section>
      <h2>Watchlist Tomorrow Feedback Gate</h2>
      {_table(watchlist_tomorrow_feedback_gate, [("gate_date", "Gate Date"), ("stock_name", "Stock"), ("gate_level", "Level"), ("gate_action", "Action"), ("allow_new_position", "Allow New"), ("max_position_cap", "Max Cap"), ("required_confirmation", "Required Confirmation"), ("feedback_label", "Feedback"), ("gate_reason", "Reason"), ("evidence", "Evidence")], 8)}
      <p class="note">This converts same-day execution feedback and the 1/3/5-day ledger into next-session risk gates.</p>
    </section>"""

    watchlist_composite_confirmation_gate_html = ""
    if watchlist_composite_confirmation_gate is not None and not watchlist_composite_confirmation_gate.empty:
        watchlist_composite_confirmation_gate_html = f"""
    <section>
      <h2>Watchlist Composite Confirmation Gate</h2>
      {_table(watchlist_composite_confirmation_gate, [("gate_date", "Gate Date"), ("stock_name", "Stock"), ("composite_action", "Composite Action"), ("allow_signal_upgrade", "Allow Upgrade"), ("allow_new_position", "Allow New"), ("max_position_cap", "Max Cap"), ("required_confirmation", "Required Confirmation"), ("confidence_score", "Score"), ("external_risk_level", "US Risk"), ("market_volume_signal", "Volume"), ("reason", "Reason")], 8)}
      <p class="note">This final layer requires next-session feedback, overnight US-market risk, and market volume to agree before upgrading a watchlist signal.</p>
    </section>"""

    watchlist_opening_execution_html = ""
    if watchlist_opening_execution is not None and not watchlist_opening_execution.empty:
        watchlist_opening_execution_html = f"""
    <section>
      <h2>重点股开盘执行检查</h2>
      {_table(watchlist_opening_execution, [("stock_name", "股票"), ("opening_scenario", "开盘情景"), ("gap_pct", "开盘缺口"), ("opening_price_zone", "开盘位置"), ("current_price_zone", "当前位置"), ("execution_permission", "执行许可"), ("opening_action", "早盘动作"), ("allow_new_position", "允许新增"), ("urgency_score", "紧急度"), ("action_rationale", "原因")], 8)}
      <p class="note">这张表把开盘缺口、关键价位和 session gate 合成早盘执行动作；它是风控覆盖层，不替代最终模型门禁。</p>
    </section>"""

    watchlist_position_sizing_html = ""
    if watchlist_position_sizing is not None and not watchlist_position_sizing.empty:
        watchlist_position_sizing_html = f"""
    <section>
      <h2>重点股风险预算仓位</h2>
      {_table(watchlist_position_sizing, [("stock_name", "股票"), ("current_price", "现价"), ("defense_level", "防守位"), ("stop_distance_pct", "止损距离"), ("risk_budget_per_trade_pct", "单笔风险"), ("risk_budget_position_pct", "风险预算仓位"), ("model_position_cap", "模型仓位上限"), ("suggested_new_position_pct", "建议新增仓位"), ("estimated_loss_at_stop_pct", "触发止损估算损失"), ("sizing_action_code", "Sizing"), ("sizing_rationale", "原因")], 8)}
      <p class="note">仓位以账户权益百分比表示；没有账户金额时不换算股数，只给风险预算边界。</p>
    </section>"""

    watchlist_live_confirmation_gate_html = ""
    if watchlist_live_confirmation_gate is not None and not watchlist_live_confirmation_gate.empty:
        watchlist_live_confirmation_gate_html = f"""
    <section>
      <h2>Watchlist Live Confirmation Gate</h2>
      {_table(watchlist_live_confirmation_gate, [("quote_time", "Quote Time"), ("stock_name", "Stock"), ("live_gate_action", "Live Gate"), ("allow_intraday_execution", "Allow Execute"), ("allow_new_position", "Allow New"), ("max_position_cap", "Max Cap"), ("required_confirmation", "Required Confirmation"), ("confidence_score", "Score"), ("composite_action", "Composite"), ("opening_action_code", "Opening"), ("reason", "Reason")], 8)}
      <p class="note">This is the final intraday execution confirmation layer. It requires valid live data, session permission, composite confirmation, and opening/sizing agreement before allowing a small capped action.</p>
    </section>"""

    watchlist_live_gate_scorecard_html = ""
    if watchlist_live_gate_scorecard is not None and not watchlist_live_gate_scorecard.empty:
        watchlist_live_gate_scorecard_html = f"""
    <section>
      <h2>Watchlist Live Gate Scorecard</h2>
      {_table(watchlist_live_gate_scorecard, [("live_gate_action", "Live Gate"), ("records", "Records"), ("settled_records", "Settled"), ("pending_records", "Pending"), ("avoided_loss_count", "Avoided Loss"), ("missed_rebound_count", "Missed Rebound"), ("confirmed_gain_count", "Confirmed Gain"), ("risk_control_help_rate", "Help Rate"), ("missed_rebound_rate", "Missed Rate"), ("confirmed_gain_rate", "Gain Rate"), ("avg_return_1d", "1D"), ("avg_return_3d", "3D"), ("avg_return_5d", "5D")], 12)}
      <p class="note">This table grades the final live execution gate after later daily bars arrive, so the system can learn whether the last confirmation layer is avoiding losses or missing rebounds.</p>
    </section>"""

    watchlist_live_gate_ledger_html = ""
    if watchlist_live_gate_ledger is not None and not watchlist_live_gate_ledger.empty:
        watchlist_live_gate_ledger_html = f"""
    <section>
      <h2>Watchlist Live Gate Ledger</h2>
      {_table(watchlist_live_gate_ledger, [("decision_date", "Date"), ("stock_name", "Stock"), ("live_gate_action", "Live Gate"), ("allow_intraday_execution", "Allow Execute"), ("allow_new_position", "Allow New"), ("max_position_cap", "Max Cap"), ("reference_price", "Reference"), ("outcome_status", "Outcome"), ("return_1d", "1D"), ("return_3d", "3D"), ("return_5d", "5D"), ("avoided_loss_flag", "Avoided"), ("missed_rebound_flag", "Missed"), ("confirmed_gain_flag", "Gain"), ("live_gate_result_label", "Result")], 16)}
      <p class="note">Rows remain pending until enough future trading-day bars exist. The ledger is an outcome-learning layer, not a trading instruction.</p>
    </section>"""

    watchlist_execution_scorecard_html = ""
    if watchlist_execution_scorecard is not None and not watchlist_execution_scorecard.empty:
        watchlist_execution_scorecard_html = f"""
    <section>
      <h2>重点股执行建议评分</h2>
      {_table(watchlist_execution_scorecard, [("action_code", "动作类型"), ("records", "记录数"), ("settled_records", "已回填"), ("pending_records", "待回填"), ("avoided_loss_count", "避险有效"), ("missed_rebound_count", "错过反弹"), ("risk_control_help_rate", "避险率"), ("missed_rebound_rate", "错过率"), ("avg_return_1d", "1D"), ("avg_return_3d", "3D"), ("avg_return_5d", "5D")], 12)}
      <p class="note">这张表评估执行层本身：不新增、弱修复观察或风险优先，后续到底是减少损失，还是错过反弹。</p>
    </section>"""

    watchlist_execution_ledger_html = ""
    if watchlist_execution_ledger is not None and not watchlist_execution_ledger.empty:
        watchlist_execution_ledger_html = f"""
    <section>
      <h2>重点股执行建议台账</h2>
      {_table(watchlist_execution_ledger, [("decision_date", "日期"), ("stock_name", "股票"), ("reference_price", "参考价"), ("defense_level", "防守位"), ("opening_action", "早盘动作"), ("allow_new_position", "允许新增"), ("suggested_new_position_pct", "建议新增"), ("outcome_status", "回填状态"), ("return_1d", "1D"), ("return_3d", "3D"), ("risk_triggered_after_decision", "触发防守"), ("execution_result_label", "结果标签")], 16)}
      <p class="note">台账记录建议发出时的价格和仓位约束，并在后续行情出现后自动回填 1/3/5 日收益。</p>
    </section>"""

    watchlist_move_attribution_html = ""
    if watchlist_move_attribution is not None and not watchlist_move_attribution.empty:
        watchlist_move_attribution_html = f"""
    <section>
      <h2>重点股异动归因</h2>
      {_table(watchlist_move_attribution, [("stock_name", "股票"), ("pct_change", "当日涨跌"), ("move_label", "异动标签"), ("primary_driver", "主因归类"), ("event_severity", "事件级别"), ("turnover", "换手率"), ("amount_billion", "成交额/亿"), ("amount_ratio_vs_20d", "成交/20日"), ("volume_price_view", "量价解释"), ("crowding_view", "拥挤解释"), ("model_view", "模型视角"), ("attribution_summary", "归因摘要")], 8)}
      <p class="note">异动归因是行情、量能、模型解释和风控产物的复盘层；公告/新闻源接入前，它不对单一公告原因做确认。</p>
    </section>"""

    focus_playbook_html = ""
    if focus_playbook is not None and not focus_playbook.empty:
        focus_playbook_html = f"""
    <section>
      <h2>重点股票操作剧本</h2>
      {_table(focus_playbook, [("stock_name", "股票"), ("final_decision", "最终决策"), ("prob_up", "上涨概率"), ("position_cap", "仓位上限"), ("confidence_grade", "可信度"), ("entry_condition", "观察条件"), ("invalidation_condition", "失效条件"), ("risk_controls", "风控"), ("top_positive_factors", "推高因子"), ("top_negative_factors", "压低因子")], 8)}
      <p class="note">这张表把重点股票池的模型信号、置信区间、解释因子、政策/国际上下文和风控边界压缩为一页复盘清单；它是观察与风控剧本，不构成投资建议。</p>
    </section>"""

    industry_model_html = ""
    if industry_model is not None and not industry_model.empty:
        top_industry = industry_model.sort_values("prob_up", ascending=False).reset_index(drop=True)
        industry_model_html = f"""
    <section>
      <h2>行业趋势模型</h2>
      {_table(top_industry, [("date", "日期"), ("industry_name", "行业"), ("close", "收盘"), ("prob_up", "校准上涨概率"), ("raw_prob_up", "原始概率"), ("calibration_delta", "校准调整"), ("threshold", "阈值"), ("signal_text", "模型信号")], 12)}
      <p class="note">行业模型基于同花顺行业指数历史训练，行业面板验证通常比单纯宽基更有结构信息。</p>
    </section>"""

    market_context_html = ""
    if market_context is not None and not market_context.empty:
        market_context_html = f"""
    <section>
      <h2>国际联动观察</h2>
      {_table(market_context, [("context_name", "指标"), ("date", "日期"), ("return_1d", "1日变化"), ("return_5d", "5日变化"), ("return_20d", "20日变化"), ("vol_20d", "20日波动"), ("drawdown_20d", "20日回撤"), ("view", "判断")], 8)}
      <p class="note">当前系统只在重点股票模块启用国际联动上下文；扩展后的重点股票池会继续用样本外验证滚动确认增益，宽基指数仍不直接加权。</p>
    </section>"""


    overnight_market_signal_html = ""
    if overnight_market_signal is not None and not overnight_market_signal.empty:
        overnight_market_signal_html = f"""
    <section>
      <h2>Overnight US Market Signal</h2>
      {_table(overnight_market_signal, [("context_date", "Date"), ("primary_context", "Context"), ("return_1d", "1D"), ("external_risk_level", "Risk"), ("external_risk_score", "Score"), ("overnight_bias", "Bias"), ("suggested_gate_action", "Gate"), ("affected_themes", "Themes"), ("evidence", "Evidence")], 4)}
    </section>"""

    overnight_signal_scorecard_html = ""
    if overnight_signal_scorecard is not None and not overnight_signal_scorecard.empty:
        overnight_signal_scorecard_html = f"""
    <section>
      <h2>Overnight US Signal Learning</h2>
      {_table(overnight_signal_scorecard, [("external_risk_level", "Risk"), ("suggested_gate_action", "Gate"), ("records", "Records"), ("settled_records", "Settled"), ("risk_warning_validation_rate", "Risk Valid"), ("risk_warning_overcautious_rate", "Over Tight"), ("supportive_validation_rate", "Support Valid"), ("supportive_failure_rate", "Support Fail"), ("external_reliability_weight", "Weight"), ("external_reliability_label", "Reliability"), ("external_reliability_reason", "Reason")], 8)}
      <p class="note">This scorecard keeps overnight US-market references as a learned reliability overlay rather than a fixed hard gate.</p>
    </section>"""

    policy_matrix_html = ""
    if policy_matrix is not None and not policy_matrix.empty:
        policy_matrix_html = f"""
    <section>
      <h2>政策/国际综合研判矩阵</h2>
      {_table(policy_matrix, [("layer", "层级"), ("theme", "政策/主题"), ("item", "对象"), ("stance", "判断"), ("priority", "优先级"), ("score", "分数"), ("market_evidence", "市场证据"), ("international_basis", "国际背景"), ("risk_note", "风险说明"), ("action", "建议动作"), ("source_files", "来源")], 30)}
      <p class="note">该矩阵把政策主题、国际风险偏好、资金流、模型概率和高位风险放在一张表里；它用于解释和风控，不构成政策预测或投资建议。</p>
    </section>"""

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>A股趋势预测系统</title>
  <style>
    :root {{
      --ink: #17201a;
      --muted: #617066;
      --line: #d8e2d8;
      --bg: #f4f7f0;
      --panel: #ffffff;
      --green: #0f8c55;
      --red: #b8362d;
      --amber: #a56c00;
      --blue: #225f9c;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      font-family: "Microsoft YaHei", "Noto Sans SC", sans-serif;
      background:
        linear-gradient(120deg, rgba(19, 97, 67, .12), transparent 34%),
        linear-gradient(300deg, rgba(164, 120, 38, .10), transparent 38%),
        var(--bg);
    }}
    header {{
      padding: 34px clamp(18px, 4vw, 56px) 18px;
      border-bottom: 1px solid var(--line);
      background: rgba(255,255,255,.72);
      backdrop-filter: blur(12px);
    }}
    h1 {{ margin: 0; font-size: clamp(28px, 4vw, 48px); }}
    h2 {{ margin: 0 0 14px; font-size: 20px; }}
    .sub {{ margin-top: 10px; color: var(--muted); line-height: 1.7; }}
    main {{ padding: 22px clamp(18px, 4vw, 56px) 48px; }}
    .stats {{
      display: grid;
      grid-template-columns: repeat(6, minmax(150px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .stat, section {{
      background: rgba(255,255,255,.86);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 12px 28px rgba(33, 51, 41, .06);
    }}
    .stat {{ padding: 16px; }}
    .label {{ color: var(--muted); font-size: 13px; }}
    .value {{ font-size: 26px; margin-top: 6px; font-weight: 700; }}
    section {{ padding: 18px; margin-top: 16px; overflow: auto; }}
    table {{ width: 100%; border-collapse: collapse; min-width: 820px; }}
    th, td {{ text-align: left; padding: 10px 11px; border-bottom: 1px solid var(--line); font-size: 14px; vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; background: #f8faf6; }}
    tr:hover td {{ background: #fbfdf8; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .docs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
    .doc-card {{
      display: block;
      padding: 14px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #f8faf6;
      text-decoration: none;
      color: var(--ink);
      transition: transform .12s ease, box-shadow .12s ease, border-color .12s ease;
    }}
    .doc-card:hover {{
      transform: translateY(-1px);
      border-color: #bfd0c0;
      box-shadow: 0 10px 20px rgba(33, 51, 41, .06);
    }}
    .doc-title {{ font-size: 15px; font-weight: 700; }}
    .doc-desc {{ color: var(--muted); line-height: 1.65; font-size: 13px; margin-top: 6px; }}
    .doc-path {{ color: var(--blue); font-size: 12px; margin-top: 8px; }}
    .note {{ color: var(--muted); line-height: 1.75; font-size: 14px; }}
    pre {{ white-space: pre-wrap; line-height: 1.75; font-family: "Microsoft YaHei", "Noto Sans SC", sans-serif; margin: 0; }}
    @media (max-width: 1000px) {{
      .stats, .grid {{ grid-template-columns: 1fr; }}
      table {{ min-width: 720px; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>A股趋势预测系统</h1>
    <div class="sub">数据截至 {html.escape(str(as_of))}，生成时间 {html.escape(generated_at)}。系统输出宽基指数、行业趋势、板块候选和重点股票的短线概率信号，并结合资金流、政策主题与风险条件做解释。</div>
  </header>
  <main>
    <div class="stats">
      <div class="stat"><div class="label">重点股票数</div><div class="value">{watchlist_count}</div></div>
      <div class="stat"><div class="label">重点股票日期</div><div class="value">{html.escape(watchlist_as_of)}</div></div>
      <div class="stat"><div class="label">重点股平均上涨概率</div><div class="value">{watchlist_avg_prob:.2f}%</div></div>
      <div class="stat"><div class="label">宽基平均上涨概率</div><div class="value">{avg_prob:.2f}%</div></div>
      <div class="stat"><div class="label">宽基谨慎信号</div><div class="value">{cautious_count}/4</div></div>
      <div class="stat"><div class="label">行业平均上涨概率</div><div class="value">{industry_avg_prob:.2f}%</div></div>
    </div>
    {watchlist_html}
    {watchlist_profit_rank_html}
    {focus_playbook_html}
    {session_signal_gate_html}
    {watchlist_sector_confirmation_html}
    {watchlist_reversal_setup_html}
    {watchlist_tomorrow_feedback_gate_html}
    {watchlist_composite_confirmation_gate_html}
    {watchlist_morning_plan_html}
    {watchlist_opening_execution_html}
    {watchlist_position_sizing_html}
    {watchlist_live_confirmation_gate_html}
    {watchlist_live_gate_scorecard_html}
    {watchlist_live_gate_ledger_html}
    {watchlist_execution_scorecard_html}
    {watchlist_execution_ledger_html}
    {watchlist_move_attribution_html}
    {watchlist_event_evidence_html}
    {watchlist_event_impact_html}
    <section>
      <h2>宽基指数预测</h2>
      {_table(latest, [("date", "日期"), ("index_name", "指数"), ("close", "收盘"), ("prob_up", "校准上涨概率"), ("raw_prob_up", "原始概率"), ("calibration_delta", "校准调整"), ("threshold", "阈值"), ("signal_label", "信号")], 10)}
      <p class="note">如果四个宽基概率集体偏低，说明系统对指数层面的进攻性并不乐观，更适合低吸和结构性布局。</p>
    </section>
    {decision_snapshot_html}
    {agent_self_review_html}
    {docs_html}
    {data_health_html}
    {market_regime_threshold_stability_html}
    {trade_gate_summary_html}
    {institution_summary_html}
    {institution_detail_html}
    {final_decisions_html}
    {prediction_confidence_html}
    {feature_importance_html}
    {signal_explanations_html}
    {industry_model_html}
    {market_context_html}
    {overnight_market_signal_html}
    {overnight_signal_scorecard_html}
    {policy_matrix_html}
    {validation_html}
    {model_health_html}
    {reliability_alerts_html}
    {calibration_html}
    {calibration_application_html}
    {calibration_method_comparison_html}
    {live_scorecard_html}
    {live_pending_html}
    {monitor_html}
    {monitor_daily_html}
    <div class="grid">
      <section>
        <h2>行业反弹候选</h2>
        {_table(industry, [("name", "行业"), ("pct_change", "涨跌幅"), ("net_inflow", "净流入"), ("model_prob_up", "行业模型概率"), ("model_signal_text", "模型信号"), ("leader", "领涨股"), ("rebound_score", "反弹分"), ("policy_theme", "政策/主题"), ("view", "判断")], 12)}
      </section>
      <section>
        <h2>概念反弹候选</h2>
        {_table(concept, [("name", "概念"), ("pct_change", "涨跌幅"), ("net_inflow", "净流入"), ("leader", "领涨股"), ("rebound_score", "反弹分"), ("policy_theme", "政策/主题"), ("view", "判断")], 12)}
      </section>
    </div>
    <div class="grid">
      <section>
        <h2>行业高位风险</h2>
        {_table(risk_industry, [("name", "行业"), ("pct_change", "涨跌幅"), ("net_inflow", "净流入"), ("model_prob_up", "行业模型概率"), ("model_signal_text", "模型信号"), ("leader", "领涨股"), ("leader_pct_change", "领涨股涨幅"), ("risk_score", "风险分"), ("risk_reason", "风险说明")], 12)}
      </section>
      <section>
        <h2>概念高位风险</h2>
        {_table(risk_concept, [("name", "概念"), ("pct_change", "涨跌幅"), ("net_inflow", "净流入"), ("leader", "领涨股"), ("leader_pct_change", "领涨股涨幅"), ("risk_score", "风险分"), ("risk_reason", "风险说明")], 12)}
      </section>
    </div>
    {report_html}
  </main>
</body>
</html>"""
    output.write_text(page, encoding="utf-8")
    return output
