from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class DataHealthSpec:
    artifact_key: str
    artifact_name: str
    filename: str
    category: str
    date_column: str | None = "date"
    min_rows: int = 1
    warn_after_days: int = 5
    stale_after_days: int = 10
    required: bool = True


DEFAULT_DATA_HEALTH_SPECS = (
    DataHealthSpec("index_panel", "宽基指数历史行情", "a_share_index_panel.csv", "原始行情", min_rows=1000),
    DataHealthSpec("index_latest", "宽基指数最新预测", "a_share_index_predictions_latest.csv", "预测结果", min_rows=4),
    DataHealthSpec("industry_latest", "行业趋势最新预测", "industry_predictions_latest.csv", "预测结果", min_rows=30),
    DataHealthSpec("watchlist_focus", "重点股票跟踪", "watchlist_stock_focus.csv", "预测结果", min_rows=4),
    DataHealthSpec("final_decisions", "最终信号决策", "final_signal_decisions.csv", "风控门禁", min_rows=5),
    DataHealthSpec(
        "session_signal_gate",
        "盘前/盘中信号口径门禁",
        "session_signal_gate.csv",
        "风控门禁",
        date_column="session_date",
        min_rows=1,
    ),
    DataHealthSpec(
        "prediction_confidence",
        "预测置信区间",
        "prediction_confidence_intervals.csv",
        "可信度评估",
        min_rows=5,
    ),
    DataHealthSpec(
        "model_feature_importance",
        "模型特征重要性",
        "model_feature_importance.csv",
        "模型解释",
        date_column=None,
        min_rows=20,
    ),
    DataHealthSpec(
        "latest_signal_explanations",
        "最新信号解释",
        "latest_signal_explanations.csv",
        "模型解释",
        min_rows=20,
    ),
    DataHealthSpec(
        "daily_decision_snapshot",
        "每日决策摘要",
        "daily_decision_snapshot.csv",
        "决策摘要",
        min_rows=10,
    ),
    DataHealthSpec(
        "agent_daily_self_review",
        "Agent 每日自审",
        "agent_daily_self_review.csv",
        "决策摘要",
        date_column="review_date",
        min_rows=6,
    ),
    DataHealthSpec(
        "watchlist_opening_execution",
        "重点股开盘执行检查",
        "watchlist_opening_execution.csv",
        "风控门禁",
        date_column="quote_time",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_position_sizing",
        "重点股风险预算仓位",
        "watchlist_position_sizing.csv",
        "风控门禁",
        date_column="quote_time",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_live_confirmation_gate",
        "Watchlist live confirmation gate",
        "watchlist_live_confirmation_gate.csv",
        "椋庢帶闂ㄧ",
        date_column="quote_time",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_live_gate_ledger",
        "Watchlist live gate outcome ledger",
        "watchlist_live_gate_ledger.csv",
        "实盘台账",
        date_column="decision_date",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_live_gate_scorecard",
        "Watchlist live gate scorecard",
        "watchlist_live_gate_scorecard.csv",
        "实盘台账",
        date_column=None,
        min_rows=1,
    ),
    DataHealthSpec(
        "watchlist_execution_intraday_review",
        "重点股当日执行反馈",
        "watchlist_execution_intraday_review.csv",
        "实盘台账",
        date_column="quote_time",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_execution_ledger",
        "重点股执行建议台账",
        "watchlist_execution_ledger.csv",
        "实盘台账",
        date_column="decision_date",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_execution_scorecard",
        "重点股执行建议评分",
        "watchlist_execution_scorecard.csv",
        "实盘台账",
        date_column=None,
        min_rows=1,
    ),
    DataHealthSpec(
        "market_context",
        "国际联动快照",
        "international_context_latest.csv",
        "宏观联动",
        min_rows=1,
    ),
    DataHealthSpec(
        "overnight_us_market_signal",
        "Overnight US market signal",
        "overnight_us_market_signal.csv",
        "????",
        date_column="context_date",
        min_rows=1,
    ),
    DataHealthSpec(
        "overnight_us_signal_ledger",
        "Overnight US signal learning ledger",
        "overnight_us_signal_ledger.csv",
        "Watchlist",
        date_column="signal_date",
        min_rows=4,
    ),
    DataHealthSpec(
        "overnight_us_signal_scorecard",
        "Overnight US signal learning scorecard",
        "overnight_us_signal_scorecard.csv",
        "Watchlist",
        date_column=None,
        min_rows=1,
    ),
    DataHealthSpec(
        "policy_international_matrix",
        "政策国际综合研判",
        "policy_international_matrix.csv",
        "宏观联动",
        date_column="as_of",
        min_rows=10,
    ),
    DataHealthSpec(
        "focus_stock_playbook",
        "重点股票操作剧本",
        "focus_stock_playbook.csv",
        "重点股票",
        date_column="as_of",
        min_rows=2,
    ),
    DataHealthSpec(
        "watchlist_profit_rank",
        "重点股盈利排序",
        "watchlist_profit_rank.csv",
        "重点股票",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_sector_confirmation",
        "Watchlist sector confirmation",
        "watchlist_sector_confirmation.csv",
        "Watchlist",
        date_column="as_of",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_reversal_setup",
        "Watchlist reversal setup",
        "watchlist_reversal_setup.csv",
        "Watchlist",
        date_column="as_of",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_morning_plan",
        "Watchlist morning plan",
        "watchlist_morning_plan.csv",
        "Watchlist",
        date_column="as_of",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_tomorrow_feedback_gate",
        "Watchlist tomorrow feedback gate",
        "watchlist_tomorrow_feedback_gate.csv",
        "Watchlist",
        date_column="gate_date",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_composite_confirmation_gate",
        "Watchlist composite confirmation gate",
        "watchlist_composite_confirmation_gate.csv",
        "Watchlist",
        date_column="gate_date",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_move_attribution",
        "重点股异动归因",
        "watchlist_move_attribution.csv",
        "重点股票",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_event_evidence",
        "重点股事件证据",
        "watchlist_event_evidence.csv",
        "重点股票",
        date_column="as_of",
        min_rows=4,
    ),
    DataHealthSpec(
        "watchlist_event_impact",
        "重点股事件影响",
        "watchlist_event_impact.csv",
        "重点股票",
        date_column="as_of",
        min_rows=4,
    ),
    DataHealthSpec(
        "sector_industry_rebound",
        "行业反弹候选",
        "sector_industry_rebound_candidates.csv",
        "板块资金",
        date_column=None,
        min_rows=5,
    ),
    DataHealthSpec(
        "sector_concept_rebound",
        "概念反弹候选",
        "sector_concept_rebound_candidates.csv",
        "板块资金",
        date_column=None,
        min_rows=5,
    ),
    DataHealthSpec(
        "sector_industry_risk",
        "行业高位风险",
        "sector_industry_high_risk.csv",
        "板块风险",
        date_column=None,
        min_rows=5,
    ),
    DataHealthSpec(
        "model_health",
        "模型健康度",
        "model_health.csv",
        "模型治理",
        date_column=None,
        min_rows=3,
    ),
    DataHealthSpec(
        "reliability_alerts",
        "预测可靠性预警",
        "prediction_reliability_alerts.csv",
        "模型治理",
        date_column=None,
        min_rows=3,
    ),
    DataHealthSpec(
        "calibration_summary",
        "概率校准摘要",
        "probability_calibration_summary.csv",
        "模型治理",
        date_column=None,
        min_rows=3,
    ),
    DataHealthSpec(
        "probability_calibration_method_comparison",
        "Probability calibration method comparison",
        "probability_calibration_method_comparison.csv",
        "????",
        date_column=None,
        min_rows=3,
    ),
    DataHealthSpec(
        "market_regime_threshold_stability",
        "Market regime threshold stability",
        "market_regime_threshold_stability.csv",
        "Market Regime",
        date_column=None,
        min_rows=3,
    ),
    DataHealthSpec(
        "live_scorecard",
        "真实运行评分卡",
        "live_prediction_scorecard.csv",
        "实盘台账",
        date_column=None,
        min_rows=3,
    ),
)


def _read_csv(path: Path) -> tuple[pd.DataFrame | None, str]:
    try:
        return pd.read_csv(path), ""
    except Exception as exc:  # pragma: no cover - defensive for corrupted local artifacts
        return None, f"{type(exc).__name__}: {exc}"


def _latest_date(frame: pd.DataFrame, column: str | None) -> pd.Timestamp | None:
    if not column or column not in frame.columns or frame.empty:
        return None
    parsed = pd.to_datetime(frame[column], errors="coerce")
    if parsed.notna().any():
        return parsed.max()
    return None


def _level_from_age(*, days: int | None, spec: DataHealthSpec) -> tuple[str, int, str, str]:
    if days is None:
        return "正常", 85, "未发现日期字段，按文件存在性和行数检查。", "可以参考，但建议结合刷新时间确认。"
    if days <= spec.warn_after_days:
        return "正常", 100, "数据新鲜度正常。", "可以正常参考。"
    if days <= spec.stale_after_days:
        return "观察", 70, f"距离最新可识别日期 {days} 天，已进入观察区间。", "建议刷新后再提高信号权重。"
    return "过期", 30, f"距离最新可识别日期 {days} 天，超过过期阈值。", "暂停把该产物作为新增交易依据，先刷新数据。"


def build_data_health_report(
    *,
    output_dir: str | Path,
    output_path: str | Path | None = None,
    specs: tuple[DataHealthSpec, ...] = DEFAULT_DATA_HEALTH_SPECS,
    as_of: datetime | None = None,
) -> pd.DataFrame:
    """Build a local data freshness and artifact integrity gate."""

    base = Path(output_dir)
    now = as_of or datetime.now()
    as_of_date = now.date()
    rows: list[dict[str, object]] = []

    for spec in specs:
        path = base / spec.filename
        exists = path.exists()
        file_modified_at = ""
        modified_age_hours: float | None = None
        row_count = 0
        latest = None
        basis = "missing"
        health_level = "缺失"
        health_score = 0
        issue = "文件缺失。"
        action = "先刷新系统，缺失产物不要参与判断。"
        read_error = ""

        if exists:
            modified_at = datetime.fromtimestamp(path.stat().st_mtime)
            file_modified_at = modified_at.strftime("%Y-%m-%d %H:%M:%S")
            modified_age_hours = round((now - modified_at).total_seconds() / 3600.0, 2)
            frame, read_error = _read_csv(path)
            if frame is None:
                health_level = "异常"
                health_score = 10
                issue = f"CSV 读取失败：{read_error}"
                action = "检查文件编码或重新生成该产物。"
            else:
                row_count = len(frame)
                latest = _latest_date(frame, spec.date_column)
                if latest is not None:
                    basis = f"date_column:{spec.date_column}"
                    days_since_latest = (as_of_date - latest.date()).days
                else:
                    basis = "file_modified_at"
                    days_since_latest = (as_of_date - modified_at.date()).days

                if row_count < spec.min_rows:
                    health_level = "异常"
                    health_score = 20
                    issue = f"行数 {row_count} 低于最低要求 {spec.min_rows}。"
                    action = "先刷新或检查上游接口返回是否完整。"
                else:
                    health_level, health_score, issue, action = _level_from_age(days=days_since_latest, spec=spec)
        else:
            days_since_latest = None

        if not spec.required and health_level in {"缺失", "异常", "过期"}:
            health_score = max(health_score, 45)
            action = "该产物为辅助项，缺失时降低相关模块权重。"

        rows.append(
            {
                "checked_at": now.strftime("%Y-%m-%d %H:%M:%S"),
                "artifact_key": spec.artifact_key,
                "artifact_name": spec.artifact_name,
                "category": spec.category,
                "filename": spec.filename,
                "exists": exists,
                "required": spec.required,
                "row_count": row_count,
                "min_rows": spec.min_rows,
                "latest_date": latest.date().isoformat() if latest is not None else "",
                "date_basis": basis,
                "days_since_latest": days_since_latest,
                "file_modified_at": file_modified_at,
                "modified_age_hours": modified_age_hours,
                "health_level": health_level,
                "health_score": health_score,
                "blocks_prediction": bool(spec.required and health_level in {"缺失", "异常", "过期"}),
                "issue": issue,
                "recommended_action": action,
            }
        )

    result = pd.DataFrame(rows).sort_values(
        by=["blocks_prediction", "health_score", "artifact_key"],
        ascending=[False, True, True],
    )
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
