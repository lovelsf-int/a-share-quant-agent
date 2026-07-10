from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from .agent_self_review import build_agent_daily_self_review
from .akshare_data import (
    DEFAULT_INDEX_SYMBOLS,
    DEFAULT_WATCHLIST_STOCKS,
    save_index_panel_csv,
    save_stock_panel_csv,
    save_ths_industry_panel_csv,
)
from .data_health import build_data_health_report
from .data_freshness_audit import build_data_freshness_audit
from .decision_snapshot import build_daily_decision_snapshot
from .dashboard import INDEX_NAMES, build_dashboard
from .decision_gate import build_final_signal_decisions
from .focus_stock_playbook import build_focus_stock_playbook
from .industry_diagnostics import build_industry_model_diagnostics
from .ledger import build_live_prediction_ledger
from .market_context import save_market_context_artifacts
from .market_regime_gate import build_market_regime_gate
from .market_regime_thresholds import build_market_regime_threshold_lookup
from .market_regime_threshold_stability import build_market_regime_threshold_stability
from .market_regime_validation import build_market_regime_validation
from .market_volume import build_market_volume_signal
from .model import MODEL_TYPES
from .model_calibration import (
    apply_probability_calibration_to_frame,
    build_probability_calibration_outputs,
    save_probability_calibration_application_summary,
)
from .probability_calibration_methods import build_probability_calibration_method_comparison
from .model_explainability import build_model_explainability
from .model_health import build_model_health
from .overnight_market_signal import build_overnight_us_market_signal
from .overnight_signal_learning import build_overnight_signal_learning
from .institution_holding import build_institution_holding_profiles, build_trade_gate_summary
from .monitor import build_validation_monitor_outputs, summarize_prediction_file, summarize_prediction_symbol_windows
from .pipeline import PerSymbolModelSelectorPipeline, PerSymbolTrendPipeline, train_pipeline
from .policy_international_matrix import build_policy_international_matrix
from .prediction_confidence import build_prediction_confidence_intervals
from .reliability_alerts import build_reliability_alerts
from .runtime_dependency_health import build_runtime_dependency_health
from .reporting import build_email_digest, build_text_report
from .sector_analysis import save_sector_snapshot
from .session_signal_gate import build_session_signal_gate
from .validation import WalkForwardOutputs, combine_walk_forward_outputs, save_walk_forward_outputs, walk_forward_validate
from .watchlist import build_watchlist_focus
from .watchlist_event_evidence import build_watchlist_event_evidence
from .watchlist_event_impact import build_watchlist_event_impact
from .watchlist_intraday import fetch_watchlist_intraday_snapshot
from .watchlist_intraday_action import build_watchlist_intraday_action
from .watchlist_morning_plan import build_watchlist_morning_plan
from .watchlist_move_attribution import build_watchlist_move_attribution
from .watchlist_opening_execution import build_watchlist_opening_execution
from .watchlist_position_sizing import build_watchlist_position_sizing
from .watchlist_composite_confirmation_gate import build_watchlist_composite_confirmation_gate
from .watchlist_live_confirmation_gate import build_watchlist_live_confirmation_gate
from .watchlist_live_gate_ledger import build_watchlist_live_gate_ledger
from .watchlist_execution_ledger import build_watchlist_execution_ledger
from .watchlist_execution_intraday_review import build_watchlist_execution_intraday_review
from .watchlist_ranker import build_watchlist_profit_rank
from .watchlist_reversal_setup import build_watchlist_reversal_setup
from .watchlist_sector_confirmation import build_watchlist_sector_confirmation
from .watchlist_tomorrow_feedback_gate import build_watchlist_tomorrow_feedback_gate


ProgressCallback = Callable[[str], None]
INDEX_BASE_MODEL_CANDIDATES = ("logistic", "hist_gb", "hist_gb_compact", "blend", "rf_balanced", "extra_trees")
INDEX_MODEL_CANDIDATES = INDEX_BASE_MODEL_CANDIDATES + ("per_symbol_auto",)
INDUSTRY_MODEL_CANDIDATES = ("logistic", "hist_gb", "blend", "grad_boost", "rf_balanced", "extra_trees")
WATCHLIST_BASE_MODEL_CANDIDATES = ("logistic", "hist_gb", "blend", "grad_boost", "rf_balanced", "extra_trees")
WATCHLIST_INCREMENTAL_MODEL_CANDIDATES = ("logistic", "hist_gb", "grad_boost")
WATCHLIST_MODEL_CANDIDATES = WATCHLIST_BASE_MODEL_CANDIDATES + ("per_symbol_auto",)
WATCHLIST_USE_MARKET_CONTEXT = True


@dataclass
class RefreshResult:
    output_dir: Path
    dashboard_path: Path
    report_path: Path
    package_path: Path
    manifest_path: Path
    index_summary: pd.DataFrame
    watchlist_focus: pd.DataFrame
    monitor_summary: pd.DataFrame
    market_regime_validation: pd.DataFrame
    market_regime_daily: pd.DataFrame
    market_regime_trade_gate: pd.DataFrame
    market_regime_threshold_delta_lookup: pd.DataFrame
    market_regime_threshold_stability: pd.DataFrame
    probability_calibration_method_comparison: pd.DataFrame
    live_scorecard: pd.DataFrame
    industry_diagnostics: pd.DataFrame
    industry_diagnostics_state: dict[str, object]
    market_volume_signal: pd.DataFrame
    market_volume_state: dict[str, object]
    runtime_dependency_health: pd.DataFrame
    runtime_dependency_state: dict[str, object]
    agent_daily_self_review: pd.DataFrame
    session_signal_gate: pd.DataFrame
    watchlist_opening_execution: pd.DataFrame
    watchlist_position_sizing: pd.DataFrame
    watchlist_execution_ledger: pd.DataFrame
    watchlist_execution_scorecard: pd.DataFrame
    watchlist_execution_intraday_review: pd.DataFrame
    watchlist_tomorrow_feedback_gate: pd.DataFrame
    watchlist_composite_confirmation_gate: pd.DataFrame
    overnight_us_signal_ledger: pd.DataFrame
    overnight_us_signal_scorecard: pd.DataFrame
    watchlist_live_confirmation_gate: pd.DataFrame
    watchlist_live_gate_ledger: pd.DataFrame
    watchlist_live_gate_scorecard: pd.DataFrame


def _parse_stock_specs(items: Iterable[str] | None) -> dict[str, str]:
    if not items:
        return dict(DEFAULT_WATCHLIST_STOCKS)

    parsed: dict[str, str] = {}
    for item in items:
        if ":" in item:
            symbol, name = item.split(":", 1)
        elif "=" in item:
            symbol, name = item.split("=", 1)
        else:
            symbol, name = item, item
        parsed[symbol.strip()] = name.strip()
    return parsed


def _notify(progress_callback: ProgressCallback | None, message: str) -> None:
    if progress_callback is not None:
        progress_callback(message)


def _mean_metric(summary: pd.DataFrame, metric: str, default: float = float("nan")) -> float:
    if summary.empty or metric not in summary.columns:
        return default
    rows = summary.loc[summary["stat"] == "mean"]
    if rows.empty:
        return default
    value = rows.iloc[0].get(metric, default)
    return float(value) if pd.notna(value) else default


def _selected_threshold(summary: pd.DataFrame, default: float) -> float:
    if summary.empty or "selected_threshold_median" not in summary.columns:
        return default
    rows = summary.loc[summary["stat"] == "mean"]
    if rows.empty:
        rows = summary.head(1)
    value = rows.iloc[0].get("selected_threshold_median", default)
    return float(value) if pd.notna(value) else default


def _model_score(summary: pd.DataFrame) -> tuple[float, float, float, float, float]:
    return (
        _mean_metric(summary, "auc", 0.0),
        -_mean_metric(summary, "brier_score", 1.0),
        _mean_metric(summary, "balanced_accuracy", 0.0),
        _mean_metric(summary, "strategy_sharpe", -999.0),
        _mean_metric(summary, "accuracy", 0.0),
    )


def _window_metric(
    summary: pd.DataFrame,
    *,
    window: str,
    metric: str,
    default: float = float("nan"),
) -> float:
    if summary.empty or "window" not in summary.columns or metric not in summary.columns:
        return default
    rows = summary.loc[summary["window"] == window]
    if rows.empty:
        return default
    value = rows.iloc[0].get(metric, default)
    return float(value) if pd.notna(value) else default


def _monitor_model_score(summary: pd.DataFrame) -> tuple[float, float, float, float, float, float, float]:
    recent_20d_ba = _window_metric(summary, window="recent_20d", metric="balanced_accuracy", default=-1.0)
    recent_60d_ba = _window_metric(summary, window="recent_60d", metric="balanced_accuracy", default=-1.0)
    recent_60d_accuracy = _window_metric(summary, window="recent_60d", metric="accuracy", default=-1.0)
    recent_60d_auc = _window_metric(summary, window="recent_60d", metric="auc", default=-1.0)
    recent_20d_accuracy = _window_metric(summary, window="recent_20d", metric="accuracy", default=-1.0)
    overall_ba = _window_metric(summary, window="overall", metric="balanced_accuracy", default=-1.0)
    clears_recent_random = 1.0 if recent_20d_ba >= 0.5 else 0.0
    return (
        clears_recent_random,
        recent_20d_ba,
        recent_60d_ba,
        recent_60d_accuracy,
        recent_60d_auc,
        recent_20d_accuracy,
        overall_ba,
    )



def _threshold_window_metrics(data: pd.DataFrame, threshold: float) -> dict[str, float | int]:
    if data.empty:
        return {
            "signals": 0,
            "coverage": float("nan"),
            "hit_rate": float("nan"),
            "total_return": float("nan"),
            "sharpe": float("nan"),
            "balanced_accuracy": float("nan"),
        }
    signal = data["prob_up"] >= threshold
    target = data["target"] == 1
    signals = int(signal.sum())
    coverage = float(signals / len(data)) if len(data) else float("nan")
    tp = int((signal & target).sum())
    tn = int((~signal & ~target).sum())
    fp = int((signal & ~target).sum())
    fn = int((~signal & target).sum())
    tpr = tp / (tp + fn) if (tp + fn) else float("nan")
    tnr = tn / (tn + fp) if (tn + fp) else float("nan")
    if pd.notna(tpr) and pd.notna(tnr):
        balanced_accuracy = float((tpr + tnr) / 2.0)
    else:
        balanced_accuracy = float("nan")
    if signals == 0:
        return {
            "signals": 0,
            "coverage": coverage,
            "hit_rate": float("nan"),
            "total_return": 0.0,
            "sharpe": float("nan"),
            "balanced_accuracy": balanced_accuracy,
        }
    selected = data.loc[signal].copy()
    returns = pd.to_numeric(selected["future_return"], errors="coerce").dropna()
    total_return = float(returns.sum()) if not returns.empty else float("nan")
    std = float(returns.std(ddof=0)) if len(returns) > 1 else 0.0
    sharpe = float((returns.mean() / std) * (252 ** 0.5)) if std > 0 else float("nan")
    hit_rate = float(pd.to_numeric(selected["target"], errors="coerce").eq(1).mean())
    return {
        "signals": signals,
        "coverage": coverage,
        "hit_rate": hit_rate,
        "total_return": total_return,
        "sharpe": sharpe,
        "balanced_accuracy": balanced_accuracy,
    }


def _select_operating_threshold_from_validation(
    prediction_path: Path,
    *,
    default_threshold: float,
    output_path: Path,
    module_key: str,
    module_name: str,
    model_type: str,
    min_recent20_signals: int = 80,
    min_recent60_signals: int = 180,
    max_recent20_coverage: float = 0.18,
    min_hit_rate: float = 0.55,
) -> tuple[float, dict[str, object]]:
    if not prediction_path.exists():
        return default_threshold, {
            "threshold_policy": "default_missing_predictions",
            "selected_threshold": default_threshold,
            "reason": "validation prediction file is missing",
        }
    data = pd.read_csv(prediction_path)
    required = {"date", "prob_up", "target", "future_return"}
    if data.empty or not required.issubset(data.columns):
        return default_threshold, {
            "threshold_policy": "default_missing_columns",
            "selected_threshold": default_threshold,
            "reason": "validation predictions are empty or missing required columns",
        }
    data = data.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["prob_up"] = pd.to_numeric(data["prob_up"], errors="coerce")
    data["target"] = pd.to_numeric(data["target"], errors="coerce")
    data["future_return"] = pd.to_numeric(data["future_return"], errors="coerce")
    data = data.dropna(subset=["date", "prob_up", "target", "future_return"])
    if data.empty:
        return default_threshold, {
            "threshold_policy": "default_no_valid_rows",
            "selected_threshold": default_threshold,
            "reason": "validation predictions have no valid rows",
        }
    unique_dates = sorted(data["date"].dropna().unique())
    windows = {
        "recent20": data.loc[data["date"].isin(unique_dates[-20:])],
        "recent60": data.loc[data["date"].isin(unique_dates[-60:])],
        "overall": data,
    }
    rows: list[dict[str, object]] = []
    for step in range(50, 81):
        threshold = round(step / 100.0, 2)
        row: dict[str, object] = {
            "module_key": module_key,
            "module_name": module_name,
            "model_type": model_type,
            "threshold": threshold,
            "default_threshold": float(default_threshold),
        }
        for window_name, window_data in windows.items():
            metrics = _threshold_window_metrics(window_data, threshold)
            for metric_name, value in metrics.items():
                row[f"{window_name}_{metric_name}"] = value
        eligible = (
            threshold >= float(default_threshold)
            and int(row.get("recent20_signals", 0) or 0) >= min_recent20_signals
            and int(row.get("recent60_signals", 0) or 0) >= min_recent60_signals
            and pd.notna(row.get("recent20_coverage"))
            and float(row.get("recent20_coverage")) <= max_recent20_coverage
            and pd.notna(row.get("recent20_hit_rate"))
            and float(row.get("recent20_hit_rate")) >= min_hit_rate
            and pd.notna(row.get("recent60_hit_rate"))
            and float(row.get("recent60_hit_rate")) >= min_hit_rate
            and pd.notna(row.get("recent20_total_return"))
            and float(row.get("recent20_total_return")) > 0
            and pd.notna(row.get("recent60_total_return"))
            and float(row.get("recent60_total_return")) > 0
        )
        recent20_sharpe = float(row.get("recent20_sharpe")) if pd.notna(row.get("recent20_sharpe")) else -99.0
        recent60_sharpe = float(row.get("recent60_sharpe")) if pd.notna(row.get("recent60_sharpe")) else -99.0
        recent20_hit = float(row.get("recent20_hit_rate")) if pd.notna(row.get("recent20_hit_rate")) else 0.0
        recent60_hit = float(row.get("recent60_hit_rate")) if pd.notna(row.get("recent60_hit_rate")) else 0.0
        recent20_ba = float(row.get("recent20_balanced_accuracy")) if pd.notna(row.get("recent20_balanced_accuracy")) else 0.0
        recent60_ba = float(row.get("recent60_balanced_accuracy")) if pd.notna(row.get("recent60_balanced_accuracy")) else 0.0
        row["eligible"] = bool(eligible)
        row["selection_score"] = (
            1.5 * recent20_sharpe
            + 0.8 * recent60_sharpe
            + 6.0 * recent20_hit
            + 3.0 * recent60_hit
            + 4.0 * recent20_ba
            + 2.0 * recent60_ba
        ) if eligible else float("nan")
        rows.append(row)
    audit = pd.DataFrame(rows)
    selected_threshold = float(default_threshold)
    policy = "default_validation_threshold"
    reason = "no eligible high-confidence threshold beat the validation threshold policy"
    if not audit.empty:
        eligible_rows = audit.loc[audit["eligible"] == True].copy()
        if not eligible_rows.empty:
            selected = eligible_rows.sort_values(
                ["selection_score", "recent20_total_return", "recent60_total_return", "threshold"],
                ascending=[False, False, False, False],
            ).iloc[0]
            selected_threshold = float(selected["threshold"])
            policy = "high_confidence_recent_return"
            reason = "selected by recent20/recent60 positive return, hit-rate, and coverage guard"
        audit["selected"] = audit["threshold"].eq(selected_threshold)
        audit["threshold_policy"] = policy
        audit["selection_reason"] = reason
        output_path.parent.mkdir(parents=True, exist_ok=True)
        audit.to_csv(output_path, index=False, encoding="utf-8-sig")
    return selected_threshold, {
        "threshold_policy": policy,
        "selected_threshold": selected_threshold,
        "default_threshold": float(default_threshold),
        "reason": reason,
        "audit_path": str(output_path),
    }


def _apply_operating_threshold_to_validation_predictions(
    prediction_path: Path,
    *,
    threshold: float,
    policy: str,
) -> None:
    if not prediction_path.exists():
        return
    predictions = pd.read_csv(prediction_path)
    if predictions.empty or "prob_up" not in predictions.columns:
        return
    if "threshold" in predictions.columns and "validation_threshold_before_policy" not in predictions.columns:
        predictions["validation_threshold_before_policy"] = predictions["threshold"]
    predictions["threshold"] = float(threshold)
    predictions["threshold_policy"] = policy
    predictions["signal"] = (pd.to_numeric(predictions["prob_up"], errors="coerce") >= float(threshold)).astype(int)
    predictions.to_csv(prediction_path, index=False, encoding="utf-8-sig")
def _validation_dir(output: Path, prefix: str, model_type: str) -> Path:
    normalized_model = "histgb" if model_type == "hist_gb" else model_type
    return output / f"{prefix}_{normalized_model}_validation"


def _select_model_type(
    summaries: dict[str, pd.DataFrame],
    *,
    default: str = "logistic",
    monitor_summaries: dict[str, pd.DataFrame] | None = None,
) -> str:
    if monitor_summaries:
        available_monitor = {model_type: summary for model_type, summary in monitor_summaries.items() if not summary.empty}
        if available_monitor:
            return max(available_monitor, key=lambda model_type: _monitor_model_score(available_monitor[model_type]))

    available = {model_type: summary for model_type, summary in summaries.items() if not summary.empty}
    if not available:
        return default
    return max(available, key=lambda model_type: _model_score(available[model_type]))


def _load_validation_config(
    output: Path,
    *,
    prefix: str,
    module_name: str,
    default_model: str,
    default_threshold: float,
    model_types: Iterable[str] = MODEL_TYPES,
    name_map: dict[str, str] | None = None,
    use_market_context: bool = False,
) -> tuple[str, float, Path, pd.DataFrame]:
    summaries: dict[str, pd.DataFrame] = {}
    monitor_summaries: dict[str, pd.DataFrame] = {}
    paths: dict[str, Path] = {}
    prediction_paths: dict[str, Path] = {}
    for model_type in model_types:
        summary_path = _validation_dir(output, prefix, model_type) / "walk_forward_summary.csv"
        prediction_path = _validation_dir(output, prefix, model_type) / "walk_forward_predictions.csv"
        paths[model_type] = summary_path
        prediction_paths[model_type] = prediction_path
        summaries[model_type] = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()
        monitor_summaries[model_type] = summarize_prediction_file(
            prediction_path,
            module_key=prefix,
            module_name=module_name,
            model_type=model_type,
            name_map=name_map,
        )

    selected_model = _select_model_type(summaries, default=default_model, monitor_summaries=monitor_summaries)
    selected_summary = summaries.get(selected_model, pd.DataFrame())
    selected_path = paths.get(selected_model, _validation_dir(output, prefix, default_model) / "walk_forward_summary.csv")
    score_rows: list[dict[str, object]] = []
    for model_type in model_types:
        summary = summaries.get(model_type, pd.DataFrame())
        monitor_summary = monitor_summaries.get(model_type, pd.DataFrame())
        score_rows.append(
            {
                "module_key": prefix,
                "module_name": module_name,
                "model_type": model_type,
                "use_market_context": bool(use_market_context),
                "selected": model_type == selected_model,
                "selected_threshold": _selected_threshold(summary, default_threshold),
                "recent_60d_balanced_accuracy": _window_metric(monitor_summary, window="recent_60d", metric="balanced_accuracy"),
                "recent_60d_accuracy": _window_metric(monitor_summary, window="recent_60d", metric="accuracy"),
                "recent_60d_auc": _window_metric(monitor_summary, window="recent_60d", metric="auc"),
                "recent_20d_balanced_accuracy": _window_metric(monitor_summary, window="recent_20d", metric="balanced_accuracy"),
                "recent_20d_accuracy": _window_metric(monitor_summary, window="recent_20d", metric="accuracy"),
                "overall_accuracy": _window_metric(monitor_summary, window="overall", metric="accuracy"),
                "overall_balanced_accuracy": _window_metric(monitor_summary, window="overall", metric="balanced_accuracy"),
                "overall_auc": _window_metric(monitor_summary, window="overall", metric="auc"),
                "overall_signal_sharpe": _window_metric(monitor_summary, window="overall", metric="signal_sharpe"),
                "overall_signal_total_return": _window_metric(monitor_summary, window="overall", metric="signal_total_return"),
                "summary_mean_accuracy_at_0_5": _mean_metric(summary, "accuracy"),
                "summary_mean_auc_at_0_5": _mean_metric(summary, "auc"),
                "summary_mean_sharpe": _mean_metric(summary, "strategy_sharpe"),
                "summary_path": str(paths.get(model_type, "")),
                "predictions_path": str(prediction_paths.get(model_type, "")),
            }
        )
    scorecard = pd.DataFrame(score_rows)
    if not scorecard.empty:
        scorecard = scorecard.sort_values(
            [
                "recent_60d_balanced_accuracy",
                "recent_60d_accuracy",
                "recent_20d_balanced_accuracy",
                "recent_60d_auc",
                "recent_20d_accuracy",
                "overall_balanced_accuracy",
            ],
            ascending=[False, False, False, False, False, False],
        ).reset_index(drop=True)
    return selected_model, _selected_threshold(selected_summary, default_threshold), selected_path, scorecard


def _load_watchlist_validation_config(output: Path, stock_map: dict[str, str]) -> tuple[str, float, Path, pd.DataFrame]:
    return _load_validation_config(
        output,
        prefix="watchlist",
        module_name="重点股票",
        default_model="logistic",
        default_threshold=0.5,
        name_map=stock_map,
        model_types=WATCHLIST_MODEL_CANDIDATES,
        use_market_context=WATCHLIST_USE_MARKET_CONTEXT,
    )


def _watchlist_symbol_model_selection_path(output: Path) -> Path:
    return output / "watchlist_symbol_model_selection.csv"


def _load_watchlist_symbol_model_selection(output: Path) -> pd.DataFrame:
    path = _watchlist_symbol_model_selection_path(output)
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_csv(path)
    if "symbol" in data.columns:
        data["symbol"] = data["symbol"].astype(str).str.zfill(6)
    return data


def _missing_watchlist_symbol_selections(output: Path, stock_map: dict[str, str]) -> list[str]:
    selection = _load_watchlist_symbol_model_selection(output)
    required = {str(symbol).zfill(6) for symbol in stock_map}
    if selection.empty or "symbol" not in selection.columns:
        return sorted(required)
    selected = set(selection["symbol"].astype(str).str.zfill(6))
    for required_col in ("selected_model", "selected_threshold"):
        if required_col not in selection.columns:
            return sorted(required)
        valid = selection.loc[selection[required_col].notna() & selection[required_col].astype(str).str.strip().ne(""), "symbol"]
        selected &= set(valid.astype(str).str.zfill(6))
    return sorted(required - selected)

def _build_per_symbol_auto_outputs_from_predictions(
    predictions: pd.DataFrame,
    *,
    reference_folds_path: Path,
    recency_weight_halflife_days: float | None = None,
    recency_weight_min: float = 0.05,
) -> WalkForwardOutputs:
    combined_predictions = predictions.copy()
    if combined_predictions.empty:
        return WalkForwardOutputs(
            folds=pd.DataFrame(),
            predictions=combined_predictions,
            summary=pd.DataFrame(),
            threshold_calibration=pd.DataFrame(),
            best_threshold=0.5,
        )

    combined_predictions["symbol"] = combined_predictions["symbol"].astype(str).str.zfill(6)
    combined_predictions["date"] = pd.to_datetime(combined_predictions["date"], format="mixed", errors="coerce").dt.date.astype(str)
    combined_predictions = combined_predictions.sort_values(["date", "symbol"]).reset_index(drop=True)
    reference_folds = pd.read_csv(reference_folds_path) if reference_folds_path.exists() else pd.DataFrame()
    fold_rows: list[dict[str, object]] = []
    calibration_rows: list[dict[str, object]] = []
    for fold, fold_frame in combined_predictions.groupby("fold", sort=True):
        y_true = fold_frame["target"].to_numpy(dtype=int)
        signal = fold_frame["signal"].to_numpy(dtype=int)
        prob = fold_frame["prob_up"].to_numpy(dtype=float)
        accuracy = float((signal == y_true).mean()) if len(fold_frame) else float("nan")
        positives = y_true == 1
        negatives = y_true == 0
        tp = int(((signal == 1) & positives).sum())
        tn = int(((signal == 0) & negatives).sum())
        fp = int(((signal == 1) & negatives).sum())
        fn = int(((signal == 0) & positives).sum())
        precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
        balanced_accuracy = 0.5 * (recall + specificity)
        f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) else 0.0
        brier_score = float(((prob - y_true) ** 2).mean()) if len(fold_frame) else float("nan")
        auc = float("nan")
        if len(pd.unique(y_true)) > 1:
            order = pd.Series(prob).rank(method="average").to_numpy(dtype=float)
            pos = int(positives.sum())
            neg = int(negatives.sum())
            if pos and neg:
                auc = float((order[positives].sum() - pos * (pos + 1) / 2.0) / (pos * neg))

        fold_work = fold_frame.sort_values(["symbol", "date"]).copy()
        fold_work["_position"] = fold_work["signal"].astype(float)
        fold_work["_turnover"] = fold_work.groupby("symbol")["_position"].diff().abs().fillna(fold_work["_position"].abs())
        fold_work["_net_return"] = fold_work["_position"] * fold_work["future_return"].astype(float) - fold_work["_turnover"] * 0.0002
        daily_return = fold_work.groupby("date")["_net_return"].mean().to_numpy(dtype=float)
        equity = (1.0 + pd.Series(daily_return)).cumprod()
        running_max = equity.cummax()
        drawdown = equity / running_max - 1.0
        total_return = float(equity.iloc[-1] - 1.0) if len(equity) else 0.0
        annualized_return = float((1.0 + total_return) ** (252.0 / max(len(daily_return), 1)) - 1.0) if total_return > -1.0 else -1.0
        annualized_volatility = float(pd.Series(daily_return).std(ddof=0) * (252.0 ** 0.5)) if len(daily_return) else float("nan")
        sharpe = float(pd.Series(daily_return).mean() / pd.Series(daily_return).std(ddof=0) * (252.0 ** 0.5)) if len(daily_return) and pd.Series(daily_return).std(ddof=0) else float("nan")
        strategy_hit_rate = float(fold_work.loc[fold_work["signal"] == 1, "target"].mean()) if (fold_work["signal"] == 1).any() else float("nan")
        strategy_coverage = float(fold_work["_position"].mean()) if len(fold_work) else float("nan")
        reference_row = reference_folds.loc[reference_folds["fold"] == fold].head(1) if "fold" in reference_folds.columns else pd.DataFrame()
        fold_rows.append(
            {
                "fold": int(fold),
                "model_type": "per_symbol_auto",
                "recency_weight_halflife_days": recency_weight_halflife_days,
                "recency_weight_min": recency_weight_min,
                "train_start": reference_row.iloc[0]["train_start"] if not reference_row.empty and "train_start" in reference_row.columns else "",
                "train_end": reference_row.iloc[0]["train_end"] if not reference_row.empty and "train_end" in reference_row.columns else "",
                "test_start": pd.Timestamp(pd.to_datetime(fold_work["date"]).min()).date().isoformat(),
                "test_end": pd.Timestamp(pd.to_datetime(fold_work["date"]).max()).date().isoformat(),
                "threshold": float(pd.to_numeric(fold_work["threshold"], errors="coerce").median()),
                "n_train": int(reference_row.iloc[0]["n_train"]) if not reference_row.empty and "n_train" in reference_row.columns and pd.notna(reference_row.iloc[0]["n_train"]) else 0,
                "n_test": int(len(fold_work)),
                "accuracy": accuracy,
                "balanced_accuracy": balanced_accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "brier_score": brier_score,
                "auc": auc,
                "strategy_total_return": total_return,
                "strategy_annualized_return": annualized_return,
                "strategy_annualized_volatility": annualized_volatility,
                "strategy_sharpe": sharpe,
                "strategy_max_drawdown": float(drawdown.min()) if len(drawdown) else float("nan"),
                "strategy_hit_rate": strategy_hit_rate,
                "strategy_coverage": strategy_coverage,
            }
        )
        calibration_rows.append(
            {
                "fold": int(fold),
                "threshold": float(pd.to_numeric(fold_work["threshold"], errors="coerce").median()),
                "selected_model": "per_symbol_auto",
                "validation_sharpe": sharpe,
                "validation_total_return": total_return,
                "validation_coverage": strategy_coverage,
                "validation_accuracy": accuracy,
                "validation_auc": auc,
            }
        )

    combined_folds = pd.DataFrame(fold_rows)
    combined_summary = pd.DataFrame()
    if not combined_folds.empty:
        metric_cols = [
            "accuracy",
            "balanced_accuracy",
            "brier_score",
            "auc",
            "strategy_total_return",
            "strategy_annualized_return",
            "strategy_sharpe",
            "strategy_max_drawdown",
            "strategy_coverage",
        ]
        combined_summary = combined_folds[metric_cols].agg(["mean", "median", "min", "max"]).reset_index().rename(columns={"index": "stat"})
        combined_summary.insert(1, "folds", len(combined_folds))
        combined_summary["selected_threshold_median"] = float(pd.to_numeric(combined_predictions["threshold"], errors="coerce").median())
    combined_calibration = pd.DataFrame(calibration_rows)
    return WalkForwardOutputs(
        folds=combined_folds,
        predictions=combined_predictions,
        summary=combined_summary,
        threshold_calibration=combined_calibration,
        best_threshold=float(pd.to_numeric(combined_predictions["threshold"], errors="coerce").median()),
    )


def _run_watchlist_per_symbol_validation(
    stock_panel: pd.DataFrame,
    *,
    output: Path,
    stock_map: dict[str, str],
    market_context: pd.DataFrame | None = None,
    recency_weight_halflife_days: float | None = None,
    recency_weight_min: float = 0.05,
    symbols: Iterable[str] | None = None,
    merge_existing: bool = False,
    candidate_models: Iterable[str] = WATCHLIST_BASE_MODEL_CANDIDATES,
) -> tuple[Path, pd.DataFrame]:
    validation_dir = _validation_dir(output, "watchlist", "per_symbol_auto")
    outputs_by_symbol: dict[str, object] = {}
    selection_rows: list[dict[str, object]] = []

    panel = stock_panel.copy()
    panel["symbol"] = panel["symbol"].astype(str).str.zfill(6)
    target_symbols = {str(symbol).zfill(6) for symbol in symbols} if symbols is not None else {str(symbol).zfill(6) for symbol in stock_map}

    for symbol, stock_name in stock_map.items():
        symbol_key = str(symbol).zfill(6)
        if symbol_key not in target_symbols:
            continue
        subset = panel.loc[panel["symbol"] == symbol_key].copy()
        if subset.empty:
            continue

        best_model = ""
        best_outputs = None
        best_score = (-1.0, -1.0, -1.0, -999.0, -1.0)
        for candidate_model in candidate_models:
            outputs = walk_forward_validate(
                subset,
                model_type=candidate_model,
                use_market_context=WATCHLIST_USE_MARKET_CONTEXT,
                market_context=market_context,
                recency_weight_halflife_days=recency_weight_halflife_days,
                recency_weight_min=recency_weight_min,
            )
            score = _model_score(outputs.summary) if not outputs.summary.empty else (-1.0, -1.0, -1.0, -999.0, -1.0)
            selection_rows.append(
                {
                    "symbol": symbol_key,
                    "stock_name": stock_name,
                    "candidate_model": candidate_model,
                    "selected_threshold": float(outputs.best_threshold),
                    "accuracy": _mean_metric(outputs.summary, "accuracy"),
                    "balanced_accuracy": _mean_metric(outputs.summary, "balanced_accuracy"),
                    "auc": _mean_metric(outputs.summary, "auc"),
                    "brier_score": _mean_metric(outputs.summary, "brier_score"),
                    "strategy_sharpe": _mean_metric(outputs.summary, "strategy_sharpe"),
                    "strategy_total_return": _mean_metric(outputs.summary, "strategy_total_return"),
                    "strategy_coverage": _mean_metric(outputs.summary, "strategy_coverage"),
                }
            )
            if best_outputs is None or score > best_score:
                best_model = candidate_model
                best_outputs = outputs
                best_score = score

        if best_outputs is None:
            continue

        if not best_outputs.folds.empty:
            best_outputs.folds = best_outputs.folds.copy()
            best_outputs.folds["selected_model"] = best_model
        if not best_outputs.predictions.empty:
            best_outputs.predictions = best_outputs.predictions.copy()
            best_outputs.predictions["selected_model"] = best_model
        if not best_outputs.threshold_calibration.empty:
            best_outputs.threshold_calibration = best_outputs.threshold_calibration.copy()
            best_outputs.threshold_calibration["selected_model"] = best_model
        outputs_by_symbol[symbol_key] = best_outputs

    selection = pd.DataFrame(selection_rows)
    if not selection.empty:
        best_pairs = selection.sort_values(
            ["symbol", "balanced_accuracy", "accuracy", "auc", "strategy_sharpe"],
            ascending=[True, False, False, False, False],
        ).groupby("symbol", as_index=False).head(1).copy()
        best_pairs = best_pairs.rename(columns={"candidate_model": "selected_model"})
    else:
        best_pairs = pd.DataFrame()

    if merge_existing:
        existing_best_path = validation_dir / "symbol_model_selection.csv"
        existing_probe_path = validation_dir / "symbol_model_probe.csv"
        if existing_best_path.exists():
            existing_best = pd.read_csv(existing_best_path, dtype={"symbol": str})
            if "symbol" in existing_best.columns:
                existing_best["symbol"] = existing_best["symbol"].astype(str).str.zfill(6)
                existing_best = existing_best.loc[~existing_best["symbol"].isin(target_symbols)]
                best_pairs = pd.concat([existing_best, best_pairs], ignore_index=True) if not best_pairs.empty else existing_best
        if existing_probe_path.exists():
            existing_probe = pd.read_csv(existing_probe_path, dtype={"symbol": str})
            if "symbol" in existing_probe.columns:
                existing_probe["symbol"] = existing_probe["symbol"].astype(str).str.zfill(6)
                existing_probe = existing_probe.loc[~existing_probe["symbol"].isin(target_symbols)]
                selection = pd.concat([existing_probe, selection], ignore_index=True) if not selection.empty else existing_probe

    selected_frames: list[pd.DataFrame] = []
    existing_predictions_path = validation_dir / "walk_forward_predictions.csv"
    if merge_existing and existing_predictions_path.exists():
        existing_predictions = pd.read_csv(existing_predictions_path, dtype={"symbol": str})
        if "symbol" in existing_predictions.columns:
            existing_predictions["symbol"] = existing_predictions["symbol"].astype(str).str.zfill(6)
            existing_predictions = existing_predictions.loc[~existing_predictions["symbol"].isin(target_symbols)]
            if not existing_predictions.empty:
                selected_frames.append(existing_predictions)
    for symbol_key, best_outputs in outputs_by_symbol.items():
        if not best_outputs.predictions.empty:
            selected_frames.append(best_outputs.predictions.copy())
    if selected_frames:
        combined_predictions = pd.concat(selected_frames, ignore_index=True)
        combined_outputs = _build_per_symbol_auto_outputs_from_predictions(
            combined_predictions,
            reference_folds_path=_validation_dir(output, "watchlist", "hist_gb") / "walk_forward_folds.csv",
            recency_weight_halflife_days=recency_weight_halflife_days,
            recency_weight_min=recency_weight_min,
        )
        save_walk_forward_outputs(combined_outputs, validation_dir)

    if not best_pairs.empty:
        best_pairs = best_pairs.sort_values("symbol").reset_index(drop=True)
    if not selection.empty:
        selection = selection.sort_values(["symbol", "candidate_model"]).reset_index(drop=True)
    best_pairs.to_csv(validation_dir / "symbol_model_selection.csv", index=False, encoding="utf-8-sig")
    best_pairs.to_csv(_watchlist_symbol_model_selection_path(output), index=False, encoding="utf-8-sig")
    selection.to_csv(validation_dir / "symbol_model_probe.csv", index=False, encoding="utf-8-sig")
    return validation_dir, best_pairs


def _index_symbol_model_selection_path(output: Path) -> Path:
    return output / "index_symbol_model_selection.csv"


def _load_index_symbol_model_selection(output: Path) -> pd.DataFrame:
    path = _index_symbol_model_selection_path(output)
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_csv(path)
    if "symbol" in data.columns:
        data["symbol"] = data["symbol"].astype(str)
    return data


def _run_index_per_symbol_validation(
    index_panel: pd.DataFrame,
    *,
    output: Path,
    recency_weight_halflife_days: float | None = None,
    recency_weight_min: float = 0.05,
) -> tuple[Path, pd.DataFrame]:
    validation_dir = _validation_dir(output, "index", "per_symbol_auto")
    prediction_frames: dict[str, pd.DataFrame] = {}
    symbol_window_frames: list[pd.DataFrame] = []

    for candidate_model in INDEX_BASE_MODEL_CANDIDATES:
        prediction_path = _validation_dir(output, "index", candidate_model) / "walk_forward_predictions.csv"
        if not prediction_path.exists():
            continue
        raw = pd.read_csv(prediction_path)
        prediction_frames[candidate_model] = raw
        symbol_windows = summarize_prediction_symbol_windows(
            raw,
            module_key="index",
            module_name="宽基指数",
            model_type=candidate_model,
            name_map=INDEX_NAMES,
        )
        if not symbol_windows.empty:
            symbol_window_frames.append(symbol_windows)

    probe = pd.concat(symbol_window_frames, ignore_index=True) if symbol_window_frames else pd.DataFrame()
    score_rows: list[dict[str, object]] = []
    if not probe.empty:
        for (symbol, entity_name, model_type), group in probe.groupby(["symbol", "entity_name", "model_type"], sort=True):
            selected_threshold = float("nan")
            prediction_frame = prediction_frames.get(model_type)
            if prediction_frame is not None:
                symbol_thresholds = prediction_frame.loc[prediction_frame["symbol"].astype(str) == symbol, "threshold"]
                if not symbol_thresholds.empty:
                    selected_threshold = float(symbol_thresholds.median())
            score_rows.append(
                {
                    "symbol": symbol,
                    "entity_name": entity_name,
                    "model_type": model_type,
                    "selected_threshold": selected_threshold,
                    "recent_60d_balanced_accuracy": _window_metric(group, window="recent_60d", metric="balanced_accuracy", default=-1.0),
                    "recent_60d_accuracy": _window_metric(group, window="recent_60d", metric="accuracy", default=-1.0),
                    "recent_20d_balanced_accuracy": _window_metric(group, window="recent_20d", metric="balanced_accuracy", default=-1.0),
                    "recent_60d_auc": _window_metric(group, window="recent_60d", metric="auc", default=-1.0),
                    "recent_20d_accuracy": _window_metric(group, window="recent_20d", metric="accuracy", default=-1.0),
                    "overall_balanced_accuracy": _window_metric(group, window="overall", metric="balanced_accuracy", default=-1.0),
                    "overall_accuracy": _window_metric(group, window="overall", metric="accuracy", default=-1.0),
                    "overall_auc": _window_metric(group, window="overall", metric="auc", default=-1.0),
                    "overall_signal_sharpe": _window_metric(group, window="overall", metric="signal_sharpe", default=-1.0),
                    "overall_signal_total_return": _window_metric(group, window="overall", metric="signal_total_return", default=-1.0),
                }
            )
    scorecard = pd.DataFrame(score_rows)
    if scorecard.empty:
        selection = pd.DataFrame()
    else:
        scorecard = scorecard.sort_values(
            [
                "symbol",
                "recent_60d_balanced_accuracy",
                "recent_60d_accuracy",
                "recent_20d_balanced_accuracy",
                "recent_60d_auc",
                "recent_20d_accuracy",
                "overall_balanced_accuracy",
            ],
            ascending=[True, False, False, False, False, False, False],
        ).reset_index(drop=True)
        selection = scorecard.groupby("symbol", as_index=False).head(1).copy()

    combined_predictions = pd.DataFrame()
    combined_folds = pd.DataFrame()
    combined_summary = pd.DataFrame()
    combined_calibration = pd.DataFrame()
    if not selection.empty:
        selected_frames: list[pd.DataFrame] = []
        for row in selection.to_dict(orient="records"):
            model_type = str(row["model_type"])
            symbol = str(row["symbol"])
            raw = prediction_frames.get(model_type)
            if raw is None:
                continue
            symbol_frame = raw.loc[raw["symbol"].astype(str) == symbol].copy()
            if symbol_frame.empty:
                continue
            symbol_frame["selected_model"] = model_type
            selected_frames.append(symbol_frame)

        if selected_frames:
            combined_predictions = pd.concat(selected_frames, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)

            reference_folds_path = _validation_dir(output, "index", "hist_gb") / "walk_forward_folds.csv"
            reference_folds = pd.read_csv(reference_folds_path) if reference_folds_path.exists() else pd.DataFrame()
            fold_rows: list[dict[str, object]] = []
            calibration_rows: list[dict[str, object]] = []
            for fold, fold_frame in combined_predictions.groupby("fold", sort=True):
                y_true = fold_frame["target"].to_numpy(dtype=int)
                signal = fold_frame["signal"].to_numpy(dtype=int)
                prob = fold_frame["prob_up"].to_numpy(dtype=float)
                accuracy = float((signal == y_true).mean()) if len(fold_frame) else float("nan")
                positives = (y_true == 1)
                negatives = (y_true == 0)
                tp = int(((signal == 1) & positives).sum())
                tn = int(((signal == 0) & negatives).sum())
                fp = int(((signal == 1) & negatives).sum())
                fn = int(((signal == 0) & positives).sum())
                precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
                recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
                specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
                balanced_accuracy = 0.5 * (recall + specificity)
                f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) else 0.0
                brier_score = float(((prob - y_true) ** 2).mean()) if len(fold_frame) else float("nan")
                auc = float("nan")
                if len(pd.unique(y_true)) > 1:
                    order = pd.Series(prob).rank(method="average").to_numpy(dtype=float)
                    pos = int(positives.sum())
                    neg = int(negatives.sum())
                    auc = float((order[positives].sum() - pos * (pos + 1) / 2.0) / (pos * neg))

                fold_frame = fold_frame.sort_values(["symbol", "date"]).copy()
                fold_frame["_position"] = fold_frame["signal"].astype(float)
                fold_frame["_turnover"] = fold_frame.groupby("symbol")["_position"].diff().abs().fillna(fold_frame["_position"].abs())
                fold_frame["_net_return"] = fold_frame["_position"] * fold_frame["future_return"].astype(float) - fold_frame["_turnover"] * 0.0002
                daily_return = fold_frame.groupby("date")["_net_return"].mean().to_numpy(dtype=float)
                equity = (1.0 + pd.Series(daily_return)).cumprod()
                running_max = equity.cummax()
                drawdown = equity / running_max - 1.0
                total_return = float(equity.iloc[-1] - 1.0) if len(equity) else 0.0
                annualized_return = float((1.0 + total_return) ** (252.0 / max(len(daily_return), 1)) - 1.0) if total_return > -1.0 else -1.0
                annualized_volatility = float(pd.Series(daily_return).std(ddof=0) * (252.0 ** 0.5)) if len(daily_return) else float("nan")
                sharpe = float(pd.Series(daily_return).mean() / pd.Series(daily_return).std(ddof=0) * (252.0 ** 0.5)) if len(daily_return) and pd.Series(daily_return).std(ddof=0) else float("nan")
                strategy_hit_rate = float(fold_frame.loc[fold_frame["signal"] == 1, "target"].mean()) if (fold_frame["signal"] == 1).any() else float("nan")
                strategy_coverage = float(fold_frame["_position"].mean()) if len(fold_frame) else float("nan")
                reference_row = reference_folds.loc[reference_folds["fold"] == fold].head(1)
                fold_rows.append(
                    {
                        "fold": int(fold),
                        "model_type": "per_symbol_auto",
                        "recency_weight_halflife_days": recency_weight_halflife_days,
                        "recency_weight_min": recency_weight_min,
                        "train_start": reference_row.iloc[0]["train_start"] if not reference_row.empty else "",
                        "train_end": reference_row.iloc[0]["train_end"] if not reference_row.empty else "",
                        "test_start": pd.Timestamp(pd.to_datetime(fold_frame["date"]).min()).date().isoformat(),
                        "test_end": pd.Timestamp(pd.to_datetime(fold_frame["date"]).max()).date().isoformat(),
                        "threshold": float(fold_frame["threshold"].median()),
                        "n_train": int(reference_row.iloc[0]["n_train"]) if not reference_row.empty and pd.notna(reference_row.iloc[0]["n_train"]) else 0,
                        "n_test": int(len(fold_frame)),
                        "accuracy": accuracy,
                        "balanced_accuracy": balanced_accuracy,
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                        "brier_score": brier_score,
                        "auc": auc,
                        "strategy_total_return": total_return,
                        "strategy_annualized_return": annualized_return,
                        "strategy_annualized_volatility": annualized_volatility,
                        "strategy_sharpe": sharpe,
                        "strategy_max_drawdown": float(drawdown.min()) if len(drawdown) else float("nan"),
                        "strategy_hit_rate": strategy_hit_rate,
                        "strategy_coverage": strategy_coverage,
                    }
                )
                calibration_rows.append(
                    {
                        "fold": int(fold),
                        "threshold": float(fold_frame["threshold"].median()),
                        "selected_model": "per_symbol_auto",
                        "validation_sharpe": sharpe,
                        "validation_total_return": total_return,
                        "validation_coverage": strategy_coverage,
                        "validation_accuracy": accuracy,
                        "validation_auc": auc,
                    }
                )

            combined_folds = pd.DataFrame(fold_rows)
            if not combined_folds.empty:
                metric_cols = [
                    "accuracy",
                    "balanced_accuracy",
                    "brier_score",
                    "auc",
                    "strategy_total_return",
                    "strategy_annualized_return",
                    "strategy_sharpe",
                    "strategy_max_drawdown",
                    "strategy_coverage",
                ]
                combined_summary = combined_folds[metric_cols].agg(["mean", "median", "min", "max"]).reset_index().rename(columns={"index": "stat"})
                combined_summary.insert(1, "folds", len(combined_folds))
                combined_summary["selected_threshold_median"] = float(combined_predictions["threshold"].median())
            combined_calibration = pd.DataFrame(calibration_rows)

    outputs = WalkForwardOutputs(
        folds=combined_folds,
        predictions=combined_predictions,
        summary=combined_summary,
        threshold_calibration=combined_calibration,
        best_threshold=float(combined_predictions["threshold"].median()) if not combined_predictions.empty else 0.5,
    )
    save_walk_forward_outputs(outputs, validation_dir)

    selection.to_csv(validation_dir / "symbol_model_selection.csv", index=False, encoding="utf-8-sig")
    selection.to_csv(_index_symbol_model_selection_path(output), index=False, encoding="utf-8-sig")
    scorecard.to_csv(validation_dir / "symbol_model_probe.csv", index=False, encoding="utf-8-sig")
    probe.to_csv(validation_dir / "symbol_window_probe.csv", index=False, encoding="utf-8-sig")
    return validation_dir, selection


def _load_index_validation_config(output: Path) -> tuple[str, float, Path, pd.DataFrame]:
    return _load_validation_config(
        output,
        prefix="index",
        module_name="宽基指数",
        default_model="logistic",
        default_threshold=0.56,
        model_types=INDEX_MODEL_CANDIDATES,
        name_map=INDEX_NAMES,
        use_market_context=False,
    )


def _load_industry_validation_config(output: Path) -> tuple[str, float, Path, pd.DataFrame]:
    return _load_validation_config(
        output,
        prefix="industry",
        module_name="行业趋势",
        default_model="logistic",
        default_threshold=0.54,
        model_types=INDUSTRY_MODEL_CANDIDATES,
        use_market_context=False,
    )


def _sync_selected_validation_files(source_dir: Path, output_dir: Path) -> None:
    for name in (
        "walk_forward_folds.csv",
        "walk_forward_predictions.csv",
        "walk_forward_summary.csv",
        "threshold_calibration.csv",
    ):
        source = source_dir / name
        if not source.exists():
            continue
        target = output_dir / name
        target.write_bytes(source.read_bytes())


def _latest_index_predictions(predictions: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    latest = predictions.sort_values(["symbol", "date"]).groupby("symbol", as_index=False).tail(1).copy()
    latest["index_name"] = latest["symbol"].map(INDEX_NAMES).fillna(latest["symbol"])
    latest["signal_text"] = latest["signal"].map({1: "偏多", 0: "谨慎"}).fillna("中性")
    optional = [
        "raw_prob_up",
        "calibrated_prob_up",
        "calibration_delta",
        "raw_threshold",
        "calibrated_threshold",
        "calibration_method",
        "calibration_strength",
        "calibration_samples",
    ]
    cols = ["date", "symbol", "index_name", "close", "prob_up", *[col for col in optional if col in latest.columns], "threshold", "signal", "signal_text"]
    latest = latest[cols]
    latest.to_csv(output_path, index=False, encoding="utf-8-sig")
    return latest


def _latest_stock_predictions(predictions: pd.DataFrame, stock_panel: pd.DataFrame, output_path: Path) -> pd.DataFrame:
    latest = predictions.sort_values(["symbol", "date"]).groupby("symbol", as_index=False).tail(1).copy()
    names = stock_panel[["symbol", "stock_name"]].drop_duplicates()
    latest["symbol"] = latest["symbol"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    names["symbol"] = names["symbol"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
    latest = latest.merge(names, on="symbol", how="left")
    latest["signal_text"] = latest["signal"].map({1: "偏多", 0: "谨慎"}).fillna("中性")
    optional = [
        "raw_prob_up",
        "calibrated_prob_up",
        "calibration_delta",
        "raw_threshold",
        "calibrated_threshold",
        "calibration_method",
        "calibration_strength",
        "calibration_samples",
    ]
    cols = ["date", "symbol", "stock_name", "close", "prob_up", *[col for col in optional if col in latest.columns], "threshold", "signal", "signal_text"]
    latest = latest[cols]
    latest.to_csv(output_path, index=False, encoding="utf-8-sig")
    return latest


def _latest_named_predictions(
    predictions: pd.DataFrame,
    panel: pd.DataFrame,
    output_path: Path,
    *,
    name_col: str,
    output_name_col: str,
) -> pd.DataFrame:
    latest = predictions.sort_values(["symbol", "date"]).groupby("symbol", as_index=False).tail(1).copy()
    names = panel[["symbol", name_col]].drop_duplicates()
    latest["symbol"] = latest["symbol"].astype(str)
    names["symbol"] = names["symbol"].astype(str)
    latest = latest.merge(names, on="symbol", how="left")
    latest = latest.rename(columns={name_col: output_name_col})
    latest["signal_text"] = latest["signal"].map({1: "偏多", 0: "谨慎"}).fillna("中性")
    optional = [
        "raw_prob_up",
        "calibrated_prob_up",
        "calibration_delta",
        "raw_threshold",
        "calibrated_threshold",
        "calibration_method",
        "calibration_strength",
        "calibration_samples",
    ]
    cols = ["date", "symbol", output_name_col, "close", "prob_up", *[col for col in optional if col in latest.columns], "threshold", "signal", "signal_text"]
    latest = latest[cols]
    latest.to_csv(output_path, index=False, encoding="utf-8-sig")
    return latest


def _write_package(package_path: Path, paths: Iterable[Path], *, base_dir: Path | None = None) -> None:
    package_path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in paths:
            if path.exists() and path.is_file():
                if base_dir is not None:
                    try:
                        arcname = path.relative_to(base_dir).as_posix()
                    except ValueError:
                        arcname = path.name
                else:
                    arcname = path.name
                if arcname in seen:
                    continue
                seen.add(arcname)
                zf.write(path, arcname=arcname)


def _json_ready_records(frame: pd.DataFrame) -> list[dict[str, object]]:
    serializable = frame.copy()
    for col in serializable.columns:
        if pd.api.types.is_datetime64_any_dtype(serializable[col]):
            serializable[col] = serializable[col].dt.strftime("%Y-%m-%d")
    return json.loads(serializable.to_json(orient="records", force_ascii=False))



def _latest_date_text(frame: pd.DataFrame, column: str = "date") -> str:
    if frame.empty or column not in frame.columns:
        return ""
    values = pd.to_datetime(frame[column], errors="coerce")
    if values.notna().any():
        return values.max().strftime("%Y-%m-%d")
    raw = frame[column].dropna()
    return str(raw.max()) if not raw.empty else ""


def _numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    if frame.empty or column not in frame.columns:
        return pd.Series(dtype=float)
    return pd.to_numeric(frame[column], errors="coerce")


def _safe_float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _build_quant_agent_state(
    output_dir: Path,
    *,
    started_at: str,
    finished_at: str,
    duration_seconds: float,
    index_latest: pd.DataFrame,
    industry_latest: pd.DataFrame,
    watchlist_focus: pd.DataFrame,
    final_decisions: pd.DataFrame,
    trade_gate_summary: pd.DataFrame,
    model_health: pd.DataFrame,
    data_health: pd.DataFrame,
    reliability_alerts: pd.DataFrame,
    live_scorecard: pd.DataFrame,
    industry_diagnostics: pd.DataFrame | None = None,
    industry_diagnostics_state: dict[str, object] | None = None,
    market_volume_signal: pd.DataFrame | None = None,
    market_volume_state: dict[str, object] | None = None,
    runtime_dependency_health: pd.DataFrame | None = None,
    runtime_dependency_state: dict[str, object] | None = None,
    market_regime_threshold_stability: pd.DataFrame | None = None,
    probability_calibration_method_comparison: pd.DataFrame | None = None,
    agent_daily_self_review: pd.DataFrame | None = None,
    session_signal_gate: pd.DataFrame | None = None,
    watchlist_execution_scorecard: pd.DataFrame | None = None,
    watchlist_execution_intraday_review: pd.DataFrame | None = None,
    watchlist_tomorrow_feedback_gate: pd.DataFrame | None = None,
    watchlist_composite_confirmation_gate: pd.DataFrame | None = None,
    watchlist_live_confirmation_gate: pd.DataFrame | None = None,
    watchlist_live_gate_scorecard: pd.DataFrame | None = None,
    watchlist_profit_rank: pd.DataFrame | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    data_blockers = 0
    if not data_health.empty and "blocks_prediction" in data_health.columns:
        data_blockers = int(data_health["blocks_prediction"].astype(str).str.lower().isin({"true", "1", "yes"}).sum())

    position_cap = _numeric_column(final_decisions, "position_cap")
    actionable = final_decisions.loc[position_cap.fillna(0.0) > 0].copy() if not final_decisions.empty else pd.DataFrame()
    blocked_modules = []
    if not trade_gate_summary.empty and {"module_name", "blocked_count"}.issubset(trade_gate_summary.columns):
        blocked_rows = trade_gate_summary.loc[_numeric_column(trade_gate_summary, "blocked_count").fillna(0.0) > 0]
        blocked_modules = [str(value) for value in blocked_rows["module_name"].dropna().tolist()]
    industry_diagnostic_rows = industry_diagnostics.copy() if industry_diagnostics is not None else pd.DataFrame()
    industry_critical_count = 0
    industry_warning_count = 0
    if not industry_diagnostic_rows.empty and "severity" in industry_diagnostic_rows.columns:
        severity = industry_diagnostic_rows["severity"].astype(str)
        industry_critical_count = int((severity == "critical").sum())
        industry_warning_count = int((severity == "warning").sum())

    threshold_stability_rows = market_regime_threshold_stability.copy() if market_regime_threshold_stability is not None else pd.DataFrame()
    threshold_stability_summary = pd.DataFrame()
    stability_status_counts: dict[str, int] = {}
    if not threshold_stability_rows.empty:
        if "window" in threshold_stability_rows.columns:
            threshold_stability_summary = threshold_stability_rows.loc[threshold_stability_rows["window"].astype(str) == "summary"].copy()
        if threshold_stability_summary.empty:
            threshold_stability_summary = threshold_stability_rows.copy()
        if "promotion_status" in threshold_stability_summary.columns:
            stability_status_counts = {
                str(key): int(value)
                for key, value in threshold_stability_summary["promotion_status"].fillna("unknown").astype(str).value_counts().to_dict().items()
            }

    calibration_method_rows = probability_calibration_method_comparison.copy() if probability_calibration_method_comparison is not None else pd.DataFrame()
    calibration_best_methods = pd.DataFrame()
    industry_calibration_best: dict[str, object] = {}
    if not calibration_method_rows.empty:
        if "is_best_method" in calibration_method_rows.columns:
            calibration_best_methods = calibration_method_rows.loc[calibration_method_rows["is_best_method"].astype(str).str.lower().isin({"true", "1"})].copy()
        if calibration_best_methods.empty and "method_rank" in calibration_method_rows.columns:
            calibration_best_methods = calibration_method_rows.loc[pd.to_numeric(calibration_method_rows["method_rank"], errors="coerce").eq(1)].copy()
        industry_best_rows = calibration_best_methods.loc[calibration_best_methods.get("module_key", "").astype(str) == "industry"].copy() if not calibration_best_methods.empty else pd.DataFrame()
        if not industry_best_rows.empty:
            industry_calibration_best = industry_best_rows.iloc[0].to_dict()

    self_review_rows = agent_daily_self_review.copy() if agent_daily_self_review is not None else pd.DataFrame()
    agent_usability_status = ""
    agent_usability_score: float | None = None
    top_self_review_items: list[dict[str, object]] = []
    module_usability_items: list[dict[str, object]] = []
    if not self_review_rows.empty:
        usability = self_review_rows.loc[self_review_rows.get("review_type", pd.Series(dtype=str)).astype(str) == "agent_usability"].copy()
        if not usability.empty:
            agent_usability_status = str(usability.iloc[0].get("status", "") or "")
            agent_usability_score = _safe_float(usability.iloc[0].get("priority_score"), float("nan"))
        module_usability = self_review_rows.loc[self_review_rows.get("review_type", pd.Series(dtype=str)).astype(str) == "module_usability"].copy()
        if not module_usability.empty:
            module_order = {"重点股票": 0, "重点股": 0, "个股": 0, "宽基指数": 1, "市场": 1, "行业趋势": 2, "行业": 2}
            module_usability["_module_order"] = module_usability.get("subject", pd.Series(dtype=str)).astype(str).map(module_order).fillna(9)
            module_usability = module_usability.sort_values(
                by=["_module_order", "priority_score"],
                ascending=[True, False],
                na_position="last",
            ).drop(columns=["_module_order"], errors="ignore")
            module_usability_items = _json_ready_records(module_usability)
        top_self_review_items = _json_ready_records(self_review_rows.head(8))
    session_signal_rows = session_signal_gate.copy() if session_signal_gate is not None else pd.DataFrame()
    session_signal_state = _json_ready_records(session_signal_rows.head(1))[0] if not session_signal_rows.empty else {}
    execution_scorecard_rows = watchlist_execution_scorecard.copy() if watchlist_execution_scorecard is not None else pd.DataFrame()
    execution_state: dict[str, object] = {
        "status": "unavailable",
        "records": 0,
        "settled_records": 0,
        "pending_records": 0,
        "avoided_loss_count": 0,
        "missed_rebound_count": 0,
        "risk_control_help_rate": None,
        "missed_rebound_rate": None,
        "actions": [],
        "warning_actions": [],
    }
    if not execution_scorecard_rows.empty:
        records = int(_numeric_column(execution_scorecard_rows, "records").fillna(0.0).sum())
        settled = int(_numeric_column(execution_scorecard_rows, "settled_records").fillna(0.0).sum())
        pending = int(_numeric_column(execution_scorecard_rows, "pending_records").fillna(0.0).sum())
        avoided_loss = int(_numeric_column(execution_scorecard_rows, "avoided_loss_count").fillna(0.0).sum())
        missed_rebound = int(_numeric_column(execution_scorecard_rows, "missed_rebound_count").fillna(0.0).sum())
        help_rate = avoided_loss / settled if settled > 0 else None
        missed_rate = missed_rebound / settled if settled > 0 else None
        action_missed = _numeric_column(execution_scorecard_rows, "missed_rebound_count").fillna(0.0)
        action_missed_rate = _numeric_column(execution_scorecard_rows, "missed_rebound_rate").fillna(0.0)
        warning_actions = execution_scorecard_rows.loc[(action_missed >= 2.0) & (action_missed_rate >= 0.35)].copy()
        if settled <= 0:
            execution_status = "pending_learning"
        elif not warning_actions.empty or (missed_rebound >= 2 and missed_rate is not None and missed_rate >= 0.35):
            execution_status = "missed_rebound_warning"
        elif avoided_loss >= 2 and help_rate is not None and help_rate >= 0.50:
            execution_status = "risk_control_helpful"
        else:
            execution_status = "neutral_watch"
        execution_state = {
            "status": execution_status,
            "records": records,
            "settled_records": settled,
            "pending_records": pending,
            "avoided_loss_count": avoided_loss,
            "missed_rebound_count": missed_rebound,
            "risk_control_help_rate": help_rate,
            "missed_rebound_rate": missed_rate,
            "actions": _json_ready_records(execution_scorecard_rows.head(12)),
            "warning_actions": _json_ready_records(warning_actions.head(12)),
        }
    intraday_review_rows = watchlist_execution_intraday_review.copy() if watchlist_execution_intraday_review is not None else pd.DataFrame()
    intraday_learning_state: dict[str, object] = {
        "status": "unavailable",
        "records": 0,
        "risk_control_validated_count": 0,
        "possible_missed_rebound_count": 0,
        "same_day_position_worked_count": 0,
        "items": [],
    }
    if not intraday_review_rows.empty:
        labels = intraday_review_rows.get("same_day_learning_label", pd.Series(dtype=str)).astype(str)
        risk_control_validated = int(labels.eq("risk_control_validated").sum())
        possible_missed = int(labels.eq("possible_missed_rebound").sum())
        position_worked = int(labels.eq("same_day_position_worked").sum())
        if possible_missed > 0:
            intraday_status = "possible_missed_rebound"
        elif risk_control_validated > 0:
            intraday_status = "same_day_risk_control_validated"
        elif position_worked > 0:
            intraday_status = "same_day_position_worked"
        else:
            intraday_status = "neutral_intraday"
        intraday_learning_state = {
            "status": intraday_status,
            "records": int(len(intraday_review_rows)),
            "risk_control_validated_count": risk_control_validated,
            "possible_missed_rebound_count": possible_missed,
            "same_day_position_worked_count": position_worked,
            "items": _json_ready_records(intraday_review_rows.head(12)),
        }

    tomorrow_gate_rows = watchlist_tomorrow_feedback_gate.copy() if watchlist_tomorrow_feedback_gate is not None else pd.DataFrame()
    tomorrow_gate_state: dict[str, object] = {
        "status": "unavailable",
        "records": 0,
        "blocked_count": 0,
        "conditional_count": 0,
        "allow_new_count": 0,
        "items": [],
    }
    if not tomorrow_gate_rows.empty:
        gate_actions = tomorrow_gate_rows.get("gate_action", pd.Series(dtype=str)).astype(str)
        allow_new = tomorrow_gate_rows.get("allow_new_position", pd.Series(dtype=object)).astype(str).str.lower().isin({"true", "1", "yes", "y"})
        blocked = int(gate_actions.eq("risk_control_first").sum())
        conditional = int(gate_actions.eq("conditional_reclaim_only").sum())
        status = "risk_control_first" if blocked else "conditional_reclaim_only" if conditional else "follow_existing_plan"
        tomorrow_gate_state = {
            "status": status,
            "records": int(len(tomorrow_gate_rows)),
            "blocked_count": blocked,
            "conditional_count": conditional,
            "allow_new_count": int(allow_new.sum()),
            "items": _json_ready_records(tomorrow_gate_rows.head(12)),
        }

    composite_gate_rows = watchlist_composite_confirmation_gate.copy() if watchlist_composite_confirmation_gate is not None else pd.DataFrame()
    composite_gate_state: dict[str, object] = {
        "status": "unavailable",
        "records": 0,
        "risk_control_count": 0,
        "confirmed_reclaim_count": 0,
        "wait_confirmation_count": 0,
        "allow_upgrade_count": 0,
        "allow_new_count": 0,
        "items": [],
    }
    if not composite_gate_rows.empty:
        actions = composite_gate_rows.get("composite_action", pd.Series(dtype=str)).astype(str)
        allow_upgrade = composite_gate_rows.get("allow_signal_upgrade", pd.Series(dtype=object)).astype(str).str.lower().isin({"true", "1", "yes", "y"})
        allow_new = composite_gate_rows.get("allow_new_position", pd.Series(dtype=object)).astype(str).str.lower().isin({"true", "1", "yes", "y"})
        risk_control = int(actions.isin({"risk_control_first", "external_or_volume_risk_control"}).sum())
        confirmed_reclaim = int(actions.eq("confirmed_reclaim_watch").sum())
        wait_confirmation = int(actions.eq("wait_for_reclaim_confirmation").sum())
        if risk_control:
            status = "risk_control_first"
        elif confirmed_reclaim:
            status = "confirmed_reclaim_watch"
        elif wait_confirmation:
            status = "wait_for_reclaim_confirmation"
        else:
            status = "follow_existing_plan"
        composite_gate_state = {
            "status": status,
            "records": int(len(composite_gate_rows)),
            "risk_control_count": risk_control,
            "confirmed_reclaim_count": confirmed_reclaim,
            "wait_confirmation_count": wait_confirmation,
            "allow_upgrade_count": int(allow_upgrade.sum()),
            "allow_new_count": int(allow_new.sum()),
            "items": _json_ready_records(composite_gate_rows.head(12)),
        }

    live_gate_rows = watchlist_live_confirmation_gate.copy() if watchlist_live_confirmation_gate is not None else pd.DataFrame()
    live_gate_state: dict[str, object] = {
        "status": "unavailable",
        "records": 0,
        "risk_control_count": 0,
        "wait_confirmation_count": 0,
        "confirmed_small_position_count": 0,
        "allow_execution_count": 0,
        "allow_new_count": 0,
        "items": [],
    }
    if not live_gate_rows.empty:
        actions = live_gate_rows.get("live_gate_action", pd.Series(dtype=str)).astype(str)
        allow_execution = live_gate_rows.get("allow_intraday_execution", pd.Series(dtype=object)).astype(str).str.lower().isin({"true", "1", "yes", "y"})
        allow_new = live_gate_rows.get("allow_new_position", pd.Series(dtype=object)).astype(str).str.lower().isin({"true", "1", "yes", "y"})
        risk_control = int(actions.isin({"risk_control_first", "observe_only_stale_session", "blocked_missing_live_quote", "do_not_chase"}).sum())
        wait_confirmation = int(actions.eq("wait_for_live_reclaim").sum())
        confirmed_small = int(actions.eq("confirmed_small_position_watch").sum())
        if risk_control:
            status = "risk_control_first"
        elif confirmed_small:
            status = "confirmed_small_position_watch"
        elif wait_confirmation:
            status = "wait_for_live_reclaim"
        else:
            status = "observe_only"
        live_gate_state = {
            "status": status,
            "records": int(len(live_gate_rows)),
            "risk_control_count": risk_control,
            "wait_confirmation_count": wait_confirmation,
            "confirmed_small_position_count": confirmed_small,
            "allow_execution_count": int(allow_execution.sum()),
            "allow_new_count": int(allow_new.sum()),
            "items": _json_ready_records(live_gate_rows.head(12)),
        }

    live_gate_scorecard_rows = watchlist_live_gate_scorecard.copy() if watchlist_live_gate_scorecard is not None else pd.DataFrame()
    live_gate_learning_state: dict[str, object] = {
        "status": "unavailable",
        "records": 0,
        "settled_records": 0,
        "pending_records": 0,
        "avoided_loss_count": 0,
        "missed_rebound_count": 0,
        "confirmed_gain_count": 0,
        "risk_control_help_rate": None,
        "missed_rebound_rate": None,
        "confirmed_gain_rate": None,
        "actions": [],
    }
    if not live_gate_scorecard_rows.empty:
        records = int(_numeric_column(live_gate_scorecard_rows, "records").fillna(0.0).sum())
        settled = int(_numeric_column(live_gate_scorecard_rows, "settled_records").fillna(0.0).sum())
        pending = int(_numeric_column(live_gate_scorecard_rows, "pending_records").fillna(0.0).sum())
        avoided_loss = int(_numeric_column(live_gate_scorecard_rows, "avoided_loss_count").fillna(0.0).sum())
        missed_rebound = int(_numeric_column(live_gate_scorecard_rows, "missed_rebound_count").fillna(0.0).sum())
        confirmed_gain = int(_numeric_column(live_gate_scorecard_rows, "confirmed_gain_count").fillna(0.0).sum())
        help_rate = avoided_loss / settled if settled > 0 else None
        missed_rate = missed_rebound / settled if settled > 0 else None
        confirmed_rate = confirmed_gain / settled if settled > 0 else None
        if settled <= 0:
            learning_status = "pending_learning"
        elif missed_rebound >= 2 and missed_rate is not None and missed_rate >= 0.35:
            learning_status = "live_gate_missed_rebound_warning"
        elif avoided_loss >= 2 and help_rate is not None and help_rate >= 0.50:
            learning_status = "live_gate_risk_control_helpful"
        elif confirmed_gain > 0 and confirmed_rate is not None and confirmed_rate >= 0.50:
            learning_status = "live_gate_confirmed_gain_working"
        else:
            learning_status = "neutral_watch"
        live_gate_learning_state = {
            "status": learning_status,
            "records": records,
            "settled_records": settled,
            "pending_records": pending,
            "avoided_loss_count": avoided_loss,
            "missed_rebound_count": missed_rebound,
            "confirmed_gain_count": confirmed_gain,
            "risk_control_help_rate": help_rate,
            "missed_rebound_rate": missed_rate,
            "confirmed_gain_rate": confirmed_rate,
            "actions": _json_ready_records(live_gate_scorecard_rows.head(12)),
        }

    profit_rank_rows = watchlist_profit_rank.copy() if watchlist_profit_rank is not None else pd.DataFrame()
    profit_rank_state: dict[str, object] = {
        "status": "unavailable",
        "top_items": [],
        "execution_downweighted_count": 0,
        "execution_adjusted_count": 0,
    }
    if not profit_rank_rows.empty:
        if "rank" in profit_rank_rows.columns:
            profit_rank_rows = profit_rank_rows.sort_values("rank")
        execution_adjustment = pd.to_numeric(
            profit_rank_rows.get("execution_feedback_adjustment", pd.Series(dtype=float)),
            errors="coerce",
        ).fillna(0.0)
        downweighted = int((execution_adjustment < 0).sum())
        adjusted = int((execution_adjustment != 0).sum())
        profit_rank_state = {
            "status": "execution_adjusted" if adjusted else "ranked",
            "top_items": _json_ready_records(profit_rank_rows.head(8)),
            "execution_downweighted_count": downweighted,
            "execution_adjusted_count": adjusted,
        }

    state = {
        "generated_at": finished_at,
        "started_at": started_at,
        "finished_at": finished_at,
        "duration_seconds": duration_seconds,
        "latest_dates": {
            "index": _latest_date_text(index_latest),
            "industry": _latest_date_text(industry_latest),
            "watchlist": _latest_date_text(watchlist_focus),
            "final_decisions": _latest_date_text(final_decisions),
        },
        "data_health": {
            "blockers": data_blockers,
            "artifacts_checked": int(len(data_health)),
            "min_health_score": float(_numeric_column(data_health, "health_score").min()) if not data_health.empty else None,
        },
        "trade_gate": {
            "modules": _json_ready_records(trade_gate_summary) if not trade_gate_summary.empty else [],
            "blocked_modules": blocked_modules,
            "actionable_signal_count": int(len(actionable)),
        },
        "actionable_signals": _json_ready_records(
            actionable.head(12)[
                [
                    column
                    for column in [
                        "module_name",
                        "entity_name",
                        "prob_up",
                        "threshold",
                        "final_decision",
                        "position_cap",
                        "risk_level",
                        "recommended_action",
                    ]
                    if column in actionable.columns
                ]
            ]
        )
        if not actionable.empty
        else [],
        "model_health": {
            "min_health_score": float(_numeric_column(model_health, "health_score").min()) if not model_health.empty else None,
            "modules": _json_ready_records(model_health) if not model_health.empty else [],
        },
        "reliability": {
            "max_alert_score": float(_numeric_column(reliability_alerts, "alert_score").max()) if not reliability_alerts.empty else None,
            "alerts": _json_ready_records(reliability_alerts) if not reliability_alerts.empty else [],
        },
        "live_scorecard": _json_ready_records(live_scorecard) if not live_scorecard.empty else [],
        "market_regime_threshold_stability": {
            "status_counts": stability_status_counts,
            "summary": _json_ready_records(threshold_stability_summary.head(12)) if not threshold_stability_summary.empty else [],
        },
        "probability_calibration_method_comparison": {
            "best_methods": _json_ready_records(calibration_best_methods.head(12)) if not calibration_best_methods.empty else [],
            "industry_best_method": str(industry_calibration_best.get("method", "") or ""),
            "industry_best_ece": _safe_float(industry_calibration_best.get("ece"), float("nan")) if industry_calibration_best else None,
            "industry_promotion_status": str(industry_calibration_best.get("module_promotion_status", "") or ""),
            "industry_passes_promotion_guard": bool(industry_calibration_best.get("passes_promotion_guard", False)) if industry_calibration_best else False,
        },
        "market_volume": market_volume_state
        if market_volume_state is not None
        else {
            "status": "unknown",
            "signal_text": "量能状态不可判定",
            "summary": _json_ready_records(market_volume_signal) if market_volume_signal is not None and not market_volume_signal.empty else [],
        },
        "runtime_dependencies": runtime_dependency_state
        if runtime_dependency_state is not None
        else {
            "status": "unknown",
            "can_refresh": None,
            "packages": _json_ready_records(runtime_dependency_health) if runtime_dependency_health is not None and not runtime_dependency_health.empty else [],
        },
        "module_diagnostics": {
            "industry": industry_diagnostics_state
            if industry_diagnostics_state is not None
            else {
                "current_status": "unknown",
                "issues": _json_ready_records(industry_diagnostic_rows) if not industry_diagnostic_rows.empty else [],
            }
        },
        "agent_self_review": {
            "usability_status": agent_usability_status,
            "usability_score": agent_usability_score,
            "top_items": top_self_review_items,
            "module_usability": module_usability_items,
        },
        "session_signal_gate": session_signal_state,
        "watchlist_execution_learning": execution_state,
        "watchlist_execution_intraday_learning": intraday_learning_state,
        "watchlist_tomorrow_feedback_gate": tomorrow_gate_state,
        "watchlist_composite_confirmation_gate": composite_gate_state,
        "watchlist_live_confirmation_gate": live_gate_state,
        "watchlist_live_gate_learning": live_gate_learning_state,
        "watchlist_profit_rank": profit_rank_state,
    }
    execution_warning_actions = ",".join(
        str(row.get("action_code", "") or "")
        for row in execution_state.get("warning_actions", [])
        if str(row.get("action_code", "") or "").strip()
    )

    summary_rows = [
        {"metric": "generated_at", "value": finished_at},
        {"metric": "started_at", "value": started_at},
        {"metric": "duration_seconds", "value": duration_seconds},
        {"metric": "latest_index_date", "value": state["latest_dates"]["index"]},
        {"metric": "latest_industry_date", "value": state["latest_dates"]["industry"]},
        {"metric": "latest_watchlist_date", "value": state["latest_dates"]["watchlist"]},
        {"metric": "data_health_blockers", "value": data_blockers},
        {"metric": "trade_gate_blocked_modules", "value": ",".join(blocked_modules)},
        {"metric": "actionable_signal_count", "value": int(len(actionable))},
        {"metric": "model_health_min_score", "value": state["model_health"]["min_health_score"]},
        {"metric": "reliability_max_alert_score", "value": state["reliability"]["max_alert_score"]},
        {"metric": "threshold_stability_status_counts", "value": json.dumps(stability_status_counts, ensure_ascii=False)},
        {"metric": "industry_calibration_best_method", "value": state["probability_calibration_method_comparison"].get("industry_best_method")},
        {"metric": "industry_calibration_best_ece", "value": state["probability_calibration_method_comparison"].get("industry_best_ece")},
        {"metric": "industry_calibration_promotion_status", "value": state["probability_calibration_method_comparison"].get("industry_promotion_status")},
        {"metric": "market_volume_signal", "value": state["market_volume"].get("signal_text", "量能状态不可判定")},
        {"metric": "market_volume_projected_vs_previous_pct", "value": state["market_volume"].get("projected_vs_previous_pct")},
        {"metric": "market_volume_projected_vs_last5_pct", "value": state["market_volume"].get("projected_vs_last5_pct")},
        {"metric": "runtime_dependency_status", "value": state["runtime_dependencies"].get("status", "unknown")},
        {"metric": "runtime_dependency_missing_packages", "value": ",".join(state["runtime_dependencies"].get("missing_packages", []))},
        {"metric": "watchlist_execution_learning_status", "value": execution_state.get("status")},
        {"metric": "watchlist_execution_learning_records", "value": execution_state.get("records")},
        {"metric": "watchlist_execution_learning_settled_records", "value": execution_state.get("settled_records")},
        {"metric": "watchlist_execution_learning_pending_records", "value": execution_state.get("pending_records")},
        {"metric": "watchlist_execution_learning_avoided_loss_count", "value": execution_state.get("avoided_loss_count")},
        {"metric": "watchlist_execution_learning_missed_rebound_count", "value": execution_state.get("missed_rebound_count")},
        {"metric": "watchlist_execution_learning_risk_control_help_rate", "value": execution_state.get("risk_control_help_rate")},
        {"metric": "watchlist_execution_learning_missed_rebound_rate", "value": execution_state.get("missed_rebound_rate")},
        {"metric": "watchlist_execution_learning_warning_actions", "value": execution_warning_actions},
        {"metric": "watchlist_execution_intraday_learning_status", "value": intraday_learning_state.get("status")},
        {"metric": "watchlist_execution_intraday_learning_records", "value": intraday_learning_state.get("records")},
        {"metric": "watchlist_execution_intraday_risk_control_validated_count", "value": intraday_learning_state.get("risk_control_validated_count")},
        {"metric": "watchlist_execution_intraday_possible_missed_rebound_count", "value": intraday_learning_state.get("possible_missed_rebound_count")},
        {"metric": "watchlist_tomorrow_feedback_gate_status", "value": tomorrow_gate_state.get("status")},
        {"metric": "watchlist_tomorrow_feedback_gate_blocked_count", "value": tomorrow_gate_state.get("blocked_count")},
        {"metric": "watchlist_tomorrow_feedback_gate_conditional_count", "value": tomorrow_gate_state.get("conditional_count")},
        {"metric": "watchlist_composite_confirmation_gate_status", "value": composite_gate_state.get("status")},
        {"metric": "watchlist_composite_confirmation_gate_risk_control_count", "value": composite_gate_state.get("risk_control_count")},
        {"metric": "watchlist_composite_confirmation_gate_confirmed_reclaim_count", "value": composite_gate_state.get("confirmed_reclaim_count")},
        {"metric": "watchlist_composite_confirmation_gate_allow_upgrade_count", "value": composite_gate_state.get("allow_upgrade_count")},
        {"metric": "watchlist_live_confirmation_gate_status", "value": live_gate_state.get("status")},
        {"metric": "watchlist_live_confirmation_gate_risk_control_count", "value": live_gate_state.get("risk_control_count")},
        {"metric": "watchlist_live_confirmation_gate_confirmed_small_position_count", "value": live_gate_state.get("confirmed_small_position_count")},
        {"metric": "watchlist_live_confirmation_gate_allow_execution_count", "value": live_gate_state.get("allow_execution_count")},
        {"metric": "watchlist_live_gate_learning_status", "value": live_gate_learning_state.get("status")},
        {"metric": "watchlist_live_gate_learning_records", "value": live_gate_learning_state.get("records")},
        {"metric": "watchlist_live_gate_learning_settled_records", "value": live_gate_learning_state.get("settled_records")},
        {"metric": "watchlist_live_gate_learning_pending_records", "value": live_gate_learning_state.get("pending_records")},
        {"metric": "watchlist_live_gate_learning_avoided_loss_count", "value": live_gate_learning_state.get("avoided_loss_count")},
        {"metric": "watchlist_live_gate_learning_missed_rebound_count", "value": live_gate_learning_state.get("missed_rebound_count")},
        {"metric": "watchlist_live_gate_learning_confirmed_gain_count", "value": live_gate_learning_state.get("confirmed_gain_count")},
        {"metric": "watchlist_live_gate_learning_risk_control_help_rate", "value": live_gate_learning_state.get("risk_control_help_rate")},
        {"metric": "watchlist_live_gate_learning_missed_rebound_rate", "value": live_gate_learning_state.get("missed_rebound_rate")},
        {"metric": "watchlist_live_gate_learning_confirmed_gain_rate", "value": live_gate_learning_state.get("confirmed_gain_rate")},
        {"metric": "watchlist_profit_rank_status", "value": profit_rank_state.get("status")},
        {"metric": "watchlist_profit_rank_top", "value": profit_rank_state.get("top_items", [{}])[0].get("stock_name") if profit_rank_state.get("top_items") else ""},
        {"metric": "watchlist_profit_rank_execution_downweighted_count", "value": profit_rank_state.get("execution_downweighted_count")},
        {"metric": "industry_diagnostics_status", "value": state["module_diagnostics"]["industry"].get("current_status", "unknown")},
        {"metric": "industry_diagnostics_critical_count", "value": industry_critical_count},
        {"metric": "industry_diagnostics_warning_count", "value": industry_warning_count},
        {"metric": "agent_self_review_status", "value": agent_usability_status},
        {"metric": "agent_self_review_score", "value": agent_usability_score},
        {"metric": "session_phase", "value": session_signal_state.get("session_phase", "")},
        {"metric": "daily_signal_scope", "value": session_signal_state.get("daily_signal_scope", "")},
        {"metric": "daily_model_date", "value": session_signal_state.get("daily_model_date", "")},
        {"metric": "live_reference_date", "value": session_signal_state.get("live_reference_date", "")},
        {"metric": "execution_mode", "value": session_signal_state.get("execution_mode", "")},
    ]

    json_path = output_dir / "quant_agent_state.json"
    csv_path = output_dir / "quant_agent_state.csv"
    json_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    return json_path, csv_path, state

def _copy_project_docs(output_dir: Path) -> dict[str, Path]:
    project_root = Path(__file__).resolve().parent.parent
    docs = {
        "project_specification": project_root / "项目说明文档.md",
        "project_guide": project_root / "PROJECT_GUIDE.md",
        "system_documentation": project_root / "SYSTEM_DOCUMENTATION.md",
        "model_accuracy_notes": project_root / "MODEL_ACCURACY_NOTES.md",
        "quant_agent_optimization_plan": project_root / "QUANT_AGENT_OPTIMIZATION_PLAN.md",
        "readme": project_root / "README.md",
        "launcher_script": project_root / "start_a_share_system.ps1",
        "health_check_script": project_root / "check_a_share_system.ps1",
        "scheduled_refresh_runner": project_root / "run_a_share_refresh.ps1",
        "scheduled_refresh_installer": project_root / "install_a_share_daily_task.ps1",
        "scheduled_refresh_uninstaller": project_root / "uninstall_a_share_daily_task.ps1",
    }
    copied: dict[str, Path] = {}
    for key, source in docs.items():
        if source.exists():
            target = output_dir / source.name
            target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
            copied[key] = target
    return copied


def _build_project_document_record(
    output_dir: Path,
    *,
    generated_at: str,
    docs: dict[str, Path],
    stock_map: dict[str, str],
    index_model_type: str,
    industry_model_type: str,
    watchlist_model_type: str,
) -> Path:
    labels = {
        "project_specification": ("项目说明文档.md", "中文项目说明入口，适合优先阅读。"),
        "delivery_note": ("DELIVERY_NOTE.md", "本次交付入口说明。"),
        "project_guide": ("PROJECT_GUIDE.md", "项目导览与常用命令。"),
        "system_documentation": ("SYSTEM_DOCUMENTATION.md", "完整设计说明与使用边界。"),
        "model_accuracy_notes": ("MODEL_ACCURACY_NOTES.md", "模型准确性、健康门禁、概率校准和置信区间说明。"),
        "readme": ("README.md", "快速上手入口。"),
        "launcher_script": ("start_a_share_system.ps1", "Windows 一键启动脚本。"),
        "health_check_script": ("check_a_share_system.ps1", "Windows 一键系统体检脚本。"),
        "scheduled_refresh_runner": ("run_a_share_refresh.ps1", "手动或定时执行系统刷新的脚本。"),
        "scheduled_refresh_installer": ("install_a_share_daily_task.ps1", "安装 Windows 每日定时刷新任务。"),
        "scheduled_refresh_uninstaller": ("uninstall_a_share_daily_task.ps1", "卸载 Windows 每日定时刷新任务。"),
    }
    tracked = "、".join(f"{name} `{symbol}`" for symbol, name in stock_map.items())
    archived_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows: list[str] = []
    for key in (
        "project_specification",
        "delivery_note",
        "project_guide",
        "system_documentation",
        "model_accuracy_notes",
        "readme",
        "launcher_script",
        "health_check_script",
        "scheduled_refresh_runner",
        "scheduled_refresh_installer",
        "scheduled_refresh_uninstaller",
    ):
        path = docs.get(key)
        if path is None or not path.exists():
            continue
        label, description = labels[key]
        stat = path.stat()
        size_kb = stat.st_size / 1024.0
        modified_at = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(f"| `{label}` | {description} | {size_kb:.1f} KB | {modified_at} |")

    content = f"""# 项目文档记录

系统生成时间：{generated_at}
归档确认时间：{archived_at}

## 记录用途

本文件用于确认本次 A 股量化预测系统交付中，项目说明相关文档已经同步进入：

- `dashboard.html` 的文档入口
- `system_manifest.json` 的项目文档清单
- 本地控制台 `http://127.0.0.1:8787/` 的交付入口
- 最终交付压缩包 `a_share_prediction_package.zip`

## 当前系统摘要

- 宽基指数当前模型：`{index_model_type}`
- 行业趋势当前模型：`{industry_model_type}`
- 重点股票当前模型：`{watchlist_model_type}`
- 当前重点关注：{tracked}

## 项目说明文档接入确认

| 接入位置 | 状态 | 说明 |
| --- | --- | --- |
| `dashboard.html` | 已接入 | “交付与文档”区域可直接打开 `项目说明文档.md`。 |
| `system_manifest.json` | 已接入 | `project_documents.project_specification` 指向该文档。 |
| `http://127.0.0.1:8787/` | 已接入 | 本地控制台“交付产物”区会固定展示项目说明文档。 |
| `http://127.0.0.1:8787/api/status` | 已接入 | `outputs.project_doc` 返回该文档的可访问 URL。 |
| `a_share_prediction_package.zip` | 已接入 | 项目说明文档会随完整交付包一起打包。 |

## 项目文档归档清单

| 文档 | 作用 | 大小 | 最后修改 |
| --- | --- | --- | --- |
{chr(10).join(rows)}

## 使用建议

1. 先看 `项目说明文档.md`，快速理解系统目标和交付范围。
2. 再看 `PROJECT_GUIDE.md`，了解命令、目录和产物。
3. 如果要判断预测结果是否可信，先查看 `data_health.csv` 和 `daily_decision_snapshot.csv`，再查看 `MODEL_ACCURACY_NOTES.md`、`model_health.csv`、`prediction_reliability_alerts.csv`、`final_signal_decisions.csv`、`focus_stock_playbook.csv`、`prediction_confidence_intervals.csv`、`model_feature_importance.csv`、`latest_signal_explanations.csv`、`probability_calibration_summary.csv` 和 `probability_calibration_application.csv`。
4. 如果要判断政策主题、国际联动、板块机会和高位风险是否共振，查看 `policy_international_matrix.csv`。
5. 如果要做维护、二开或归档，继续看 `SYSTEM_DOCUMENTATION.md`。

## 关联产物

- 页面入口：`dashboard.html`
- 运行清单：`system_manifest.json`
- 交付说明：`DELIVERY_NOTE.md`
- 数据健康：`data_health.csv`
- 每日决策摘要：`daily_decision_snapshot.csv`
- 政策/国际综合研判：`policy_international_matrix.csv`
- 重点股票操作剧本：`focus_stock_playbook.csv`
- 可靠性预警：`prediction_reliability_alerts.csv`
- 最终决策：`final_signal_decisions.csv`
- 预测置信区间：`prediction_confidence_intervals.csv`
- 模型特征重要性：`model_feature_importance.csv`
- 最新信号解释：`latest_signal_explanations.csv`
- 概率校准：`probability_calibration_summary.csv`
- 校准应用：`probability_calibration_application.csv`
- 完整交付包：`a_share_prediction_package.zip`
"""

    path = output_dir / "项目文档记录.md"
    path.write_text(content, encoding="utf-8")
    return path


def _build_delivery_note(output_dir: Path, *, generated_at: str, stock_map: dict[str, str]) -> Path:
    tracked = ", ".join(f"{name} `{symbol}`" for symbol, name in stock_map.items())
    note = f"""# A股量化预测系统交付说明

生成时间：{generated_at}

## 快速入口

- `dashboard.html`：本地总览页面，适合直接查看结果
- `a_share_trend_report.txt`：文本版分析报告，适合邮件正文或存档
- `a_share_prediction_package.zip`：完整交付附件包
- `system_manifest.json`：本次运行产物清单与摘要

## 项目说明文档

- `项目说明文档.md`：中文项目说明入口
- `README.md`：快速上手说明
- `PROJECT_GUIDE.md`：项目导览说明
- `SYSTEM_DOCUMENTATION.md`：完整项目说明文档
- `start_a_share_system.ps1`：Windows 下一键启动本地控制台服务
- `check_a_share_system.ps1`：Windows 下一键系统体检脚本，检查 URL、关键产物、数据健康和重点股票覆盖
- `run_a_share_refresh.ps1`：手动或定时刷新系统，并写入 `scheduled_refresh.log`
- `install_a_share_daily_task.ps1`：安装 Windows 每日定时刷新任务
- `uninstall_a_share_daily_task.ps1`：卸载 Windows 每日定时刷新任务
- `项目文档记录.md`：确认项目说明文档已纳入本次交付记录

## 关键数据输出

- `a_share_index_predictions_latest.csv`：宽基指数最新预测
- `data_health.csv`：数据健康门禁，检查核心产物是否缺失、过期或行数异常
- `daily_decision_snapshot.csv`：每日决策摘要，优先查看的综合结论入口
- `policy_international_matrix.csv`：政策主题、国际联动、板块机会和高位风险综合研判矩阵
- `focus_stock_playbook.csv`：重点股票池操作剧本，汇总观察条件、失效条件、仓位上限、风控和关键解释因子
- `industry_predictions_latest.csv`：行业指数最新预测
- `watchlist_stock_focus.csv`：重点股票关注结果
- `international_context_latest.csv`：最新国际联动快照
- `international_market_context.csv`：重点股模块使用的国际上下文历史序列
- `live_prediction_ledger.csv`：真实运行预测台账
- `live_prediction_scorecard.csv`：真实运行预测评分卡
- `live_prediction_pending.csv`：待次日回填的最新预测
- `prediction_confidence_intervals.csv`：当前信号对应历史同概率区间的真实上涨率和置信边界
- `model_feature_importance.csv`：模型整体特征敏感度
- `latest_signal_explanations.csv`：当前最新信号的主要推高/压低因子
- `validation_monitor_summary.csv`：样本外信号监控摘要
- `validation_monitor_recent_daily.csv`：近期监控日历
- `index_symbol_model_selection.csv`：宽基指数的分指数模型选择结果
- `sector_industry_rebound_candidates.csv`：行业反弹候选
- `sector_industry_high_risk.csv`：行业高位风险

## 当前重点关注

- 重点股票：{tracked}
- 宽基指数模块已支持分指数自动选型
- 重点股票模块已启用国际联动上下文增强
- 页面查看路径：`D:\\Codex—Project\\artifacts\\dashboard.html`
- 打包附件路径：`D:\\Codex—Project\\artifacts\\a_share_prediction_package.zip`
- 本地控制台地址：`http://127.0.0.1:8787/`

## 数据源说明

系统优先使用当前环境下可稳定访问的数据源。部分网页型行情接口可能受签名、Cookie、限流、代理和反爬影响，因此系统内置了多源回退和本地缓存机制，避免因为单个接口波动导致整套流程中断。

## 使用提醒

系统输出属于概率信号和风险参考，不构成投资建议。建议结合仓位控制、止损、公告、财报和市场环境一起使用。
"""

    path = output_dir / "DELIVERY_NOTE.md"
    path.write_text(note, encoding="utf-8")
    return path


def run_full_refresh(
    *,
    output_dir: str | Path = "artifacts",
    index_symbols: Iterable[str] = DEFAULT_INDEX_SYMBOLS,
    stock_symbols: Iterable[str] | None = None,
    index_start_date: str | None = None,
    stock_start_date: str = "20150101",
    end_date: str | None = None,
    model_type: str = "logistic",
    run_validation: bool = True,
    recency_weight_halflife_days: float | None = None,
    recency_weight_min: float = 0.05,
    progress_callback: ProgressCallback | None = None,
) -> RefreshResult:
    """Run the complete local A-share prediction workflow."""

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    _notify(progress_callback, "开始刷新本地A股预测系统")
    started_at_dt = datetime.now()
    started_at = started_at_dt.strftime("%Y-%m-%d %H:%M:%S")
    generated_at = started_at
    stock_map = _parse_stock_specs(stock_symbols)
    calibration_application_rows: list[dict[str, object]] = []

    _notify(progress_callback, "下载宽基指数历史数据")
    index_panel_path = output / "a_share_index_panel.csv"
    index_panel = save_index_panel_csv(
        index_panel_path,
        symbols=index_symbols,
        start_date=index_start_date,
        end_date=end_date,
    )

    _notify(progress_callback, "下载行业指数历史数据")
    industry_panel_path = output / "a_share_industry_panel.csv"
    try:
        industry_panel = save_ths_industry_panel_csv(
            industry_panel_path,
            end_date=end_date or "20500101",
        )
    except Exception:
        if industry_panel_path.exists():
            industry_panel = pd.read_csv(industry_panel_path)
        else:
            raise

    _notify(progress_callback, "下载重点股票历史数据")
    stock_panel_path = output / "watchlist_stock_panel.csv"
    try:
        stock_panel = save_stock_panel_csv(
            stock_panel_path,
            symbols=stock_map,
            start_date=stock_start_date,
            end_date=end_date or "20500101",
            adjust="qfq",
        )
    except Exception:
        if stock_panel_path.exists():
            stock_panel = pd.read_csv(stock_panel_path)
        else:
            raise

    _notify(progress_callback, "生成国际市场联动上下文")
    market_context_path = output / "international_market_context.csv"
    market_context_snapshot_path = output / "international_context_latest.csv"
    try:
        watchlist_context_start = pd.to_datetime(stock_panel["date"]).min()
        watchlist_context_end = max(
            pd.to_datetime(index_panel["date"]).max(),
            pd.to_datetime(industry_panel["date"]).max(),
            pd.to_datetime(stock_panel["date"]).max(),
        )
        market_context_path, market_context_snapshot_path, market_context, market_context_snapshot = save_market_context_artifacts(
            output_dir=output,
            start_date=watchlist_context_start,
            end_date=watchlist_context_end,
        )
    except Exception:
        if market_context_path.exists() and market_context_snapshot_path.exists():
            market_context = pd.read_csv(market_context_path)
            market_context_snapshot = pd.read_csv(market_context_snapshot_path)
        else:
            raise

    if run_validation:
        _notify(progress_callback, "执行宽基指数样本外验证并选择模型")
        for candidate_model in INDEX_BASE_MODEL_CANDIDATES:
            validation_output = walk_forward_validate(
                index_panel,
                model_type=candidate_model,
                recency_weight_halflife_days=recency_weight_halflife_days,
                recency_weight_min=recency_weight_min,
            )
            save_walk_forward_outputs(validation_output, _validation_dir(output, "index", candidate_model))
        _run_index_per_symbol_validation(
            index_panel,
            output=output,
            recency_weight_halflife_days=recency_weight_halflife_days,
            recency_weight_min=recency_weight_min,
        )
        index_model_type, index_threshold, index_validation_summary_path, index_selection_scorecard = _load_index_validation_config(
            output
        )
        index_summary = (
            pd.read_csv(index_validation_summary_path) if index_validation_summary_path.exists() else pd.DataFrame()
        )
        index_validation_dir = _validation_dir(output, "index", index_model_type)
        _sync_selected_validation_files(index_validation_dir, output)
    else:
        _notify(progress_callback, "加载已保存的宽基指数验证配置")
        index_model_type, index_threshold, index_validation_summary_path, index_selection_scorecard = _load_index_validation_config(
            output
        )
        index_summary = (
            pd.read_csv(index_validation_summary_path) if index_validation_summary_path.exists() else pd.DataFrame()
        )
        _sync_selected_validation_files(_validation_dir(output, "index", index_model_type), output)

    _notify(progress_callback, "训练宽基指数模型并生成最新预测")
    index_model_path = output / "a_share_index_model.pkl"
    index_symbol_selection = _load_index_symbol_model_selection(output)
    if index_model_type == "per_symbol_auto":
        model_by_symbol = {
            str(row["symbol"]): str(row["model_type"])
            for row in index_symbol_selection.to_dict(orient="records")
        }
        threshold_by_symbol = {
            str(row["symbol"]): float(row.get("selected_threshold", index_threshold))
            for row in index_symbol_selection.to_dict(orient="records")
        }
        index_pipeline = PerSymbolModelSelectorPipeline(
            symbol_col="symbol",
            model_by_symbol=model_by_symbol,
            threshold_by_symbol=threshold_by_symbol,
            recency_weight_halflife_days=recency_weight_halflife_days,
            recency_weight_min=recency_weight_min,
        )
        index_pipeline.fit_final(index_panel)
        index_pipeline.save(index_model_path)
    else:
        index_pipeline, _ = train_pipeline(
            index_panel,
            decision_threshold=index_threshold,
            model_type=index_model_type,
            recency_weight_halflife_days=recency_weight_halflife_days,
            recency_weight_min=recency_weight_min,
        )
        index_pipeline.fit_final(index_panel)
        index_pipeline.save(index_model_path)
    index_predictions = index_pipeline.predict_frame(index_panel)
    index_validation_predictions_path = _validation_dir(output, "index", index_model_type) / "walk_forward_predictions.csv"
    index_validation_predictions = (
        pd.read_csv(index_validation_predictions_path) if index_validation_predictions_path.exists() else pd.DataFrame()
    )
    index_predictions, index_calibration_row = apply_probability_calibration_to_frame(
        index_predictions,
        validation_predictions=index_validation_predictions,
        module_key="index",
        module_name="宽基指数",
        model_type=index_model_type,
    )
    calibration_application_rows.append(index_calibration_row)
    index_predictions_path = output / "a_share_index_predictions_full.csv"
    index_latest_path = output / "a_share_index_predictions_latest.csv"
    index_predictions.to_csv(index_predictions_path, index=False, encoding="utf-8-sig")
    index_latest = _latest_index_predictions(index_predictions, index_latest_path)

    if run_validation:
        _notify(progress_callback, "执行行业指数样本外验证并选择模型")
        for candidate_model in INDUSTRY_MODEL_CANDIDATES:
            validation_output = walk_forward_validate(
                industry_panel,
                model_type=candidate_model,
                recency_weight_halflife_days=recency_weight_halflife_days,
                recency_weight_min=recency_weight_min,
            )
            save_walk_forward_outputs(validation_output, _validation_dir(output, "industry", candidate_model))
        industry_model_type, industry_threshold, industry_validation_summary_path, industry_selection_scorecard = _load_industry_validation_config(
            output
        )
        industry_summary = (
            pd.read_csv(industry_validation_summary_path) if industry_validation_summary_path.exists() else pd.DataFrame()
        )
    else:
        _notify(progress_callback, "加载已保存的行业指数验证配置")
        industry_model_type, industry_threshold, industry_validation_summary_path, industry_selection_scorecard = _load_industry_validation_config(
            output
        )
        industry_summary = (
            pd.read_csv(industry_validation_summary_path) if industry_validation_summary_path.exists() else pd.DataFrame()
        )

    _notify(progress_callback, "训练行业指数模型并生成最新预测")
    industry_validation_predictions_path = _validation_dir(output, "industry", industry_model_type) / "walk_forward_predictions.csv"
    industry_threshold_policy_path = output / "industry_threshold_policy_audit.csv"
    industry_threshold, industry_threshold_policy = _select_operating_threshold_from_validation(
        industry_validation_predictions_path,
        default_threshold=industry_threshold,
        output_path=industry_threshold_policy_path,
        module_key="industry",
        module_name="琛屼笟瓒嬪娍",
        model_type=industry_model_type,
    )
    _apply_operating_threshold_to_validation_predictions(
        industry_validation_predictions_path,
        threshold=industry_threshold,
        policy=str(industry_threshold_policy.get("threshold_policy", "default_validation_threshold")),
    )
    if not industry_selection_scorecard.empty and "selected" in industry_selection_scorecard.columns:
        selected_mask = industry_selection_scorecard["selected"].astype(str).str.lower().isin({"true", "1", "yes"})
        industry_selection_scorecard.loc[selected_mask, "selected_threshold"] = float(industry_threshold)
        industry_selection_scorecard.loc[selected_mask, "threshold_policy"] = industry_threshold_policy.get("threshold_policy")
        industry_selection_scorecard.loc[selected_mask, "threshold_policy_reason"] = industry_threshold_policy.get("reason")
    industry_model_path = output / "industry_model.pkl"
    industry_pipeline, _ = train_pipeline(
        industry_panel,
        decision_threshold=industry_threshold,
        model_type=industry_model_type,
        recency_weight_halflife_days=recency_weight_halflife_days,
        recency_weight_min=recency_weight_min,
    )
    industry_pipeline.fit_final(industry_panel)
    industry_pipeline.save(industry_model_path)
    industry_predictions = industry_pipeline.predict_frame(industry_panel)
    industry_validation_predictions_path = _validation_dir(output, "industry", industry_model_type) / "walk_forward_predictions.csv"
    industry_validation_predictions = (
        pd.read_csv(industry_validation_predictions_path) if industry_validation_predictions_path.exists() else pd.DataFrame()
    )
    industry_predictions, industry_calibration_row = apply_probability_calibration_to_frame(
        industry_predictions,
        validation_predictions=industry_validation_predictions,
        module_key="industry",
        module_name="行业趋势",
        model_type=industry_model_type,
    )
    calibration_application_rows.append(industry_calibration_row)
    industry_predictions_path = output / "industry_predictions_full.csv"
    industry_latest_path = output / "industry_predictions_latest.csv"
    industry_predictions.to_csv(industry_predictions_path, index=False, encoding="utf-8-sig")
    industry_latest = _latest_named_predictions(
        industry_predictions,
        industry_panel,
        industry_latest_path,
        name_col="industry_name",
        output_name_col="industry_name",
    )

    if run_validation:
        _notify(progress_callback, "执行重点股票样本外验证并选择模型")
        for candidate_model in WATCHLIST_BASE_MODEL_CANDIDATES:
            validation_output = walk_forward_validate(
                stock_panel,
                model_type=candidate_model,
                use_market_context=WATCHLIST_USE_MARKET_CONTEXT,
                market_context=market_context,
                recency_weight_halflife_days=recency_weight_halflife_days,
                recency_weight_min=recency_weight_min,
            )
            save_walk_forward_outputs(validation_output, _validation_dir(output, "watchlist", candidate_model))
        _run_watchlist_per_symbol_validation(
            stock_panel,
            output=output,
            stock_map=stock_map,
            market_context=market_context,
            recency_weight_halflife_days=recency_weight_halflife_days,
            recency_weight_min=recency_weight_min,
        )
        watchlist_model_type, watchlist_threshold, watchlist_validation_summary_path, watchlist_selection_scorecard = _load_watchlist_validation_config(
            output,
            stock_map,
        )
    else:
        _notify(progress_callback, "加载已保存的重点股票验证配置")
        watchlist_model_type, watchlist_threshold, watchlist_validation_summary_path, watchlist_selection_scorecard = _load_watchlist_validation_config(
            output,
            stock_map,
        )
        if watchlist_model_type == "per_symbol_auto":
            missing_symbols = _missing_watchlist_symbol_selections(output, stock_map)
            if missing_symbols:
                missing_labels = "、".join(f"{stock_map.get(symbol, symbol)}({symbol})" for symbol in missing_symbols)
                _notify(progress_callback, f"补跑新增重点股分股验证：{missing_labels}")
                _run_watchlist_per_symbol_validation(
                    stock_panel,
                    output=output,
                    stock_map=stock_map,
                    market_context=market_context,
                    recency_weight_halflife_days=recency_weight_halflife_days,
                    recency_weight_min=recency_weight_min,
                    symbols=missing_symbols,
                    merge_existing=True,
                    candidate_models=WATCHLIST_INCREMENTAL_MODEL_CANDIDATES,
                )
                watchlist_model_type, watchlist_threshold, watchlist_validation_summary_path, watchlist_selection_scorecard = _load_watchlist_validation_config(
                    output,
                    stock_map,
                )

    _notify(progress_callback, "训练重点股票模型并生成关注列表")
    watchlist_model_path = output / "watchlist_stock_model.pkl"
    watchlist_symbol_selection = _load_watchlist_symbol_model_selection(output)
    if watchlist_model_type == "per_symbol_auto":
        model_by_symbol = {
            str(row["symbol"]).zfill(6): str(row["selected_model"])
            for row in watchlist_symbol_selection.to_dict(orient="records")
        }
        threshold_by_symbol = {
            str(row["symbol"]).zfill(6): float(row["selected_threshold"])
            for row in watchlist_symbol_selection.to_dict(orient="records")
        }
        watchlist_pipeline = PerSymbolTrendPipeline(
            symbol_col="symbol",
            use_market_context=WATCHLIST_USE_MARKET_CONTEXT,
            model_by_symbol=model_by_symbol,
            threshold_by_symbol=threshold_by_symbol,
            market_context_frame=market_context,
            recency_weight_halflife_days=recency_weight_halflife_days,
            recency_weight_min=recency_weight_min,
        )
        watchlist_pipeline.fit_final(stock_panel)
        watchlist_pipeline.save(watchlist_model_path)
    else:
        watchlist_pipeline, _ = train_pipeline(
            stock_panel,
            decision_threshold=watchlist_threshold,
            model_type=watchlist_model_type,
            use_market_context=WATCHLIST_USE_MARKET_CONTEXT,
            market_context_frame=market_context,
            recency_weight_halflife_days=recency_weight_halflife_days,
            recency_weight_min=recency_weight_min,
        )
        watchlist_pipeline.fit_final(stock_panel)
    watchlist_pipeline.save(watchlist_model_path)
    watchlist_predictions = watchlist_pipeline.predict_frame(stock_panel)
    watchlist_validation_predictions_path = _validation_dir(output, "watchlist", watchlist_model_type) / "walk_forward_predictions.csv"
    watchlist_validation_predictions = (
        pd.read_csv(watchlist_validation_predictions_path) if watchlist_validation_predictions_path.exists() else pd.DataFrame()
    )
    watchlist_predictions, watchlist_calibration_row = apply_probability_calibration_to_frame(
        watchlist_predictions,
        validation_predictions=watchlist_validation_predictions,
        module_key="watchlist",
        module_name="重点股票",
        model_type=watchlist_model_type,
    )
    calibration_application_rows.append(watchlist_calibration_row)
    watchlist_predictions_path = output / "watchlist_stock_predictions_full.csv"
    watchlist_latest_path = output / "watchlist_stock_predictions_latest.csv"
    watchlist_predictions.to_csv(watchlist_predictions_path, index=False, encoding="utf-8-sig")
    watchlist_latest = _latest_stock_predictions(watchlist_predictions, stock_panel, watchlist_latest_path)

    watchlist_focus_path = output / "watchlist_stock_focus.csv"
    watchlist_focus = build_watchlist_focus(stock_panel, watchlist_predictions, output_path=watchlist_focus_path)

    calibration_application_artifacts = save_probability_calibration_application_summary(
        calibration_application_rows,
        output / "probability_calibration_application.csv",
    )

    _notify(progress_callback, "计算板块资金流、反弹机会与高位风险")
    sector_snapshot = save_sector_snapshot(output, industry_prediction_path=industry_latest_path)

    selection_scorecard = pd.concat(
        [index_selection_scorecard, industry_selection_scorecard, watchlist_selection_scorecard],
        ignore_index=True,
    )
    selection_scorecard_path = output / "model_selection_scorecard.csv"
    selection_scorecard.to_csv(selection_scorecard_path, index=False, encoding="utf-8-sig")

    _notify(progress_callback, "更新真实运行预测台账")
    live_ledger_artifacts = build_live_prediction_ledger(
        output_dir=output,
        generated_at=generated_at,
        latest_sources={
            "index": {
                "latest_path": index_latest_path,
                "module_name": "宽基指数",
                "model_type": index_model_type,
                "entity_col": "index_name",
            },
            "industry": {
                "latest_path": industry_latest_path,
                "module_name": "行业趋势",
                "model_type": industry_model_type,
                "entity_col": "industry_name",
            },
            "watchlist": {
                "latest_path": watchlist_latest_path,
                "module_name": "重点股票",
                "model_type": watchlist_model_type,
                "entity_col": "stock_name",
                "zero_pad_symbol": True,
            },
        },
        panel_sources={
            "index": index_panel,
            "industry": industry_panel,
            "watchlist": stock_panel,
        },
    )

    _notify(progress_callback, "同步项目文档与交付说明")
    docs = _copy_project_docs(output)
    delivery_note_path = _build_delivery_note(output, generated_at=generated_at, stock_map=stock_map)
    docs["delivery_note"] = delivery_note_path
    project_document_record_path = _build_project_document_record(
        output,
        generated_at=generated_at,
        docs=docs,
        stock_map=stock_map,
        index_model_type=index_model_type,
        industry_model_type=industry_model_type,
        watchlist_model_type=watchlist_model_type,
    )
    docs["project_document_record"] = project_document_record_path

    _notify(progress_callback, "生成样本外信号监控摘要")
    monitor_artifacts = build_validation_monitor_outputs(
        output_dir=output,
        prediction_sources={
            "index": {
                "predictions_path": _validation_dir(output, "index", index_model_type) / "walk_forward_predictions.csv",
                "module_name": "宽基指数",
                "model_type": index_model_type,
                "name_map": INDEX_NAMES,
            },
            "industry": {
                "predictions_path": _validation_dir(output, "industry", industry_model_type) / "walk_forward_predictions.csv",
                "module_name": "行业趋势",
                "model_type": industry_model_type,
            },
            "watchlist": {
                "predictions_path": _validation_dir(output, "watchlist", watchlist_model_type) / "walk_forward_predictions.csv",
                "module_name": "重点股票",
                "model_type": watchlist_model_type,
                "name_map": stock_map,
            },
        },
    )

    _notify(progress_callback, "生成文本报告与本地可视化页面")
    market_regime_artifacts = build_market_regime_validation(
        output_dir=output,
        index_panel=index_panel,
        prediction_sources={
            "index": {
                "predictions_path": _validation_dir(output, "index", index_model_type) / "walk_forward_predictions.csv",
                "module_name": "Index",
                "model_type": index_model_type,
                "name_map": INDEX_NAMES,
            },
            "industry": {
                "predictions_path": _validation_dir(output, "industry", industry_model_type) / "walk_forward_predictions.csv",
                "module_name": "Industry",
                "model_type": industry_model_type,
            },
            "watchlist": {
                "predictions_path": _validation_dir(output, "watchlist", watchlist_model_type) / "walk_forward_predictions.csv",
                "module_name": "Watchlist",
                "model_type": watchlist_model_type,
                "name_map": stock_map,
            },
        },
    )
    model_health_path = output / "model_health.csv"
    model_health = build_model_health(
        validation_monitor=monitor_artifacts.summary,
        live_scorecard=live_ledger_artifacts.scorecard,
        output_path=model_health_path,
    )
    calibration_prediction_sources = {
        "index": {
            "predictions_path": _validation_dir(output, "index", index_model_type) / "walk_forward_predictions.csv",
            "module_name": "\u5bbd\u57fa\u6307\u6570",
            "model_type": index_model_type,
        },
        "industry": {
            "predictions_path": _validation_dir(output, "industry", industry_model_type) / "walk_forward_predictions.csv",
            "module_name": "\u884c\u4e1a\u8d8b\u52bf",
            "model_type": industry_model_type,
        },
        "watchlist": {
            "predictions_path": _validation_dir(output, "watchlist", watchlist_model_type) / "walk_forward_predictions.csv",
            "module_name": "\u91cd\u70b9\u80a1\u7968",
            "model_type": watchlist_model_type,
        },
    }
    calibration_artifacts = build_probability_calibration_outputs(
        output_dir=output,
        prediction_sources=calibration_prediction_sources,
    )
    calibration_method_comparison_path = output / "probability_calibration_method_comparison.csv"
    calibration_method_comparison_artifacts = build_probability_calibration_method_comparison(
        output_path=calibration_method_comparison_path,
        prediction_sources=calibration_prediction_sources,
    )
    regime_threshold_lookup_path = output / "market_regime_threshold_delta_lookup.csv"
    market_regime_threshold_lookup_artifacts = build_market_regime_threshold_lookup(
        output_path=regime_threshold_lookup_path,
        market_regime_daily=market_regime_artifacts.daily,
        prediction_sources={
            "index": {
                "predictions_path": _validation_dir(output, "index", index_model_type) / "walk_forward_predictions.csv",
                "model_type": index_model_type,
            },
            "industry": {
                "predictions_path": _validation_dir(output, "industry", industry_model_type) / "walk_forward_predictions.csv",
                "model_type": industry_model_type,
            },
            "watchlist": {
                "predictions_path": _validation_dir(output, "watchlist", watchlist_model_type) / "walk_forward_predictions.csv",
                "model_type": watchlist_model_type,
            },
        },
    )
    regime_threshold_stability_path = output / "market_regime_threshold_stability.csv"
    market_regime_threshold_stability_artifacts = build_market_regime_threshold_stability(
        output_path=regime_threshold_stability_path,
        market_regime_daily=market_regime_artifacts.daily,
        threshold_delta_lookup=market_regime_threshold_lookup_artifacts.frame,
        prediction_sources={
            "index": {
                "predictions_path": _validation_dir(output, "index", index_model_type) / "walk_forward_predictions.csv",
                "model_type": index_model_type,
            },
            "industry": {
                "predictions_path": _validation_dir(output, "industry", industry_model_type) / "walk_forward_predictions.csv",
                "model_type": industry_model_type,
            },
            "watchlist": {
                "predictions_path": _validation_dir(output, "watchlist", watchlist_model_type) / "walk_forward_predictions.csv",
                "model_type": watchlist_model_type,
            },
        },
    )
    regime_trade_gate_path = output / "market_regime_trade_gate.csv"
    market_regime_gate_artifacts = build_market_regime_gate(
        market_regime_validation=market_regime_artifacts.summary,
        market_regime_daily=market_regime_artifacts.daily,
        model_health=model_health,
        live_scorecard=live_ledger_artifacts.scorecard,
        calibration_summary=calibration_artifacts.summary,
        threshold_delta_lookup=market_regime_threshold_lookup_artifacts.frame,
        threshold_delta_stability=market_regime_threshold_stability_artifacts.frame,
        output_path=regime_trade_gate_path,
    )
    reliability_alerts_path = output / "prediction_reliability_alerts.csv"
    reliability_alerts = build_reliability_alerts(
        model_health=model_health,
        calibration_summary=calibration_artifacts.summary,
        calibration_application=calibration_application_artifacts.summary,
        live_scorecard=live_ledger_artifacts.scorecard,
        output_path=reliability_alerts_path,
    )
    overnight_signal_path = output / "overnight_us_market_signal.csv"
    overnight_signal = build_overnight_us_market_signal(
        output_path=overnight_signal_path,
        market_context_path=market_context_snapshot_path,
    )
    final_decisions_path = output / "final_signal_decisions.csv"
    final_decisions = build_final_signal_decisions(
        index_latest=index_latest,
        industry_latest=industry_latest,
        watchlist_focus=watchlist_focus,
        reliability_alerts=reliability_alerts,
        regime_gate=market_regime_gate_artifacts.frame,
        overnight_market_signal=overnight_signal.frame,
        output_path=final_decisions_path,
    )
    trade_gate_summary_path = output / "prediction_trade_gate.csv"
    trade_gate_summary = build_trade_gate_summary(
        final_decisions_path=final_decisions_path,
        reliability_alerts_path=reliability_alerts_path,
        output_path=trade_gate_summary_path,
    )
    institution_summary_path = output / "institution_holding_summary.csv"
    institution_detail_path = output / "institution_holding_detail.csv"
    institution_summary, institution_detail = build_institution_holding_profiles(
        watchlist_path=watchlist_focus_path,
        final_decisions_path=final_decisions_path,
        output_summary_path=institution_summary_path,
        output_detail_path=institution_detail_path,
    )
    prediction_confidence_path = output / "prediction_confidence_intervals.csv"
    prediction_confidence = build_prediction_confidence_intervals(
        final_decisions=final_decisions,
        calibration_bins=calibration_artifacts.bins,
        output_path=prediction_confidence_path,
    )
    feature_importance_path = output / "model_feature_importance.csv"
    signal_explanations_path = output / "latest_signal_explanations.csv"
    explainability_artifacts = build_model_explainability(
        output_dir=output,
        feature_importance_output_path=feature_importance_path,
        signal_explanations_output_path=signal_explanations_path,
        final_decisions_path=final_decisions_path,
    )
    policy_matrix_path = output / "policy_international_matrix.csv"
    policy_matrix = build_policy_international_matrix(
        output_path=policy_matrix_path,
        industry_rebound_path=output / "sector_industry_rebound_candidates.csv",
        concept_rebound_path=output / "sector_concept_rebound_candidates.csv",
        industry_risk_path=output / "sector_industry_high_risk.csv",
        concept_risk_path=output / "sector_concept_high_risk.csv",
        market_context_path=market_context_snapshot_path,
        watchlist_path=watchlist_focus_path,
    )
    focus_playbook_path = output / "focus_stock_playbook.csv"
    focus_playbook = build_focus_stock_playbook(
        output_path=focus_playbook_path,
        watchlist_path=watchlist_focus_path,
        final_decisions_path=final_decisions_path,
        prediction_confidence_path=prediction_confidence_path,
        signal_explanations_path=signal_explanations_path,
        policy_matrix_path=policy_matrix_path,
        market_context_path=market_context_snapshot_path,
    )
    interim_generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    watchlist_sector_confirmation_path = output / "watchlist_sector_confirmation.csv"
    watchlist_sector_confirmation = build_watchlist_sector_confirmation(
        output_path=watchlist_sector_confirmation_path,
        watchlist_path=watchlist_focus_path,
        industry_flow_path=output / "sector_industry_fund_flow.csv",
        concept_flow_path=output / "sector_concept_fund_flow.csv",
        generated_at=interim_generated_at,
    )
    watchlist_profit_rank_path = output / "watchlist_profit_rank.csv"
    watchlist_profit_rank = build_watchlist_profit_rank(
        output_path=watchlist_profit_rank_path,
        watchlist_path=watchlist_focus_path,
        final_decisions_path=final_decisions_path,
        focus_playbook_path=focus_playbook_path,
        prediction_confidence_path=prediction_confidence_path,
        watchlist_symbol_model_selection_path=_watchlist_symbol_model_selection_path(output),
        live_scorecard_path=live_ledger_artifacts.scorecard_path,
        sector_confirmation_path=watchlist_sector_confirmation_path,
    )
    watchlist_reversal_setup_path = output / "watchlist_reversal_setup.csv"
    watchlist_reversal_setup = build_watchlist_reversal_setup(
        output_path=watchlist_reversal_setup_path,
        stock_panel_path=stock_panel_path,
        watchlist_path=watchlist_focus_path,
        profit_rank_path=watchlist_profit_rank_path,
        sector_confirmation_path=watchlist_sector_confirmation_path,
        generated_at=interim_generated_at,
    )
    watchlist_morning_plan_path = output / "watchlist_morning_plan.csv"
    watchlist_tomorrow_feedback_gate_path = output / "watchlist_tomorrow_feedback_gate.csv"
    watchlist_composite_confirmation_gate_path = output / "watchlist_composite_confirmation_gate.csv"
    overnight_signal_ledger_path = output / "overnight_us_signal_ledger.csv"
    overnight_signal_scorecard_path = output / "overnight_us_signal_scorecard.csv"
    watchlist_live_confirmation_gate_path = output / "watchlist_live_confirmation_gate.csv"
    watchlist_morning_plan = build_watchlist_morning_plan(
        output_path=watchlist_morning_plan_path,
        watchlist_path=watchlist_focus_path,
        profit_rank_path=watchlist_profit_rank_path,
        sector_confirmation_path=watchlist_sector_confirmation_path,
        reversal_setup_path=watchlist_reversal_setup_path,
        stock_panel_path=stock_panel_path,
        tomorrow_feedback_gate_path=watchlist_tomorrow_feedback_gate_path,
        generated_at=interim_generated_at,
    )
    market_volume = build_market_volume_signal(output_dir=output, generated_at=interim_generated_at)
    watchlist_intraday_path = output / "watchlist_intraday_snapshot.csv"
    try:
        watchlist_intraday = fetch_watchlist_intraday_snapshot(output_path=watchlist_intraday_path)
    except Exception as exc:  # pragma: no cover - network dependent
        watchlist_intraday = pd.DataFrame([
            {
                "generated_at": interim_generated_at,
                "symbol": "",
                "stock_name": "",
                "current_price": float("nan"),
                "pct_change": float("nan"),
                "quote_status": "unavailable",
                "error": f"{type(exc).__name__}: {exc}",
            }
        ])
        watchlist_intraday.to_csv(watchlist_intraday_path, index=False, encoding="utf-8-sig")
    watchlist_intraday_action_path = output / "watchlist_intraday_action.csv"
    watchlist_intraday_action = build_watchlist_intraday_action(
        intraday_snapshot=watchlist_intraday,
        final_decisions=final_decisions_path,
        morning_plan=watchlist_morning_plan_path,
        reversal_setup=watchlist_reversal_setup_path,
        profit_rank=watchlist_profit_rank_path,
        output_path=watchlist_intraday_action_path,
    )
    session_signal_gate_path = output / "session_signal_gate.csv"
    session_signal_gate = build_session_signal_gate(
        output_path=session_signal_gate_path,
        final_decisions=final_decisions,
        market_volume_signal=market_volume.summary,
        watchlist_intraday_snapshot=watchlist_intraday,
        generated_at=interim_generated_at,
    )
    watchlist_opening_execution_path = output / "watchlist_opening_execution.csv"
    watchlist_opening_execution = build_watchlist_opening_execution(
        output_path=watchlist_opening_execution_path,
        intraday_snapshot=watchlist_intraday,
        morning_plan=watchlist_morning_plan,
        intraday_action=watchlist_intraday_action,
        session_signal_gate=session_signal_gate,
    )
    watchlist_position_sizing_path = output / "watchlist_position_sizing.csv"
    watchlist_position_sizing = build_watchlist_position_sizing(
        output_path=watchlist_position_sizing_path,
        opening_execution=watchlist_opening_execution,
    )
    watchlist_execution_intraday_review_path = output / "watchlist_execution_intraday_review.csv"
    watchlist_execution_intraday_review = build_watchlist_execution_intraday_review(
        output_path=watchlist_execution_intraday_review_path,
        opening_execution=watchlist_opening_execution,
        intraday_snapshot=watchlist_intraday,
        position_sizing=watchlist_position_sizing,
        generated_at=interim_generated_at,
    )
    watchlist_profit_rank = build_watchlist_profit_rank(
        output_path=watchlist_profit_rank_path,
        watchlist_path=watchlist_focus_path,
        final_decisions_path=final_decisions_path,
        focus_playbook_path=focus_playbook_path,
        prediction_confidence_path=prediction_confidence_path,
        watchlist_symbol_model_selection_path=_watchlist_symbol_model_selection_path(output),
        live_scorecard_path=live_ledger_artifacts.scorecard_path,
        sector_confirmation_path=watchlist_sector_confirmation_path,
        watchlist_execution_intraday_review_path=watchlist_execution_intraday_review_path,
        generated_at=interim_generated_at,
    )
    watchlist_execution_ledger_path = output / "watchlist_execution_ledger.csv"
    watchlist_execution_scorecard_path = output / "watchlist_execution_scorecard.csv"
    watchlist_execution_artifacts = build_watchlist_execution_ledger(
        output_path=watchlist_execution_ledger_path,
        scorecard_output_path=watchlist_execution_scorecard_path,
        opening_execution=watchlist_opening_execution,
        position_sizing=watchlist_position_sizing,
        stock_panel=stock_panel,
        existing_ledger=watchlist_execution_ledger_path,
        generated_at=interim_generated_at,
    )
    watchlist_event_evidence_path = output / "watchlist_event_evidence.csv"
    watchlist_event_evidence = build_watchlist_event_evidence(
        output_path=watchlist_event_evidence_path,
        watchlist_path=watchlist_focus_path,
        generated_at=interim_generated_at,
    )
    watchlist_event_impact_path = output / "watchlist_event_impact.csv"
    watchlist_event_impact = build_watchlist_event_impact(
        output_path=watchlist_event_impact_path,
        event_evidence_path=watchlist_event_evidence_path,
        stock_panel_path=stock_panel_path,
        generated_at=interim_generated_at,
    )
    watchlist_move_attribution_path = output / "watchlist_move_attribution.csv"
    watchlist_move_attribution = build_watchlist_move_attribution(
        output_path=watchlist_move_attribution_path,
        watchlist_path=watchlist_focus_path,
        stock_panel_path=stock_panel_path,
        watchlist_profit_rank_path=watchlist_profit_rank_path,
        signal_explanations_path=signal_explanations_path,
        event_evidence_path=watchlist_event_evidence_path,
        policy_matrix_path=policy_matrix_path,
        market_volume_path=market_volume.csv_path,
        generated_at=interim_generated_at,
    )
    data_health_path = output / "data_health.csv"
    data_health = build_data_health_report(
        output_dir=output,
        output_path=data_health_path,
    )
    data_freshness_audit_path = output / "data_freshness_audit.csv"
    data_freshness_audit = build_data_freshness_audit(
        output_dir=output,
        output_path=data_freshness_audit_path,
    )
    agent_self_review_path = output / "agent_daily_self_review.csv"
    agent_self_review = build_agent_daily_self_review(
        output_path=agent_self_review_path,
        final_decisions=final_decisions,
        data_health=data_health,
        data_freshness_audit=data_freshness_audit,
        reliability_alerts=reliability_alerts,
        model_health=model_health,
        trade_gate_summary=trade_gate_summary,
        market_volume_signal=market_volume.summary,
        live_scorecard=live_ledger_artifacts.scorecard,
        watchlist_intraday_action=watchlist_intraday_action,
        watchlist_opening_execution=watchlist_opening_execution,
        watchlist_execution_scorecard=watchlist_execution_artifacts.scorecard,
        watchlist_execution_intraday_review=watchlist_execution_intraday_review,
        watchlist_profit_rank=watchlist_profit_rank,
        prediction_confidence=prediction_confidence,
        market_regime_trade_gate=market_regime_gate_artifacts.frame,
        calibration_method_comparison=calibration_method_comparison_artifacts.frame,
        generated_at=interim_generated_at,
    )
    watchlist_tomorrow_feedback_gate = build_watchlist_tomorrow_feedback_gate(
        output_path=watchlist_tomorrow_feedback_gate_path,
        agent_self_review=agent_self_review,
        watchlist_execution_intraday_review=watchlist_execution_intraday_review,
        watchlist_execution_scorecard=watchlist_execution_artifacts.scorecard,
        watchlist_profit_rank=watchlist_profit_rank,
        generated_at=interim_generated_at,
    )
    watchlist_morning_plan = build_watchlist_morning_plan(
        output_path=watchlist_morning_plan_path,
        watchlist_path=watchlist_focus_path,
        profit_rank_path=watchlist_profit_rank_path,
        sector_confirmation_path=watchlist_sector_confirmation_path,
        reversal_setup_path=watchlist_reversal_setup_path,
        stock_panel_path=stock_panel_path,
        tomorrow_feedback_gate_path=watchlist_tomorrow_feedback_gate_path,
        generated_at=interim_generated_at,
    )
    watchlist_composite_confirmation_gate = build_watchlist_composite_confirmation_gate(
        output_path=watchlist_composite_confirmation_gate_path,
        overnight_us_market_signal=overnight_signal.frame,
        overnight_signal_scorecard=overnight_signal_scorecard_path,
        market_volume_signal=market_volume.summary,
        watchlist_tomorrow_feedback_gate=watchlist_tomorrow_feedback_gate,
        watchlist_profit_rank=watchlist_profit_rank,
        watchlist_morning_plan=watchlist_morning_plan,
        generated_at=interim_generated_at,
    )
    overnight_signal_learning_artifacts = build_overnight_signal_learning(
        output_path=overnight_signal_ledger_path,
        scorecard_output_path=overnight_signal_scorecard_path,
        overnight_signal=overnight_signal.frame,
        composite_confirmation_gate=watchlist_composite_confirmation_gate,
        stock_panel=stock_panel,
        existing_ledger=overnight_signal_ledger_path,
        generated_at=interim_generated_at,
    )
    watchlist_live_confirmation_gate = build_watchlist_live_confirmation_gate(
        output_path=watchlist_live_confirmation_gate_path,
        session_signal_gate=session_signal_gate,
        intraday_snapshot=watchlist_intraday,
        opening_execution=watchlist_opening_execution,
        composite_confirmation_gate=watchlist_composite_confirmation_gate,
        position_sizing=watchlist_position_sizing,
        generated_at=interim_generated_at,
    )
    watchlist_live_gate_ledger_path = output / "watchlist_live_gate_ledger.csv"
    watchlist_live_gate_scorecard_path = output / "watchlist_live_gate_scorecard.csv"
    watchlist_live_gate_artifacts = build_watchlist_live_gate_ledger(
        output_path=watchlist_live_gate_ledger_path,
        scorecard_output_path=watchlist_live_gate_scorecard_path,
        live_confirmation_gate=watchlist_live_confirmation_gate,
        stock_panel=stock_panel,
        existing_ledger=watchlist_live_gate_ledger_path,
        generated_at=interim_generated_at,
    )
    decision_snapshot_path = output / "daily_decision_snapshot.csv"
    decision_snapshot_artifacts = build_daily_decision_snapshot(
        latest_predictions_path=index_latest_path,
        final_decisions_path=final_decisions_path,
        prediction_confidence_path=prediction_confidence_path,
        signal_explanations_path=signal_explanations_path,
        industry_rebound_path=output / "sector_industry_rebound_candidates.csv",
        concept_rebound_path=output / "sector_concept_rebound_candidates.csv",
        industry_risk_path=output / "sector_industry_high_risk.csv",
        concept_risk_path=output / "sector_concept_high_risk.csv",
        data_health_path=data_health_path,
        model_health_path=model_health_path,
        reliability_alerts_path=reliability_alerts_path,
        market_context_path=market_context_snapshot_path,
        watchlist_profit_rank_path=watchlist_profit_rank_path,
        output_path=decision_snapshot_path,
    )
    data_health = build_data_health_report(
        output_dir=output,
        output_path=data_health_path,
    )
    data_freshness_audit = build_data_freshness_audit(
        output_dir=output,
        output_path=data_freshness_audit_path,
    )
    decision_snapshot_artifacts = build_daily_decision_snapshot(
        latest_predictions_path=index_latest_path,
        final_decisions_path=final_decisions_path,
        prediction_confidence_path=prediction_confidence_path,
        signal_explanations_path=signal_explanations_path,
        industry_rebound_path=output / "sector_industry_rebound_candidates.csv",
        concept_rebound_path=output / "sector_concept_rebound_candidates.csv",
        industry_risk_path=output / "sector_industry_high_risk.csv",
        concept_risk_path=output / "sector_concept_high_risk.csv",
        data_health_path=data_health_path,
        model_health_path=model_health_path,
        reliability_alerts_path=reliability_alerts_path,
        market_context_path=market_context_snapshot_path,
        watchlist_profit_rank_path=watchlist_profit_rank_path,
        output_path=decision_snapshot_path,
    )

    report_path = output / "a_share_trend_report.txt"
    build_text_report(
        output_path=report_path,
        latest_predictions_path=index_latest_path,
        industry_candidates_path=output / "sector_industry_rebound_candidates.csv",
        concept_candidates_path=output / "sector_concept_rebound_candidates.csv",
        high_risk_industries_path=output / "sector_industry_high_risk.csv",
        high_risk_concepts_path=output / "sector_concept_high_risk.csv",
        validation_summary_path=output / "walk_forward_summary.csv",
        watchlist_path=watchlist_focus_path,
        industry_model_path=industry_latest_path,
        market_context_path=market_context_snapshot_path,
        monitor_summary_path=monitor_artifacts.summary_path,
        model_health_path=model_health_path,
        reliability_alerts_path=reliability_alerts_path,
        final_decisions_path=final_decisions_path,
        prediction_confidence_path=prediction_confidence_path,
        feature_importance_path=feature_importance_path,
        signal_explanations_path=signal_explanations_path,
        decision_snapshot_path=decision_snapshot_path,
        policy_matrix_path=policy_matrix_path,
        focus_playbook_path=focus_playbook_path,
        data_health_path=data_health_path,
        calibration_summary_path=calibration_artifacts.summary_path,
        calibration_application_path=calibration_application_artifacts.summary_path,
        live_scorecard_path=live_ledger_artifacts.scorecard_path,
        live_pending_path=live_ledger_artifacts.pending_path,
        trade_gate_summary_path=trade_gate_summary_path,
        institution_summary_path=institution_summary_path,
        institution_detail_path=institution_detail_path,
    )
    email_subject_path, email_summary_path = build_email_digest(
        subject_output_path=output / "a_share_email_subject.txt",
        body_output_path=output / "a_share_email_summary.md",
        latest_predictions_path=index_latest_path,
        industry_candidates_path=output / "sector_industry_rebound_candidates.csv",
        concept_candidates_path=output / "sector_concept_rebound_candidates.csv",
        high_risk_industries_path=output / "sector_industry_high_risk.csv",
        high_risk_concepts_path=output / "sector_concept_high_risk.csv",
        watchlist_path=watchlist_focus_path,
        market_context_path=market_context_snapshot_path,
        reliability_alerts_path=reliability_alerts_path,
        final_decisions_path=final_decisions_path,
        prediction_confidence_path=prediction_confidence_path,
        feature_importance_path=feature_importance_path,
        signal_explanations_path=signal_explanations_path,
        decision_snapshot_path=decision_snapshot_path,
        policy_matrix_path=policy_matrix_path,
        focus_playbook_path=focus_playbook_path,
        data_health_path=data_health_path,
        trade_gate_summary_path=trade_gate_summary_path,
        institution_summary_path=institution_summary_path,
        institution_detail_path=institution_detail_path,
    )

    dashboard_path = output / "dashboard.html"
    build_dashboard(
        output_path=dashboard_path,
        latest_predictions_path=index_latest_path,
        industry_candidates_path=output / "sector_industry_rebound_candidates.csv",
        concept_candidates_path=output / "sector_concept_rebound_candidates.csv",
        high_risk_industries_path=output / "sector_industry_high_risk.csv",
        high_risk_concepts_path=output / "sector_concept_high_risk.csv",
        report_path=report_path,
        validation_summary_path=output / "walk_forward_summary.csv",
        watchlist_path=watchlist_focus_path,
        industry_model_path=industry_latest_path,
        market_context_path=market_context_snapshot_path,
        overnight_market_signal_path=overnight_signal_path,
        overnight_signal_scorecard_path=overnight_signal_scorecard_path,
        monitor_summary_path=monitor_artifacts.summary_path,
        model_health_path=model_health_path,
        reliability_alerts_path=reliability_alerts_path,
        final_decisions_path=final_decisions_path,
        prediction_confidence_path=prediction_confidence_path,
        feature_importance_path=feature_importance_path,
        signal_explanations_path=signal_explanations_path,
        decision_snapshot_path=decision_snapshot_path,
        policy_matrix_path=policy_matrix_path,
        focus_playbook_path=focus_playbook_path,
        watchlist_profit_rank_path=watchlist_profit_rank_path,
        watchlist_sector_confirmation_path=watchlist_sector_confirmation_path,
        watchlist_reversal_setup_path=watchlist_reversal_setup_path,
        watchlist_morning_plan_path=watchlist_morning_plan_path,
        watchlist_tomorrow_feedback_gate_path=watchlist_tomorrow_feedback_gate_path,
        watchlist_composite_confirmation_gate_path=watchlist_composite_confirmation_gate_path,
        watchlist_live_confirmation_gate_path=watchlist_live_confirmation_gate_path,
        watchlist_live_gate_ledger_path=watchlist_live_gate_ledger_path,
        watchlist_live_gate_scorecard_path=watchlist_live_gate_scorecard_path,
        watchlist_opening_execution_path=watchlist_opening_execution_path,
        watchlist_position_sizing_path=watchlist_position_sizing_path,
        watchlist_execution_ledger_path=watchlist_execution_ledger_path,
        watchlist_execution_scorecard_path=watchlist_execution_scorecard_path,
        watchlist_move_attribution_path=watchlist_move_attribution_path,
        watchlist_event_evidence_path=watchlist_event_evidence_path,
        watchlist_event_impact_path=watchlist_event_impact_path,
        agent_self_review_path=agent_self_review_path,
        session_signal_gate_path=session_signal_gate_path,
        market_regime_threshold_stability_path=regime_threshold_stability_path,
        data_health_path=data_health_path,
        calibration_summary_path=calibration_artifacts.summary_path,
        calibration_application_path=calibration_application_artifacts.summary_path,
        calibration_method_comparison_path=calibration_method_comparison_path,
        monitor_daily_path=monitor_artifacts.recent_daily_path,
        live_scorecard_path=live_ledger_artifacts.scorecard_path,
        live_pending_path=live_ledger_artifacts.pending_path,
        trade_gate_summary_path=trade_gate_summary_path,
        institution_summary_path=institution_summary_path,
        institution_detail_path=institution_detail_path,
    )

    agent_finished_at_dt = datetime.now()
    agent_finished_at = agent_finished_at_dt.strftime("%Y-%m-%d %H:%M:%S")
    agent_duration_seconds = round((agent_finished_at_dt - started_at_dt).total_seconds(), 2)
    runtime_dependencies = build_runtime_dependency_health(output_dir=output, generated_at=agent_finished_at)
    industry_diagnostics = build_industry_model_diagnostics(
        output_dir=output,
        model_selection=selection_scorecard,
        validation_summary=monitor_artifacts.summary,
        model_health=model_health,
        calibration_summary=calibration_artifacts.summary,
        calibration_application=calibration_application_artifacts.summary,
        reliability_alerts=reliability_alerts,
        trade_gate_summary=trade_gate_summary,
        industry_latest=industry_latest,
        generated_at=agent_finished_at,
    )
    agent_state_json_path, agent_state_csv_path, agent_state = _build_quant_agent_state(
        output,
        started_at=started_at,
        finished_at=agent_finished_at,
        duration_seconds=agent_duration_seconds,
        index_latest=index_latest,
        industry_latest=industry_latest,
        watchlist_focus=watchlist_focus,
        final_decisions=final_decisions,
        trade_gate_summary=trade_gate_summary,
        model_health=model_health,
        data_health=data_health,
        reliability_alerts=reliability_alerts,
        live_scorecard=live_ledger_artifacts.scorecard,
        industry_diagnostics=industry_diagnostics.summary,
        industry_diagnostics_state=industry_diagnostics.state,
        market_volume_signal=market_volume.summary,
        market_volume_state=market_volume.state,
        runtime_dependency_health=runtime_dependencies.summary,
        runtime_dependency_state=runtime_dependencies.state,
        market_regime_threshold_stability=market_regime_threshold_stability_artifacts.frame,
        probability_calibration_method_comparison=calibration_method_comparison_artifacts.frame,
        agent_daily_self_review=agent_self_review,
        session_signal_gate=session_signal_gate,
        watchlist_execution_scorecard=watchlist_execution_artifacts.scorecard,
        watchlist_execution_intraday_review=watchlist_execution_intraday_review,
        watchlist_tomorrow_feedback_gate=watchlist_tomorrow_feedback_gate,
        watchlist_composite_confirmation_gate=watchlist_composite_confirmation_gate,
        overnight_us_signal_ledger=overnight_signal_learning_artifacts.ledger,
        overnight_us_signal_scorecard=overnight_signal_learning_artifacts.scorecard,
        watchlist_live_confirmation_gate=watchlist_live_confirmation_gate,
        watchlist_live_gate_scorecard=watchlist_live_gate_artifacts.scorecard,
        watchlist_profit_rank=watchlist_profit_rank,
    )
    _notify(progress_callback, "写入系统清单并打包交付文件")
    manifest = {
        "generated_at": agent_finished_at,
        "started_at": started_at,
        "finished_at": agent_finished_at,
        "duration_seconds": agent_duration_seconds,
        "output_dir": str(output.resolve()),
        "index_symbols": list(index_symbols),
        "stock_symbols": stock_map,
        "index_rows": int(len(index_panel)),
        "industry_rows": int(len(industry_panel)),
        "stock_rows": int(len(stock_panel)),
        "sector_industries": int(len(sector_snapshot.industries)),
        "sector_concepts": int(len(sector_snapshot.concepts)),
        "recency_weight_halflife_days": recency_weight_halflife_days,
        "recency_weight_min": recency_weight_min,
        "index_model_type": index_model_type,
        "index_threshold": float(index_threshold),
        "index_validation_summary": str(index_validation_summary_path),
        "industry_model_type": industry_model_type,
        "industry_threshold": float(industry_threshold),
        "industry_validation_summary": str(industry_validation_summary_path),
        "watchlist_model_type": watchlist_model_type,
        "watchlist_threshold": float(watchlist_threshold),
        "watchlist_use_market_context": WATCHLIST_USE_MARKET_CONTEXT,
        "watchlist_validation_summary": str(watchlist_validation_summary_path),
        "model_selection_scorecard": str(selection_scorecard_path),
        "industry_threshold_policy_audit": str(industry_threshold_policy_path),
        "industry_threshold_policy": industry_threshold_policy,
        "live_prediction_ledger": str(live_ledger_artifacts.ledger_path),
        "live_prediction_scorecard": str(live_ledger_artifacts.scorecard_path),
        "live_prediction_pending": str(live_ledger_artifacts.pending_path),
        "live_prediction_recent_settled": str(live_ledger_artifacts.settled_path),
        "validation_monitor_summary": str(monitor_artifacts.summary_path),
        "validation_monitor_recent_daily": str(monitor_artifacts.recent_daily_path),
        "validation_monitor_symbol_breakdown": str(monitor_artifacts.symbol_path),
        "market_regime_validation": str(market_regime_artifacts.summary_path),
        "market_regime_daily": str(market_regime_artifacts.daily_path),
        "market_regime_trade_gate": str(regime_trade_gate_path),
        "market_regime_threshold_delta_lookup": str(regime_threshold_lookup_path),
        "market_regime_threshold_stability": str(regime_threshold_stability_path),
        "model_health": str(model_health_path),
        "prediction_reliability_alerts": str(reliability_alerts_path),
        "final_signal_decisions": str(final_decisions_path),
        "prediction_trade_gate": str(trade_gate_summary_path),
        "institution_holding_summary": str(institution_summary_path),
        "institution_holding_detail": str(institution_detail_path),
        "prediction_confidence_intervals": str(prediction_confidence_path),
        "model_feature_importance": str(feature_importance_path),
        "latest_signal_explanations": str(signal_explanations_path),
        "policy_international_matrix": str(policy_matrix_path),
        "focus_stock_playbook": str(focus_playbook_path),
        "watchlist_profit_rank": str(watchlist_profit_rank_path),
        "watchlist_sector_confirmation": str(watchlist_sector_confirmation_path),
        "watchlist_reversal_setup": str(watchlist_reversal_setup_path),
        "watchlist_morning_plan": str(watchlist_morning_plan_path),
        "watchlist_tomorrow_feedback_gate": str(watchlist_tomorrow_feedback_gate_path),
        "watchlist_composite_confirmation_gate": str(watchlist_composite_confirmation_gate_path),
        "watchlist_live_confirmation_gate": str(watchlist_live_confirmation_gate_path),
        "watchlist_live_gate_ledger": str(watchlist_live_gate_ledger_path),
        "watchlist_live_gate_scorecard": str(watchlist_live_gate_scorecard_path),
        "watchlist_intraday_snapshot": str(watchlist_intraday_path),
        "watchlist_intraday_action": str(watchlist_intraday_action_path),
        "session_signal_gate": str(session_signal_gate_path),
        "watchlist_opening_execution": str(watchlist_opening_execution_path),
        "watchlist_position_sizing": str(watchlist_position_sizing_path),
        "watchlist_execution_intraday_review": str(watchlist_execution_intraday_review_path),
        "watchlist_execution_ledger": str(watchlist_execution_ledger_path),
        "watchlist_execution_scorecard": str(watchlist_execution_scorecard_path),
        "watchlist_move_attribution": str(watchlist_move_attribution_path),
        "watchlist_event_evidence": str(watchlist_event_evidence_path),
        "watchlist_event_impact": str(watchlist_event_impact_path),
        "agent_daily_self_review": str(agent_self_review_path),
        "daily_decision_snapshot": str(decision_snapshot_path),
        "data_health": str(data_health_path),
        "data_freshness_audit": str(data_freshness_audit_path),
        "quant_agent_state": str(agent_state_json_path),
        "quant_agent_state_csv": str(agent_state_csv_path),
        "industry_model_diagnostics": str(industry_diagnostics.json_path),
        "industry_model_diagnostics_csv": str(industry_diagnostics.csv_path),
        "market_volume_signal": str(market_volume.json_path),
        "market_volume_signal_csv": str(market_volume.csv_path),
        "runtime_dependency_health": str(runtime_dependencies.json_path),
        "runtime_dependency_health_csv": str(runtime_dependencies.csv_path),
        "probability_calibration_summary": str(calibration_artifacts.summary_path),
        "probability_calibration_application": str(calibration_application_artifacts.summary_path),
        "probability_calibration_method_comparison": str(calibration_method_comparison_path),
        "probability_calibration_bins": str(calibration_artifacts.bins_path),
        "project_document_record": str(project_document_record_path),
        "email_subject_file": str(email_subject_path),
        "email_summary_file": str(email_summary_path),
        "index_symbol_model_selection": str(_index_symbol_model_selection_path(output)),
        "watchlist_symbol_model_selection": str(_watchlist_symbol_model_selection_path(output)),
        "international_market_context": str(market_context_path),
        "international_context_snapshot": str(market_context_snapshot_path),
        "overnight_us_market_signal": str(overnight_signal_path),
        "overnight_us_signal_ledger": str(overnight_signal_ledger_path),
        "overnight_us_signal_scorecard": str(overnight_signal_scorecard_path),
        "project_documents": {key: str(path) for key, path in docs.items()},
        "latest_index_predictions": _json_ready_records(index_latest),
        "latest_industry_predictions": _json_ready_records(industry_latest.sort_values("prob_up", ascending=False).head(12)),
        "latest_watchlist_predictions": _json_ready_records(watchlist_latest),
        "latest_market_context": _json_ready_records(market_context_snapshot),
        "overnight_us_market_signal_highlights": _json_ready_records(overnight_signal.frame) if not overnight_signal.frame.empty else [],
        "overnight_us_signal_ledger_highlights": _json_ready_records(overnight_signal_learning_artifacts.ledger.head(12)) if not overnight_signal_learning_artifacts.ledger.empty else [],
        "overnight_us_signal_scorecard_highlights": _json_ready_records(overnight_signal_learning_artifacts.scorecard.head(12)) if not overnight_signal_learning_artifacts.scorecard.empty else [],
        "live_prediction_highlights": _json_ready_records(live_ledger_artifacts.scorecard.head(9)) if not live_ledger_artifacts.scorecard.empty else [],
        "validation_monitor_highlights": _json_ready_records(monitor_artifacts.summary.head(9)) if not monitor_artifacts.summary.empty else [],
        "market_regime_validation_highlights": _json_ready_records(market_regime_artifacts.summary.head(18)) if not market_regime_artifacts.summary.empty else [],
        "market_regime_trade_gate_highlights": _json_ready_records(market_regime_gate_artifacts.frame) if not market_regime_gate_artifacts.frame.empty else [],
        "market_regime_threshold_delta_lookup_highlights": _json_ready_records(market_regime_threshold_lookup_artifacts.frame.loc[market_regime_threshold_lookup_artifacts.frame.get("selected", pd.Series(dtype=bool)).astype(bool)].head(18)) if not market_regime_threshold_lookup_artifacts.frame.empty and "selected" in market_regime_threshold_lookup_artifacts.frame.columns else [],
        "market_regime_threshold_stability_highlights": _json_ready_records(market_regime_threshold_stability_artifacts.frame.loc[market_regime_threshold_stability_artifacts.frame.get("window", pd.Series(dtype=str)).astype(str).eq("summary")].head(18)) if not market_regime_threshold_stability_artifacts.frame.empty and "window" in market_regime_threshold_stability_artifacts.frame.columns else [],
        "model_health_highlights": _json_ready_records(model_health) if not model_health.empty else [],
        "prediction_reliability_alert_highlights": _json_ready_records(reliability_alerts) if not reliability_alerts.empty else [],
        "final_signal_decision_highlights": _json_ready_records(final_decisions.head(18)) if not final_decisions.empty else [],
        "prediction_trade_gate_highlights": _json_ready_records(trade_gate_summary.head(10)) if not trade_gate_summary.empty else [],
        "institution_holding_summary_highlights": _json_ready_records(institution_summary.head(12)) if not institution_summary.empty else [],
        "institution_holding_detail_highlights": _json_ready_records(institution_detail.head(18)) if not institution_detail.empty else [],
        "prediction_confidence_highlights": _json_ready_records(prediction_confidence.head(18)) if not prediction_confidence.empty else [],
        "model_feature_importance_highlights": _json_ready_records(explainability_artifacts.feature_importance.head(18)) if not explainability_artifacts.feature_importance.empty else [],
        "latest_signal_explanation_highlights": _json_ready_records(explainability_artifacts.signal_explanations.head(18)) if not explainability_artifacts.signal_explanations.empty else [],
        "policy_international_matrix_highlights": _json_ready_records(policy_matrix.head(24)) if not policy_matrix.empty else [],
        "focus_stock_playbook_highlights": _json_ready_records(focus_playbook.head(8)) if not focus_playbook.empty else [],
        "watchlist_profit_rank_highlights": _json_ready_records(watchlist_profit_rank.head(8)) if not watchlist_profit_rank.empty else [],
        "watchlist_sector_confirmation_highlights": _json_ready_records(watchlist_sector_confirmation.head(8)) if not watchlist_sector_confirmation.empty else [],
        "watchlist_reversal_setup_highlights": _json_ready_records(watchlist_reversal_setup.head(8)) if not watchlist_reversal_setup.empty else [],
        "watchlist_morning_plan_highlights": _json_ready_records(watchlist_morning_plan.head(8)) if not watchlist_morning_plan.empty else [],
        "watchlist_tomorrow_feedback_gate_highlights": _json_ready_records(watchlist_tomorrow_feedback_gate.head(8)) if not watchlist_tomorrow_feedback_gate.empty else [],
        "watchlist_composite_confirmation_gate_highlights": _json_ready_records(watchlist_composite_confirmation_gate.head(8)) if not watchlist_composite_confirmation_gate.empty else [],
        "watchlist_live_confirmation_gate_highlights": _json_ready_records(watchlist_live_confirmation_gate.head(8)) if not watchlist_live_confirmation_gate.empty else [],
        "watchlist_live_gate_ledger_highlights": _json_ready_records(watchlist_live_gate_artifacts.ledger.head(12)) if not watchlist_live_gate_artifacts.ledger.empty else [],
        "watchlist_live_gate_scorecard_highlights": _json_ready_records(watchlist_live_gate_artifacts.scorecard.head(12)) if not watchlist_live_gate_artifacts.scorecard.empty else [],
        "watchlist_intraday_snapshot_highlights": _json_ready_records(watchlist_intraday.head(8)) if not watchlist_intraday.empty else [],
        "watchlist_intraday_action_highlights": _json_ready_records(watchlist_intraday_action.head(8)) if not watchlist_intraday_action.empty else [],
        "session_signal_gate_highlights": _json_ready_records(session_signal_gate.head(4)) if not session_signal_gate.empty else [],
        "watchlist_opening_execution_highlights": _json_ready_records(watchlist_opening_execution.head(8)) if not watchlist_opening_execution.empty else [],
        "watchlist_position_sizing_highlights": _json_ready_records(watchlist_position_sizing.head(8)) if not watchlist_position_sizing.empty else [],
        "watchlist_execution_intraday_review_highlights": _json_ready_records(watchlist_execution_intraday_review.head(8)) if not watchlist_execution_intraday_review.empty else [],
        "watchlist_execution_ledger_highlights": _json_ready_records(watchlist_execution_artifacts.ledger.head(12)) if not watchlist_execution_artifacts.ledger.empty else [],
        "watchlist_execution_scorecard_highlights": _json_ready_records(watchlist_execution_artifacts.scorecard.head(12)) if not watchlist_execution_artifacts.scorecard.empty else [],
        "watchlist_move_attribution_highlights": _json_ready_records(watchlist_move_attribution.head(8)) if not watchlist_move_attribution.empty else [],
        "watchlist_event_evidence_highlights": _json_ready_records(watchlist_event_evidence.head(12)) if not watchlist_event_evidence.empty else [],
        "watchlist_event_impact_highlights": _json_ready_records(watchlist_event_impact.head(12)) if not watchlist_event_impact.empty else [],
        "agent_daily_self_review_highlights": _json_ready_records(agent_self_review.head(12)) if not agent_self_review.empty else [],
        "daily_decision_snapshot_highlights": _json_ready_records(decision_snapshot_artifacts.frame.head(24)) if not decision_snapshot_artifacts.frame.empty else [],
        "data_health_highlights": _json_ready_records(data_health.head(18)) if not data_health.empty else [],
        "data_freshness_audit_highlights": _json_ready_records(data_freshness_audit.head(24)) if not data_freshness_audit.empty else [],
        "quant_agent_state_summary": agent_state,
        "industry_model_diagnostics_summary": industry_diagnostics.state,
        "industry_model_diagnostics_highlights": _json_ready_records(industry_diagnostics.summary),
        "market_volume_signal_summary": market_volume.state,
        "market_volume_signal_highlights": _json_ready_records(market_volume.summary),
        "runtime_dependency_health_summary": runtime_dependencies.state,
        "runtime_dependency_health_highlights": _json_ready_records(runtime_dependencies.summary),
        "probability_calibration_highlights": _json_ready_records(calibration_artifacts.summary) if not calibration_artifacts.summary.empty else [],
        "probability_calibration_application_highlights": _json_ready_records(calibration_application_artifacts.summary) if not calibration_application_artifacts.summary.empty else [],
        "probability_calibration_method_comparison_highlights": _json_ready_records(calibration_method_comparison_artifacts.frame.head(18)) if not calibration_method_comparison_artifacts.frame.empty else [],
    }
    manifest_path = output / "system_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    package_path = output / "a_share_prediction_package.zip"
    validation_files = []
    candidate_map = {
        "index": INDEX_MODEL_CANDIDATES,
        "industry": INDUSTRY_MODEL_CANDIDATES,
        "watchlist": WATCHLIST_MODEL_CANDIDATES,
    }
    for prefix, candidate_models in candidate_map.items():
        for candidate_model in candidate_models:
            validation_dir = _validation_dir(output, prefix, candidate_model)
            validation_files.extend(
                [
                    validation_dir / "walk_forward_summary.csv",
                    validation_dir / "walk_forward_folds.csv",
                    validation_dir / "threshold_calibration.csv",
                    validation_dir / "symbol_model_selection.csv",
                    validation_dir / "symbol_model_probe.csv",
                ]
            )
    package_files = [
        dashboard_path,
        report_path,
        manifest_path,
        index_panel_path,
        index_model_path,
        index_latest_path,
        index_predictions_path,
        industry_panel_path,
        industry_model_path,
        industry_predictions_path,
        industry_latest_path,
        output / "walk_forward_summary.csv",
        output / "walk_forward_folds.csv",
        output / "threshold_calibration.csv",
        selection_scorecard_path,
        industry_threshold_policy_path,
        live_ledger_artifacts.ledger_path,
        live_ledger_artifacts.scorecard_path,
        live_ledger_artifacts.pending_path,
        live_ledger_artifacts.settled_path,
        monitor_artifacts.summary_path,
        monitor_artifacts.recent_daily_path,
        monitor_artifacts.symbol_path,
        market_regime_artifacts.summary_path,
        market_regime_artifacts.daily_path,
        regime_trade_gate_path,
        regime_threshold_lookup_path,
        regime_threshold_stability_path,
        model_health_path,
        reliability_alerts_path,
        final_decisions_path,
        prediction_confidence_path,
        feature_importance_path,
        signal_explanations_path,
        policy_matrix_path,
        focus_playbook_path,
        watchlist_profit_rank_path,
        watchlist_sector_confirmation_path,
        watchlist_reversal_setup_path,
        watchlist_morning_plan_path,
        watchlist_tomorrow_feedback_gate_path,
        watchlist_composite_confirmation_gate_path,
        watchlist_live_confirmation_gate_path,
        watchlist_live_gate_ledger_path,
        watchlist_live_gate_scorecard_path,
        watchlist_intraday_path,
        watchlist_intraday_action_path,
        session_signal_gate_path,
        watchlist_opening_execution_path,
        watchlist_position_sizing_path,
        watchlist_execution_intraday_review_path,
        watchlist_execution_ledger_path,
        watchlist_execution_scorecard_path,
        watchlist_event_evidence_path,
        watchlist_event_impact_path,
        watchlist_move_attribution_path,
        agent_self_review_path,
        trade_gate_summary_path,
        institution_summary_path,
        institution_detail_path,
        decision_snapshot_path,
        data_health_path,
        data_freshness_audit_path,
        agent_state_json_path,
        agent_state_csv_path,
        industry_diagnostics.json_path,
        industry_diagnostics.csv_path,
        market_volume.json_path,
        market_volume.csv_path,
        runtime_dependencies.json_path,
        runtime_dependencies.csv_path,
        calibration_artifacts.summary_path,
        calibration_application_artifacts.summary_path,
        calibration_method_comparison_path,
        calibration_artifacts.bins_path,
        output / "sector_industry_rebound_candidates.csv",
        output / "sector_concept_rebound_candidates.csv",
        output / "sector_industry_high_risk.csv",
        output / "sector_concept_high_risk.csv",
        output / "sector_industry_fund_flow.csv",
        output / "sector_concept_fund_flow.csv",
        market_context_path,
        market_context_snapshot_path,
        overnight_signal_path,
        overnight_signal_ledger_path,
        overnight_signal_scorecard_path,
        stock_panel_path,
        _index_symbol_model_selection_path(output),
        watchlist_model_path,
        watchlist_predictions_path,
        watchlist_latest_path,
        watchlist_focus_path,
        _watchlist_symbol_model_selection_path(output),
        *validation_files,
        delivery_note_path,
        email_subject_path,
        email_summary_path,
        *docs.values(),
    ]
    _write_package(package_path, package_files, base_dir=output)
    _notify(progress_callback, "刷新完成")

    return RefreshResult(
        output_dir=output,
        dashboard_path=dashboard_path,
        report_path=report_path,
        package_path=package_path,
        manifest_path=manifest_path,
        index_summary=index_summary,
        watchlist_focus=watchlist_focus,
        monitor_summary=monitor_artifacts.summary,
        market_regime_validation=market_regime_artifacts.summary,
        market_regime_daily=market_regime_artifacts.daily,
        market_regime_trade_gate=market_regime_gate_artifacts.frame,
        market_regime_threshold_delta_lookup=market_regime_threshold_lookup_artifacts.frame,
        market_regime_threshold_stability=market_regime_threshold_stability_artifacts.frame,
        probability_calibration_method_comparison=calibration_method_comparison_artifacts.frame,
        live_scorecard=live_ledger_artifacts.scorecard,
        industry_diagnostics=industry_diagnostics.summary,
        industry_diagnostics_state=industry_diagnostics.state,
        market_volume_signal=market_volume.summary,
        market_volume_state=market_volume.state,
        runtime_dependency_health=runtime_dependencies.summary,
        runtime_dependency_state=runtime_dependencies.state,
        agent_daily_self_review=agent_self_review,
        session_signal_gate=session_signal_gate,
        watchlist_opening_execution=watchlist_opening_execution,
        watchlist_position_sizing=watchlist_position_sizing,
        watchlist_execution_ledger=watchlist_execution_artifacts.ledger,
        watchlist_execution_scorecard=watchlist_execution_artifacts.scorecard,
        watchlist_execution_intraday_review=watchlist_execution_intraday_review,
        watchlist_tomorrow_feedback_gate=watchlist_tomorrow_feedback_gate,
        watchlist_composite_confirmation_gate=watchlist_composite_confirmation_gate,
        watchlist_live_confirmation_gate=watchlist_live_confirmation_gate,
        watchlist_live_gate_ledger=watchlist_live_gate_artifacts.ledger,
        watchlist_live_gate_scorecard=watchlist_live_gate_artifacts.scorecard,
    )
