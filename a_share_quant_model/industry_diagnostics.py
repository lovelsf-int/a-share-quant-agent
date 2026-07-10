from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class IndustryDiagnosticsArtifacts:
    summary: pd.DataFrame
    json_path: Path
    csv_path: Path
    state: dict[str, Any]


def _now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _first_module_row(frame: pd.DataFrame | None, module_key: str = "industry") -> dict[str, Any]:
    if frame is None or frame.empty or "module_key" not in frame.columns:
        return {}
    rows = frame.loc[frame["module_key"].astype(str) == module_key]
    if rows.empty:
        return {}
    return rows.iloc[0].to_dict()


def _selected_model_row(frame: pd.DataFrame | None) -> dict[str, Any]:
    if frame is None or frame.empty:
        return {}
    industry = frame.loc[frame.get("module_key", pd.Series(dtype=str)).astype(str) == "industry"].copy()
    if industry.empty:
        return {}
    if "selected" in industry.columns:
        selected = industry.loc[industry["selected"].astype(str).str.lower().isin({"true", "1", "yes"})]
        if not selected.empty:
            return selected.iloc[0].to_dict()
    return industry.iloc[0].to_dict()


def _industry_candidates(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty or "module_key" not in frame.columns:
        return pd.DataFrame()
    return frame.loc[frame["module_key"].astype(str) == "industry"].copy()


def _monitor_window(frame: pd.DataFrame | None, window: str) -> dict[str, Any]:
    if frame is None or frame.empty or not {"module_key", "window"}.issubset(frame.columns):
        return {}
    rows = frame.loc[
        (frame["module_key"].astype(str) == "industry")
        & (frame["window"].astype(str) == window)
    ]
    if rows.empty:
        return {}
    return rows.iloc[0].to_dict()


def _num(row: dict[str, Any], key: str) -> float | None:
    if key not in row:
        return None
    value = pd.to_numeric(pd.Series([row.get(key)]), errors="coerce").iloc[0]
    if pd.isna(value):
        return None
    return float(value)


def _text(row: dict[str, Any], key: str) -> str:
    value = row.get(key)
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _latest_date(frame: pd.DataFrame | None) -> str:
    if frame is None or frame.empty or "date" not in frame.columns:
        return ""
    parsed = pd.to_datetime(frame["date"], errors="coerce")
    if parsed.notna().any():
        return parsed.max().strftime("%Y-%m-%d")
    raw = frame["date"].dropna()
    return str(raw.max()) if not raw.empty else ""


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _records(frame: pd.DataFrame | None, limit: int | None = None) -> list[dict[str, Any]]:
    if frame is None or frame.empty:
        return []
    serializable = frame.head(limit).copy() if limit else frame.copy()
    return [_json_ready(row) for row in serializable.to_dict(orient="records")]


def _issue(
    *,
    generated_at: str,
    code: str,
    severity: str,
    status: str,
    evidence: str,
    metric_value: float | str | None,
    threshold: float | str | None,
    recommended_action: str,
    owner_stage: str,
) -> dict[str, Any]:
    return {
        "generated_at": generated_at,
        "module_key": "industry",
        "module_name": "行业趋势",
        "diagnostic_code": code,
        "severity": severity,
        "status": status,
        "evidence": evidence,
        "metric_value": metric_value,
        "threshold": threshold,
        "recommended_action": recommended_action,
        "owner_stage": owner_stage,
    }


def build_industry_model_diagnostics(
    *,
    output_dir: str | Path,
    model_selection: pd.DataFrame | None,
    validation_summary: pd.DataFrame | None,
    model_health: pd.DataFrame | None,
    calibration_summary: pd.DataFrame | None,
    calibration_application: pd.DataFrame | None,
    reliability_alerts: pd.DataFrame | None,
    trade_gate_summary: pd.DataFrame | None,
    industry_latest: pd.DataFrame | None,
    generated_at: str | None = None,
) -> IndustryDiagnosticsArtifacts:
    """Build a compact audit trail for the industry module's current reliability."""
    generated = generated_at or _now_text()
    output = Path(output_dir)
    selected = _selected_model_row(model_selection)
    candidates = _industry_candidates(model_selection)
    recent_20d = _monitor_window(validation_summary, "recent_20d")
    recent_60d = _monitor_window(validation_summary, "recent_60d")
    overall = _monitor_window(validation_summary, "overall")
    health = _first_module_row(model_health)
    calibration = _first_module_row(calibration_summary)
    application = _first_module_row(calibration_application)
    alert = _first_module_row(reliability_alerts)
    gate = _first_module_row(trade_gate_summary)

    latest = industry_latest.copy() if industry_latest is not None else pd.DataFrame()
    prob = pd.to_numeric(latest["prob_up"], errors="coerce") if not latest.empty and "prob_up" in latest.columns else pd.Series(dtype=float)
    threshold = pd.to_numeric(latest["threshold"], errors="coerce") if not latest.empty and "threshold" in latest.columns else pd.Series(dtype=float)
    signal = pd.to_numeric(latest["signal"], errors="coerce") if not latest.empty and "signal" in latest.columns else pd.Series(dtype=float)
    above_threshold = int((prob >= threshold).sum()) if len(prob) and len(threshold) else int(signal.fillna(0).gt(0).sum())

    candidate_models = candidates["model_type"].dropna().astype(str).tolist() if not candidates.empty and "model_type" in candidates.columns else []
    candidate_metric_cols = [
        "recent_20d_balanced_accuracy",
        "recent_60d_balanced_accuracy",
        "overall_auc",
        "overall_signal_sharpe",
    ]
    missing_candidate_metrics = 0
    if not candidates.empty:
        metric_cols = [col for col in candidate_metric_cols if col in candidates.columns]
        if metric_cols:
            missing_candidate_metrics = int(candidates[metric_cols].isna().any(axis=1).sum())

    recent_20d_ba = _num(recent_20d, "balanced_accuracy")
    recent_20d_auc = _num(recent_20d, "auc")
    recent_20d_sharpe = _num(recent_20d, "signal_sharpe")
    recent_20d_coverage = _num(recent_20d, "coverage")
    ece = _num(calibration, "ece")
    max_delta = _num(application, "max_abs_delta")
    health_score = _num(health, "health_score")
    alert_score = _num(alert, "alert_score")

    rows: list[dict[str, Any]] = []
    if recent_20d_ba is not None and recent_20d_ba < 0.5:
        rows.append(
            _issue(
                generated_at=generated,
                code="recent_20d_under_random",
                severity="critical",
                status="active",
                evidence="Recent 20-day balanced accuracy is below the 0.50 random baseline.",
                metric_value=recent_20d_ba,
                threshold=0.5,
                recommended_action="Keep industry long signals paused until rolling validation recovers above baseline.",
                owner_stage="validation",
            )
        )
    if _text(alert, "alert_level") == "暂停" or "强控" in _text(gate, "trade_gate"):
        rows.append(
            _issue(
                generated_at=generated,
                code="trade_gate_pause",
                severity="critical",
                status="active",
                evidence=f"Reliability level={_text(alert, 'alert_level') or '-'}, trade_gate={_text(gate, 'trade_gate') or '-'}.",
                metric_value=alert_score,
                threshold="alert pause or strong gate",
                recommended_action="Do not promote industry module outputs into actionable trade candidates.",
                owner_stage="risk_gate",
            )
        )
    if health_score is not None and health_score < 70:
        rows.append(
            _issue(
                generated_at=generated,
                code="model_health_watch",
                severity="warning",
                status="active",
                evidence="Model health score is below the production-ready band.",
                metric_value=health_score,
                threshold=70,
                recommended_action="Treat industry output as research-only until health score improves.",
                owner_stage="model_health",
            )
        )
    if ece is not None and (ece > 0.04 or _text(calibration, "calibration_level") in {"可用", "偏弱", "失准"}):
        rows.append(
            _issue(
                generated_at=generated,
                code="calibration_watch",
                severity="warning",
                status="active",
                evidence=f"Calibration level={_text(calibration, 'calibration_level') or '-'}, ECE={ece:.4f}.",
                metric_value=ece,
                threshold=0.04,
                recommended_action="Recheck isotonic mapping and require confirmation features before acting on marginal probabilities.",
                owner_stage="calibration",
            )
        )
    if max_delta is not None and max_delta > 0.12:
        rows.append(
            _issue(
                generated_at=generated,
                code="large_local_calibration_delta",
                severity="warning",
                status="active",
                evidence="Maximum probability calibration adjustment is large for at least one latest prediction.",
                metric_value=max_delta,
                threshold=0.12,
                recommended_action="Flag industries with large calibration deltas for manual review before action.",
                owner_stage="calibration",
            )
        )
    if len(candidate_models) < 5 or missing_candidate_metrics > 0:
        rows.append(
            _issue(
                generated_at=generated,
                code="candidate_pool_too_narrow",
                severity="warning",
                status="active",
                evidence=f"Industry candidate pool={len(candidate_models)}, missing metric rows={missing_candidate_metrics}.",
                metric_value=len(candidate_models),
                threshold=">=5 candidates with complete validation metrics",
                recommended_action="Expand industry candidate pool and rerun walk-forward validation before re-enabling signals.",
                owner_stage="model_selection",
            )
        )
    if recent_20d_coverage is not None and recent_20d_coverage > 0.55 and recent_20d_ba is not None and recent_20d_ba < 0.5:
        rows.append(
            _issue(
                generated_at=generated,
                code="weak_high_coverage_signals",
                severity="warning",
                status="active",
                evidence="Recent signal coverage is broad while accuracy is below baseline.",
                metric_value=recent_20d_coverage,
                threshold="coverage <= 0.55 when recent BA < 0.50",
                recommended_action="Raise industry threshold or require fund-flow/trend confirmation for any industry long signal.",
                owner_stage="decision_gate",
            )
        )

    if not rows:
        rows.append(
            _issue(
                generated_at=generated,
                code="no_active_issue",
                severity="info",
                status="clear",
                evidence="No critical industry diagnostic issue was detected from the available artifacts.",
                metric_value=None,
                threshold=None,
                recommended_action="Keep normal monitoring cadence.",
                owner_stage="monitoring",
            )
        )

    diagnostics = pd.DataFrame(rows)
    severity_order = {"critical": 0, "warning": 1, "info": 2}
    diagnostics["_severity_order"] = diagnostics["severity"].map(severity_order).fillna(9)
    diagnostics = diagnostics.sort_values(["_severity_order", "diagnostic_code"]).drop(columns=["_severity_order"])

    latest_top = pd.DataFrame()
    if not latest.empty and "prob_up" in latest.columns:
        latest_top = latest.sort_values("prob_up", ascending=False).head(8)

    state = {
        "generated_at": generated,
        "module_key": "industry",
        "module_name": "行业趋势",
        "current_status": "paused" if any(row["severity"] == "critical" for row in rows) else "watch",
        "selected_model": {
            "model_type": _text(selected, "model_type"),
            "selected_threshold": _num(selected, "selected_threshold"),
            "recent_20d_balanced_accuracy": _num(selected, "recent_20d_balanced_accuracy"),
            "recent_60d_balanced_accuracy": _num(selected, "recent_60d_balanced_accuracy"),
            "overall_auc": _num(selected, "overall_auc"),
            "overall_signal_sharpe": _num(selected, "overall_signal_sharpe"),
        },
        "candidate_pool": {
            "candidate_count": int(len(candidate_models)),
            "candidate_models": candidate_models,
            "missing_metric_rows": missing_candidate_metrics,
            "rows": _records(candidates),
        },
        "validation": {
            "recent_20d": _json_ready(recent_20d),
            "recent_60d": _json_ready(recent_60d),
            "overall": _json_ready(overall),
        },
        "health": _json_ready(health),
        "calibration": _json_ready(calibration),
        "calibration_application": _json_ready(application),
        "reliability": _json_ready(alert),
        "trade_gate": _json_ready(gate),
        "latest_prediction_distribution": {
            "date": _latest_date(latest),
            "rows": int(len(latest)),
            "above_threshold_count": above_threshold,
            "prob_min": float(prob.min()) if not prob.empty else None,
            "prob_mean": float(prob.mean()) if not prob.empty else None,
            "prob_max": float(prob.max()) if not prob.empty else None,
            "prob_std": float(prob.std()) if len(prob) > 1 else None,
        },
        "top_latest_signals": _records(latest_top),
        "issues": _records(diagnostics),
        "next_actions": [
            "Keep industry module as risk-control/research-only while critical diagnostics are active.",
            "Expand industry model candidates and require complete walk-forward metrics for every candidate.",
            "Add fund-flow, trend-regime, and cross-module confirmation before allowing industry long signals.",
            "Re-enable only after recent 20-day balanced accuracy, calibration, and trade gate all clear together.",
        ],
    }

    json_path = output / "industry_model_diagnostics.json"
    csv_path = output / "industry_model_diagnostics.csv"
    json_path.write_text(json.dumps(_json_ready(state), ensure_ascii=False, indent=2), encoding="utf-8")
    diagnostics.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return IndustryDiagnosticsArtifacts(summary=diagnostics, json_path=json_path, csv_path=csv_path, state=state)
