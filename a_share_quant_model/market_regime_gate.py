from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd


MODULE_KEYS = ("index", "industry", "watchlist")
REGIME_DIMENSIONS = (
    ("combined_regime", "combined_regime"),
    ("trend_regime", "trend_regime"),
    ("volatility_regime", "volatility_regime"),
    ("liquidity_regime", "liquidity_regime"),
)
MODULE_GUARDS = {
    "index": {"min_samples": 400, "min_recent_dates": 80, "min_live_records": 20},
    "industry": {"min_samples": 600, "min_recent_dates": 30, "min_live_records": 120},
    "watchlist": {"min_samples": 120, "min_recent_dates": 40, "min_live_records": 15},
}


@dataclass(frozen=True)
class MarketRegimeGateArtifacts:
    path: Path
    frame: pd.DataFrame


def _as_float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _as_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value)) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _clip_multiplier(value: float) -> float:
    if pd.isna(value):
        return 1.0
    return max(0.0, min(float(value), 1.0))


def _latest_regime(daily: pd.DataFrame | None) -> dict[str, object]:
    if daily is None or daily.empty or "date" not in daily.columns:
        return {}
    data = daily.copy()
    data["_date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["_date"]).sort_values("_date", ascending=False)
    if data.empty:
        return {}
    row = data.iloc[0].to_dict()
    row["date"] = data.iloc[0]["_date"].date().isoformat()
    return row


def _matched_summary_row(summary: pd.DataFrame, module_key: str, latest: dict[str, object]) -> tuple[str, str, dict[str, object]]:
    if summary is None or summary.empty or "module_key" not in summary.columns:
        return "", "", {}
    data = summary.loc[summary["module_key"].astype(str) == module_key].copy()
    if data.empty:
        return "", "", {}

    for dimension, latest_key in REGIME_DIMENSIONS:
        regime = str(latest.get(latest_key, "") or "")
        if not regime:
            continue
        matched = data.loc[
            (data.get("regime_dimension", "").astype(str) == dimension)
            & (data.get("regime", "").astype(str) == regime)
        ].copy()
        if matched.empty:
            continue
        if "samples" in matched.columns:
            matched["_samples"] = pd.to_numeric(matched["samples"], errors="coerce").fillna(0)
            matched = matched.sort_values("_samples", ascending=False)
        return dimension, regime, matched.iloc[0].to_dict()
    return "", "", {}


def _module_row(frame: pd.DataFrame | None, module_key: str) -> dict[str, object]:
    if frame is None or frame.empty or "module_key" not in frame.columns:
        return {}
    rows = frame.loc[frame["module_key"].astype(str) == module_key]
    return rows.iloc[0].to_dict() if not rows.empty else {}


def _module_live_row(live_scorecard: pd.DataFrame | None, module_key: str) -> dict[str, object]:
    if live_scorecard is None or live_scorecard.empty or "module_key" not in live_scorecard.columns:
        return {}
    rows = live_scorecard.loc[live_scorecard["module_key"].astype(str) == module_key].copy()
    if rows.empty:
        return {}
    if "window" in rows.columns:
        for window in ("recent_20d", "recent_60d", "overall"):
            subset = rows.loc[rows["window"].astype(str) == window]
            if not subset.empty:
                return subset.iloc[0].to_dict()
    return rows.iloc[0].to_dict()


def _base_regime_gate(row: dict[str, object], *, min_samples: int) -> tuple[str, float, str]:
    if not row:
        return "unknown", 0.75, "No matching market-regime validation row; keep only conservative exposure."

    samples = _as_int(row.get("samples"))
    hit_rate = _as_float(row.get("signal_hit_rate"))
    total_return = _as_float(row.get("signal_total_return"))
    sharpe = _as_float(row.get("signal_sharpe"))
    balanced_accuracy = _as_float(row.get("balanced_accuracy"))
    coverage = _as_float(row.get("coverage"))

    if samples < min_samples:
        return (
            "insufficient_samples",
            0.75,
            f"Regime sample size {samples} is below {min_samples}; do not promote exposure.",
        )

    weak_return = pd.notna(total_return) and total_return <= 0.0
    weak_sharpe = pd.notna(sharpe) and sharpe < 0.0
    weak_hit = pd.notna(hit_rate) and hit_rate < 0.50
    if weak_return or weak_sharpe or weak_hit:
        return (
            "defensive",
            0.0,
            "Current regime has weak historical signal evidence; block new long exposure from this module.",
        )

    thin_edge = (
        (pd.notna(total_return) and total_return < 0.03)
        or (pd.notna(sharpe) and sharpe < 0.75)
        or (pd.notna(hit_rate) and hit_rate < 0.53)
    )
    if thin_edge:
        return (
            "weak_edge",
            0.50,
            "Current regime has only a thin historical edge; cut allowed position size by half.",
        )

    strong_edge = (
        (pd.notna(total_return) and total_return > 0.05)
        and (pd.notna(sharpe) and sharpe >= 1.20)
        and (pd.notna(hit_rate) and hit_rate >= 0.56)
    )
    if strong_edge:
        return (
            "supportive",
            1.00,
            "Current regime has supportive historical signal evidence; keep existing gates unchanged.",
        )

    if pd.notna(balanced_accuracy) and balanced_accuracy < 0.50 and pd.notna(coverage) and coverage > 0.20:
        return (
            "mixed",
            0.80,
            "Current regime has mixed classification evidence; trim allowed position size by 20%.",
        )

    return (
        "neutral",
        0.80,
        "Current regime is acceptable but not strong enough to increase exposure; trim allowed position size by 20%.",
    )


def _evidence_adjustment(*, samples: int, recent_dates: int, guards: dict[str, int]) -> tuple[float, str]:
    multiplier = 1.0
    notes: list[str] = []
    min_samples = int(guards.get("min_samples", 120))
    min_recent_dates = int(guards.get("min_recent_dates", 30))
    if samples < min_samples:
        multiplier = min(multiplier, 0.75)
        notes.append(f"samples {samples} below guard {min_samples}")
    if recent_dates < min_recent_dates:
        multiplier = min(multiplier, 0.70)
        notes.append(f"regime dates {recent_dates} below guard {min_recent_dates}")
    return multiplier, "; ".join(notes)


def _health_adjustment(row: dict[str, object]) -> tuple[float, str]:
    if not row:
        return 0.90, "model health unavailable"
    health_score = _as_float(row.get("health_score"))
    permission = str(row.get("signal_permission", "") or "")
    permission_lower = permission.lower()
    if "pause" in permission_lower or "暂停" in permission:
        return 0.0, f"signal permission {permission}"
    if "cautious" in permission_lower or "谨慎" in permission:
        return 0.65, f"signal permission {permission}"
    if "selective" in permission_lower or "选择" in permission:
        return 0.85, f"signal permission {permission}"
    if pd.notna(health_score):
        if health_score < 50:
            return 0.50, f"health score {health_score:.0f} below 50"
        if health_score < 60:
            return 0.75, f"health score {health_score:.0f} below 60"
        if health_score < 70:
            return 0.90, f"health score {health_score:.0f} below 70"
    return 1.0, "model health supports current gate"


def _live_adjustment(row: dict[str, object], *, min_live_records: int) -> tuple[float, str]:
    if not row:
        return 0.90, "live score unavailable"
    settled = _as_int(row.get("settled_records"))
    accuracy = _as_float(row.get("accuracy"))
    hit_rate = _as_float(row.get("signal_hit_rate"))
    total_return = _as_float(row.get("signal_total_return"))
    if settled < min_live_records:
        return 0.90, f"live settled records {settled} below guard {min_live_records}"
    weak = []
    if pd.notna(total_return) and total_return < 0:
        weak.append("negative live signal return")
    if pd.notna(hit_rate) and hit_rate < 0.45:
        weak.append("live signal hit rate below 45%")
    if pd.notna(accuracy) and accuracy < 0.48:
        weak.append("live accuracy below 48%")
    if weak:
        return 0.50, "; ".join(weak)
    if pd.notna(total_return) and total_return > 0 and pd.notna(hit_rate) and hit_rate >= 0.55:
        return 1.0, "live score supports current gate"
    return 0.85, "live score is not strong enough to promote exposure"


def _final_gate_label(base_gate: str, multiplier: float, notes: list[str]) -> str:
    if multiplier <= 0:
        return "defensive"
    if any(note for note in notes) and multiplier < 0.999:
        return f"guarded_{base_gate}"
    return base_gate


def _calibration_state(row: dict[str, object]) -> tuple[float, str, str]:
    if not row:
        return float("nan"), "unknown", "calibration unavailable"
    ece = _as_float(row.get("ece"))
    level = str(row.get("calibration_level", "") or "")
    if pd.isna(ece):
        return ece, level, "calibration ECE unavailable"
    if ece > 0.08:
        return ece, level, f"ECE {ece:.4f} is high"
    if ece > 0.06:
        return ece, level, f"ECE {ece:.4f} is above promotion guard"
    return ece, level, f"ECE {ece:.4f} passes promotion guard"


def _threshold_lookup_row(
    frame: pd.DataFrame | None,
    *,
    module_key: str,
    regime_dimension: str,
    regime: str,
) -> dict[str, object]:
    if frame is None or frame.empty:
        return {}
    required = {"module_key", "regime_dimension", "regime", "selected", "threshold_delta"}
    if not required.issubset(frame.columns):
        return {}
    data = frame.copy()
    selected = data["selected"].astype(str).str.lower().isin({"true", "1", "yes"})
    matched = data.loc[
        selected
        & (data["module_key"].astype(str) == module_key)
        & (data["regime_dimension"].astype(str) == regime_dimension)
        & (data["regime"].astype(str) == regime)
    ]
    if matched.empty:
        return {}
    return matched.iloc[0].to_dict()


def _threshold_stability_row(
    frame: pd.DataFrame | None,
    *,
    module_key: str,
    regime_dimension: str,
    regime: str,
) -> dict[str, object]:
    if frame is None or frame.empty:
        return {}
    required = {"module_key", "regime_dimension", "regime", "window", "promotion_status"}
    if not required.issubset(frame.columns):
        return {}
    matched = frame.loc[
        (frame["module_key"].astype(str) == module_key)
        & (frame["regime_dimension"].astype(str) == regime_dimension)
        & (frame["regime"].astype(str) == regime)
        & (frame["window"].astype(str) == "summary")
    ]
    if matched.empty:
        return {}
    return matched.iloc[0].to_dict()


def _stability_state(row: dict[str, object] | None) -> tuple[str, float, str, bool]:
    if not row:
        return "missing", float("nan"), "threshold stability evidence missing", False
    status = str(row.get("promotion_status", "") or "missing")
    score = _as_float(row.get("stability_score"), float("nan"))
    passed = _as_int(row.get("passed_windows"))
    required = _as_int(row.get("required_windows"))
    promotion_passed = _as_int(row.get("promotion_passed_windows"), passed)
    promotion_required = _as_int(row.get("promotion_required_windows"), required)
    missing_windows = str(row.get("promotion_missing_windows", "") or "")
    reason = str(row.get("promotion_reason", "") or "")
    note = (
        f"stability={status}, passed_windows={passed}/{required}, "
        f"promotion_windows={promotion_passed}/{promotion_required}, score={score:.2f}."
    )
    if missing_windows:
        note = f"{note} Missing required promotion windows: {missing_windows}."
    if reason:
        note = f"{note} {reason}"
    return status, score, note, status == "primary_candidate" or status == "baseline_retained"


def _heuristic_threshold_adjustment(
    *,
    module_key: str,
    base_gate: str,
    final_gate: str,
    final_multiplier: float,
    health_row: dict[str, object],
    live_row: dict[str, object],
    calibration_row: dict[str, object],
) -> tuple[float, str, str]:
    ece, level, calibration_note = _calibration_state(calibration_row)
    health_score = _as_float(health_row.get("health_score"))
    permission = str(health_row.get("signal_permission", "") or "")
    live_hit = _as_float(live_row.get("signal_hit_rate"))
    live_return = _as_float(live_row.get("signal_total_return"))
    live_settled = _as_int(live_row.get("settled_records"))

    if final_multiplier <= 0.05 or final_gate == "defensive":
        return 0.08, "tighten_hard", f"{calibration_note}; defensive regime gate requires a much stricter threshold."
    if final_multiplier < 0.35:
        return 0.06, "tighten", f"{calibration_note}; guarded regime multiplier below 0.35 requires a stricter threshold."
    if final_multiplier < 0.60:
        return 0.04, "tighten", f"{calibration_note}; guarded regime multiplier below 0.60 requires a stricter threshold."
    if final_multiplier < 0.85:
        return 0.02, "tighten_light", f"{calibration_note}; regime evidence is acceptable but not strong enough to keep the raw threshold."

    can_relax = (
        base_gate == "supportive"
        and final_gate == "supportive"
        and final_multiplier >= 0.95
        and pd.notna(health_score)
        and health_score >= 80
        and "normal" in permission.lower()
        and live_settled >= MODULE_GUARDS.get(module_key, {}).get("min_live_records", 20)
        and pd.notna(live_hit)
        and live_hit >= 0.55
        and pd.notna(live_return)
        and live_return > 0
        and pd.notna(ece)
        and ece <= 0.06
    )
    if can_relax:
        return -0.005, "relax_tiny", f"{calibration_note}; supportive regime, strong health, and positive live score allow a tiny threshold relaxation."
    return 0.0, "keep", f"{calibration_note}; threshold stays unchanged because promotion guards are not fully satisfied."


def _threshold_adjustment(
    *,
    module_key: str,
    base_gate: str,
    final_gate: str,
    final_multiplier: float,
    health_row: dict[str, object],
    live_row: dict[str, object],
    calibration_row: dict[str, object],
    lookup_row: dict[str, object],
    stability_row: dict[str, object] | None = None,
) -> tuple[float, str, str, str, float, str]:
    heuristic_delta, heuristic_action, heuristic_note = _heuristic_threshold_adjustment(
        module_key=module_key,
        base_gate=base_gate,
        final_gate=final_gate,
        final_multiplier=final_multiplier,
        health_row=health_row,
        live_row=live_row,
        calibration_row=calibration_row,
    )
    if not lookup_row:
        return heuristic_delta, heuristic_action, heuristic_note, "heuristic_guard", float("nan"), "no selected lookup row"

    learned_delta = _as_float(lookup_row.get("threshold_delta"), float("nan"))
    learned_reason = str(lookup_row.get("selection_reason", "") or "")
    stability_status, stability_score, stability_note, stability_primary = _stability_state(stability_row)
    if learned_reason:
        learned_reason = f"{learned_reason}; {stability_note}"
    else:
        learned_reason = stability_note
    source = "learned_lookup_primary" if stability_primary else "learned_lookup_guarded"
    if pd.isna(learned_delta):
        return heuristic_delta, heuristic_action, heuristic_note, "heuristic_guard", learned_delta, "lookup delta unavailable"
    learned_delta = max(-0.03, min(float(learned_delta), 0.10))

    if learned_delta < 0 and not stability_primary:
        return heuristic_delta, heuristic_action, f"{heuristic_note} Learned relaxation {learned_delta:+.3f} blocked because {stability_note}", "heuristic_guard_overrides_lookup", learned_delta, learned_reason

    if heuristic_delta > 0:
        final_delta = max(float(heuristic_delta), learned_delta)
        if abs(final_delta - heuristic_delta) <= 1e-12:
            return final_delta, heuristic_action, f"{heuristic_note} Learned lookup delta {learned_delta:+.3f} did not override the more conservative guard. {stability_note}", "heuristic_guard_overrides_lookup", learned_delta, learned_reason
        return final_delta, "tighten_learned", f"{heuristic_note} Learned lookup selected a stricter delta {learned_delta:+.3f}. {stability_note}", source, learned_delta, learned_reason

    if heuristic_delta < 0:
        if learned_delta >= 0:
            return learned_delta, "tighten_learned", f"{heuristic_note} Learned lookup does not support relaxation and selected {learned_delta:+.3f}. {stability_note}", source, learned_delta, learned_reason
        final_delta = max(learned_delta, -0.01)
        return final_delta, "relax_learned", f"{heuristic_note} Learned lookup supports limited relaxation {final_delta:+.3f}. {stability_note}", source, learned_delta, learned_reason

    if learned_delta > 0:
        return learned_delta, "tighten_learned", f"{heuristic_note} Learned lookup selected stricter threshold delta {learned_delta:+.3f}. {stability_note}", source, learned_delta, learned_reason
    if learned_delta < 0:
        return 0.0, "keep", f"{heuristic_note} Learned relaxation {learned_delta:+.3f} ignored because heuristic guards do not allow relaxation. {stability_note}", "heuristic_guard_overrides_lookup", learned_delta, learned_reason
    return 0.0, "keep", f"{heuristic_note} Learned lookup keeps baseline threshold. {stability_note}", source, learned_delta, learned_reason

def build_market_regime_gate(
    *,
    market_regime_validation: pd.DataFrame,
    market_regime_daily: pd.DataFrame,
    output_path: str | Path,
    model_health: pd.DataFrame | None = None,
    live_scorecard: pd.DataFrame | None = None,
    calibration_summary: pd.DataFrame | None = None,
    threshold_delta_lookup: pd.DataFrame | None = None,
    threshold_delta_stability: pd.DataFrame | None = None,
    min_samples: int = 120,
) -> MarketRegimeGateArtifacts:
    """Build adaptive module-level trade-gate evidence from the latest market regime."""

    latest = _latest_regime(market_regime_daily)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows: list[dict[str, object]] = []

    for module_key in MODULE_KEYS:
        guards = dict(MODULE_GUARDS.get(module_key, {}))
        guards.setdefault("min_samples", min_samples)
        guards.setdefault("min_recent_dates", 30)
        guards.setdefault("min_live_records", 20)
        matched_dimension, matched_regime, matched = _matched_summary_row(
            market_regime_validation,
            module_key,
            latest,
        )
        base_gate, base_multiplier, base_note = _base_regime_gate(
            matched,
            min_samples=int(guards["min_samples"]),
        )
        samples = _as_int(matched.get("samples")) if matched else 0
        recent_dates = _as_int(matched.get("recent_dates")) if matched else 0
        health_row = _module_row(model_health, module_key)
        live_row = _module_live_row(live_scorecard, module_key)
        calibration_row = _module_row(calibration_summary, module_key)
        lookup_row = _threshold_lookup_row(
            threshold_delta_lookup,
            module_key=module_key,
            regime_dimension=matched_dimension,
            regime=matched_regime,
        )
        stability_row = _threshold_stability_row(
            threshold_delta_stability,
            module_key=module_key,
            regime_dimension=matched_dimension,
            regime=matched_regime,
        )
        evidence_multiplier, evidence_note = _evidence_adjustment(
            samples=samples,
            recent_dates=recent_dates,
            guards=guards,
        )
        health_multiplier, health_note = _health_adjustment(health_row)
        live_multiplier, live_note = _live_adjustment(
            live_row,
            min_live_records=int(guards["min_live_records"]),
        )
        final_multiplier = _clip_multiplier(
            base_multiplier * evidence_multiplier * health_multiplier * live_multiplier
        )
        adjustment_notes = [note for note in (evidence_note, health_note, live_note) if note]
        final_gate = _final_gate_label(base_gate, final_multiplier, adjustment_notes)
        threshold_delta, threshold_action, threshold_note, threshold_delta_source, learned_threshold_delta, learned_threshold_reason = _threshold_adjustment(
            module_key=module_key,
            base_gate=base_gate,
            final_gate=final_gate,
            final_multiplier=final_multiplier,
            health_row=health_row,
            live_row=live_row,
            calibration_row=calibration_row,
            lookup_row=lookup_row,
            stability_row=stability_row,
        )
        regime_note = base_note
        if adjustment_notes:
            regime_note = f"{base_note} Adaptive guards: {'; '.join(adjustment_notes)}."

        rows.append(
            {
                "generated_at": generated_at,
                "module_key": module_key,
                "current_regime_date": latest.get("date", ""),
                "benchmark_symbol": latest.get("benchmark_symbol", ""),
                "trend_regime": latest.get("trend_regime", ""),
                "volatility_regime": latest.get("volatility_regime", ""),
                "liquidity_regime": latest.get("liquidity_regime", ""),
                "combined_regime": latest.get("combined_regime", ""),
                "matched_dimension": matched_dimension,
                "matched_regime": matched_regime,
                "samples": samples,
                "recent_dates": recent_dates,
                "min_samples_guard": int(guards["min_samples"]),
                "min_recent_dates_guard": int(guards["min_recent_dates"]),
                "signal_hit_rate": _as_float(matched.get("signal_hit_rate")) if matched else float("nan"),
                "signal_total_return": _as_float(matched.get("signal_total_return")) if matched else float("nan"),
                "signal_sharpe": _as_float(matched.get("signal_sharpe")) if matched else float("nan"),
                "balanced_accuracy": _as_float(matched.get("balanced_accuracy")) if matched else float("nan"),
                "coverage": _as_float(matched.get("coverage")) if matched else float("nan"),
                "base_regime_gate": base_gate,
                "base_position_multiplier": base_multiplier,
                "evidence_multiplier": evidence_multiplier,
                "health_score": _as_float(health_row.get("health_score")) if health_row else float("nan"),
                "signal_permission": str(health_row.get("signal_permission", "") or ""),
                "health_multiplier": health_multiplier,
                "live_window": str(live_row.get("window", "") or ""),
                "live_settled_records": _as_int(live_row.get("settled_records")) if live_row else 0,
                "live_accuracy": _as_float(live_row.get("accuracy")) if live_row else float("nan"),
                "live_signal_hit_rate": _as_float(live_row.get("signal_hit_rate")) if live_row else float("nan"),
                "live_signal_total_return": _as_float(live_row.get("signal_total_return")) if live_row else float("nan"),
                "live_multiplier": live_multiplier,
                "calibration_level": str(calibration_row.get("calibration_level", "") or ""),
                "ece": _as_float(calibration_row.get("ece")) if calibration_row else float("nan"),
                "regime_gate": final_gate,
                "position_multiplier": final_multiplier,
                "threshold_delta": threshold_delta,
                "threshold_action": threshold_action,
                "threshold_delta_source": threshold_delta_source,
                "learned_threshold_delta": learned_threshold_delta,
                "learned_threshold_reason": learned_threshold_reason,
                "threshold_lookup_return_lift": _as_float(lookup_row.get("return_lift_vs_baseline")) if lookup_row else float("nan"),
                "threshold_lookup_hit_rate_lift": _as_float(lookup_row.get("hit_rate_lift_vs_baseline")) if lookup_row else float("nan"),
                "threshold_stability_status": str(stability_row.get("promotion_status", "") or ""),
                "threshold_stability_score": _as_float(stability_row.get("stability_score")) if stability_row else float("nan"),
                "threshold_stability_windows_passed": _as_int(stability_row.get("passed_windows")) if stability_row else 0,
                "threshold_stability_required_windows": _as_int(stability_row.get("required_windows")) if stability_row else 0,
                "threshold_stability_promotion_passed_windows": _as_int(stability_row.get("promotion_passed_windows")) if stability_row else 0,
                "threshold_stability_promotion_required_windows": _as_int(stability_row.get("promotion_required_windows")) if stability_row else 0,
                "threshold_stability_missing_windows": str(stability_row.get("promotion_missing_windows", "") or ""),
                "threshold_stability_reason": str(stability_row.get("promotion_reason", "") or ""),
                "threshold_note": threshold_note,
                "regime_note": regime_note,
            }
        )

    frame = pd.DataFrame(rows)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    return MarketRegimeGateArtifacts(path=output, frame=frame)
