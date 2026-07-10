from __future__ import annotations

from math import sqrt
from pathlib import Path

import pandas as pd


def _as_float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _wilson_interval(successes: float, total: float, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return float("nan"), float("nan")
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    margin = z * sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _confidence_grade(samples: int, ci_width: float, gap: float) -> tuple[str, str]:
    notes: list[str] = []
    if samples < 50:
        return "样本不足", "历史同概率区间样本不足，仅作提示"
    if samples < 200:
        notes.append("同概率区间样本偏少")
    if ci_width > 0.18:
        notes.append("置信区间较宽")
    if abs(gap) > 0.08:
        notes.append("当前校准概率与历史频率差异偏大")

    if not notes and samples >= 500 and ci_width <= 0.08:
        return "强", "历史同概率区间样本充足且区间较窄"
    if not notes:
        return "可用", "历史同概率区间支持当前概率"
    if samples >= 200 and ci_width <= 0.14:
        return "观察", "；".join(notes)
    return "弱", "；".join(notes)


def _find_bin(raw_prob: float, bins: pd.DataFrame) -> pd.Series | None:
    if bins.empty or pd.isna(raw_prob):
        return None
    rows = bins.loc[
        (pd.to_numeric(bins["bin_left"], errors="coerce") < raw_prob)
        & (raw_prob <= pd.to_numeric(bins["bin_right"], errors="coerce"))
    ]
    if rows.empty and raw_prob == 0.0:
        rows = bins.loc[pd.to_numeric(bins["bin_left"], errors="coerce") <= raw_prob]
    if rows.empty:
        return None
    return rows.iloc[0]


def build_prediction_confidence_intervals(
    *,
    final_decisions: pd.DataFrame | None,
    calibration_bins: pd.DataFrame | None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Attach empirical same-bin rates and Wilson confidence intervals."""

    decisions = final_decisions.copy() if final_decisions is not None else pd.DataFrame()
    bins = calibration_bins.copy() if calibration_bins is not None else pd.DataFrame()
    rows: list[dict[str, object]] = []

    if not decisions.empty and not bins.empty:
        for _, decision in decisions.iterrows():
            module_key = str(decision.get("module_key", ""))
            module_bins = bins.loc[bins["module_key"].astype(str) == module_key].copy()
            raw_prob = _as_float(decision.get("raw_prob_up"), _as_float(decision.get("prob_up")))
            matched = _find_bin(raw_prob, module_bins)

            if matched is None:
                samples = 0
                empirical_rate = float("nan")
                avg_prob = float("nan")
                bin_label = ""
                ci_low = float("nan")
                ci_high = float("nan")
            else:
                samples = int(_as_float(matched.get("samples"), 0.0))
                empirical_rate = _as_float(matched.get("realized_up_rate"))
                avg_prob = _as_float(matched.get("avg_prob_up"))
                bin_label = str(matched.get("prob_bin", ""))
                successes = empirical_rate * samples if pd.notna(empirical_rate) else float("nan")
                ci_low, ci_high = _wilson_interval(successes, samples) if pd.notna(successes) else (float("nan"), float("nan"))

            current_prob = _as_float(decision.get("prob_up"))
            ci_width = ci_high - ci_low if pd.notna(ci_high) and pd.notna(ci_low) else float("nan")
            gap = current_prob - empirical_rate if pd.notna(current_prob) and pd.notna(empirical_rate) else float("nan")
            grade, note = _confidence_grade(samples, ci_width if pd.notna(ci_width) else 1.0, gap if pd.notna(gap) else 0.0)

            rows.append(
                {
                    "date": decision.get("date", ""),
                    "module_key": module_key,
                    "module_name": decision.get("module_name", ""),
                    "model_type": decision.get("model_type", ""),
                    "symbol": str(decision.get("symbol", "")),
                    "entity_name": decision.get("entity_name", ""),
                    "final_decision": decision.get("final_decision", ""),
                    "position_cap": decision.get("position_cap", float("nan")),
                    "current_prob_up": current_prob,
                    "raw_prob_up": raw_prob,
                    "threshold": decision.get("threshold", float("nan")),
                    "prob_bin": bin_label,
                    "bin_samples": samples,
                    "bin_avg_prob_up": avg_prob,
                    "empirical_up_rate": empirical_rate,
                    "empirical_ci_low": ci_low,
                    "empirical_ci_high": ci_high,
                    "empirical_ci_width": ci_width,
                    "current_vs_empirical_gap": gap,
                    "confidence_grade": grade,
                    "confidence_note": note,
                }
            )

    result = pd.DataFrame(rows)
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
