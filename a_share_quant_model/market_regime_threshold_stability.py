from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import pandas as pd

from .market_regime_thresholds import MODULE_GUARDS, _as_float, _prepare_predictions, _strategy_metrics


WINDOW_SPECS = (
    ("recent_20_regime_dates", 20),
    ("recent_40_regime_dates", 40),
    ("recent_80_regime_dates", 80),
    ("all_regime_dates", 0),
)
REQUIRED_PROMOTION_WINDOWS = (
    "recent_20_regime_dates",
    "recent_40_regime_dates",
    "all_regime_dates",
)
WINDOW_GUARDS = {
    "index": {"min_samples": 100, "min_recent_dates": 12, "min_signals": 6, "required_passes": 3},
    "industry": {"min_samples": 160, "min_recent_dates": 10, "min_signals": 8, "required_passes": 3},
    "watchlist": {"min_samples": 24, "min_recent_dates": 8, "min_signals": 3, "required_passes": 3},
}
OUTPUT_COLUMNS = [
    "module_key",
    "model_type",
    "regime_dimension",
    "regime",
    "threshold_delta",
    "window",
    "samples",
    "regime_dates",
    "selected_signal_count",
    "baseline_signal_count",
    "selected_hit_rate",
    "baseline_hit_rate",
    "hit_rate_lift_vs_baseline",
    "selected_total_return",
    "baseline_total_return",
    "return_lift_vs_baseline",
    "selected_sharpe",
    "baseline_sharpe",
    "selected_balanced_accuracy",
    "baseline_balanced_accuracy",
    "balanced_accuracy_lift_vs_baseline",
    "window_pass",
    "window_reason",
    "passed_windows",
    "required_windows",
    "promotion_passed_windows",
    "promotion_required_windows",
    "promotion_missing_windows",
    "stability_score",
    "promotion_status",
    "promotion_reason",
]


@dataclass(frozen=True)
class MarketRegimeThresholdStabilityArtifacts:
    path: Path
    frame: pd.DataFrame


def _selected_lookup_rows(frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    required = {"module_key", "model_type", "regime_dimension", "regime", "threshold_delta", "selected"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    selected = frame["selected"].astype(str).str.lower().isin({"true", "1", "yes", "y"})
    rows = frame.loc[selected].copy()
    if rows.empty:
        return rows
    rows["threshold_delta"] = pd.to_numeric(rows["threshold_delta"], errors="coerce")
    return rows.dropna(subset=["threshold_delta"])


def _window_slice(frame: pd.DataFrame, max_regime_dates: int) -> pd.DataFrame:
    if frame.empty or max_regime_dates <= 0:
        return frame.copy()
    dates = sorted(pd.to_datetime(frame["date"], errors="coerce").dropna().unique())
    if not dates:
        return frame.iloc[0:0].copy()
    keep = set(dates[-max_regime_dates:])
    return frame.loc[pd.to_datetime(frame["date"], errors="coerce").isin(keep)].copy()


def _metrics_for_delta(frame: pd.DataFrame, delta: float, *, transaction_cost_bps: float) -> dict[str, float | int]:
    if frame.empty:
        return {
            "samples": 0,
            "recent_dates": 0,
            "signal_count": 0,
            "signal_hit_rate": float("nan"),
            "signal_total_return": float("nan"),
            "signal_sharpe": float("nan"),
            "balanced_accuracy": float("nan"),
        }
    adjusted_threshold = (frame["threshold"].astype(float) + float(delta)).clip(lower=0.01, upper=0.95)
    signal = frame["prob_up"].astype(float) >= adjusted_threshold
    return _strategy_metrics(frame, signal, transaction_cost_bps=transaction_cost_bps)


def _window_guard(module_key: str, selected: dict[str, float | int], baseline: dict[str, float | int], delta: float) -> tuple[bool, str]:
    guards = dict(WINDOW_GUARDS.get(module_key, {}))
    fallback = MODULE_GUARDS.get(module_key, {})
    min_samples = int(guards.get("min_samples", max(24, int(fallback.get("min_samples", 120)) // 5)))
    min_dates = int(guards.get("min_recent_dates", max(8, int(fallback.get("min_recent_dates", 30)) // 4)))
    min_signals = int(guards.get("min_signals", max(3, int(fallback.get("min_signals", 15)) // 4)))

    samples = int(selected.get("samples", 0) or 0)
    recent_dates = int(selected.get("recent_dates", 0) or 0)
    signal_count = int(selected.get("signal_count", 0) or 0)
    if samples < min_samples:
        return False, f"samples {samples} below stability guard {min_samples}"
    if recent_dates < min_dates:
        return False, f"regime dates {recent_dates} below stability guard {min_dates}"
    if signal_count < min_signals:
        return False, f"signals {signal_count} below stability guard {min_signals}"

    selected_return = _as_float(selected.get("signal_total_return"), float("nan"))
    baseline_return = _as_float(baseline.get("signal_total_return"), 0.0)
    selected_hit = _as_float(selected.get("signal_hit_rate"), float("nan"))
    baseline_hit = _as_float(baseline.get("signal_hit_rate"), float("nan"))
    selected_sharpe = _as_float(selected.get("signal_sharpe"), float("nan"))
    return_lift = selected_return - baseline_return if pd.notna(selected_return) else float("nan")
    hit_lift = selected_hit - baseline_hit if pd.notna(selected_hit) and pd.notna(baseline_hit) else float("nan")

    if pd.isna(selected_return):
        return False, "selected return unavailable"
    if return_lift < 0.001:
        return False, f"return lift {return_lift:.4f} below 0.001"
    if pd.notna(selected_sharpe) and selected_sharpe < 0:
        return False, f"selected Sharpe {selected_sharpe:.2f} below 0"
    if pd.notna(selected_hit) and selected_hit < 0.50:
        return False, f"selected hit rate {selected_hit:.2%} below 50%"
    if delta < 0:
        if pd.isna(selected_hit) or selected_hit < 0.56:
            return False, "threshold relaxation requires selected hit rate >= 56%"
        if pd.notna(hit_lift) and hit_lift < 0:
            return False, "threshold relaxation does not improve hit rate"
        if pd.isna(selected_sharpe) or selected_sharpe < 1.0:
            return False, "threshold relaxation requires Sharpe >= 1.0"
    return True, "window passed stability guards"


def _promotion_status(delta: float, window_rows: list[dict[str, object]], module_key: str) -> tuple[int, int, float, str, str, int, int, str]:
    if abs(float(delta)) < 1e-12:
        return 0, 0, 1.0, "baseline_retained", "selected lookup retained the baseline threshold", 0, 0, ""
    required_windows = int(WINDOW_GUARDS.get(module_key, {}).get("required_passes", 3))
    passed_names = {str(row["window"]) for row in window_rows if bool(row.get("window_pass"))}
    passed_count = len(passed_names)
    missing_required = [name for name in REQUIRED_PROMOTION_WINDOWS if name not in passed_names]
    promotion_required = len(REQUIRED_PROMOTION_WINDOWS)
    promotion_passed = promotion_required - len(missing_required)
    count_score = float(min(passed_count, required_windows) / required_windows) if required_windows else 1.0
    promotion_score = float(promotion_passed / promotion_required) if promotion_required else 1.0
    score = min(count_score, promotion_score)
    missing_text = ", ".join(missing_required)
    if passed_count >= required_windows and not missing_required:
        return (
            passed_count,
            required_windows,
            score,
            "primary_candidate",
            "delta persisted across required rolling windows",
            promotion_passed,
            promotion_required,
            missing_text,
        )
    if passed_count > 0:
        reason = "delta has partial rolling support but is not stable enough for primary promotion"
        if missing_required:
            reason = (
                f"delta passed {passed_count}/{required_windows} stability windows "
                f"but missed required promotion windows: {missing_text}"
            )
        return passed_count, required_windows, score, "guard_assisted", reason, promotion_passed, promotion_required, missing_text
    reason = "delta failed rolling stability guards"
    if missing_required:
        reason = f"{reason}; missed required promotion windows: {missing_text}"
    return passed_count, required_windows, score, "unstable", reason, promotion_passed, promotion_required, missing_text


def build_market_regime_threshold_stability(
    *,
    output_path: str | Path,
    market_regime_daily: pd.DataFrame,
    threshold_delta_lookup: pd.DataFrame | None,
    prediction_sources: Mapping[str, Mapping[str, object]],
    transaction_cost_bps: float = 2.0,
) -> MarketRegimeThresholdStabilityArtifacts:
    regimes = market_regime_daily.copy()
    selected_rows = _selected_lookup_rows(threshold_delta_lookup)
    rows: list[dict[str, object]] = []

    if not regimes.empty and "date" in regimes.columns and not selected_rows.empty:
        regimes["date"] = pd.to_datetime(regimes["date"], errors="coerce")
        regimes = regimes.dropna(subset=["date"])
        prediction_cache: dict[str, pd.DataFrame] = {}
        for module_key, config in prediction_sources.items():
            predictions = _prepare_predictions(
                Path(str(config.get("predictions_path", ""))),
                str(module_key),
                str(config.get("model_type", "")),
            )
            if predictions.empty:
                prediction_cache[str(module_key)] = pd.DataFrame()
                continue
            merged = predictions.merge(regimes, on="date", how="left").dropna(subset=["combined_regime"])
            prediction_cache[str(module_key)] = merged

        for _, lookup_row in selected_rows.iterrows():
            module_key = str(lookup_row.get("module_key", ""))
            dimension = str(lookup_row.get("regime_dimension", ""))
            regime = str(lookup_row.get("regime", ""))
            delta = float(lookup_row.get("threshold_delta", 0.0))
            model_type = str(lookup_row.get("model_type", ""))
            merged = prediction_cache.get(module_key, pd.DataFrame())
            if merged.empty or dimension not in merged.columns:
                continue
            group = merged.loc[merged[dimension].astype(str) == regime].copy()
            if group.empty:
                continue
            group = group.sort_values(["date", "symbol"]).reset_index(drop=True)
            window_rows: list[dict[str, object]] = []
            for window_name, max_dates in WINDOW_SPECS:
                window = _window_slice(group, max_dates)
                selected_metrics = _metrics_for_delta(window, delta, transaction_cost_bps=transaction_cost_bps)
                baseline_metrics = _metrics_for_delta(window, 0.0, transaction_cost_bps=transaction_cost_bps)
                window_pass, window_reason = _window_guard(module_key, selected_metrics, baseline_metrics, delta)
                selected_hit = _as_float(selected_metrics.get("signal_hit_rate"), float("nan"))
                baseline_hit = _as_float(baseline_metrics.get("signal_hit_rate"), float("nan"))
                selected_return = _as_float(selected_metrics.get("signal_total_return"), float("nan"))
                baseline_return = _as_float(baseline_metrics.get("signal_total_return"), float("nan"))
                selected_ba = _as_float(selected_metrics.get("balanced_accuracy"), float("nan"))
                baseline_ba = _as_float(baseline_metrics.get("balanced_accuracy"), float("nan"))
                row = {
                    "module_key": module_key,
                    "model_type": model_type,
                    "regime_dimension": dimension,
                    "regime": regime,
                    "threshold_delta": delta,
                    "window": window_name,
                    "samples": int(selected_metrics.get("samples", 0) or 0),
                    "regime_dates": int(selected_metrics.get("recent_dates", 0) or 0),
                    "selected_signal_count": int(selected_metrics.get("signal_count", 0) or 0),
                    "baseline_signal_count": int(baseline_metrics.get("signal_count", 0) or 0),
                    "selected_hit_rate": selected_hit,
                    "baseline_hit_rate": baseline_hit,
                    "hit_rate_lift_vs_baseline": selected_hit - baseline_hit if pd.notna(selected_hit) and pd.notna(baseline_hit) else float("nan"),
                    "selected_total_return": selected_return,
                    "baseline_total_return": baseline_return,
                    "return_lift_vs_baseline": selected_return - baseline_return if pd.notna(selected_return) else float("nan"),
                    "selected_sharpe": _as_float(selected_metrics.get("signal_sharpe"), float("nan")),
                    "baseline_sharpe": _as_float(baseline_metrics.get("signal_sharpe"), float("nan")),
                    "selected_balanced_accuracy": selected_ba,
                    "baseline_balanced_accuracy": baseline_ba,
                    "balanced_accuracy_lift_vs_baseline": selected_ba - baseline_ba if pd.notna(selected_ba) and pd.notna(baseline_ba) else float("nan"),
                    "window_pass": bool(window_pass),
                    "window_reason": window_reason,
                }
                window_rows.append(row)

            passed, required, score, status, reason, promotion_passed, promotion_required, missing_windows = _promotion_status(delta, window_rows, module_key)
            summary_base = next((row for row in window_rows if row["window"] == "all_regime_dates"), window_rows[-1])
            summary = dict(summary_base)
            summary.update(
                {
                    "window": "summary",
                    "window_pass": status == "primary_candidate" or status == "baseline_retained",
                    "window_reason": reason,
                    "passed_windows": passed,
                    "required_windows": required,
                    "promotion_passed_windows": promotion_passed,
                    "promotion_required_windows": promotion_required,
                    "promotion_missing_windows": missing_windows,
                    "stability_score": score,
                    "promotion_status": status,
                    "promotion_reason": reason,
                }
            )
            for row in window_rows:
                row.update(
                    {
                        "passed_windows": passed,
                        "required_windows": required,
                        "promotion_passed_windows": promotion_passed,
                        "promotion_required_windows": promotion_required,
                        "promotion_missing_windows": missing_windows,
                        "stability_score": score,
                        "promotion_status": status,
                        "promotion_reason": reason,
                    }
                )
            rows.extend([summary, *window_rows])

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if not result.empty:
        result = result.sort_values(
            ["module_key", "regime_dimension", "regime", "window"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return MarketRegimeThresholdStabilityArtifacts(path=output, frame=result)
