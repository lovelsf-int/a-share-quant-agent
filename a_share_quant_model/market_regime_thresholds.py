from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd


DELTA_GRID = (-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04, 0.06, 0.08)
REGIME_DIMENSIONS = ("combined_regime", "trend_regime", "volatility_regime", "liquidity_regime")
MODULE_GUARDS = {
    "index": {"min_samples": 400, "min_recent_dates": 80, "min_signals": 30},
    "industry": {"min_samples": 600, "min_recent_dates": 30, "min_signals": 30},
    "watchlist": {"min_samples": 120, "min_recent_dates": 40, "min_signals": 15},
}


@dataclass(frozen=True)
class MarketRegimeThresholdLookupArtifacts:
    path: Path
    frame: pd.DataFrame


def _as_float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _safe_symbol(frame: pd.DataFrame, module_key: str) -> pd.Series:
    if "symbol" not in frame.columns:
        return pd.Series([module_key] * len(frame), index=frame.index)
    symbols = frame["symbol"].astype(str).str.replace(r"\.0$", "", regex=True)
    if module_key == "watchlist":
        symbols = symbols.str.zfill(6)
    return symbols


def _prepare_predictions(path: Path, module_key: str, model_type: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_csv(path)
    required = {"date", "prob_up", "threshold", "future_return", "target"}
    if data.empty or not required.issubset(data.columns):
        return pd.DataFrame()
    result = data.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    result["symbol"] = _safe_symbol(result, module_key)
    result["prob_up"] = pd.to_numeric(result["prob_up"], errors="coerce")
    result["threshold"] = pd.to_numeric(result["threshold"], errors="coerce")
    result["future_return"] = pd.to_numeric(result["future_return"], errors="coerce")
    result["target"] = pd.to_numeric(result["target"], errors="coerce")
    result = result.dropna(subset=["date", "prob_up", "threshold", "future_return", "target"])
    if result.empty:
        return result
    result["target"] = result["target"].astype(int)
    result["module_key"] = module_key
    result["model_type"] = model_type
    return result


def _strategy_metrics(frame: pd.DataFrame, signal: pd.Series, *, transaction_cost_bps: float) -> dict[str, float | int]:
    data = frame[["date", "symbol", "future_return", "target", "prob_up"]].copy()
    data["signal"] = signal.astype(int).to_numpy()
    samples = int(len(data))
    signal_count = int(data["signal"].sum())
    coverage = float(signal_count / samples) if samples else float("nan")
    signal_hit_rate = float(data.loc[data["signal"] == 1, "target"].mean()) if signal_count else float("nan")

    y_true = data["target"].astype(int)
    pred = data["signal"].astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    data = data.sort_values(["symbol", "date"]).reset_index(drop=True)
    data["_position"] = data["signal"].astype(float)
    data["_turnover"] = data.groupby("symbol")["_position"].diff().abs().fillna(data["_position"].abs())
    data["_net_return"] = data["_position"] * data["future_return"].astype(float) - data["_turnover"] * (transaction_cost_bps / 10_000.0)
    daily_return = data.groupby("date")["_net_return"].mean().to_numpy(dtype=float)
    equity = np.cumprod(1.0 + daily_return) if len(daily_return) else np.array([1.0], dtype=float)
    mean_return = float(np.mean(daily_return)) if len(daily_return) else 0.0
    vol = float(np.std(daily_return, ddof=0)) if len(daily_return) else 0.0
    total_return = float(equity[-1] - 1.0) if len(equity) else 0.0
    sharpe = float((mean_return / vol) * sqrt(252.0)) if vol else float("nan")

    return {
        "samples": samples,
        "recent_dates": int(data["date"].nunique()),
        "signal_count": signal_count,
        "coverage": coverage,
        "signal_hit_rate": signal_hit_rate,
        "balanced_accuracy": balanced_accuracy,
        "signal_total_return": total_return,
        "signal_sharpe": sharpe,
        "avg_signal_return": float(data["_net_return"].mean()) if samples else float("nan"),
    }


def _evaluate_delta_group(
    frame: pd.DataFrame,
    *,
    module_key: str,
    model_type: str,
    regime_dimension: str,
    regime: str,
    delta: float,
    transaction_cost_bps: float,
) -> dict[str, object]:
    adjusted_threshold = (frame["threshold"].astype(float) + float(delta)).clip(lower=0.01, upper=0.95)
    signal = frame["prob_up"].astype(float) >= adjusted_threshold
    metrics = _strategy_metrics(frame, signal, transaction_cost_bps=transaction_cost_bps)
    return {
        "module_key": module_key,
        "model_type": model_type,
        "regime_dimension": regime_dimension,
        "regime": regime,
        "threshold_delta": float(delta),
        **metrics,
    }


def _selection_reason(row: pd.Series, baseline: pd.Series, guards: dict[str, int]) -> tuple[bool, str]:
    samples = int(row.get("samples", 0))
    recent_dates = int(row.get("recent_dates", 0))
    signal_count = int(row.get("signal_count", 0))
    min_samples = int(guards.get("min_samples", 120))
    min_recent_dates = int(guards.get("min_recent_dates", 30))
    min_signals = int(guards.get("min_signals", 15))
    if samples < min_samples:
        return False, f"samples {samples} below guard {min_samples}"
    if recent_dates < min_recent_dates:
        return False, f"regime dates {recent_dates} below guard {min_recent_dates}"
    if signal_count < min_signals:
        return False, f"signals {signal_count} below guard {min_signals}"
    if pd.isna(row.get("signal_total_return")):
        return False, "signal return unavailable"
    baseline_return = _as_float(baseline.get("signal_total_return"), 0.0)
    row_return = _as_float(row.get("signal_total_return"), 0.0)
    row_sharpe = _as_float(row.get("signal_sharpe"), float("nan"))
    row_hit = _as_float(row.get("signal_hit_rate"), float("nan"))
    delta = _as_float(row.get("threshold_delta"), 0.0)
    if row_return < baseline_return + 0.002 and abs(delta) > 1e-12:
        return False, "does not improve baseline return enough"
    if pd.notna(row_sharpe) and row_sharpe < 0:
        return False, "negative signal Sharpe"
    if pd.notna(row_hit) and row_hit < 0.50:
        return False, "signal hit rate below 50%"
    if delta < 0:
        if pd.isna(row_hit) or row_hit < 0.56:
            return False, "relaxation requires hit rate >= 56%"
        if pd.isna(row_sharpe) or row_sharpe < 1.0:
            return False, "relaxation requires Sharpe >= 1.0"
    return True, "selected by out-of-sample regime return with guard checks"


def _mark_selected(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    result = frame.copy()
    result["eligible"] = False
    result["selected"] = False
    result["selection_reason"] = "not evaluated"
    result["return_lift_vs_baseline"] = float("nan")
    result["hit_rate_lift_vs_baseline"] = float("nan")
    result["selected_threshold_delta"] = 0.0

    group_cols = ["module_key", "regime_dimension", "regime"]
    for _, idx in result.groupby(group_cols).groups.items():
        group = result.loc[list(idx)].copy()
        baseline_rows = group.loc[group["threshold_delta"].abs() < 1e-12]
        baseline = baseline_rows.iloc[0] if not baseline_rows.empty else group.iloc[0]
        guards = MODULE_GUARDS.get(str(group["module_key"].iloc[0]), {})
        scored = []
        for row_idx, row in group.iterrows():
            eligible, reason = _selection_reason(row, baseline, guards)
            result.loc[row_idx, "eligible"] = eligible
            result.loc[row_idx, "selection_reason"] = reason
            result.loc[row_idx, "return_lift_vs_baseline"] = _as_float(row.get("signal_total_return"), 0.0) - _as_float(baseline.get("signal_total_return"), 0.0)
            result.loc[row_idx, "hit_rate_lift_vs_baseline"] = _as_float(row.get("signal_hit_rate"), float("nan")) - _as_float(baseline.get("signal_hit_rate"), float("nan"))
            if eligible:
                scored.append(row_idx)
        if scored:
            candidates = result.loc[scored].copy()
            candidates["_abs_delta"] = candidates["threshold_delta"].abs()
            candidates = candidates.sort_values(
                ["signal_total_return", "signal_sharpe", "signal_hit_rate", "_abs_delta"],
                ascending=[False, False, False, True],
            )
            selected_idx = candidates.index[0]
        else:
            selected_idx = baseline.name
            result.loc[selected_idx, "eligible"] = True
            result.loc[selected_idx, "selection_reason"] = "baseline retained because no candidate passed guards"
        selected_delta = float(result.loc[selected_idx, "threshold_delta"])
        result.loc[selected_idx, "selected"] = True
        result.loc[list(idx), "selected_threshold_delta"] = selected_delta
    return result.reset_index(drop=True)


def build_market_regime_threshold_lookup(
    *,
    output_path: str | Path,
    market_regime_daily: pd.DataFrame,
    prediction_sources: Mapping[str, Mapping[str, object]],
    delta_grid: tuple[float, ...] = DELTA_GRID,
    transaction_cost_bps: float = 2.0,
) -> MarketRegimeThresholdLookupArtifacts:
    regimes = market_regime_daily.copy()
    if regimes.empty or "date" not in regimes.columns:
        result = pd.DataFrame()
    else:
        regimes["date"] = pd.to_datetime(regimes["date"], errors="coerce")
        regimes = regimes.dropna(subset=["date"])
        rows: list[dict[str, object]] = []
        for module_key, config in prediction_sources.items():
            predictions_path = Path(str(config.get("predictions_path", "")))
            model_type = str(config.get("model_type", ""))
            predictions = _prepare_predictions(predictions_path, str(module_key), model_type)
            if predictions.empty:
                continue
            merged = predictions.merge(regimes, on="date", how="left")
            merged = merged.dropna(subset=["combined_regime"])
            if merged.empty:
                continue
            for dimension in REGIME_DIMENSIONS:
                if dimension not in merged.columns:
                    continue
                for regime, group in merged.groupby(dimension, sort=True):
                    if group.empty:
                        continue
                    for delta in delta_grid:
                        rows.append(
                            _evaluate_delta_group(
                                group,
                                module_key=str(module_key),
                                model_type=model_type,
                                regime_dimension=dimension,
                                regime=str(regime),
                                delta=float(delta),
                                transaction_cost_bps=transaction_cost_bps,
                            )
                        )
        result = _mark_selected(pd.DataFrame(rows)) if rows else pd.DataFrame()
        if not result.empty:
            result = result.sort_values(
                ["module_key", "regime_dimension", "regime", "threshold_delta"],
                ascending=[True, True, True, True],
            ).reset_index(drop=True)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return MarketRegimeThresholdLookupArtifacts(path=output, frame=result)