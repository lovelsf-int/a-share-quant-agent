from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .backtest import (
    classification_metrics,
    strategy_metrics_from_frame,
    walk_forward_date_folds,
)
from .data import normalize_ohlcv_frame
from .features import build_feature_frame, feature_columns
from .market_context import augment_with_market_context
from .model import Standardizer, create_probability_model
from .weights import recency_sample_weight


@dataclass
class WalkForwardOutputs:
    folds: pd.DataFrame
    predictions: pd.DataFrame
    summary: pd.DataFrame
    threshold_calibration: pd.DataFrame
    best_threshold: float


def combine_walk_forward_outputs(
    outputs_by_group: dict[str, WalkForwardOutputs],
    *,
    group_col: str = "group_key",
) -> WalkForwardOutputs:
    fold_frames: list[pd.DataFrame] = []
    prediction_frames: list[pd.DataFrame] = []
    calibration_frames: list[pd.DataFrame] = []
    best_thresholds: list[float] = []

    for group_key, outputs in outputs_by_group.items():
        best_thresholds.append(float(outputs.best_threshold))

        if not outputs.folds.empty:
            folds = outputs.folds.copy()
            folds[group_col] = group_key
            fold_frames.append(folds)

        if not outputs.predictions.empty:
            predictions = outputs.predictions.copy()
            predictions[group_col] = group_key
            prediction_frames.append(predictions)

        if not outputs.threshold_calibration.empty:
            calibration = outputs.threshold_calibration.copy()
            calibration[group_col] = group_key
            calibration_frames.append(calibration)

    folds_df = pd.concat(fold_frames, ignore_index=True) if fold_frames else pd.DataFrame()
    predictions_df = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    calibration_df = pd.concat(calibration_frames, ignore_index=True) if calibration_frames else pd.DataFrame()
    best_threshold = float(np.median(best_thresholds)) if best_thresholds else 0.5

    if folds_df.empty:
        summary = pd.DataFrame()
    else:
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
        summary = folds_df[metric_cols].agg(["mean", "median", "min", "max"]).reset_index().rename(columns={"index": "stat"})
        summary.insert(1, "folds", len(folds_df))
        summary["selected_threshold_median"] = best_threshold

    return WalkForwardOutputs(
        folds=folds_df,
        predictions=predictions_df,
        summary=summary,
        threshold_calibration=calibration_df,
        best_threshold=best_threshold,
    )


def _train_probabilities(
    train: pd.DataFrame,
    score: pd.DataFrame,
    feature_names: list[str],
    *,
    model_type: str,
    date_col: str,
    recency_weight_halflife_days: float | None = None,
    recency_weight_min: float = 0.05,
) -> tuple[np.ndarray, object, Standardizer]:
    scaler = Standardizer()
    model = create_probability_model(model_type)
    X_train = train[feature_names].to_numpy(dtype=float)
    y_train = train["target"].to_numpy(dtype=int)
    X_score = score[feature_names].to_numpy(dtype=float)
    X_train_scaled = scaler.fit_transform(X_train)
    X_score_scaled = scaler.transform(X_score)
    sample_weight = recency_sample_weight(
        train,
        date_col=date_col,
        half_life_days=recency_weight_halflife_days,
        min_weight=recency_weight_min,
    )
    model.fit(X_train_scaled, y_train, sample_weight=sample_weight)
    prob = model.predict_proba(X_score_scaled)[:, 1]
    return prob, model, scaler


def _calibrate_threshold(
    train: pd.DataFrame,
    feature_names: list[str],
    *,
    date_col: str,
    symbol_col: str | None,
    thresholds: Iterable[float],
    transaction_cost_bps: float,
    long_only: bool,
    model_type: str,
    recency_weight_halflife_days: float | None = None,
    recency_weight_min: float = 0.05,
    calibration_ratio: float = 0.2,
) -> tuple[float, pd.DataFrame]:
    dates = pd.DatetimeIndex(pd.to_datetime(train[date_col]).unique()).sort_values()
    if len(dates) < 30:
        return 0.5, pd.DataFrame()

    split = max(1, int(len(dates) * (1.0 - calibration_ratio)))
    fit_dates = dates[:split]
    validation_dates = dates[split:]
    fit = train.loc[train[date_col].isin(fit_dates)].copy()
    validation = train.loc[train[date_col].isin(validation_dates)].copy()
    if not validation.empty:
        # A label must be fully observed before the calibration period begins.
        fit = fit.loc[fit["target_end_date"] < validation[date_col].min()].copy()
    if fit.empty or validation.empty or fit["target"].nunique() < 2:
        return 0.5, pd.DataFrame()

    prob, _, _ = _train_probabilities(
        fit,
        validation,
        feature_names,
        model_type=model_type,
        date_col=date_col,
        recency_weight_halflife_days=recency_weight_halflife_days,
        recency_weight_min=recency_weight_min,
    )
    rows = []
    for threshold in thresholds:
        strategy = strategy_metrics_from_frame(
            validation,
            prob,
            date_col=date_col,
            symbol_col=symbol_col,
            threshold=float(threshold),
            transaction_cost_bps=transaction_cost_bps,
            long_only=long_only,
        )
        cls = classification_metrics(validation["target"].to_numpy(dtype=int), prob, threshold=0.5)
        rows.append(
            {
                "threshold": float(threshold),
                "validation_sharpe": strategy.sharpe if strategy.sharpe is not None else -999.0,
                "validation_total_return": strategy.total_return,
                "validation_coverage": strategy.coverage,
                "validation_accuracy": cls.accuracy,
                "validation_auc": cls.auc,
            }
        )

    table = pd.DataFrame(rows)
    viable = table.loc[table["validation_coverage"] >= 0.05].copy()
    if viable.empty:
        viable = table
    best_row = viable.sort_values(
        ["validation_sharpe", "validation_total_return", "validation_accuracy"],
        ascending=[False, False, False],
    ).iloc[0]
    return float(best_row["threshold"]), table


def walk_forward_validate(
    frame: pd.DataFrame,
    *,
    horizon: int = 1,
    date_col: str = "date",
    symbol_col: str | None = "symbol",
    min_train_size: float = 0.45,
    test_size: float = 0.1,
    step_size: float = 0.1,
    thresholds: Iterable[float] | None = None,
    transaction_cost_bps: float = 2.0,
    long_only: bool = True,
    model_type: str = "logistic",
    use_market_context: bool = False,
    market_context: pd.DataFrame | None = None,
    recency_weight_halflife_days: float | None = None,
    recency_weight_min: float = 0.05,
) -> WalkForwardOutputs:
    if thresholds is None:
        thresholds = np.round(np.arange(0.45, 0.61, 0.01), 2)

    raw = normalize_ohlcv_frame(frame, date_col=date_col, symbol_col=symbol_col)
    if use_market_context:
        raw, _ = augment_with_market_context(raw, context=market_context, date_col=date_col)
    features = build_feature_frame(raw, horizon=horizon, date_col=date_col, symbol_col=symbol_col)
    names = feature_columns(features)
    folds = walk_forward_date_folds(
        pd.DatetimeIndex(features[date_col]),
        min_train_size=min_train_size,
        test_size=test_size,
        step_size=step_size,
    )

    fold_rows = []
    prediction_frames = []
    calibration_frames = []
    selected_thresholds = []

    for fold_index, (train_dates, test_dates) in enumerate(folds, start=1):
        # Per-symbol label dates also handle suspensions and missing sessions.
        train = features.loc[
            features[date_col].isin(train_dates)
            & (features["target_end_date"] < pd.Timestamp(test_dates[0]))
        ].copy()
        test = features.loc[features[date_col].isin(test_dates)].copy()
        if train.empty or test.empty or train["target"].nunique() < 2:
            continue

        threshold, calibration = _calibrate_threshold(
            train,
            names,
            date_col=date_col,
            symbol_col=symbol_col,
            thresholds=thresholds,
            transaction_cost_bps=transaction_cost_bps,
            long_only=long_only,
            model_type=model_type,
            recency_weight_halflife_days=recency_weight_halflife_days,
            recency_weight_min=recency_weight_min,
        )
        selected_thresholds.append(threshold)
        if not calibration.empty:
            calibration.insert(0, "fold", fold_index)
            calibration_frames.append(calibration)

        prob, _, _ = _train_probabilities(
            train,
            test,
            names,
            model_type=model_type,
            date_col=date_col,
            recency_weight_halflife_days=recency_weight_halflife_days,
            recency_weight_min=recency_weight_min,
        )
        cls = classification_metrics(test["target"].to_numpy(dtype=int), prob, threshold=0.5)
        strategy = strategy_metrics_from_frame(
            test,
            prob,
            date_col=date_col,
            symbol_col=symbol_col,
            threshold=threshold,
            transaction_cost_bps=transaction_cost_bps,
            long_only=long_only,
        )

        fold_rows.append(
            {
                "fold": fold_index,
                "model_type": model_type,
                "recency_weight_halflife_days": recency_weight_halflife_days,
                "recency_weight_min": recency_weight_min,
                "train_start": pd.Timestamp(train[date_col].min()).date().isoformat(),
                "train_end": pd.Timestamp(train[date_col].max()).date().isoformat(),
                "test_start": pd.Timestamp(test[date_col].min()).date().isoformat(),
                "test_end": pd.Timestamp(test[date_col].max()).date().isoformat(),
                "threshold": threshold,
                "n_train": len(train),
                "n_test": len(test),
                "accuracy": cls.accuracy,
                "balanced_accuracy": cls.balanced_accuracy,
                "precision": cls.precision,
                "recall": cls.recall,
                "f1": cls.f1,
                "brier_score": cls.brier_score,
                "auc": cls.auc,
                "strategy_total_return": strategy.total_return,
                "strategy_annualized_return": strategy.annualized_return,
                "strategy_annualized_volatility": strategy.annualized_volatility,
                "strategy_sharpe": strategy.sharpe,
                "strategy_max_drawdown": strategy.max_drawdown,
                "strategy_hit_rate": strategy.hit_rate,
                "strategy_coverage": strategy.coverage,
            }
        )

        pred = test[[date_col] + ([symbol_col] if symbol_col and symbol_col in test.columns else []) + ["close", "future_return", "target"]].copy()
        pred.insert(0, "fold", fold_index)
        pred["prob_up"] = prob
        pred["threshold"] = threshold
        pred["signal"] = (pred["prob_up"] >= threshold).astype(int)
        prediction_frames.append(pred)

    folds_df = pd.DataFrame(fold_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    calibration = pd.concat(calibration_frames, ignore_index=True) if calibration_frames else pd.DataFrame()
    best_threshold = float(np.median(selected_thresholds)) if selected_thresholds else 0.5

    if folds_df.empty:
        summary = pd.DataFrame()
    else:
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
        summary = folds_df[metric_cols].agg(["mean", "median", "min", "max"]).reset_index().rename(columns={"index": "stat"})
        summary.insert(1, "folds", len(folds_df))
        summary["selected_threshold_median"] = best_threshold

    return WalkForwardOutputs(
        folds=folds_df,
        predictions=predictions,
        summary=summary,
        threshold_calibration=calibration,
        best_threshold=best_threshold,
    )


def save_walk_forward_outputs(outputs: WalkForwardOutputs, output_dir: str | Path) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    outputs.folds.to_csv(output / "walk_forward_folds.csv", index=False, encoding="utf-8-sig")
    outputs.predictions.to_csv(output / "walk_forward_predictions.csv", index=False, encoding="utf-8-sig")
    outputs.summary.to_csv(output / "walk_forward_summary.csv", index=False, encoding="utf-8-sig")
    outputs.threshold_calibration.to_csv(output / "threshold_calibration.csv", index=False, encoding="utf-8-sig")
