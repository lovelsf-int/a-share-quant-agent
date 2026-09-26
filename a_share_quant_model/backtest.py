from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
import pandas as pd


@dataclass
class ClassificationMetrics:
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1: float
    brier_score: float
    auc: float | None


@dataclass
class StrategyMetrics:
    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe: float | None
    max_drawdown: float
    hit_rate: float
    coverage: float


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den != 0 else 0.0


def binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Compute ROC AUC using the rank-sum formulation."""

    y_true = np.asarray(y_true).astype(int).reshape(-1)
    y_score = np.asarray(y_score, dtype=float).reshape(-1)
    pos = y_true == 1
    neg = y_true == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=float)

    # Average tied ranks.
    unique_scores, inverse, counts = np.unique(y_score, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for score_index, count in enumerate(counts):
            if count > 1:
                mask = inverse == score_index
                ranks[mask] = ranks[mask].mean()

    rank_sum = ranks[pos].sum()
    auc = (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def classification_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> ClassificationMetrics:
    y_true = np.asarray(y_true).astype(int).reshape(-1)
    prob = np.asarray(prob, dtype=float).reshape(-1)
    pred = (prob >= threshold).astype(int)

    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())

    accuracy = _safe_div(tp + tn, len(y_true))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    balanced_accuracy = 0.5 * (recall + specificity)
    f1 = _safe_div(2.0 * precision * recall, precision + recall) if precision + recall > 0 else 0.0
    brier_score = float(np.mean((prob - y_true) ** 2))
    auc = binary_auc(y_true, prob)
    return ClassificationMetrics(
        accuracy=accuracy,
        balanced_accuracy=balanced_accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        brier_score=brier_score,
        auc=auc,
    )


def strategy_metrics(
    future_returns: np.ndarray,
    prob: np.ndarray,
    *,
    threshold: float = 0.55,
    transaction_cost_bps: float = 2.0,
    long_only: bool = True,
) -> StrategyMetrics:
    """Compute a simple next-day trading backtest."""

    future_returns = np.asarray(future_returns, dtype=float).reshape(-1)
    prob = np.asarray(prob, dtype=float).reshape(-1)

    if len(future_returns) != len(prob):
        raise ValueError("future_returns and prob must have the same length")

    if long_only:
        position = (prob >= threshold).astype(float)
    else:
        position = np.where(prob >= threshold, 1.0, np.where(prob <= 1.0 - threshold, -1.0, 0.0))

    turnover = np.abs(np.diff(np.r_[0.0, position]))
    cost = turnover * (transaction_cost_bps / 10_000.0)
    net_return = position * future_returns - cost

    equity = np.cumprod(1.0 + net_return)
    # Initial capital is a high-water mark even if the first trade loses.
    running_max = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / running_max - 1.0

    mean_return = float(np.mean(net_return))
    vol = float(np.std(net_return, ddof=0))
    sharpe = None if vol == 0.0 else (mean_return / vol) * sqrt(252.0)
    total_return = float(equity[-1] - 1.0)
    annualized_return = float((1.0 + total_return) ** (252.0 / max(len(net_return), 1)) - 1.0) if total_return > -1.0 else -1.0
    annualized_volatility = vol * sqrt(252.0)
    hit_rate = _safe_div(float((net_return > 0.0).sum()), len(net_return))
    coverage = _safe_div(float((position != 0.0).sum()), len(position))

    return StrategyMetrics(
        total_return=total_return,
        annualized_return=annualized_return,
        annualized_volatility=annualized_volatility,
        sharpe=sharpe,
        max_drawdown=float(drawdown.min()),
        hit_rate=hit_rate,
        coverage=coverage,
    )


def strategy_metrics_from_frame(
    frame: pd.DataFrame,
    prob: np.ndarray,
    *,
    date_col: str = "date",
    symbol_col: str | None = "symbol",
    future_return_col: str = "future_return",
    threshold: float = 0.55,
    transaction_cost_bps: float = 2.0,
    long_only: bool = True,
) -> StrategyMetrics:
    """Compute a panel-aware equal-weight next-period strategy backtest."""

    if future_return_col not in frame.columns:
        raise ValueError(f"Missing future return column: {future_return_col}")

    data = frame.copy()
    data["_prob"] = np.asarray(prob, dtype=float).reshape(-1)
    if len(data) != len(data["_prob"]):
        raise ValueError("prob must match the number of rows in frame")

    if long_only:
        data["_position"] = (data["_prob"] >= threshold).astype(float)
    else:
        data["_position"] = np.where(
            data["_prob"] >= threshold,
            1.0,
            np.where(data["_prob"] <= 1.0 - threshold, -1.0, 0.0),
        )

    cost_rate = transaction_cost_bps / 10_000.0
    if symbol_col is not None and symbol_col in data.columns:
        data = data.sort_values([symbol_col, date_col]).reset_index(drop=True)
        data["_turnover"] = data.groupby(symbol_col)["_position"].diff().abs().fillna(data["_position"].abs())
    else:
        data = data.sort_values(date_col).reset_index(drop=True)
        data["_turnover"] = data["_position"].diff().abs().fillna(data["_position"].abs())

    data["_net_return"] = data["_position"] * data[future_return_col].astype(float) - data["_turnover"] * cost_rate

    if date_col in data.columns:
        daily_return = data.groupby(date_col)["_net_return"].mean().to_numpy(dtype=float)
    else:
        daily_return = data["_net_return"].to_numpy(dtype=float)

    if len(daily_return) == 0:
        raise ValueError("No returns available for strategy metrics")

    equity = np.cumprod(1.0 + daily_return)
    # Initial capital is a high-water mark even if the first trade loses.
    running_max = np.maximum.accumulate(np.r_[1.0, equity])[1:]
    drawdown = equity / running_max - 1.0

    mean_return = float(np.mean(daily_return))
    vol = float(np.std(daily_return, ddof=0))
    sharpe = None if vol == 0.0 else (mean_return / vol) * sqrt(252.0)
    total_return = float(equity[-1] - 1.0)
    annualized_return = float((1.0 + total_return) ** (252.0 / max(len(daily_return), 1)) - 1.0) if total_return > -1.0 else -1.0
    annualized_volatility = vol * sqrt(252.0)
    hit_rate = _safe_div(float((data["_net_return"] > 0.0).sum()), len(data))
    coverage = _safe_div(float((data["_position"] != 0.0).sum()), len(data))

    return StrategyMetrics(
        total_return=total_return,
        annualized_return=annualized_return,
        annualized_volatility=annualized_volatility,
        sharpe=sharpe,
        max_drawdown=float(drawdown.min()),
        hit_rate=hit_rate,
        coverage=coverage,
    )


@dataclass
class FoldResult:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    classification: ClassificationMetrics
    strategy: StrategyMetrics
    n_train: int
    n_test: int


def walk_forward_date_folds(
    dates: pd.DatetimeIndex,
    *,
    min_train_size: float = 0.5,
    test_size: float = 0.1,
    step_size: float = 0.1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding-window walk-forward folds over dates."""

    if not 0.0 < min_train_size < 1.0:
        raise ValueError("min_train_size must be in (0, 1)")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be in (0, 1)")
    if not 0.0 < step_size <= 1.0:
        raise ValueError("step_size must be in (0, 1]")

    unique_dates = pd.DatetimeIndex(dates).sort_values().unique()
    n_dates = len(unique_dates)
    if n_dates < 20:
        raise ValueError("Need at least 20 unique dates for walk-forward folds")

    min_train_dates = max(1, int(n_dates * min_train_size))
    test_dates = max(1, int(n_dates * test_size))
    step_dates = max(1, int(n_dates * step_size))

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    start = min_train_dates
    while start + test_dates <= n_dates:
        train_dates = unique_dates[:start]
        test_dates_slice = unique_dates[start : start + test_dates]
        folds.append((train_dates, test_dates_slice))
        start += step_dates
    return folds
