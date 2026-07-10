from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .backtest import binary_auc


@dataclass
class ValidationMonitorArtifacts:
    summary_path: Path
    recent_daily_path: Path
    symbol_path: Path
    summary: pd.DataFrame
    recent_daily: pd.DataFrame
    symbol_breakdown: pd.DataFrame


WINDOW_CONFIG: tuple[tuple[str, int | None], ...] = (
    ("overall", None),
    ("recent_60d", 60),
    ("recent_20d", 20),
)


def _normalize_prediction_frame(
    frame: pd.DataFrame,
    *,
    module_key: str,
    module_name: str,
    model_type: str,
    name_map: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    data = frame.copy()
    if data.empty:
        return data

    data["date"] = pd.to_datetime(data["date"], format="mixed", errors="coerce")
    if "symbol" in data.columns:
        data["symbol"] = data["symbol"].astype(str).str.replace(r"\.0$", "", regex=True)
    else:
        data["symbol"] = module_key

    if module_key == "watchlist":
        data["symbol"] = data["symbol"].str.zfill(6)

    if name_map:
        data["entity_name"] = data["symbol"].map(name_map).fillna(data["symbol"])
    else:
        data["entity_name"] = data["symbol"]

    data["module_key"] = module_key
    data["module_name"] = module_name
    data["model_type"] = model_type
    data["prob_up"] = data["prob_up"].astype(float)
    data["future_return"] = data["future_return"].astype(float)
    data["target"] = data["target"].astype(int)
    data["signal"] = data["signal"].astype(int)
    return data


def _classification_from_signals(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "brier_score": float("nan"),
            "auc": float("nan"),
        }

    y_true = frame["target"].to_numpy(dtype=int)
    signal = frame["signal"].to_numpy(dtype=int)
    prob = frame["prob_up"].to_numpy(dtype=float)

    tp = int(((signal == 1) & (y_true == 1)).sum())
    tn = int(((signal == 0) & (y_true == 0)).sum())
    fp = int(((signal == 1) & (y_true == 0)).sum())
    fn = int(((signal == 0) & (y_true == 1)).sum())

    accuracy = float((signal == y_true).mean()) if len(frame) else float("nan")
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) else 0.0
    brier_score = float(np.mean((prob - y_true) ** 2))
    auc = binary_auc(y_true, prob)

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier_score": brier_score,
        "auc": float(auc) if auc is not None else float("nan"),
    }


def _strategy_from_signals(
    frame: pd.DataFrame,
    *,
    transaction_cost_bps: float = 2.0,
    date_col: str = "date",
    symbol_col: str = "symbol",
) -> dict[str, float]:
    if frame.empty:
        return {
            "coverage": float("nan"),
            "signal_hit_rate": float("nan"),
            "signal_total_return": float("nan"),
            "signal_annualized_return": float("nan"),
            "signal_sharpe": float("nan"),
            "signal_max_drawdown": float("nan"),
            "avg_signal_return": float("nan"),
        }

    data = frame.copy().sort_values([symbol_col, date_col]).reset_index(drop=True)
    data["_position"] = data["signal"].astype(float)
    data["_turnover"] = data.groupby(symbol_col)["_position"].diff().abs().fillna(data["_position"].abs())
    data["_net_return"] = data["_position"] * data["future_return"].astype(float) - data["_turnover"] * (
        transaction_cost_bps / 10_000.0
    )

    daily_return = data.groupby(date_col)["_net_return"].mean().to_numpy(dtype=float)
    equity = np.cumprod(1.0 + daily_return) if len(daily_return) else np.array([1.0], dtype=float)
    running_max = np.maximum.accumulate(equity)
    drawdown = equity / running_max - 1.0

    mean_return = float(np.mean(daily_return)) if len(daily_return) else 0.0
    vol = float(np.std(daily_return, ddof=0)) if len(daily_return) else 0.0
    total_return = float(equity[-1] - 1.0)
    annualized_return = (
        float((1.0 + total_return) ** (252.0 / max(len(daily_return), 1)) - 1.0) if total_return > -1.0 else -1.0
    )
    sharpe = float((mean_return / vol) * sqrt(252.0)) if vol else float("nan")
    signal_mask = data["signal"] == 1
    signal_hit_rate = float(data.loc[signal_mask, "target"].mean()) if signal_mask.any() else float("nan")

    return {
        "coverage": float(data["_position"].mean()),
        "signal_hit_rate": signal_hit_rate,
        "signal_total_return": total_return,
        "signal_annualized_return": annualized_return,
        "signal_sharpe": sharpe,
        "signal_max_drawdown": float(drawdown.min()) if len(drawdown) else float("nan"),
        "avg_signal_return": float(data["_net_return"].mean()),
    }


def _window_slice(frame: pd.DataFrame, window: int | None) -> pd.DataFrame:
    if frame.empty or window is None:
        return frame

    unique_dates = pd.Index(frame["date"].drop_duplicates().sort_values())
    if len(unique_dates) <= window:
        return frame
    keep_dates = unique_dates[-window:]
    return frame.loc[frame["date"].isin(keep_dates)].copy()


def _window_summary(
    frame: pd.DataFrame,
    *,
    module_name: str,
    module_key: str,
    model_type: str,
    window_label: str,
    transaction_cost_bps: float,
) -> dict[str, object]:
    cls = _classification_from_signals(frame)
    strategy = _strategy_from_signals(frame, transaction_cost_bps=transaction_cost_bps)
    date_start = frame["date"].min()
    date_end = frame["date"].max()
    return {
        "module_key": module_key,
        "module_name": module_name,
        "model_type": model_type,
        "window": window_label,
        "date_start": date_start.date().isoformat() if pd.notna(date_start) else "",
        "date_end": date_end.date().isoformat() if pd.notna(date_end) else "",
        "samples": int(len(frame)),
        "unique_dates": int(frame["date"].nunique()),
        "unique_symbols": int(frame["symbol"].nunique()),
        "avg_prob_up": float(frame["prob_up"].mean()) if len(frame) else float("nan"),
        "avg_future_return": float(frame["future_return"].mean()) if len(frame) else float("nan"),
        **cls,
        **strategy,
    }


def summarize_prediction_frame(
    frame: pd.DataFrame,
    *,
    module_key: str,
    module_name: str,
    model_type: str,
    name_map: Mapping[str, str] | None = None,
    transaction_cost_bps: float = 2.0,
) -> pd.DataFrame:
    normalized = _normalize_prediction_frame(
        frame,
        module_key=module_key,
        module_name=module_name,
        model_type=model_type,
        name_map=name_map,
    )
    if normalized.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for label, window in WINDOW_CONFIG:
        window_frame = _window_slice(normalized, window)
        if window_frame.empty:
            continue
        rows.append(
            _window_summary(
                window_frame,
                module_name=module_name,
                module_key=module_key,
                model_type=model_type,
                window_label=label,
                transaction_cost_bps=transaction_cost_bps,
            )
        )
    return pd.DataFrame(rows)


def summarize_prediction_symbol_windows(
    frame: pd.DataFrame,
    *,
    module_key: str,
    module_name: str,
    model_type: str,
    name_map: Mapping[str, str] | None = None,
    transaction_cost_bps: float = 2.0,
) -> pd.DataFrame:
    normalized = _normalize_prediction_frame(
        frame,
        module_key=module_key,
        module_name=module_name,
        model_type=model_type,
        name_map=name_map,
    )
    if normalized.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for (symbol, entity_name), group in normalized.groupby(["symbol", "entity_name"], sort=True):
        for label, window in WINDOW_CONFIG:
            window_frame = _window_slice(group, window)
            if window_frame.empty:
                continue
            row = _window_summary(
                window_frame,
                module_name=module_name,
                module_key=module_key,
                model_type=model_type,
                window_label=label,
                transaction_cost_bps=transaction_cost_bps,
            )
            row["symbol"] = symbol
            row["entity_name"] = entity_name
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_prediction_file(
    predictions_path: str | Path,
    *,
    module_key: str,
    module_name: str,
    model_type: str,
    name_map: Mapping[str, str] | None = None,
    transaction_cost_bps: float = 2.0,
) -> pd.DataFrame:
    path = Path(predictions_path)
    if not path.exists():
        return pd.DataFrame()
    raw = pd.read_csv(path)
    return summarize_prediction_frame(
        raw,
        module_key=module_key,
        module_name=module_name,
        model_type=model_type,
        name_map=name_map,
        transaction_cost_bps=transaction_cost_bps,
    )


def _daily_monitor(frame: pd.DataFrame, *, module_name: str, module_key: str, model_type: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for date, day in frame.groupby("date", sort=True):
        rows.append(
            {
                "module_key": module_key,
                "module_name": module_name,
                "model_type": model_type,
                "date": pd.Timestamp(date).date().isoformat(),
                "samples": int(len(day)),
                "accuracy": float((day["signal"] == day["target"]).mean()),
                "bullish_ratio": float(day["signal"].mean()),
                "avg_prob_up": float(day["prob_up"].mean()),
                "avg_future_return": float(day["future_return"].mean()),
                "avg_signal_return": float((day["signal"] * day["future_return"]).mean()),
            }
        )

    daily = pd.DataFrame(rows).sort_values(["module_key", "date"]).reset_index(drop=True)
    for col in ("accuracy", "avg_signal_return"):
        daily[f"rolling20_{col}"] = daily.groupby("module_key")[col].transform(
            lambda series: series.rolling(20, min_periods=5).mean()
        )
    return daily


def _symbol_monitor(frame: pd.DataFrame, *, module_name: str, module_key: str, model_type: str) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for (symbol, entity_name), group in frame.groupby(["symbol", "entity_name"], sort=True):
        cls = _classification_from_signals(group)
        strategy = _strategy_from_signals(group)
        rows.append(
            {
                "module_key": module_key,
                "module_name": module_name,
                "model_type": model_type,
                "symbol": symbol,
                "entity_name": entity_name,
                "samples": int(len(group)),
                "unique_dates": int(group["date"].nunique()),
                "avg_prob_up": float(group["prob_up"].mean()),
                "avg_future_return": float(group["future_return"].mean()),
                **cls,
                **strategy,
            }
        )
    return pd.DataFrame(rows).sort_values(["module_key", "accuracy", "signal_total_return"], ascending=[True, False, False])


def build_validation_monitor_outputs(
    *,
    output_dir: str | Path,
    prediction_sources: Mapping[str, Mapping[str, object]],
    transaction_cost_bps: float = 2.0,
) -> ValidationMonitorArtifacts:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    daily_frames: list[pd.DataFrame] = []
    symbol_frames: list[pd.DataFrame] = []

    for module_key, config in prediction_sources.items():
        predictions_path = Path(config["predictions_path"])
        if not predictions_path.exists():
            continue

        raw = pd.read_csv(predictions_path)
        frame = _normalize_prediction_frame(
            raw,
            module_key=module_key,
            module_name=str(config["module_name"]),
            model_type=str(config["model_type"]),
            name_map=config.get("name_map"),
        )
        if frame.empty:
            continue

        for label, window in WINDOW_CONFIG:
            window_frame = _window_slice(frame, window)
            if window_frame.empty:
                continue
            summary_rows.append(
                _window_summary(
                    window_frame,
                    module_name=str(config["module_name"]),
                    module_key=module_key,
                    model_type=str(config["model_type"]),
                    window_label=label,
                    transaction_cost_bps=transaction_cost_bps,
                )
            )

        daily_frames.append(_daily_monitor(frame, module_name=str(config["module_name"]), module_key=module_key, model_type=str(config["model_type"])))
        symbol_frames.append(_symbol_monitor(frame, module_name=str(config["module_name"]), module_key=module_key, model_type=str(config["model_type"])))

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary["_window_order"] = pd.Categorical(
            summary["window"],
            categories=["overall", "recent_60d", "recent_20d"],
            ordered=True,
        )
        summary = summary.sort_values(["module_key", "_window_order"]).drop(columns="_window_order").reset_index(drop=True)
    recent_daily = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()
    if not recent_daily.empty:
        recent_daily["date"] = pd.to_datetime(recent_daily["date"], format="mixed", errors="coerce")
        recent_daily = recent_daily.sort_values(["date", "module_key"], ascending=[False, True]).head(60).copy()
        recent_daily["date"] = recent_daily["date"].dt.date.astype(str)
    symbol_breakdown = pd.concat(symbol_frames, ignore_index=True) if symbol_frames else pd.DataFrame()

    summary_path = output / "validation_monitor_summary.csv"
    recent_daily_path = output / "validation_monitor_recent_daily.csv"
    symbol_path = output / "validation_monitor_symbol_breakdown.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    recent_daily.to_csv(recent_daily_path, index=False, encoding="utf-8-sig")
    symbol_breakdown.to_csv(symbol_path, index=False, encoding="utf-8-sig")

    return ValidationMonitorArtifacts(
        summary_path=summary_path,
        recent_daily_path=recent_daily_path,
        symbol_path=symbol_path,
        summary=summary,
        recent_daily=recent_daily,
        symbol_breakdown=symbol_breakdown,
    )
