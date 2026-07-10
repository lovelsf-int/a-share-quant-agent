from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .monitor import _normalize_prediction_frame, _window_summary


@dataclass(frozen=True)
class MarketRegimeValidationArtifacts:
    summary_path: Path
    daily_path: Path
    summary: pd.DataFrame
    daily: pd.DataFrame


def _choose_benchmark(index_panel: pd.DataFrame) -> pd.DataFrame:
    if index_panel.empty:
        return pd.DataFrame()
    data = index_panel.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["symbol"] = data["symbol"].astype(str)
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    if "volume" in data.columns:
        data["volume"] = pd.to_numeric(data["volume"], errors="coerce")
    else:
        data["volume"] = np.nan
    data = data.dropna(subset=["date", "close"])
    if data.empty:
        return pd.DataFrame()

    for symbol in ("sh000300", "sh000001", "sz399001", "sz399006"):
        subset = data.loc[data["symbol"] == symbol].copy()
        if len(subset) >= 120:
            return subset.sort_values("date").reset_index(drop=True)
    return data.sort_values(["symbol", "date"]).groupby("symbol", as_index=False).tail(len(data)).sort_values("date")


def _market_regime_frame(index_panel: pd.DataFrame) -> pd.DataFrame:
    bench = _choose_benchmark(index_panel)
    if bench.empty:
        return pd.DataFrame()
    bench = bench.sort_values("date").copy()
    bench["market_return_1d"] = bench["close"].pct_change()
    bench["market_return_5d"] = bench["close"].pct_change(5)
    bench["market_return_20d"] = bench["close"].pct_change(20)
    bench["market_ma20"] = bench["close"].rolling(20, min_periods=10).mean()
    bench["market_vol20"] = bench["market_return_1d"].rolling(20, min_periods=10).std()
    bench["market_volume_ma20"] = bench["volume"].rolling(20, min_periods=10).mean()
    bench["market_volume_ratio20"] = bench["volume"] / bench["market_volume_ma20"]

    valid_vol = bench["market_vol20"].dropna()
    vol_low = float(valid_vol.quantile(0.33)) if not valid_vol.empty else np.nan
    vol_high = float(valid_vol.quantile(0.67)) if not valid_vol.empty else np.nan

    def trend(row: pd.Series) -> str:
        close = row.get("close")
        ma20 = row.get("market_ma20")
        ret20 = row.get("market_return_20d")
        ret5 = row.get("market_return_5d")
        if pd.isna(ma20) or pd.isna(ret20):
            return "unknown_trend"
        if close >= ma20 and ret20 >= 0:
            return "uptrend"
        if close < ma20 and ret20 < 0:
            return "downtrend"
        if ret5 >= 0:
            return "rebound_or_chop"
        return "pullback_or_chop"

    def vol(value: object) -> str:
        if pd.isna(value) or pd.isna(vol_low) or pd.isna(vol_high):
            return "unknown_volatility"
        value = float(value)
        if value >= vol_high:
            return "high_volatility"
        if value <= vol_low:
            return "low_volatility"
        return "normal_volatility"

    def liquidity(value: object) -> str:
        if pd.isna(value):
            return "unknown_liquidity"
        value = float(value)
        if value >= 1.20:
            return "high_liquidity"
        if value <= 0.80:
            return "low_liquidity"
        return "normal_liquidity"

    bench["trend_regime"] = bench.apply(trend, axis=1)
    bench["volatility_regime"] = bench["market_vol20"].map(vol)
    bench["liquidity_regime"] = bench["market_volume_ratio20"].map(liquidity)
    bench["combined_regime"] = bench["trend_regime"] + "|" + bench["volatility_regime"]
    return bench[
        [
            "date",
            "symbol",
            "close",
            "market_return_1d",
            "market_return_5d",
            "market_return_20d",
            "market_vol20",
            "market_volume_ratio20",
            "trend_regime",
            "volatility_regime",
            "liquidity_regime",
            "combined_regime",
        ]
    ].rename(columns={"symbol": "benchmark_symbol", "close": "benchmark_close"})


def _regime_summary_rows(
    frame: pd.DataFrame,
    *,
    module_key: str,
    module_name: str,
    model_type: str,
    dimension: str,
    transaction_cost_bps: float,
    min_samples: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if frame.empty or dimension not in frame.columns:
        return rows
    for regime, group in frame.groupby(dimension, sort=True):
        if len(group) < min_samples:
            continue
        row = _window_summary(
            group,
            module_name=module_name,
            module_key=module_key,
            model_type=model_type,
            window_label="market_regime",
            transaction_cost_bps=transaction_cost_bps,
        )
        row["regime_dimension"] = dimension
        row["regime"] = str(regime)
        row["recent_dates"] = int(group["date"].nunique())
        rows.append(row)
    return rows


def build_market_regime_validation(
    *,
    output_dir: str | Path,
    index_panel: pd.DataFrame,
    prediction_sources: Mapping[str, Mapping[str, object]],
    transaction_cost_bps: float = 2.0,
    min_samples: int = 40,
) -> MarketRegimeValidationArtifacts:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    regimes = _market_regime_frame(index_panel)

    summary_rows: list[dict[str, object]] = []
    daily_frames: list[pd.DataFrame] = []
    if not regimes.empty:
        daily_frames.append(regimes.copy())

    for module_key, config in prediction_sources.items():
        predictions_path = Path(str(config["predictions_path"]))
        if not predictions_path.exists() or regimes.empty:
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
        enriched = frame.merge(regimes, on="date", how="left")
        enriched = enriched.dropna(subset=["trend_regime"])
        for dimension in ("trend_regime", "volatility_regime", "liquidity_regime", "combined_regime"):
            summary_rows.extend(
                _regime_summary_rows(
                    enriched,
                    module_key=module_key,
                    module_name=str(config["module_name"]),
                    model_type=str(config["model_type"]),
                    dimension=dimension,
                    transaction_cost_bps=transaction_cost_bps,
                    min_samples=min_samples,
                )
            )

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values(
            ["module_key", "regime_dimension", "signal_sharpe", "signal_total_return"],
            ascending=[True, True, False, False],
        ).reset_index(drop=True)
    daily = pd.concat(daily_frames, ignore_index=True) if daily_frames else pd.DataFrame()
    if not daily.empty and "date" in daily.columns:
        daily = daily.sort_values("date", ascending=False).reset_index(drop=True)
        daily["date"] = pd.to_datetime(daily["date"]).dt.date.astype(str)

    summary_path = output / "market_regime_validation.csv"
    daily_path = output / "market_regime_daily.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    daily.to_csv(daily_path, index=False, encoding="utf-8-sig")
    return MarketRegimeValidationArtifacts(
        summary_path=summary_path,
        daily_path=daily_path,
        summary=summary,
        daily=daily,
    )