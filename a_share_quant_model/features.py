from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .data import iter_symbol_groups


DEFAULT_WINDOWS = (3, 5, 10, 20, 60)
DEFAULT_EMA_FAST = 12
DEFAULT_EMA_SLOW = 26
DEFAULT_RSI_WINDOW = 14


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    out = a / b.replace(0.0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False, min_periods=span // 2).mean()


def _rsi(close: pd.Series, window: int = DEFAULT_RSI_WINDOW) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~avg_loss.eq(0.0), 100.0)
    rsi = rsi.where(~avg_gain.eq(0.0), 0.0)
    return rsi


def _add_date_features(frame: pd.DataFrame, date_col: str) -> pd.DataFrame:
    date = pd.to_datetime(frame[date_col])
    weekday = date.dt.dayofweek.astype(float)
    month = date.dt.month.astype(float)
    frame["weekday_sin"] = np.sin(2.0 * np.pi * weekday / 5.0)
    frame["weekday_cos"] = np.cos(2.0 * np.pi * weekday / 5.0)
    frame["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    frame["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    return frame


def _add_breadth_features(frame: pd.DataFrame, *, date_col: str, symbol_col: str | None) -> pd.DataFrame:
    if symbol_col is None or symbol_col not in frame.columns or frame[symbol_col].nunique() < 2:
        return frame

    daily = frame.groupby(date_col).agg(
        breadth_mean_return_1=("return_1", "mean"),
        breadth_mean_momentum_5=("ret_momentum_5", "mean"),
        breadth_mean_sma_ratio_20=("sma_ratio_20", "mean"),
        breadth_mean_volume_change_1=("volume_change_1", "mean"),
        breadth_cross_std_return_1=("return_1", lambda s: float(s.std(ddof=0))),
        breadth_pos_ratio_1=("return_1", lambda s: float((s > 0.0).mean())),
        breadth_above_ma20_ratio=("sma_ratio_20", lambda s: float((s > 0.0).mean())),
        breadth_above_ma60_ratio=("sma_ratio_60", lambda s: float((s > 0.0).mean())),
    ).sort_index()

    daily["breadth_pos_ratio_5"] = daily["breadth_pos_ratio_1"].rolling(5, min_periods=2).mean()
    daily["breadth_pos_ratio_20"] = daily["breadth_pos_ratio_1"].rolling(20, min_periods=5).mean()
    daily["breadth_return_mean_5"] = daily["breadth_mean_return_1"].rolling(5, min_periods=2).mean()
    daily["breadth_return_mean_20"] = daily["breadth_mean_return_1"].rolling(20, min_periods=5).mean()
    daily["breadth_trend_5"] = daily["breadth_mean_sma_ratio_20"].rolling(5, min_periods=2).mean()
    daily["breadth_volume_5"] = daily["breadth_mean_volume_change_1"].rolling(5, min_periods=2).mean()
    daily["breadth_dispersion_5"] = daily["breadth_cross_std_return_1"].rolling(5, min_periods=2).mean()

    return frame.merge(daily.reset_index(), on=date_col, how="left")


def build_feature_frame(
    frame: pd.DataFrame,
    *,
    horizon: int = 1,
    date_col: str = "date",
    symbol_col: str | None = "symbol",
    windows: Iterable[int] = DEFAULT_WINDOWS,
    include_target: bool = True,
) -> pd.DataFrame:
    """Create a supervised learning frame from raw OHLCV data."""

    if horizon < 1:
        raise ValueError("horizon must be at least 1")

    groups: list[pd.DataFrame] = []

    for symbol, group in iter_symbol_groups(frame, symbol_col=symbol_col):
        g = group.sort_values(date_col).copy().reset_index(drop=True)
        close = g["close"].astype(float)
        open_ = g["open"].astype(float)
        high = g["high"].astype(float)
        low = g["low"].astype(float)
        volume = g["volume"].astype(float)

        prev_close = close.shift(1)
        prev_volume = volume.shift(1)

        g["return_1"] = close.pct_change()
        g["log_return_1"] = np.log(close / prev_close)
        g["gap"] = _safe_div(open_, prev_close) - 1.0
        g["body"] = _safe_div(close, open_) - 1.0
        g["intraday_range"] = _safe_div(high - low, close)
        g["close_position"] = _safe_div(close - low, high - low)
        g["volume_change_1"] = _safe_div(volume, prev_volume) - 1.0
        g["true_range"] = pd.concat(
            [
                high - low,
                (high - prev_close).abs(),
                (low - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        g["atr_14"] = g["true_range"].rolling(14, min_periods=7).mean() / close
        g["rsi_14"] = _rsi(close, window=14)

        ema_fast = _ema(close, span=DEFAULT_EMA_FAST)
        ema_slow = _ema(close, span=DEFAULT_EMA_SLOW)
        macd = ema_fast - ema_slow
        macd_signal = _ema(macd, span=9)
        g["macd"] = macd
        g["macd_signal"] = macd_signal
        g["macd_hist"] = macd - macd_signal
        g["ema_fast_ratio"] = _safe_div(close, ema_fast) - 1.0
        g["ema_slow_ratio"] = _safe_div(close, ema_slow) - 1.0

        sma_20 = close.rolling(20, min_periods=10).mean()
        sma_60 = close.rolling(60, min_periods=20).mean()
        sma_120 = close.rolling(120, min_periods=40).mean()
        volume_ma_20 = volume.rolling(20, min_periods=10).mean()
        volume_ma_60 = volume.rolling(60, min_periods=20).mean()
        rolling_high_60 = close.rolling(60, min_periods=20).max()
        rolling_low_60 = close.rolling(60, min_periods=20).min()
        rolling_high_120 = close.rolling(120, min_periods=40).max()

        for window in windows:
            min_periods = max(2, window // 2)
            rolling_close = close.rolling(window, min_periods=min_periods)
            rolling_vol = volume.rolling(window, min_periods=min_periods)
            rolling_ret = g["return_1"].rolling(window, min_periods=min_periods)

            g[f"ret_mean_{window}"] = rolling_ret.mean()
            g[f"ret_std_{window}"] = rolling_ret.std(ddof=0)
            g[f"ret_momentum_{window}"] = _safe_div(close, close.shift(window)) - 1.0
            g[f"sma_ratio_{window}"] = _safe_div(close, rolling_close.mean()) - 1.0
            g[f"vol_ratio_{window}"] = _safe_div(volume, rolling_vol.mean()) - 1.0
            g[f"high_break_{window}"] = _safe_div(close, rolling_close.max()) - 1.0
            g[f"low_break_{window}"] = _safe_div(close, rolling_close.min()) - 1.0

        g["rolling_high_20"] = close.rolling(20, min_periods=10).max()
        g["rolling_low_20"] = close.rolling(20, min_periods=10).min()
        g["position_in_range_20"] = _safe_div(close - g["rolling_low_20"], g["rolling_high_20"] - g["rolling_low_20"])
        g["volatility_20"] = g["return_1"].rolling(20, min_periods=10).std(ddof=0)
        g["volatility_60"] = g["return_1"].rolling(60, min_periods=30).std(ddof=0)
        g["volume_z_20"] = _safe_div(
            volume - volume.rolling(20, min_periods=10).mean(),
            volume.rolling(20, min_periods=10).std(ddof=0),
        )
        g["ret_momentum_120"] = _safe_div(close, close.shift(120)) - 1.0
        g["sma_ratio_120"] = _safe_div(close, sma_120) - 1.0
        g["trend_strength_20_60"] = _safe_div(sma_20, sma_60) - 1.0
        g["trend_strength_60_120"] = _safe_div(sma_60, sma_120) - 1.0
        g["drawdown_20"] = _safe_div(close, g["rolling_high_20"]) - 1.0
        g["drawdown_60"] = _safe_div(close, rolling_high_60) - 1.0
        g["drawdown_120"] = _safe_div(close, rolling_high_120) - 1.0
        g["position_in_range_60"] = _safe_div(close - rolling_low_60, rolling_high_60 - rolling_low_60)
        g["volatility_ratio_20_60"] = _safe_div(g["volatility_20"], g["volatility_60"]) - 1.0
        g["volume_ratio_20_60"] = _safe_div(volume_ma_20, volume_ma_60) - 1.0
        g["up_day_ratio_20"] = (g["return_1"] > 0.0).astype(float).rolling(20, min_periods=10).mean()
        g["up_day_ratio_60"] = (g["return_1"] > 0.0).astype(float).rolling(60, min_periods=20).mean()
        g["rsi_change_5"] = g["rsi_14"].diff(5) / 100.0

        if include_target:
            future_close = close.shift(-horizon)
            # Preserve the actual per-symbol label boundary before dropping rows.
            g["target_end_date"] = pd.to_datetime(g[date_col]).shift(-horizon)
            g["future_return"] = _safe_div(future_close, close) - 1.0
            g["target"] = (g["future_return"] > 0.0).astype(int)

        if symbol_col is not None and symbol_col in g.columns:
            g[symbol_col] = g[symbol_col].astype(str)
        elif symbol_col is not None:
            g[symbol_col] = symbol

        g = _add_date_features(g, date_col)
        required_columns = feature_columns(g)
        # Breadth must use the current observable cohort, regardless of whether
        # each symbol has enough future observations to form its label.
        g = g.dropna(axis=0, subset=required_columns).reset_index(drop=True)
        groups.append(g)

    if not groups:
        raise ValueError("No groups were produced from the input frame")

    out = pd.concat(groups, axis=0, ignore_index=True)
    out = _add_breadth_features(out, date_col=date_col, symbol_col=symbol_col)
    required_columns = feature_columns(out)
    if include_target:
        required_columns = required_columns + ["future_return", "target"]
    out = out.dropna(axis=0, subset=required_columns).reset_index(drop=True)
    out = out.sort_values([date_col] + ([symbol_col] if symbol_col and symbol_col in out.columns else [])).reset_index(drop=True)
    return out


def feature_columns(frame: pd.DataFrame) -> list[str]:
    # Keep engineered, scale-free features only.
    excluded = {
        "target",
        "future_return",
        "target_end_date",
        "date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "pct_change",
        "change_amount",
        "amplitude",
        "true_range",
        "rolling_high_20",
        "rolling_low_20",
    }
    return [col for col in frame.columns if col not in excluded and pd.api.types.is_numeric_dtype(frame[col])]
