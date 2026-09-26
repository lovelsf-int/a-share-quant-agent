from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume")


def load_ohlcv_csv(
    path: str | Path,
    *,
    date_col: str = "date",
    symbol_col: str | None = "symbol",
) -> pd.DataFrame:
    """Load a CSV containing OHLCV data.

    The file may contain a single symbol or a panel of symbols. If `symbol_col`
    is absent, the data is treated as one series.
    """

    frame = pd.read_csv(path)
    return normalize_ohlcv_frame(frame, date_col=date_col, symbol_col=symbol_col)


def normalize_ohlcv_frame(
    frame: pd.DataFrame,
    *,
    date_col: str = "date",
    symbol_col: str | None = "symbol",
) -> pd.DataFrame:
    """Validate and normalize an OHLCV frame."""

    df = frame.copy()

    if date_col not in df.columns:
        raise ValueError(f"Missing required date column: {date_col}")

    if symbol_col is not None and symbol_col not in df.columns:
        symbol_col = None

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required OHLCV columns: {missing}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    if df[date_col].isna().any():
        bad = int(df[date_col].isna().sum())
        raise ValueError(f"Failed to parse {bad} date values in column {date_col}")

    sort_cols = [date_col]
    if symbol_col is not None:
        sort_cols = [symbol_col, date_col]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    numeric_cols = [col for col in REQUIRED_COLUMNS if col != date_col]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if symbol_col is not None:
        df[symbol_col] = df[symbol_col].astype(str)

    return df


def unique_dates(frame: pd.DataFrame, date_col: str = "date") -> pd.DatetimeIndex:
    """Return sorted unique dates from a frame."""

    return pd.DatetimeIndex(pd.to_datetime(frame[date_col].dropna().unique())).sort_values()


def train_test_split_by_date(
    frame: pd.DataFrame,
    *,
    date_col: str = "date",
    test_ratio: float = 0.2,
    embargo: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date, excluding embargo dates between train and test."""

    if not 0.0 < test_ratio < 1.0:
        raise ValueError("test_ratio must be between 0 and 1")
    if embargo < 0:
        raise ValueError("embargo must be non-negative")

    dates = unique_dates(frame, date_col=date_col)
    if len(dates) < 10:
        raise ValueError("Need at least 10 unique dates for a meaningful split")

    cutoff_index = max(1, int(len(dates) * (1.0 - test_ratio)))
    train_end_index = cutoff_index - embargo - 1
    if train_end_index < 0:
        raise ValueError("Not enough dates to apply the requested embargo")

    cutoff_date = dates[train_end_index]
    test_start_date = dates[cutoff_index]

    train = frame.loc[frame[date_col] <= cutoff_date].copy()
    test = frame.loc[frame[date_col] >= test_start_date].copy()
    if train.empty or test.empty:
        raise ValueError("Date split produced an empty train or test set")
    return train, test


def iter_symbol_groups(
    frame: pd.DataFrame,
    *,
    symbol_col: str | None = "symbol",
) -> Iterable[tuple[str, pd.DataFrame]]:
    """Yield per-symbol groups or a single synthetic symbol group."""

    if symbol_col is None or symbol_col not in frame.columns:
        yield "__single__", frame.copy()
        return

    for symbol, group in frame.groupby(symbol_col, sort=False):
        yield str(symbol), group.copy()
