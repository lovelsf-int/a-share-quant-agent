from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class SyntheticSpec:
    n_symbols: int = 4
    n_days: int = 900
    start_price: float = 10.0
    seed: int = 42


def _regime_series(n_days: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a persistent latent market regime."""

    regime = np.zeros(n_days, dtype=float)
    shock = rng.normal(0.0, 0.15, size=n_days)
    for i in range(1, n_days):
        regime[i] = 0.96 * regime[i - 1] + shock[i]
    return np.tanh(regime)


def generate_synthetic_ohlcv(
    *,
    n_symbols: int = 4,
    n_days: int = 900,
    start_price: float = 10.0,
    seed: int = 42,
    start_date: str = "2018-01-02",
) -> pd.DataFrame:
    """Generate a realistic-ish panel of OHLCV data.

    The process intentionally has momentum and regime persistence so the model
    has something learnable in smoke tests.
    """

    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start_date, periods=n_days)
    market_regime = _regime_series(n_days, rng)
    market_momentum = np.zeros(n_days, dtype=float)
    for i in range(1, n_days):
        market_momentum[i] = 0.88 * market_momentum[i - 1] + 0.12 * market_regime[i - 1]

    rows: list[dict[str, float | str | pd.Timestamp]] = []
    for symbol_index in range(n_symbols):
        symbol = f"SYM{symbol_index:02d}"
        price = start_price * (1.0 + 0.12 * symbol_index)
        symbol_state = rng.normal(0.0, 0.02)
        base_volume = 1_000_000.0 * (1.0 + 0.18 * symbol_index)
        prev_close = price
        prev_ret = 0.0

        for i, date in enumerate(dates):
            latent = 0.65 * market_regime[i] + 0.25 * market_momentum[i] + 0.10 * symbol_state
            drift = 0.0038 * latent + 0.0025 * np.tanh(4.0 * prev_ret)
            noise = rng.normal(0.0, 0.0075 + 0.001 * abs(latent))
            ret = drift + noise
            price = max(1.0, prev_close * (1.0 + ret))

            open_noise = rng.normal(0.0, 0.003)
            open_price = prev_close * (1.0 + 0.30 * ret + open_noise)
            close_price = price
            intraday_amp = abs(ret) * 1.4 + rng.uniform(0.003, 0.015)
            high_price = max(open_price, close_price) * (1.0 + intraday_amp)
            low_price = min(open_price, close_price) * (1.0 - 0.7 * intraday_amp)
            volume = base_volume * (1.0 + 6.0 * abs(ret) + 0.8 * max(latent, 0.0) + rng.normal(0.0, 0.05))
            volume = max(volume, 10_000.0)

            rows.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "open": float(open_price),
                    "high": float(high_price),
                    "low": float(low_price),
                    "close": float(close_price),
                    "volume": float(volume),
                }
            )
            symbol_state = 0.93 * symbol_state + 0.07 * latent + rng.normal(0.0, 0.01)
            prev_close = close_price
            prev_ret = ret

    frame = pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)
    return frame
