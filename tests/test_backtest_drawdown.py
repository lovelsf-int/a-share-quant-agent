from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from a_share_quant_model.backtest import strategy_metrics, strategy_metrics_from_frame


class BacktestDrawdownTests(unittest.TestCase):
    def test_drawdown_includes_initial_capital_for_both_backtests(self) -> None:
        cases = [
            ([-0.10], -0.10, -0.10),
            ([-0.10, -0.10], -0.19, -0.19),
            ([-0.10, 0.05], -0.10, -0.055),
            ([0.10, -0.20], -0.20, -0.12),
            ([0.10, 0.05], 0.0, 0.155),
        ]
        for returns, drawdown, total_return in cases:
            frame = pd.DataFrame({
                "date": pd.bdate_range("2026-01-05", periods=len(returns)),
                "symbol": "000001",
                "future_return": returns,
            })
            prob = np.full(len(returns), 0.9)
            for kind in ("array", "panel"):
                with self.subTest(returns=returns, kind=kind):
                    result = (
                        strategy_metrics(np.array(returns), prob, transaction_cost_bps=0)
                        if kind == "array"
                        else strategy_metrics_from_frame(frame, prob, transaction_cost_bps=0)
                    )
                    self.assertAlmostEqual(result.max_drawdown, drawdown)
                    self.assertAlmostEqual(result.total_return, total_return)

    def test_opening_transaction_cost_counts_as_drawdown(self) -> None:
        frame = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-05"]),
            "symbol": ["000001"],
            "future_return": [0.0],
        })
        prob = np.array([0.9])
        for result in (
            strategy_metrics(np.array([0.0]), prob, transaction_cost_bps=10),
            strategy_metrics_from_frame(frame, prob, transaction_cost_bps=10),
        ):
            self.assertAlmostEqual(result.max_drawdown, -0.001)

    def test_panel_drawdown_uses_equal_weight_portfolio(self) -> None:
        frame = pd.DataFrame({
            "date": pd.to_datetime(["2026-01-05", "2026-01-05"]),
            "symbol": ["000001", "000002"],
            "future_return": [-0.10, 0.02],
        })
        result = strategy_metrics_from_frame(frame, np.array([0.9, 0.9]), transaction_cost_bps=0)
        self.assertAlmostEqual(result.max_drawdown, -0.04)


if __name__ == "__main__":
    unittest.main()
