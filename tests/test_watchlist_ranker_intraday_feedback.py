from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.watchlist_ranker import build_watchlist_profit_rank


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


class WatchlistRankerIntradayFeedbackTests(unittest.TestCase):
    def test_wide_confidence_interval_downweights_otherwise_equal_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            symbols = [
                ("000001", "Tight Evidence"),
                ("000002", "Wide Evidence"),
            ]
            watchlist = _write_csv(
                base / "watchlist_stock_focus.csv",
                [
                    {
                        "date": "2026-07-07",
                        "symbol": symbol,
                        "stock_name": name,
                        "prob_up": 0.62,
                        "threshold": 0.54,
                        "technical_state": "watch",
                        "risk_level": "normal",
                        "turnover": 3.0,
                        "amount_billion": 20.0,
                        "return_60d": 0.05,
                        "distance_ma60": 0.05,
                        "volatility_20": 0.02,
                    }
                    for symbol, name in symbols
                ],
            )
            final_decisions = _write_csv(
                base / "final_signal_decisions.csv",
                [
                    {
                        "date": "2026-07-07",
                        "module_key": "watchlist",
                        "symbol": symbol,
                        "entity_name": name,
                        "prob_up": 0.62,
                        "threshold": 0.54,
                        "prob_edge": 0.08,
                        "position_cap": 0.10,
                        "final_decision": "long",
                        "recommended_action": "observe",
                    }
                    for symbol, name in symbols
                ],
            )
            confidence = _write_csv(
                base / "prediction_confidence_intervals.csv",
                [
                    {
                        "date": "2026-07-07",
                        "module_key": "watchlist",
                        "symbol": "000001",
                        "entity_name": "Tight Evidence",
                        "confidence_grade": "usable",
                        "bin_samples": 640,
                        "empirical_up_rate": 0.59,
                        "empirical_ci_low": 0.55,
                        "empirical_ci_high": 0.63,
                        "empirical_ci_width": 0.08,
                        "current_vs_empirical_gap": 0.03,
                        "confidence_note": "tight interval",
                    },
                    {
                        "date": "2026-07-07",
                        "module_key": "watchlist",
                        "symbol": "000002",
                        "entity_name": "Wide Evidence",
                        "confidence_grade": "usable",
                        "bin_samples": 42,
                        "empirical_up_rate": 0.43,
                        "empirical_ci_low": 0.29,
                        "empirical_ci_high": 0.61,
                        "empirical_ci_width": 0.32,
                        "current_vs_empirical_gap": 0.19,
                        "confidence_note": "wide interval and large gap",
                    },
                ],
            )
            selection = _write_csv(
                base / "watchlist_symbol_model_selection.csv",
                [
                    {
                        "symbol": symbol,
                        "selected_model": "blend",
                        "selected_threshold": 0.54,
                        "balanced_accuracy": 0.56,
                        "auc": 0.57,
                        "strategy_sharpe": 0.40,
                        "strategy_total_return": 0.08,
                        "strategy_coverage": 0.30,
                    }
                    for symbol, _ in symbols
                ],
            )
            sector = _write_csv(
                base / "watchlist_sector_confirmation.csv",
                [
                    {
                        "as_of": "2026-07-07",
                        "symbol": symbol,
                        "stock_name": name,
                        "confirmation_score": 0.60,
                    }
                    for symbol, name in symbols
                ],
            )

            result = build_watchlist_profit_rank(
                output_path=base / "watchlist_profit_rank.csv",
                watchlist_path=watchlist,
                final_decisions_path=final_decisions,
                prediction_confidence_path=confidence,
                watchlist_symbol_model_selection_path=selection,
                sector_confirmation_path=sector,
                generated_at="2026-07-07 18:00:00",
            )

            by_symbol = result.set_index("symbol")
            self.assertLess(
                by_symbol.loc["000002", "risk_adjusted_score"],
                by_symbol.loc["000001", "risk_adjusted_score"],
            )
            self.assertGreater(by_symbol.loc["000002", "confidence_penalty"], 0)
            self.assertEqual(by_symbol.loc["000001", "confidence_penalty"], 0)
            self.assertIn("confidence evidence penalty", by_symbol.loc["000002", "score_reason"])

    def test_risk_control_validated_feedback_downweights_rank_score(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            symbols = [
                ("000001", "Neutral A"),
                ("000002", "Risk B"),
            ]
            watchlist = _write_csv(
                base / "watchlist_stock_focus.csv",
                [
                    {
                        "date": "2026-07-07",
                        "symbol": symbol,
                        "stock_name": name,
                        "prob_up": 0.62,
                        "threshold": 0.54,
                        "technical_state": "watch",
                        "risk_level": "normal",
                        "turnover": 3.0,
                        "amount_billion": 20.0,
                        "return_60d": 0.05,
                        "distance_ma60": 0.05,
                        "volatility_20": 0.02,
                    }
                    for symbol, name in symbols
                ],
            )
            final_decisions = _write_csv(
                base / "final_signal_decisions.csv",
                [
                    {
                        "date": "2026-07-07",
                        "module_key": "watchlist",
                        "symbol": symbol,
                        "entity_name": name,
                        "prob_up": 0.62,
                        "threshold": 0.54,
                        "prob_edge": 0.08,
                        "position_cap": 0.10,
                        "final_decision": "long",
                        "recommended_action": "observe",
                    }
                    for symbol, name in symbols
                ],
            )
            confidence = _write_csv(
                base / "prediction_confidence_intervals.csv",
                [
                    {
                        "date": "2026-07-07",
                        "module_key": "watchlist",
                        "symbol": symbol,
                        "entity_name": name,
                        "confidence_grade": "usable",
                        "empirical_up_rate": 0.58,
                    }
                    for symbol, name in symbols
                ],
            )
            selection = _write_csv(
                base / "watchlist_symbol_model_selection.csv",
                [
                    {
                        "symbol": symbol,
                        "selected_model": "blend",
                        "selected_threshold": 0.54,
                        "balanced_accuracy": 0.56,
                        "auc": 0.57,
                        "strategy_sharpe": 0.40,
                        "strategy_total_return": 0.08,
                        "strategy_coverage": 0.30,
                    }
                    for symbol, _ in symbols
                ],
            )
            sector = _write_csv(
                base / "watchlist_sector_confirmation.csv",
                [
                    {
                        "as_of": "2026-07-07",
                        "symbol": symbol,
                        "stock_name": name,
                        "confirmation_score": 0.60,
                    }
                    for symbol, name in symbols
                ],
            )
            intraday_review = _write_csv(
                base / "watchlist_execution_intraday_review.csv",
                [
                    {
                        "decision_date": "2026-07-07",
                        "symbol": "000002",
                        "stock_name": "Risk B",
                        "same_day_learning_label": "risk_control_validated",
                        "defense_broken_intraday": True,
                        "same_day_return": -0.03,
                        "intraday_low_return_from_reference": -0.05,
                    }
                ],
            )

            result = build_watchlist_profit_rank(
                output_path=base / "watchlist_profit_rank.csv",
                watchlist_path=watchlist,
                final_decisions_path=final_decisions,
                prediction_confidence_path=confidence,
                watchlist_symbol_model_selection_path=selection,
                sector_confirmation_path=sector,
                watchlist_execution_intraday_review_path=intraday_review,
                generated_at="2026-07-07 18:00:00",
            )

            by_symbol = result.set_index("symbol")
            self.assertLess(
                by_symbol.loc["000002", "risk_adjusted_score"],
                by_symbol.loc["000001", "risk_adjusted_score"],
            )
            self.assertLess(by_symbol.loc["000002", "execution_feedback_adjustment"], 0)
            self.assertEqual(by_symbol.loc["000002", "execution_feedback_label"], "risk_control_validated")
            self.assertIn("execution", by_symbol.loc["000002", "score_reason"])


if __name__ == "__main__":
    unittest.main()
