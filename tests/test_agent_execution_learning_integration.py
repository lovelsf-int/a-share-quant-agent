from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.agent_self_review import build_agent_daily_self_review
from a_share_quant_model.workflow import _build_quant_agent_state


class AgentExecutionLearningIntegrationTests(unittest.TestCase):
    def test_self_review_warns_when_execution_advice_misses_rebounds(self) -> None:
        scorecard = pd.DataFrame(
            [
                {
                    "action_code": "plan_observe",
                    "records": 12,
                    "settled_records": 10,
                    "pending_records": 2,
                    "avoided_loss_count": 1,
                    "missed_rebound_count": 5,
                    "risk_control_help_rate": 0.10,
                    "missed_rebound_rate": 0.50,
                    "avg_return_1d": 0.018,
                    "avg_return_3d": 0.032,
                }
            ]
        )

        review = build_agent_daily_self_review(
            watchlist_execution_scorecard=scorecard,
            generated_at="2026-07-07 18:30:00",
        )

        learning = review.loc[review["review_type"] == "watchlist_execution_learning"]

        self.assertEqual(len(learning), 1)
        row = learning.iloc[0]
        self.assertEqual(row["priority"], "P1")
        self.assertEqual(row["subject"], "plan_observe")
        self.assertEqual(row["status"], "missed_rebound_warning")
        self.assertIn("missed_rebound_rate=50.00%", row["evidence"])
        self.assertIn("错过反弹", row["failure_or_risk"])

    def test_self_review_marks_execution_learning_pending_without_settled_rows(self) -> None:
        scorecard = pd.DataFrame(
            [
                {
                    "action_code": "risk_first",
                    "records": 4,
                    "settled_records": 0,
                    "pending_records": 4,
                    "avoided_loss_count": 0,
                    "missed_rebound_count": 0,
                    "risk_control_help_rate": 0.0,
                    "missed_rebound_rate": 0.0,
                    "avg_return_1d": "",
                    "avg_return_3d": "",
                }
            ]
        )

        review = build_agent_daily_self_review(
            watchlist_execution_scorecard=scorecard,
            generated_at="2026-07-07 18:30:00",
        )

        learning = review.loc[review["review_type"] == "watchlist_execution_learning"]

        self.assertEqual(len(learning), 1)
        row = learning.iloc[0]
        self.assertEqual(row["priority"], "P3")
        self.assertEqual(row["status"], "pending_learning")
        self.assertIn("pending=4", row["evidence"])

    def test_self_review_summarizes_same_day_execution_feedback(self) -> None:
        intraday_review = pd.DataFrame(
            [
                {
                    "stock_name": "华工科技",
                    "same_day_learning_label": "risk_control_validated",
                    "defense_broken_intraday": True,
                    "possible_missed_rebound": False,
                    "same_day_return": 0.0302,
                    "intraday_low_return_from_reference": -0.0072,
                    "opening_action_code": "risk_first",
                    "reference_price_source": "open",
                },
                {
                    "stock_name": "长川科技",
                    "same_day_learning_label": "risk_control_validated",
                    "defense_broken_intraday": True,
                    "possible_missed_rebound": False,
                    "same_day_return": 0.0212,
                    "intraday_low_return_from_reference": -0.0079,
                    "opening_action_code": "risk_first",
                    "reference_price_source": "open",
                },
            ]
        )

        review = build_agent_daily_self_review(
            watchlist_execution_intraday_review=intraday_review,
            generated_at="2026-07-07 18:30:00",
        )

        learning = review.loc[review["review_type"] == "watchlist_intraday_execution_learning"]

        self.assertEqual(len(learning), 1)
        row = learning.iloc[0]
        self.assertEqual(row["status"], "same_day_risk_control_validated")
        self.assertIn("risk_control_validated=2", row["evidence"])
        self.assertIn("reference=open", row["evidence"])

    def test_self_review_warns_when_same_day_feedback_suggests_missed_rebound(self) -> None:
        intraday_review = pd.DataFrame(
            [
                {
                    "stock_name": "长川科技",
                    "same_day_learning_label": "possible_missed_rebound",
                    "defense_broken_intraday": False,
                    "possible_missed_rebound": True,
                    "same_day_return": 0.041,
                    "intraday_low_return_from_reference": -0.004,
                    "opening_action_code": "plan_observe",
                    "reference_price_source": "open",
                }
            ]
        )

        review = build_agent_daily_self_review(
            watchlist_execution_intraday_review=intraday_review,
            generated_at="2026-07-07 18:30:00",
        )

        learning = review.loc[review["review_type"] == "watchlist_intraday_execution_learning"]

        self.assertEqual(len(learning), 1)
        row = learning.iloc[0]
        self.assertEqual(row["priority"], "P1")
        self.assertEqual(row["status"], "possible_missed_rebound")
        self.assertIn("possible_missed=1", row["evidence"])

    def test_quant_agent_state_summarizes_execution_learning(self) -> None:
        scorecard = pd.DataFrame(
            [
                {
                    "action_code": "risk_first",
                    "records": 8,
                    "settled_records": 8,
                    "pending_records": 0,
                    "avoided_loss_count": 6,
                    "missed_rebound_count": 0,
                    "risk_control_help_rate": 0.75,
                    "missed_rebound_rate": 0.0,
                    "avg_return_1d": -0.012,
                    "avg_return_3d": -0.018,
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            _, csv_path, state = _build_quant_agent_state(
                Path(tmp),
                started_at="2026-07-07 18:00:00",
                finished_at="2026-07-07 18:30:00",
                duration_seconds=1800.0,
                index_latest=pd.DataFrame(),
                industry_latest=pd.DataFrame(),
                watchlist_focus=pd.DataFrame(),
                final_decisions=pd.DataFrame(),
                trade_gate_summary=pd.DataFrame(),
                model_health=pd.DataFrame(),
                data_health=pd.DataFrame(),
                reliability_alerts=pd.DataFrame(),
                live_scorecard=pd.DataFrame(),
                watchlist_execution_scorecard=scorecard,
            )

            execution_state = state["watchlist_execution_learning"]
            summary = pd.read_csv(csv_path, encoding="utf-8-sig")

        self.assertEqual(execution_state["status"], "risk_control_helpful")
        self.assertEqual(execution_state["records"], 8)
        self.assertEqual(execution_state["settled_records"], 8)
        self.assertEqual(execution_state["avoided_loss_count"], 6)
        self.assertAlmostEqual(execution_state["risk_control_help_rate"], 0.75)
        self.assertIn("watchlist_execution_learning_status", set(summary["metric"]))

    def test_quant_agent_state_preserves_action_level_missed_rebound_warning(self) -> None:
        scorecard = pd.DataFrame(
            [
                {
                    "action_code": "risk_first",
                    "records": 10,
                    "settled_records": 10,
                    "pending_records": 0,
                    "avoided_loss_count": 8,
                    "missed_rebound_count": 0,
                    "risk_control_help_rate": 0.80,
                    "missed_rebound_rate": 0.0,
                    "avg_return_1d": -0.01,
                    "avg_return_3d": -0.02,
                },
                {
                    "action_code": "zero_cap_observe",
                    "records": 2,
                    "settled_records": 2,
                    "pending_records": 0,
                    "avoided_loss_count": 0,
                    "missed_rebound_count": 2,
                    "risk_control_help_rate": 0.0,
                    "missed_rebound_rate": 1.0,
                    "avg_return_1d": 0.10,
                    "avg_return_3d": 0.12,
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            _, csv_path, state = _build_quant_agent_state(
                Path(tmp),
                started_at="2026-07-07 18:00:00",
                finished_at="2026-07-07 18:30:00",
                duration_seconds=1800.0,
                index_latest=pd.DataFrame(),
                industry_latest=pd.DataFrame(),
                watchlist_focus=pd.DataFrame(),
                final_decisions=pd.DataFrame(),
                trade_gate_summary=pd.DataFrame(),
                model_health=pd.DataFrame(),
                data_health=pd.DataFrame(),
                reliability_alerts=pd.DataFrame(),
                live_scorecard=pd.DataFrame(),
                watchlist_execution_scorecard=scorecard,
            )
            summary = pd.read_csv(csv_path, encoding="utf-8-sig")

        execution_state = state["watchlist_execution_learning"]
        warning_metric = summary.loc[summary["metric"] == "watchlist_execution_learning_warning_actions", "value"]
        self.assertEqual(execution_state["status"], "missed_rebound_warning")
        self.assertEqual(execution_state["warning_actions"][0]["action_code"], "zero_cap_observe")
        self.assertEqual(warning_metric.iloc[0], "zero_cap_observe")

    def test_quant_agent_state_exposes_execution_adjusted_watchlist_rank(self) -> None:
        rank = pd.DataFrame(
            [
                {
                    "rank": 1,
                    "symbol": "002415",
                    "stock_name": "Hikvision",
                    "risk_adjusted_score": 60.96,
                    "execution_feedback_label": "neutral_intraday",
                    "execution_feedback_adjustment": 0.0,
                },
                {
                    "rank": 2,
                    "symbol": "000988",
                    "stock_name": "HGT",
                    "risk_adjusted_score": 49.32,
                    "execution_feedback_label": "risk_control_validated",
                    "execution_feedback_adjustment": -0.08,
                },
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            _, csv_path, state = _build_quant_agent_state(
                Path(tmp),
                started_at="2026-07-07 18:00:00",
                finished_at="2026-07-07 18:30:00",
                duration_seconds=1800.0,
                index_latest=pd.DataFrame(),
                industry_latest=pd.DataFrame(),
                watchlist_focus=pd.DataFrame(),
                final_decisions=pd.DataFrame(),
                trade_gate_summary=pd.DataFrame(),
                model_health=pd.DataFrame(),
                data_health=pd.DataFrame(),
                reliability_alerts=pd.DataFrame(),
                live_scorecard=pd.DataFrame(),
                watchlist_profit_rank=rank,
            )

            summary = pd.read_csv(csv_path, encoding="utf-8-sig")

        rank_state = state["watchlist_profit_rank"]
        self.assertEqual(rank_state["top_items"][0]["stock_name"], "Hikvision")
        self.assertEqual(rank_state["execution_downweighted_count"], 1)
        self.assertIn("watchlist_profit_rank_top", set(summary["metric"]))
        self.assertIn("watchlist_profit_rank_execution_downweighted_count", set(summary["metric"]))


if __name__ == "__main__":
    unittest.main()
