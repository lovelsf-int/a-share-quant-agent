from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.agent_self_review import build_agent_daily_self_review
from a_share_quant_model.workflow import _build_quant_agent_state


def _freshness_with_stale_industry(industry_rows: int = 87, final_industry_rows: int = 20) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for idx in range(4):
        rows.append(
            {
                "artifact_name": "watchlist_stock_focus.csv",
                "module_key": "watchlist",
                "freshness_scope": "daily",
                "entity_name": f"watch-{idx}",
                "source_date": "2026-07-07",
                "reference_date": "2026-07-07",
                "lag_days": 0,
                "freshness_level": "current",
                "blocks_prediction": False,
            }
        )
    for idx in range(industry_rows):
        rows.append(
            {
                "artifact_name": "industry_predictions_latest.csv",
                "module_key": "industry",
                "freshness_scope": "daily",
                "entity_name": f"industry-{idx}",
                "source_date": "2026-07-06",
                "reference_date": "2026-07-07",
                "lag_days": 1,
                "freshness_level": "stale_1d",
                "blocks_prediction": True,
            }
        )
    for idx in range(final_industry_rows):
        rows.append(
            {
                "artifact_name": "final_signal_decisions.csv",
                "module_key": "final_decisions",
                "freshness_scope": "daily",
                "entity_name": f"industry-final-{idx}",
                "source_date": "2026-07-06",
                "reference_date": "2026-07-07",
                "lag_days": 1,
                "freshness_level": "stale_1d",
                "blocks_prediction": True,
            }
        )
    return pd.DataFrame(rows)


class AgentSelfReviewModuleUsabilityTests(unittest.TestCase):
    def test_industry_staleness_does_not_zero_current_watchlist_usability(self) -> None:
        review = build_agent_daily_self_review(
            final_decisions=pd.DataFrame(
                [
                    {
                        "date": "2026-07-07",
                        "module_key": "watchlist",
                        "module_name": "重点股票",
                        "entity_name": "华工科技",
                        "position_cap": 0.05,
                        "prob_up": 0.62,
                        "threshold": 0.54,
                        "prob_edge": 0.08,
                    }
                ]
            ),
            data_health=pd.DataFrame([{"blocks_prediction": False, "health_score": 100}]),
            data_freshness_audit=_freshness_with_stale_industry(),
            model_health=pd.DataFrame(
                [
                    {"module_key": "watchlist", "module_name": "重点股票", "health_score": 100, "signal_permission": "normal"},
                    {"module_key": "industry", "module_name": "行业趋势", "health_score": 65, "signal_permission": "selective"},
                ]
            ),
            generated_at="2026-07-07 18:50:00",
        )

        usability = review.loc[review["review_type"] == "agent_usability"].iloc[0]
        module_rows = review.loc[review["review_type"] == "module_usability"].set_index("subject")

        self.assertNotEqual(usability["status"], "risk_control_mode")
        self.assertGreater(float(usability["priority_score"]), 0.0)
        self.assertIn("freshness_blockers=2", usability["evidence"])
        self.assertEqual(module_rows.loc["重点股票", "status"], "usable_with_gates")
        self.assertEqual(module_rows.loc["行业趋势", "status"], "freshness_downweighted")

    def test_quant_agent_state_exposes_module_usability_rows(self) -> None:
        review = pd.DataFrame(
            [
                {
                    "review_type": "module_usability",
                    "priority": "P1",
                    "subject": "行业趋势",
                    "status": "freshness_downweighted",
                    "priority_score": 88,
                    "evidence": "module_key=industry; direct_freshness_blocks=1",
                    "failure_or_risk": "行业源滞后",
                    "tomorrow_action": "降权参考",
                    "source_files": "data_freshness_audit.csv;model_health.csv",
                },
                {
                    "review_type": "module_usability",
                    "priority": "P2",
                    "subject": "重点股票",
                    "status": "usable_with_gates",
                    "priority_score": 78,
                    "evidence": "module_key=watchlist; freshness=current",
                    "failure_or_risk": "",
                    "tomorrow_action": "按仓位上限执行",
                    "source_files": "data_freshness_audit.csv;model_health.csv",
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            _, _, state = _build_quant_agent_state(
                Path(tmp),
                started_at="2026-07-07 18:00:00",
                finished_at="2026-07-07 18:50:00",
                duration_seconds=100.0,
                index_latest=pd.DataFrame(),
                industry_latest=pd.DataFrame(),
                watchlist_focus=pd.DataFrame(),
                final_decisions=pd.DataFrame(),
                trade_gate_summary=pd.DataFrame(),
                model_health=pd.DataFrame(),
                data_health=pd.DataFrame(),
                reliability_alerts=pd.DataFrame(),
                live_scorecard=pd.DataFrame(),
                agent_daily_self_review=review,
            )

        self.assertEqual(state["agent_self_review"]["module_usability"][0]["subject"], "重点股票")
        self.assertEqual(state["agent_self_review"]["module_usability"][0]["status"], "usable_with_gates")


if __name__ == "__main__":
    unittest.main()
