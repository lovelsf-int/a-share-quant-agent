from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.decision_snapshot import build_daily_decision_snapshot
from a_share_quant_model.system_server import RefreshRuntime


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


class DecisionSnapshotWatchlistRankFeedbackTests(unittest.TestCase):
    def test_watchlist_rows_use_execution_adjusted_profit_rank_action(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            latest = _write_csv(base / "index.csv", [{"date": "2026-07-07", "prob_up": 0.50, "signal": 0}])
            final_decisions = _write_csv(
                base / "final.csv",
                [
                    {
                        "date": "2026-07-07",
                        "module_key": "watchlist",
                        "symbol": "000988",
                        "entity_name": "HGT",
                        "final_decision": "long",
                        "recommended_action": "normal model action",
                        "position_cap": 0.10,
                        "prob_edge": 0.08,
                        "prob_up": 0.62,
                        "risk_level": "normal",
                        "decision_reason": "model-only evidence",
                    }
                ],
            )
            confidence = _write_csv(
                base / "confidence.csv",
                [{"module_key": "watchlist", "entity_name": "HGT", "confidence_grade": "usable", "empirical_up_rate": 0.58}],
            )
            explanations = _write_csv(
                base / "explanations.csv",
                [{"module_key": "watchlist", "entity_name": "HGT", "feature_rank": 1, "feature_label": "edge", "contribution": 0.03}],
            )
            rank = _write_csv(
                base / "rank.csv",
                [
                    {
                        "date": "2026-07-07",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "rank": 2,
                        "risk_adjusted_score": 49.32,
                        "rank_label": "wait_confirm",
                        "action_label": "wait_for_reclaim",
                        "execution_feedback_label": "risk_control_validated",
                        "execution_feedback_adjustment": -0.08,
                        "execution_feedback_note": "defense broken intraday",
                    }
                ],
            )

            empty = _write_csv(base / "empty.csv", [])
            health = _write_csv(base / "health.csv", [])
            alerts = _write_csv(base / "alerts.csv", [])
            context = _write_csv(base / "context.csv", [])

            artifacts = build_daily_decision_snapshot(
                latest_predictions_path=latest,
                final_decisions_path=final_decisions,
                prediction_confidence_path=confidence,
                signal_explanations_path=explanations,
                industry_rebound_path=empty,
                concept_rebound_path=empty,
                industry_risk_path=empty,
                concept_risk_path=empty,
                data_health_path=health,
                model_health_path=health,
                reliability_alerts_path=alerts,
                market_context_path=context,
                watchlist_profit_rank_path=rank,
                output_path=base / "daily_decision_snapshot.csv",
            )

            row = artifacts.frame.loc[artifacts.frame["item"] == "HGT"].iloc[0]
            self.assertEqual(row["symbol"], "000988")
            self.assertIn("wait_for_reclaim", row["action"])
            self.assertIn("执行反馈", row["evidence"])
            self.assertIn("risk_control_validated", row["evidence"])
            self.assertAlmostEqual(float(row["priority_score"]), 49.32)

            payload = RefreshRuntime(output_dir=base).status_payload()
            payload_row = next(item for item in payload["daily_decision_snapshot"] if item.get("item") == "HGT")
            self.assertEqual(payload_row["symbol"], "000988")
            self.assertEqual(payload_row["as_of"], "2026-07-07")


if __name__ == "__main__":
    unittest.main()
