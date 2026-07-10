from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.overnight_signal_learning import build_overnight_signal_learning


class OvernightSignalLearningTests(unittest.TestCase):
    def test_high_external_risk_followed_by_drawdown_is_validated_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)

            artifacts = build_overnight_signal_learning(
                output_path=base / "overnight_us_signal_ledger.csv",
                scorecard_output_path=base / "overnight_us_signal_scorecard.csv",
                overnight_signal=pd.DataFrame(
                    [
                        {
                            "generated_at": "2026-07-09 23:10:00",
                            "context_date": "2026-07-09",
                            "primary_context": "SOX",
                            "external_risk_level": "high_external_risk",
                            "external_risk_score": 88,
                            "suggested_gate_action": "tighten_tech_growth_gate",
                            "evidence": "SOX fell sharply",
                        }
                    ]
                ),
                composite_confirmation_gate=pd.DataFrame(
                    [
                        {
                            "generated_at": "2026-07-09 23:12:00",
                            "gate_date": "2026-07-09",
                            "symbol": "300604",
                            "stock_name": "CCT",
                            "composite_action": "external_or_volume_risk_control",
                            "allow_new_position": False,
                            "max_position_cap": 0.0,
                            "external_risk_level": "high_external_risk",
                            "external_risk_score": 88,
                            "external_gate_action": "tighten_tech_growth_gate",
                        }
                    ]
                ),
                stock_panel=pd.DataFrame(
                    [
                        {"date": "2026-07-09", "symbol": "300604", "close": 100.0, "low": 99.0},
                        {"date": "2026-07-10", "symbol": "300604", "close": 96.0, "low": 95.0},
                        {"date": "2026-07-13", "symbol": "300604", "close": 94.0, "low": 93.0},
                        {"date": "2026-07-14", "symbol": "300604", "close": 93.0, "low": 92.0},
                    ]
                ),
                generated_at="2026-07-14 18:00:00",
            )

            row = artifacts.ledger.iloc[0]
            self.assertEqual(row["signal_result_label"], "risk_warning_validated")
            self.assertTrue(bool(row["risk_warning_validated_flag"]))
            self.assertEqual(row["outcome_status"], "settled_3d")
            self.assertAlmostEqual(float(row["return_1d"]), -0.04)
            self.assertAlmostEqual(float(row["return_3d"]), -0.07)

            scorecard = artifacts.scorecard.iloc[0]
            self.assertEqual(scorecard["external_risk_level"], "high_external_risk")
            self.assertEqual(int(scorecard["settled_records"]), 1)
            self.assertEqual(int(scorecard["risk_warning_validated_count"]), 1)
            self.assertEqual(float(scorecard["risk_warning_validation_rate"]), 1.0)

            saved = pd.read_csv(base / "overnight_us_signal_ledger.csv", dtype={"symbol": str})
            self.assertEqual(saved.iloc[0]["symbol"], "300604")


if __name__ == "__main__":
    unittest.main()
