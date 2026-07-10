from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.data_freshness_audit import build_data_freshness_audit


class DataFreshnessAuditTests(unittest.TestCase):
    def test_daily_current_can_still_report_lag_against_observed_live_date(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "date": "2026-07-07",
                        "symbol": "000988",
                        "stock_name": "HGT",
                    }
                ]
            ).to_csv(output / "watchlist_stock_focus.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "quote_time": "2026-07-08 15:30:00",
                        "symbol": "000988",
                        "stock_name": "HGT",
                    }
                ]
            ).to_csv(output / "watchlist_intraday_snapshot.csv", index=False, encoding="utf-8-sig")

            audit = build_data_freshness_audit(output_dir=output)
            row = audit.loc[audit["artifact_name"] == "watchlist_stock_focus.csv"].iloc[0]

            self.assertEqual(row["reference_date"], "2026-07-07")
            self.assertEqual(row["freshness_level"], "current")
            self.assertEqual(row["observed_reference_date"], "2026-07-08")
            self.assertEqual(row["observed_lag_days"], 1)
            self.assertEqual(row["observed_freshness_level"], "lags_observed_1d")
            self.assertFalse(bool(row["blocks_prediction"]))

    def test_live_source_falls_back_to_generated_at_when_quote_time_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-09 21:50:12",
                        "quote_time": "",
                        "symbol": "000988",
                        "stock_name": "HGT",
                    }
                ]
            ).to_csv(output / "watchlist_intraday_snapshot.csv", index=False, encoding="utf-8-sig")

            audit = build_data_freshness_audit(output_dir=output)
            row = audit.loc[audit["artifact_name"] == "watchlist_intraday_snapshot.csv"].iloc[0]

            self.assertEqual(row["source_date"], "2026-07-09")
            self.assertEqual(row["reference_date"], "2026-07-09")
            self.assertEqual(row["freshness_level"], "current")
            self.assertFalse(bool(row["blocks_prediction"]))

    def test_live_source_falls_back_to_generated_at_when_date_column_is_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-09 21:50:12",
                        "symbol": "000988",
                        "stock_name": "HGT",
                    }
                ]
            ).to_csv(output / "watchlist_intraday_snapshot.csv", index=False, encoding="utf-8-sig")

            audit = build_data_freshness_audit(output_dir=output)
            row = audit.loc[audit["artifact_name"] == "watchlist_intraday_snapshot.csv"].iloc[0]

            self.assertEqual(row["source_date"], "2026-07-09")
            self.assertEqual(row["reference_date"], "2026-07-09")
            self.assertEqual(row["freshness_level"], "current")
            self.assertFalse(bool(row["blocks_prediction"]))

    def test_live_confirmation_gate_uses_live_freshness_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-10 10:08:00",
                        "quote_time": "2026-07-10 10:08:00",
                        "symbol": "300604",
                        "stock_name": "CCT",
                        "live_gate_action": "confirmed_small_position_watch",
                    }
                ]
            ).to_csv(output / "watchlist_live_confirmation_gate.csv", index=False, encoding="utf-8-sig")

            audit = build_data_freshness_audit(output_dir=output)
            row = audit.loc[audit["artifact_name"] == "watchlist_live_confirmation_gate.csv"].iloc[0]

            self.assertEqual(row["module_key"], "live_confirmation_gate")
            self.assertEqual(row["freshness_scope"], "live")
            self.assertEqual(row["source_date"], "2026-07-10")
            self.assertEqual(row["freshness_level"], "current")
            self.assertFalse(bool(row["blocks_prediction"]))

    def test_live_gate_ledger_uses_live_freshness_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "decision_date": "2026-07-10",
                        "symbol": "300604",
                        "stock_name": "CCT",
                        "live_gate_action": "risk_control_first",
                    }
                ]
            ).to_csv(output / "watchlist_live_gate_ledger.csv", index=False, encoding="utf-8-sig")

            audit = build_data_freshness_audit(output_dir=output)
            row = audit.loc[audit["artifact_name"] == "watchlist_live_gate_ledger.csv"].iloc[0]

            self.assertEqual(row["module_key"], "live_gate_ledger")
            self.assertEqual(row["freshness_scope"], "live")
            self.assertEqual(row["source_date"], "2026-07-10")
            self.assertEqual(row["freshness_level"], "current")
            self.assertFalse(bool(row["blocks_prediction"]))


if __name__ == "__main__":
    unittest.main()
