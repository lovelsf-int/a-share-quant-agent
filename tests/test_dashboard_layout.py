from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.dashboard import build_dashboard


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


class DashboardLayoutTests(unittest.TestCase):
    def test_static_dashboard_prioritizes_watchlist_before_market_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            latest = _write_csv(
                base / "latest.csv",
                [
                    {
                        "date": "2026-07-10",
                        "symbol": "sh000001",
                        "close": 3500.0,
                        "prob_up": 0.48,
                        "raw_prob_up": 0.5,
                        "calibration_delta": -0.02,
                        "threshold": 0.56,
                        "signal": 0,
                    }
                ],
            )
            sector_rows = [
                {
                    "name": "Semiconductor",
                    "pct_change": 1.2,
                    "net_inflow": 2.3,
                    "model_prob_up": 0.51,
                    "model_signal_text": "watch",
                    "leader": "HGT",
                    "rebound_score": 0.7,
                    "policy_theme": "AI",
                    "view": "watch",
                    "risk_score": 0.2,
                    "risk_reason": "none",
                    "leader_pct_change": 1.0,
                }
            ]
            industry = _write_csv(base / "industry.csv", sector_rows)
            concept = _write_csv(base / "concept.csv", sector_rows)
            risk_industry = _write_csv(base / "risk_industry.csv", sector_rows)
            risk_concept = _write_csv(base / "risk_concept.csv", sector_rows)
            watchlist = _write_csv(
                base / "watchlist.csv",
                [
                    {
                        "date": "2026-07-10",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "close": 50.0,
                        "pct_change": -4.7,
                        "prob_up": 0.52,
                        "raw_prob_up": 0.53,
                        "calibration_delta": -0.01,
                        "threshold": 0.55,
                        "signal_text": "cautious",
                        "technical_state": "watch",
                        "risk_level": "high volatility",
                        "turnover": 6.1,
                        "amount_billion": 12.3,
                        "return_5d": -0.03,
                        "return_20d": 0.05,
                        "return_60d": 0.12,
                        "above_ma20": True,
                        "above_ma60": True,
                        "risk_note": "watch only",
                    }
                ],
            )
            playbook = _write_csv(
                base / "playbook.csv",
                [
                    {
                        "stock_name": "HGT",
                        "final_decision": "cautious",
                        "prob_up": 0.52,
                        "position_cap": 0.02,
                        "confidence_grade": "usable",
                        "entry_condition": "reclaim",
                        "invalidation_condition": "break defense",
                        "risk_controls": "small size",
                        "top_positive_factors": "edge",
                        "top_negative_factors": "crowding",
                    }
                ],
            )
            session_gate = _write_csv(
                base / "session_gate.csv",
                [
                    {
                        "session_phase": "close",
                        "daily_model_date": "2026-07-10",
                        "live_reference_date": "2026-07-10",
                        "execution_mode": "watch",
                        "recommended_action": "wait",
                        "evidence": "market gate",
                    }
                ],
            )

            html_path = build_dashboard(
                output_path=base / "dashboard.html",
                latest_predictions_path=latest,
                industry_candidates_path=industry,
                concept_candidates_path=concept,
                high_risk_industries_path=risk_industry,
                high_risk_concepts_path=risk_concept,
                watchlist_path=watchlist,
                focus_playbook_path=playbook,
                session_signal_gate_path=session_gate,
            )

            html = html_path.read_text(encoding="utf-8")

            self.assertLess(html.index("重点股票数"), html.index("宽基平均上涨概率"))
            self.assertLess(html.index("重点关注股票"), html.index("盘前/盘中信号口径门禁"))
            self.assertLess(html.index("重点股票操作剧本"), html.index("宽基指数预测"))


if __name__ == "__main__":
    unittest.main()
