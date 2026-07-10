from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from a_share_quant_model.system_server import RefreshRuntime, _render_app_html


class SystemServerStatusPayloadTests(unittest.TestCase):
    def test_status_payload_preserves_dates_for_market_and_watchlist_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "date": "2026-07-06",
                        "symbol": "sh000001",
                        "index_name": "上证指数",
                        "close": 4041.238,
                        "prob_up": 0.57,
                        "threshold": 0.56,
                        "signal_text": "偏多",
                    }
                ]
            ).to_csv(output / "a_share_index_predictions_latest.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "date": "2026-07-07",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "close": 153.59,
                        "pct_change": 2.6,
                        "prob_up": 0.62,
                        "threshold": 0.54,
                        "signal_text": "偏多",
                        "technical_state": "反弹观察",
                        "risk_level": "高波动风险",
                    }
                ]
            ).to_csv(output / "watchlist_stock_focus.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-07 18:02:50",
                        "as_of": "2026-07-07",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "confirmation_score": 42.0,
                        "confirmation_label": "funding_divergence",
                        "funding_alignment": "diverges_from_model",
                        "matched_industries": "通信设备",
                        "matched_concepts": "F5G概念",
                        "industry_flow_view": "通信设备: pct=-2.53%",
                        "concept_flow_view": "F5G概念: pct=-2.29%",
                        "divergence_flags": "industry_down",
                        "score_reason": "industry support is stale or weak",
                    }
                ]
            ).to_csv(output / "watchlist_sector_confirmation.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-07 18:02:50",
                        "date": "2026-07-07",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "pct_change": 2.6,
                        "move_label": "反弹",
                        "primary_driver": "price_recovery",
                        "event_severity": "watch",
                        "turnover": 6.2,
                        "amount_billion": 42.1,
                        "amount_ratio_vs_20d": 1.4,
                        "volume_price_view": "volume did not confirm",
                        "crowding_view": "high volatility",
                        "model_view": "model positive",
                        "event_evidence_count": 0,
                        "top_event_titles": "",
                        "attribution_summary": "rebound without confirmation",
                    }
                ]
            ).to_csv(output / "watchlist_move_attribution.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()

            self.assertEqual(payload["latest_index_predictions"][0]["date"], "2026-07-06")
            self.assertEqual(payload["watchlist_focus"][0]["date"], "2026-07-07")
            self.assertEqual(payload["watchlist_focus"][0]["symbol"], "000988")
            self.assertEqual(payload["watchlist_sector_confirmation"][0]["as_of"], "2026-07-07")
            self.assertEqual(payload["watchlist_sector_confirmation"][0]["generated_at"], "2026-07-07 18:02:50")
            self.assertEqual(payload["watchlist_move_attribution"][0]["date"], "2026-07-07")
            self.assertEqual(payload["watchlist_move_attribution"][0]["generated_at"], "2026-07-07 18:02:50")

    def test_status_payload_preserves_daily_decision_snapshot_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-07 18:02:50",
                        "as_of": "2026-07-07",
                        "section": "watchlist",
                        "priority": "P1",
                        "item": "HGT",
                        "symbol": "000988",
                        "stance": "cautious",
                        "action": "wait",
                        "priority_score": 49.32,
                        "prob_up": 0.62,
                        "confidence": "usable",
                        "evidence": "rank feedback",
                        "risk_note": "high volatility",
                    }
                ]
            ).to_csv(output / "daily_decision_snapshot.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()

            self.assertEqual(payload["daily_decision_snapshot"][0]["generated_at"], "2026-07-07 18:02:50")
            self.assertEqual(payload["daily_decision_snapshot"][0]["as_of"], "2026-07-07")
            self.assertEqual(payload["daily_decision_snapshot"][0]["symbol"], "000988")
            self.assertEqual(payload["daily_decision_snapshot"][0]["item"], "HGT")

    def test_status_payload_preserves_focus_stock_playbook_identity_and_dates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-07 18:02:50",
                        "as_of": "2026-07-07",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "final_decision": "cautious",
                        "prob_up": 0.62,
                        "position_cap": 0.02,
                        "confidence_grade": "usable",
                        "entry_condition": "reclaim",
                        "invalidation_condition": "break defense",
                        "risk_controls": "small size",
                        "top_positive_factors": "edge",
                        "top_negative_factors": "crowding",
                    }
                ]
            ).to_csv(output / "focus_stock_playbook.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()

            self.assertEqual(payload["focus_stock_playbook"][0]["generated_at"], "2026-07-07 18:02:50")
            self.assertEqual(payload["focus_stock_playbook"][0]["as_of"], "2026-07-07")
            self.assertEqual(payload["focus_stock_playbook"][0]["symbol"], "000988")
            self.assertEqual(payload["focus_stock_playbook"][0]["stock_name"], "HGT")

    def test_homepage_has_watchlist_freshness_summary_mount(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            html = _render_app_html(RefreshRuntime(output_dir=Path(tmp)).status_payload(), host="127.0.0.1", port=8787)

            self.assertIn('id="watchlist-freshness-summary"', html)
            self.assertIn("watchlist_stock_predictions_latest.csv", html)
            self.assertIn("数据日期早于模型/参考日期", html)
            self.assertIn("重点依赖滞后", html)
            self.assertIn("执行建议学习", html)
            self.assertIn("模块可用性", html)

    def test_status_payload_exposes_untruncated_watchlist_freshness_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "date": "2026-07-07",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "close": 153.59,
                    }
                ]
            ).to_csv(output / "watchlist_stock_focus.csv", index=False, encoding="utf-8-sig")
            stale_rows = [
                {
                    "artifact_name": "industry_predictions_latest.csv",
                    "module_key": "industry",
                    "freshness_scope": "daily",
                    "entity_name": f"industry-{idx}",
                    "symbol": "",
                    "source_date": "2026-07-05",
                    "reference_date": "2026-07-07",
                    "lag_days": 2,
                    "freshness_level": "stale",
                    "blocks_prediction": True,
                    "issue": "stale industry row",
                    "recommended_action": "downweight",
                }
                for idx in range(40)
            ]
            current_watchlist_rows = [
                {
                    "artifact_name": "watchlist_stock_focus.csv",
                    "module_key": "watchlist",
                    "freshness_scope": "daily",
                    "entity_name": "HGT",
                    "symbol": "000988",
                    "source_date": "2026-07-07",
                    "reference_date": "2026-07-07",
                    "lag_days": 0,
                    "observed_reference_date": "2026-07-08",
                    "observed_lag_days": 1,
                    "observed_freshness_level": "lags_observed_1d",
                    "freshness_level": "current",
                    "blocks_prediction": False,
                    "issue": "",
                    "recommended_action": "no action needed",
                }
            ]
            pd.DataFrame(stale_rows + current_watchlist_rows).to_csv(
                output / "data_freshness_audit.csv",
                index=False,
                encoding="utf-8-sig",
            )

            payload = RefreshRuntime(output_dir=output).status_payload()
            summary = {
                row["artifact_name"]: row
                for row in payload["watchlist_freshness_summary"]
            }

            self.assertEqual(summary["watchlist_stock_focus.csv"]["source_date"], "2026-07-07")
            self.assertEqual(summary["watchlist_stock_focus.csv"]["stale_count"], 0)
            self.assertEqual(summary["watchlist_stock_focus.csv"]["row_count"], 1)
            self.assertEqual(summary["watchlist_stock_focus.csv"]["observed_reference_date"], "2026-07-08")
            self.assertEqual(summary["watchlist_stock_focus.csv"]["observed_max_lag_days"], 1.0)
            self.assertEqual(summary["watchlist_stock_focus.csv"]["observed_freshness_level"], "lags_observed_1d")
            self.assertNotIn(
                "watchlist_stock_focus.csv",
                {row["artifact_name"] for row in payload["data_freshness_audit"]},
            )

    def test_watchlist_ledger_history_does_not_make_latest_freshness_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {"decision_date": "2026-07-07", "symbol": "000988", "stock_name": "HGT"},
                    {"decision_date": "2026-07-08", "symbol": "000988", "stock_name": "HGT"},
                    {"decision_date": "2026-07-09", "symbol": "000988", "stock_name": "HGT"},
                ]
            ).to_csv(output / "watchlist_execution_ledger.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "artifact_name": "watchlist_execution_ledger.csv",
                        "module_key": "watchlist",
                        "freshness_scope": "daily",
                        "entity_name": "HGT",
                        "symbol": "000988",
                        "source_date": "2026-07-07",
                        "reference_date": "2026-07-09",
                        "lag_days": 2,
                        "observed_reference_date": "2026-07-09",
                        "observed_lag_days": 2,
                        "observed_freshness_level": "lags_observed",
                        "freshness_level": "stale",
                        "blocks_prediction": False,
                        "issue": "historical ledger row",
                        "recommended_action": "keep for review",
                    },
                    {
                        "artifact_name": "watchlist_execution_ledger.csv",
                        "module_key": "watchlist",
                        "freshness_scope": "daily",
                        "entity_name": "HGT",
                        "symbol": "000988",
                        "source_date": "2026-07-09",
                        "reference_date": "2026-07-09",
                        "lag_days": 0,
                        "observed_reference_date": "2026-07-09",
                        "observed_lag_days": 0,
                        "observed_freshness_level": "current",
                        "freshness_level": "current",
                        "blocks_prediction": False,
                        "issue": "",
                        "recommended_action": "no action needed",
                    },
                ]
            ).to_csv(output / "data_freshness_audit.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            summary = {
                row["artifact_name"]: row
                for row in payload["watchlist_freshness_summary"]
            }

            ledger = summary["watchlist_execution_ledger.csv"]
            self.assertEqual(ledger["source_date"], "2026-07-09")
            self.assertEqual(ledger["freshness_level"], "current")
            self.assertEqual(ledger["stale_count"], 0)
            self.assertEqual(ledger["max_lag_days"], 0.0)

    def test_watchlist_dependency_freshness_gate_flags_stale_industry_and_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "date": "2026-07-10",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "close": 153.59,
                    }
                ]
            ).to_csv(output / "watchlist_stock_focus.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "artifact_name": "watchlist_stock_focus.csv",
                        "module_key": "watchlist",
                        "freshness_scope": "daily",
                        "entity_name": "HGT",
                        "symbol": "000988",
                        "source_date": "2026-07-10",
                        "reference_date": "2026-07-10",
                        "lag_days": 0,
                        "observed_reference_date": "2026-07-10",
                        "observed_lag_days": 0,
                        "observed_freshness_level": "current",
                        "freshness_level": "current",
                        "blocks_prediction": False,
                        "issue": "",
                        "recommended_action": "no action needed",
                    },
                    {
                        "artifact_name": "industry_predictions_latest.csv",
                        "module_key": "industry",
                        "freshness_scope": "daily",
                        "entity_name": "semiconductor",
                        "symbol": "",
                        "source_date": "2026-07-09",
                        "reference_date": "2026-07-10",
                        "lag_days": 1,
                        "observed_reference_date": "2026-07-10",
                        "observed_lag_days": 1,
                        "observed_freshness_level": "lags_observed_1d",
                        "freshness_level": "stale_1d",
                        "blocks_prediction": True,
                        "issue": "industry source lags watchlist",
                        "recommended_action": "block upgrades",
                    },
                    {
                        "artifact_name": "international_context_latest.csv",
                        "module_key": "international_context",
                        "freshness_scope": "context",
                        "entity_name": "SOX",
                        "symbol": "",
                        "source_date": "2026-07-09",
                        "reference_date": "2026-07-10",
                        "lag_days": 1,
                        "observed_reference_date": "2026-07-10",
                        "observed_lag_days": 1,
                        "observed_freshness_level": "lags_observed_1d",
                        "freshness_level": "stale_1d",
                        "blocks_prediction": False,
                        "issue": "context source lags watchlist",
                        "recommended_action": "show warning",
                    },
                    {
                        "artifact_name": "overnight_us_market_signal.csv",
                        "module_key": "overnight_us_market",
                        "freshness_scope": "context",
                        "entity_name": "US",
                        "symbol": "",
                        "source_date": "2026-07-10",
                        "reference_date": "2026-07-10",
                        "lag_days": 0,
                        "observed_reference_date": "2026-07-10",
                        "observed_lag_days": 0,
                        "observed_freshness_level": "current",
                        "freshness_level": "current",
                        "blocks_prediction": False,
                        "issue": "",
                        "recommended_action": "no action needed",
                    },
                ]
            ).to_csv(output / "data_freshness_audit.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            gate = payload["watchlist_dependency_freshness_gate"]

            self.assertEqual(gate["status"], "blocked")
            self.assertEqual(gate["watchlist_date"], "2026-07-10")
            self.assertEqual(gate["stale_dependency_count"], 2)
            self.assertEqual(gate["blocking_dependency_count"], 1)
            self.assertIn("industry_predictions_latest.csv 2026-07-09 < 2026-07-10", gate["evidence"])
            self.assertIn("international_context_latest.csv 2026-07-09 < 2026-07-10", gate["evidence"])
            self.assertIn("block upgrades", gate["action"])

    def test_status_payload_keeps_execution_learning_self_review_visible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            rows = [
                {
                    "review_type": "module_reliability",
                    "priority": "P2",
                    "subject": f"item-{idx}",
                    "status": "watch",
                    "priority_score": 50,
                    "evidence": "",
                    "failure_or_risk": "",
                    "tomorrow_action": "",
                    "source_files": "",
                }
                for idx in range(25)
            ]
            rows.append(
                {
                    "review_type": "watchlist_execution_learning",
                    "priority": "P3",
                    "subject": "risk_first",
                    "status": "pending_learning",
                    "priority_score": 40,
                    "evidence": "pending=4",
                    "failure_or_risk": "",
                    "tomorrow_action": "continue ledger fill",
                    "source_files": "watchlist_execution_scorecard.csv",
                }
            )
            pd.DataFrame(rows).to_csv(output / "agent_daily_self_review.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            review_types = [row["review_type"] for row in payload["agent_daily_self_review"]]

            self.assertIn("watchlist_execution_learning", review_types)

    def test_status_payload_keeps_quant_agent_warning_metrics_visible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            rows = [{"metric": f"filler_{idx}", "value": str(idx)} for idx in range(25)]
            rows.append(
                {
                    "metric": "watchlist_execution_learning_warning_actions",
                    "value": "zero_cap_observe",
                }
            )
            pd.DataFrame(rows).to_csv(output / "quant_agent_state.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            metrics = {row["metric"]: row["value"] for row in payload["quant_agent_state_csv"]}

            self.assertEqual(metrics["watchlist_execution_learning_warning_actions"], "zero_cap_observe")

    def test_status_payload_prioritizes_latest_execution_ledger_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            old_rows = [
                {
                    "decision_date": "2026-07-08",
                    "symbol": f"old-{idx}",
                    "stock_name": f"old-{idx}",
                    "reference_price": 10 + idx,
                    "defense_level": 9 + idx,
                    "opening_action": "observe",
                    "allow_new_position": False,
                    "suggested_new_position_pct": 0.0,
                    "outcome_status": "settled_1d",
                    "return_1d": -0.01,
                    "return_3d": "",
                    "risk_triggered_after_decision": True,
                    "execution_result_label": "old_row",
                }
                for idx in range(20)
            ]
            latest_row = {
                "decision_date": "2026-07-10",
                "symbol": "000988",
                "stock_name": "HGT",
                "reference_price": 153.59,
                "defense_level": 148.0,
                "opening_action": "risk_first",
                "allow_new_position": False,
                "suggested_new_position_pct": 0.0,
                "outcome_status": "pending",
                "return_1d": "",
                "return_3d": "",
                "risk_triggered_after_decision": False,
                "execution_result_label": "latest_row",
            }
            pd.DataFrame(old_rows + [latest_row]).to_csv(
                output / "watchlist_execution_ledger.csv",
                index=False,
                encoding="utf-8-sig",
            )

            payload = RefreshRuntime(output_dir=output).status_payload()

            self.assertEqual(payload["watchlist_execution_ledger"][0]["decision_date"], "2026-07-10")
            self.assertEqual(payload["watchlist_execution_ledger"][0]["execution_result_label"], "latest_row")

    def test_status_payload_prioritizes_latest_intraday_action_quote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-10 09:35:00",
                        "quote_time": "2026-07-10 09:35:00",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "current_price": 146.2,
                        "intraday_pct_change": -4.1,
                        "intraday_action": "risk first",
                        "urgency_score": 92,
                        "action_rationale": "old quote",
                        "quote_status": "live_sina",
                    },
                    {
                        "generated_at": "2026-07-10 10:25:00",
                        "quote_time": "2026-07-10 10:25:00",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "current_price": 151.8,
                        "intraday_pct_change": -0.4,
                        "intraday_action": "observe rebound",
                        "urgency_score": 40,
                        "action_rationale": "latest quote",
                        "quote_status": "live_sina",
                    },
                ]
            ).to_csv(output / "watchlist_intraday_action.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()

            self.assertEqual(payload["watchlist_intraday_action"][0]["quote_time"], "2026-07-10 10:25:00")
            self.assertEqual(payload["watchlist_intraday_action"][0]["action_rationale"], "latest quote")

    def test_priority_view_uses_latest_intraday_quote_for_same_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-10 09:35:00",
                        "quote_time": "2026-07-10 09:35:00",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "current_price": 146.2,
                        "intraday_pct_change": -4.1,
                        "intraday_action": "risk first",
                        "urgency_score": 92,
                        "action_rationale": "old quote",
                        "quote_status": "live_sina",
                    },
                    {
                        "generated_at": "2026-07-10 10:25:00",
                        "quote_time": "2026-07-10 10:25:00",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "current_price": 151.8,
                        "intraday_pct_change": -0.4,
                        "intraday_action": "observe rebound",
                        "urgency_score": 40,
                        "action_rationale": "latest quote",
                        "quote_status": "live_sina",
                    },
                ]
            ).to_csv(output / "watchlist_intraday_action.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            row = payload["watchlist_priority_view"][0]

            self.assertEqual(row["quote_time"], "2026-07-10 10:25:00")
            self.assertEqual(row["current_price"], 151.8)
            self.assertEqual(row["action_rationale"], "latest quote")

    def test_priority_view_uses_profit_rank_order_when_live_gate_covers_all_symbols(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-10 10:25:00",
                        "quote_time": "2026-07-10 10:25:00",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "live_gate_action": "observe_only",
                        "allow_intraday_execution": False,
                        "allow_new_position": False,
                        "max_position_cap": 0.0,
                        "required_confirmation": "risk_control_first",
                        "confidence_score": 40,
                        "session_phase": "morning_session",
                        "execution_mode": "live_overlay_required",
                        "composite_action": "risk_control_first",
                        "opening_action_code": "zero_cap_observe",
                        "current_price": 151.8,
                        "intraday_pct_change": -0.4,
                        "freshness_status": "current",
                        "reason": "rank 2 live row appears first in source file",
                    },
                    {
                        "generated_at": "2026-07-10 10:25:00",
                        "quote_time": "2026-07-10 10:25:00",
                        "symbol": "002415",
                        "stock_name": "HKWS",
                        "live_gate_action": "confirmed_small_position_watch",
                        "allow_intraday_execution": True,
                        "allow_new_position": True,
                        "max_position_cap": 0.03,
                        "required_confirmation": "reclaim_level_and_sector_confirmation",
                        "confidence_score": 76,
                        "session_phase": "morning_session",
                        "execution_mode": "live_overlay_required",
                        "composite_action": "confirmed_reclaim_watch",
                        "opening_action_code": "confirmed_small_position_watch",
                        "current_price": 34.45,
                        "intraday_pct_change": 1.2,
                        "freshness_status": "current",
                        "reason": "rank 1 live row appears second in source file",
                    },
                ]
            ).to_csv(output / "watchlist_live_confirmation_gate.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-10 15:10:00",
                        "date": "2026-07-10",
                        "rank": 2,
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "risk_adjusted_score": 21.12,
                    },
                    {
                        "generated_at": "2026-07-10 15:10:00",
                        "date": "2026-07-10",
                        "rank": 1,
                        "symbol": "002415",
                        "stock_name": "HKWS",
                        "risk_adjusted_score": 38.16,
                    },
                ]
            ).to_csv(output / "watchlist_profit_rank.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()

            self.assertEqual(payload["watchlist_priority_view"][0]["symbol"], "002415")
            self.assertEqual(payload["watchlist_priority_view"][0]["rank"], 1)
            self.assertEqual(payload["watchlist_priority_view"][1]["symbol"], "000988")
            self.assertEqual(payload["watchlist_priority_view"][1]["rank"], 2)

    def test_status_payload_exposes_watchlist_intraday_execution_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "same_day_learning_label": "risk_control_validated",
                        "same_day_return": 0.01,
                        "defense_broken_intraday": True,
                    }
                ]
            ).to_csv(output / "watchlist_execution_intraday_review.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            html = _render_app_html(payload, host="127.0.0.1", port=8787)

            self.assertEqual(payload["watchlist_execution_intraday_review"][0]["stock_name"], "华工科技")
            self.assertIn('id="watchlist-execution-intraday-review-table"', html)
            self.assertIn("当日执行反馈", html)

    def test_status_payload_exposes_tomorrow_feedback_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-09 22:30:00",
                        "gate_date": "2026-07-09",
                        "symbol": "000988",
                        "stock_name": "华工科技",
                        "gate_level": "block_new_position",
                        "gate_action": "risk_control_first",
                        "allow_new_position": False,
                        "max_position_cap": 0.0,
                        "required_confirmation": "reclaim_level_and_volume_confirmation",
                        "feedback_label": "risk_control_validated",
                        "gate_reason": "risk-control feedback validated",
                    }
                ]
            ).to_csv(output / "watchlist_tomorrow_feedback_gate.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            html = _render_app_html(payload, host="127.0.0.1", port=8787)

            self.assertEqual(payload["watchlist_tomorrow_feedback_gate"][0]["gate_action"], "risk_control_first")
            self.assertIn('id="watchlist-tomorrow-feedback-gate-table"', html)
            self.assertIn("明日反馈门禁", html)

    def test_status_payload_exposes_composite_confirmation_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-09 23:10:00",
                        "gate_date": "2026-07-09",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "composite_action": "risk_control_first",
                        "allow_signal_upgrade": False,
                        "allow_new_position": False,
                        "max_position_cap": 0.0,
                        "required_confirmation": "reclaim_level_and_volume_confirmation",
                        "external_risk_level": "supportive_external_risk",
                        "market_volume_signal": "volume_expansion",
                        "tomorrow_gate_action": "risk_control_first",
                        "confidence_score": 40.0,
                        "reason": "supportive external and volume cannot override tomorrow gate",
                    }
                ]
            ).to_csv(output / "watchlist_composite_confirmation_gate.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            html = _render_app_html(payload, host="127.0.0.1", port=8787)

            self.assertEqual(payload["watchlist_composite_confirmation_gate"][0]["composite_action"], "risk_control_first")
            self.assertIn('id="watchlist-composite-confirmation-gate-table"', html)
            self.assertIn("复合确认门禁", html)

    def test_status_payload_exposes_overnight_signal_scorecard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "module_key": "overnight_us_signal",
                        "external_risk_level": "high_external_risk",
                        "suggested_gate_action": "tighten_tech_growth_gate",
                        "records": 6,
                        "settled_records": 6,
                        "pending_records": 0,
                        "risk_warning_validated_count": 1,
                        "risk_warning_overcautious_count": 4,
                        "risk_warning_validation_rate": 0.1667,
                        "risk_warning_overcautious_rate": 0.6667,
                        "external_reliability_weight": 0.5,
                        "external_reliability_label": "downweight_external_risk",
                        "external_reliability_reason": "overcautious=4 exceeds validated=1",
                    }
                ]
            ).to_csv(output / "overnight_us_signal_scorecard.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            html = _render_app_html(payload, host="127.0.0.1", port=8787)

            self.assertEqual(payload["overnight_us_signal_scorecard"][0]["module_key"], "overnight_us_signal")
            self.assertEqual(payload["overnight_us_signal_scorecard"][0]["external_reliability_weight"], 0.5)
            self.assertIn('id="overnight-us-signal-scorecard-table"', html)

    def test_status_payload_exposes_live_confirmation_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "date": "2026-07-10",
                        "symbol": "300604",
                        "stock_name": "CCT",
                        "close": 386.5,
                        "prob_up": 0.62,
                        "threshold": 0.54,
                    }
                ]
            ).to_csv(output / "watchlist_stock_focus.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-10 10:08:00",
                        "quote_time": "2026-07-10 10:08:00",
                        "session_date": "2026-07-10",
                        "symbol": "300604",
                        "stock_name": "CCT",
                        "live_gate_action": "confirmed_small_position_watch",
                        "allow_intraday_execution": True,
                        "allow_new_position": True,
                        "max_position_cap": 0.03,
                        "required_confirmation": "reclaim_level_and_sector_confirmation",
                        "confidence_score": 78,
                        "session_phase": "morning_session",
                        "execution_mode": "live_overlay_required",
                        "composite_action": "confirmed_reclaim_watch",
                        "opening_action_code": "confirmed_small_position_watch",
                        "current_price": 386.5,
                        "intraday_pct_change": 2.9,
                        "freshness_status": "current",
                        "reason": "composite gate and live reclaim both confirmed small capped execution",
                    }
                ]
            ).to_csv(output / "watchlist_live_confirmation_gate.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            html = _render_app_html(payload, host="127.0.0.1", port=8787)

            self.assertEqual(payload["watchlist_live_confirmation_gate"][0]["live_gate_action"], "confirmed_small_position_watch")
            self.assertEqual(payload["watchlist_priority_view"][0]["live_gate_action"], "confirmed_small_position_watch")
            self.assertIn('id="watchlist-live-confirmation-gate-table"', html)
            self.assertIn("盘中确认门禁", html)

    def test_status_payload_prioritizes_current_live_watchlist_view(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "date": "2026-07-07",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "close": 153.59,
                        "prob_up": 0.49,
                        "threshold": 0.50,
                        "signal_text": "cautious",
                    }
                ]
            ).to_csv(output / "watchlist_stock_focus.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-08 15:32:38",
                        "date": "2026-07-07",
                        "rank": 2,
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "final_decision": "stale_data_observe",
                        "action_label": "observe only",
                        "position_cap": 0.0,
                        "model_edge": -0.04,
                        "risk_adjusted_score": 22.0,
                        "rank_label": "track only",
                        "confidence_score": 0.55,
                        "confidence_grade": "usable",
                        "bin_samples": 42,
                        "empirical_up_rate": 0.43,
                        "empirical_ci_low": 0.29,
                        "empirical_ci_high": 0.61,
                        "empirical_ci_width": 0.32,
                        "current_vs_empirical_gap": 0.19,
                        "confidence_penalty": 0.12,
                        "confidence_note": "confidence evidence penalty: wide empirical CI 0.32",
                        "sector_confirmation_score": 0.44,
                        "funding_alignment": "weak",
                    }
                ]
            ).to_csv(output / "watchlist_profit_rank.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "generated_at": "2026-07-08 15:32:38",
                        "quote_time": "2026-07-08 15:32:15",
                        "symbol": "000988",
                        "stock_name": "HGT",
                        "current_price": 147.50,
                        "intraday_pct_change": -3.96,
                        "intraday_action": "risk first",
                        "urgency_score": 95,
                        "action_rationale": "below defense",
                        "quote_status": "live_sina",
                    }
                ]
            ).to_csv(output / "watchlist_intraday_action.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            html = _render_app_html(payload, host="127.0.0.1", port=8787)

            priority = payload["watchlist_priority_view"][0]
            self.assertEqual(priority["display_date"], "2026-07-08")
            self.assertEqual(priority["model_date"], "2026-07-07")
            self.assertEqual(priority["data_mode"], "live_action")
            self.assertEqual(priority["current_price"], 147.5)
            rank_row = payload["watchlist_profit_rank"][0]
            self.assertEqual(rank_row["symbol"], "000988")
            self.assertEqual(rank_row["confidence_penalty"], 0.12)
            self.assertEqual(rank_row["bin_samples"], 42)
            self.assertEqual(rank_row["empirical_ci_width"], 0.32)
            self.assertEqual(rank_row["current_vs_empirical_gap"], 0.19)
            self.assertIn("confidence evidence penalty", rank_row["confidence_note"])
            self.assertEqual(rank_row["sector_confirmation_score"], 0.44)
            self.assertEqual(rank_row["funding_alignment"], "weak")
            self.assertNotRegex(html, r'key:\s*"[^"]+",\s*label":')
            self.assertIn('id="watchlist-priority-table"', html)

    def test_status_payload_exposes_observed_freshness_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "artifact_name": "watchlist_stock_focus.csv",
                        "module_key": "watchlist",
                        "freshness_scope": "daily",
                        "entity_name": "HGT",
                        "symbol": "000988",
                        "source_date": "2026-07-07",
                        "reference_date": "2026-07-07",
                        "lag_days": 0,
                        "observed_reference_date": "2026-07-08",
                        "observed_lag_days": 1,
                        "observed_freshness_level": "lags_observed_1d",
                        "freshness_level": "current",
                        "blocks_prediction": False,
                        "issue": "",
                        "recommended_action": "no action needed",
                    }
                ]
            ).to_csv(output / "data_freshness_audit.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            row = payload["data_freshness_audit"][0]

            self.assertEqual(row["observed_reference_date"], "2026-07-08")
            self.assertEqual(row["observed_lag_days"], 1)
            self.assertEqual(row["observed_freshness_level"], "lags_observed_1d")

    def test_status_payload_exposes_live_gate_learning_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "live_gate_action": "confirmed_small_position_watch",
                        "records": 1,
                        "settled_records": 1,
                        "pending_records": 0,
                        "avoided_loss_count": 0,
                        "missed_rebound_count": 0,
                        "confirmed_gain_count": 1,
                        "risk_control_help_rate": 0.0,
                        "missed_rebound_rate": 0.0,
                        "confirmed_gain_rate": 1.0,
                        "avg_return_1d": 0.01,
                        "avg_return_3d": 0.03,
                        "avg_return_5d": 0.04,
                    }
                ]
            ).to_csv(output / "watchlist_live_gate_scorecard.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "decision_date": "2026-07-10",
                        "symbol": "300604",
                        "stock_name": "CCT",
                        "live_gate_action": "confirmed_small_position_watch",
                        "allow_intraday_execution": True,
                        "allow_new_position": True,
                        "max_position_cap": 0.03,
                        "reference_price": 386.5,
                        "outcome_status": "settled_3d",
                        "return_1d": 0.01,
                        "return_3d": 0.03,
                        "return_5d": 0.04,
                        "avoided_loss_flag": False,
                        "missed_rebound_flag": False,
                        "confirmed_gain_flag": True,
                        "live_gate_result_label": "confirmed_gain",
                    }
                ]
            ).to_csv(output / "watchlist_live_gate_ledger.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            html = _render_app_html(payload, host="127.0.0.1", port=8787)

            self.assertEqual(payload["watchlist_live_gate_scorecard"][0]["confirmed_gain_count"], 1)
            self.assertEqual(payload["watchlist_live_gate_ledger"][0]["live_gate_result_label"], "confirmed_gain")
            self.assertIn('id="watchlist-live-gate-scorecard-table"', html)
            self.assertIn('id="watchlist-live-gate-ledger-table"', html)

    def test_homepage_uses_execution_scorecard_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "module_key": "watchlist_execution",
                        "action_code": "risk_first",
                        "records": 4,
                        "settled_records": 3,
                        "pending_records": 1,
                        "avoided_loss_count": 2,
                        "missed_rebound_count": 0,
                        "risk_control_help_rate": 0.6667,
                        "missed_rebound_rate": 0.0,
                        "avg_return_1d": -0.01,
                        "avg_return_3d": 0.02,
                        "avg_return_5d": 0.03,
                    }
                ]
            ).to_csv(output / "watchlist_execution_scorecard.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()
            html = _render_app_html(payload, host="127.0.0.1", port=8787)

            self.assertEqual(payload["watchlist_execution_scorecard"][0]["action_code"], "risk_first")
            self.assertIn('id="watchlist-execution-scorecard-table"', html)
            self.assertIn('key: "action_code"', html)
            self.assertIn('key: "avg_return_1d"', html)

    def test_status_payload_preserves_symbols_for_final_decision_and_confidence_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "module_name": "重点股票",
                        "symbol": "300223",
                        "entity_name": "北京君正",
                        "prob_up": 0.62,
                        "threshold": 0.54,
                        "final_decision": "偏多",
                        "position_cap": 0.02,
                        "recommended_action": "small capped position",
                    }
                ]
            ).to_csv(output / "final_signal_decisions.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(
                [
                    {
                        "module_name": "重点股票",
                        "symbol": "300223",
                        "entity_name": "北京君正",
                        "final_decision": "偏多",
                        "current_prob_up": 0.62,
                        "prob_bin": "(0.6, 0.7]",
                        "bin_samples": 213,
                        "empirical_up_rate": 0.62,
                        "confidence_grade": "usable",
                        "confidence_note": "historical bin supports current probability",
                    }
                ]
            ).to_csv(output / "prediction_confidence_intervals.csv", index=False, encoding="utf-8-sig")

            payload = RefreshRuntime(output_dir=output).status_payload()

            self.assertEqual(payload["final_signal_decisions"][0]["symbol"], "300223")
            self.assertEqual(payload["prediction_confidence_intervals"][0]["symbol"], "300223")


if __name__ == "__main__":
    unittest.main()
