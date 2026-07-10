from __future__ import annotations

import html
import json
import mimetypes
import sys
import threading
import traceback
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterable
from urllib.parse import quote, unquote, urlparse

import pandas as pd

from .akshare_data import DEFAULT_INDEX_SYMBOLS, DEFAULT_WATCHLIST_STOCKS
from .model import MODEL_TYPES
from .session_signal_gate import build_session_signal_gate
from .system_health import build_system_health
from .watchlist_intraday import fetch_watchlist_intraday_snapshot
from .watchlist_intraday_action import build_watchlist_intraday_action
from .watchlist_opening_execution import build_watchlist_opening_execution
from .watchlist_position_sizing import build_watchlist_position_sizing
from .watchlist_execution_intraday_review import build_watchlist_execution_intraday_review
from .watchlist_ranker import build_watchlist_profit_rank
from .watchlist_composite_confirmation_gate import build_watchlist_composite_confirmation_gate
from .watchlist_live_confirmation_gate import build_watchlist_live_confirmation_gate
from .watchlist_tomorrow_feedback_gate import build_watchlist_tomorrow_feedback_gate


def _now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _read_json(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        return {"read_error": f"{path.name}: {exc}"}


def _read_csv_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype={"symbol": "string"})
    except UnicodeDecodeError:
        frame = pd.read_csv(path, dtype={"symbol": "string"})
    return frame


def _sort_frame_by_date_desc(frame: pd.DataFrame, date_column: str | None) -> pd.DataFrame:
    if date_column is None or frame.empty or date_column not in frame.columns:
        return frame
    return (
        frame.assign(_status_payload_sort_date=pd.to_datetime(frame[date_column], errors="coerce"))
        .sort_values("_status_payload_sort_date", ascending=False, na_position="last", kind="mergesort")
        .drop(columns=["_status_payload_sort_date"])
    )


def _records_from_csv(
    path: Path,
    *,
    columns: list[str] | None = None,
    limit: int | None = None,
    sort_by_date: str | None = None,
) -> list[dict[str, object]]:
    frame = _read_csv_frame(path)
    if frame.empty:
        return []
    frame = _sort_frame_by_date_desc(frame, sort_by_date)
    if columns is not None:
        keep = [column for column in columns if column in frame.columns]
        frame = frame[keep]
    if limit is not None:
        frame = frame.head(limit)
    return json.loads(frame.to_json(orient="records", force_ascii=False))


WATCHLIST_FRESHNESS_DATE_COLUMNS = {
    "watchlist_stock_focus.csv": "date",
    "watchlist_stock_predictions_latest.csv": "date",
    "watchlist_profit_rank.csv": "date",
    "watchlist_sector_confirmation.csv": "as_of",
    "watchlist_reversal_setup.csv": "as_of",
    "watchlist_morning_plan.csv": "as_of",
    "watchlist_intraday_snapshot.csv": "quote_time",
    "watchlist_intraday_action.csv": "quote_time",
    "watchlist_opening_execution.csv": "quote_time",
    "watchlist_position_sizing.csv": "quote_time",
    "watchlist_live_confirmation_gate.csv": "quote_time",
    "watchlist_live_gate_ledger.csv": "decision_date",
    "watchlist_execution_intraday_review.csv": "quote_time",
    "watchlist_tomorrow_feedback_gate.csv": "gate_date",
    "watchlist_composite_confirmation_gate.csv": "gate_date",
    "watchlist_execution_ledger.csv": "decision_date",
    "watchlist_move_attribution.csv": "date",
    "watchlist_event_evidence.csv": "as_of",
    "watchlist_event_impact.csv": "as_of",
    "industry_predictions_latest.csv": "date",
    "international_context_latest.csv": "date",
    "overnight_us_market_signal.csv": "context_date",
    "overnight_us_signal_ledger.csv": "signal_date",
}

LATEST_DATE_ONLY_FRESHNESS_ARTIFACTS = {"watchlist_execution_ledger.csv", "watchlist_live_gate_ledger.csv"}

WATCHLIST_DEPENDENCY_FRESHNESS_ARTIFACTS = {
    "industry_predictions_latest.csv": "industry",
    "international_context_latest.csv": "international_context",
    "overnight_us_market_signal.csv": "overnight_us_market",
}


def _date_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.notna(parsed):
        return pd.Timestamp(parsed).date().isoformat()
    text = str(value).strip()
    return text[:10] if len(text) >= 10 else text


def _max_date_text(values: Iterable[object]) -> str:
    dates = [_date_text(value) for value in values]
    dates = [value for value in dates if value]
    return max(dates) if dates else ""


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _build_watchlist_freshness_summary(output_dir: Path) -> list[dict[str, object]]:
    audit = _read_csv_frame(output_dir / "data_freshness_audit.csv")
    rows: list[dict[str, object]] = []
    for artifact_name, date_column in WATCHLIST_FRESHNESS_DATE_COLUMNS.items():
        artifact = _read_csv_frame(output_dir / artifact_name)
        artifact_latest_date = _max_date_text(artifact[date_column]) if date_column in artifact.columns else ""
        audit_rows = pd.DataFrame()
        if not audit.empty and "artifact_name" in audit.columns:
            audit_rows = audit.loc[audit["artifact_name"].astype(str) == artifact_name].copy()
            if artifact_name in LATEST_DATE_ONLY_FRESHNESS_ARTIFACTS and not audit_rows.empty:
                latest_audit_date = _max_date_text(audit_rows["source_date"]) if "source_date" in audit_rows.columns else ""
                latest_date = artifact_latest_date or latest_audit_date
                if latest_date and "source_date" in audit_rows.columns:
                    audit_rows = audit_rows.loc[audit_rows["source_date"].map(_date_text) == latest_date].copy()

        if not audit_rows.empty:
            levels = audit_rows.get("freshness_level", pd.Series(dtype="string")).fillna("").astype(str)
            stale_mask = ~levels.isin(["", "current"])
            source_date = _max_date_text(audit_rows["source_date"]) if "source_date" in audit_rows.columns else ""
            reference_date = _max_date_text(audit_rows["reference_date"]) if "reference_date" in audit_rows.columns else ""
            lag_days = pd.to_numeric(audit_rows.get("lag_days"), errors="coerce") if "lag_days" in audit_rows.columns else pd.Series(dtype="float64")
            observed_reference_date = _max_date_text(audit_rows["observed_reference_date"]) if "observed_reference_date" in audit_rows.columns else ""
            observed_lag_days = (
                pd.to_numeric(audit_rows.get("observed_lag_days"), errors="coerce")
                if "observed_lag_days" in audit_rows.columns
                else pd.Series(dtype="float64")
            )
            observed_levels = audit_rows.get("observed_freshness_level", pd.Series(dtype="string")).fillna("").astype(str)
            observed_stale_levels = [level for level in observed_levels if level not in {"", "current"}]
            blocks = audit_rows.get("blocks_prediction", pd.Series(dtype="object")).map(_truthy).sum()
            freshness_level = "current" if int(stale_mask.sum()) == 0 else "stale"
            rows.append(
                {
                    "artifact_name": artifact_name,
                    "source_date": source_date or artifact_latest_date,
                    "reference_date": reference_date,
                    "artifact_latest_date": artifact_latest_date,
                    "freshness_level": freshness_level,
                    "stale_count": int(stale_mask.sum()),
                    "blocks_count": int(blocks),
                    "row_count": int(len(audit_rows)),
                    "max_lag_days": float(lag_days.max()) if not lag_days.dropna().empty else None,
                    "observed_reference_date": observed_reference_date,
                    "observed_freshness_level": observed_stale_levels[0] if observed_stale_levels else "current" if len(observed_levels) else "",
                    "observed_max_lag_days": float(observed_lag_days.max()) if not observed_lag_days.dropna().empty else None,
                    "source": "data_freshness_audit.csv",
                }
            )
            continue

        rows.append(
            {
                "artifact_name": artifact_name,
                "source_date": artifact_latest_date,
                "reference_date": "",
                "artifact_latest_date": artifact_latest_date,
                "freshness_level": "current" if artifact_latest_date else "missing",
                "stale_count": 0 if artifact_latest_date else 1,
                "blocks_count": 0,
                "row_count": int(len(artifact)),
                "max_lag_days": None,
                "observed_reference_date": "",
                "observed_freshness_level": "",
                "observed_max_lag_days": None,
                "source": artifact_name,
            }
        )
    return rows


def _build_watchlist_dependency_freshness_gate(output_dir: Path) -> dict[str, object]:
    summary_rows = _build_watchlist_freshness_summary(output_dir)
    summaries = {str(row.get("artifact_name", "")): row for row in summary_rows}
    watchlist = summaries.get("watchlist_stock_focus.csv", {})
    watchlist_date = _date_text(watchlist.get("source_date") or watchlist.get("artifact_latest_date"))
    dependencies: list[dict[str, object]] = []

    for artifact_name, dependency_name in WATCHLIST_DEPENDENCY_FRESHNESS_ARTIFACTS.items():
        row = summaries.get(artifact_name, {})
        source_date = _date_text(row.get("source_date") or row.get("artifact_latest_date"))
        reference_date = _date_text(row.get("reference_date")) or watchlist_date or _date_text(row.get("observed_reference_date"))
        freshness_level = str(row.get("freshness_level", ""))
        observed_level = str(row.get("observed_freshness_level", ""))
        stale_count = int(row.get("stale_count") or 0)
        blocks_count = int(row.get("blocks_count") or 0)
        date_lags_reference = bool(source_date and reference_date and source_date < reference_date)
        is_stale = (
            stale_count > 0
            or freshness_level not in {"", "current"}
            or observed_level not in {"", "current"}
            or date_lags_reference
        )
        if not is_stale:
            continue
        dependencies.append(
            {
                "artifact_name": artifact_name,
                "dependency": dependency_name,
                "source_date": source_date,
                "reference_date": reference_date,
                "freshness_level": freshness_level or "stale",
                "observed_freshness_level": observed_level,
                "blocks_prediction": blocks_count > 0,
                "blocks_count": blocks_count,
                "lag_days": row.get("max_lag_days"),
                "observed_lag_days": row.get("observed_max_lag_days"),
            }
        )

    blocking_count = sum(1 for row in dependencies if row["blocks_prediction"])
    status = "blocked" if blocking_count else "warn" if dependencies else "current"
    if status == "blocked":
        action = "block upgrades; refresh stale dependencies before upgrading watchlist signals"
    elif status == "warn":
        action = "downweight stale dependencies and show warning before using watchlist signals"
    else:
        action = "dependencies current"
    evidence = "; ".join(
        f"{row['artifact_name']} {row['source_date'] or '-'} < {row['reference_date'] or '-'} ({row['freshness_level']})"
        for row in dependencies
    )
    return {
        "status": status,
        "action": action,
        "watchlist_date": watchlist_date,
        "stale_dependency_count": len(dependencies),
        "blocking_dependency_count": blocking_count,
        "dependencies": dependencies,
        "evidence": evidence,
    }


def _cell_value(row: pd.Series | None, column: str) -> object | None:
    if row is None or column not in row.index:
        return None
    value = row[column]
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    if isinstance(value, str) and value.strip() == "":
        return None
    return value


def _pick_value(*values: object | None) -> object | None:
    for value in values:
        if value is None:
            continue
        try:
            if pd.isna(value):
                continue
        except TypeError:
            pass
        if isinstance(value, str) and value.strip() == "":
            continue
        return value
    return None


def _symbol_rows(frame: pd.DataFrame) -> dict[str, pd.Series]:
    if frame.empty or "symbol" not in frame.columns:
        return {}
    rows: dict[str, pd.Series] = {}
    for _, row in frame.iterrows():
        raw_symbol = _cell_value(row, "symbol")
        if raw_symbol is None:
            continue
        symbol = str(raw_symbol).strip()
        if not symbol or symbol in rows:
            continue
        rows[symbol] = row
    return rows


def _ordered_symbols(*frames: pd.DataFrame) -> list[str]:
    ordered: list[str] = []
    for frame in frames:
        if frame.empty or "symbol" not in frame.columns:
            continue
        working = frame.copy()
        if "rank" in working.columns:
            working["_rank_sort"] = pd.to_numeric(working["rank"], errors="coerce")
            working = working.sort_values("_rank_sort", na_position="last")
        elif "urgency_score" in working.columns:
            working["_urgency_sort"] = pd.to_numeric(working["urgency_score"], errors="coerce")
            working = working.sort_values("_urgency_sort", ascending=False, na_position="last")
        for raw_symbol in working["symbol"]:
            if raw_symbol is None or pd.isna(raw_symbol):
                continue
            symbol = str(raw_symbol).strip()
            if symbol and symbol not in ordered:
                ordered.append(symbol)
    return ordered


def _build_watchlist_priority_view(output_dir: Path) -> list[dict[str, object]]:
    focus = _read_csv_frame(output_dir / "watchlist_stock_focus.csv")
    rank = _read_csv_frame(output_dir / "watchlist_profit_rank.csv")
    action = _sort_frame_by_date_desc(_read_csv_frame(output_dir / "watchlist_intraday_action.csv"), "quote_time")
    tomorrow_gate = _read_csv_frame(output_dir / "watchlist_tomorrow_feedback_gate.csv")
    composite_gate = _read_csv_frame(output_dir / "watchlist_composite_confirmation_gate.csv")
    live_gate = _sort_frame_by_date_desc(_read_csv_frame(output_dir / "watchlist_live_confirmation_gate.csv"), "quote_time")

    focus_rows = _symbol_rows(focus)
    rank_rows = _symbol_rows(rank)
    action_rows = _symbol_rows(action)
    tomorrow_gate_rows = _symbol_rows(tomorrow_gate)
    composite_gate_rows = _symbol_rows(composite_gate)
    live_gate_rows = _symbol_rows(live_gate)
    rows: list[dict[str, object]] = []

    for symbol in _ordered_symbols(rank, action, live_gate, focus, tomorrow_gate, composite_gate):
        focus_row = focus_rows.get(symbol)
        rank_row = rank_rows.get(symbol)
        action_row = action_rows.get(symbol)
        tomorrow_gate_row = tomorrow_gate_rows.get(symbol)
        composite_gate_row = composite_gate_rows.get(symbol)
        live_gate_row = live_gate_rows.get(symbol)
        quote_time = _pick_value(_cell_value(action_row, "quote_time"))
        live_gate_quote_time = _pick_value(_cell_value(live_gate_row, "quote_time"))
        generated_at = _pick_value(
            _cell_value(live_gate_row, "generated_at"),
            _cell_value(action_row, "generated_at"),
            _cell_value(rank_row, "generated_at"),
            _cell_value(focus_row, "generated_at"),
        )
        model_date = _date_text(_pick_value(_cell_value(rank_row, "date"), _cell_value(focus_row, "date")))
        display_date = _date_text(_pick_value(live_gate_quote_time, quote_time, generated_at, model_date))
        data_mode = "live_gate" if live_gate_quote_time is not None else "live_action" if quote_time is not None else "rank_overlay" if rank_row is not None else "daily_model"

        rows.append(
            {
                "display_date": display_date,
                "quote_time": _pick_value(live_gate_quote_time, quote_time),
                "generated_at": generated_at,
                "model_date": model_date,
                "symbol": symbol,
                "stock_name": _pick_value(
                    _cell_value(live_gate_row, "stock_name"),
                    _cell_value(action_row, "stock_name"),
                    _cell_value(rank_row, "stock_name"),
                    _cell_value(focus_row, "stock_name"),
                ),
                "current_price": _pick_value(_cell_value(live_gate_row, "current_price"), _cell_value(action_row, "current_price")),
                "intraday_pct_change": _pick_value(_cell_value(live_gate_row, "intraday_pct_change"), _cell_value(action_row, "intraday_pct_change")),
                "close": _pick_value(_cell_value(focus_row, "close")),
                "prob_up": _pick_value(_cell_value(rank_row, "prob_up"), _cell_value(focus_row, "prob_up")),
                "threshold": _pick_value(_cell_value(rank_row, "threshold"), _cell_value(focus_row, "threshold")),
                "rank": _pick_value(_cell_value(rank_row, "rank")),
                "risk_adjusted_score": _pick_value(_cell_value(rank_row, "risk_adjusted_score")),
                "rank_label": _pick_value(_cell_value(rank_row, "rank_label")),
                "action_label": _pick_value(_cell_value(rank_row, "action_label")),
                "final_decision": _pick_value(_cell_value(action_row, "final_decision"), _cell_value(rank_row, "final_decision")),
                "position_cap": _pick_value(_cell_value(action_row, "position_cap"), _cell_value(rank_row, "position_cap")),
                "model_edge": _pick_value(_cell_value(action_row, "model_edge"), _cell_value(rank_row, "model_edge")),
                "intraday_action": _pick_value(_cell_value(action_row, "intraday_action")),
                "tomorrow_gate_action": _pick_value(_cell_value(tomorrow_gate_row, "gate_action")),
                "tomorrow_max_position_cap": _pick_value(_cell_value(tomorrow_gate_row, "max_position_cap")),
                "tomorrow_required_confirmation": _pick_value(_cell_value(tomorrow_gate_row, "required_confirmation")),
                "composite_action": _pick_value(_cell_value(composite_gate_row, "composite_action")),
                "allow_signal_upgrade": _pick_value(_cell_value(composite_gate_row, "allow_signal_upgrade")),
                "composite_allow_new_position": _pick_value(_cell_value(composite_gate_row, "allow_new_position")),
                "composite_max_position_cap": _pick_value(_cell_value(composite_gate_row, "max_position_cap")),
                "composite_required_confirmation": _pick_value(_cell_value(composite_gate_row, "required_confirmation")),
                "composite_confidence_score": _pick_value(_cell_value(composite_gate_row, "confidence_score")),
                "composite_reason": _pick_value(_cell_value(composite_gate_row, "reason")),
                "live_gate_action": _pick_value(_cell_value(live_gate_row, "live_gate_action")),
                "allow_intraday_execution": _pick_value(_cell_value(live_gate_row, "allow_intraday_execution")),
                "live_allow_new_position": _pick_value(_cell_value(live_gate_row, "allow_new_position")),
                "live_max_position_cap": _pick_value(_cell_value(live_gate_row, "max_position_cap")),
                "live_required_confirmation": _pick_value(_cell_value(live_gate_row, "required_confirmation")),
                "live_confidence_score": _pick_value(_cell_value(live_gate_row, "confidence_score")),
                "live_gate_reason": _pick_value(_cell_value(live_gate_row, "reason")),
                "urgency_score": _pick_value(_cell_value(action_row, "urgency_score")),
                "price_zone": _pick_value(_cell_value(action_row, "price_zone")),
                "action_rationale": _pick_value(_cell_value(action_row, "action_rationale"), _cell_value(rank_row, "recommended_action")),
                "quote_status": _pick_value(_cell_value(action_row, "quote_status")),
                "data_mode": data_mode,
            }
        )

    return json.loads(pd.DataFrame(rows).to_json(orient="records", force_ascii=False)) if rows else []


WATCHLIST_INTRADAY_COLUMNS = [
    "generated_at",
    "quote_time",
    "symbol",
    "stock_name",
    "current_price",
    "pct_change",
    "change_amount",
    "open",
    "high",
    "low",
    "previous_close",
    "amount_billion",
    "main_net_inflow_billion",
    "main_net_inflow_pct",
    "quote_status",
    "fallback_reason",
]

WATCHLIST_INTRADAY_ACTION_COLUMNS = [
    "generated_at",
    "quote_time",
    "symbol",
    "stock_name",
    "current_price",
    "intraday_pct_change",
    "final_decision",
    "position_cap",
    "model_edge",
    "morning_stance",
    "primary_action",
    "defense_level",
    "reclaim_level",
    "pressure_level",
    "price_zone",
    "intraday_action",
    "urgency_score",
    "action_rationale",
    "quote_status",
]

WATCHLIST_OPENING_EXECUTION_COLUMNS = [
    "generated_at",
    "quote_time",
    "symbol",
    "stock_name",
    "previous_close",
    "open",
    "current_price",
    "gap_pct",
    "intraday_pct_change",
    "opening_scenario",
    "opening_price_zone",
    "current_price_zone",
    "execution_permission",
    "defense_level",
    "reclaim_level",
    "pressure_level",
    "position_cap",
    "sector_confirmation_score",
    "opening_action",
    "opening_action_code",
    "allow_new_position",
    "urgency_score",
    "action_rationale",
]

WATCHLIST_POSITION_SIZING_COLUMNS = [
    "generated_at",
    "quote_time",
    "symbol",
    "stock_name",
    "current_price",
    "defense_level",
    "stop_distance_pct",
    "risk_budget_per_trade_pct",
    "risk_budget_position_pct",
    "model_position_cap",
    "suggested_new_position_pct",
    "estimated_loss_at_stop_pct",
    "allow_new_position",
    "opening_action",
    "execution_permission",
    "sizing_action_code",
    "sizing_rationale",
]

WATCHLIST_EXECUTION_SCORECARD_COLUMNS = [
    "action_code",
    "records",
    "settled_records",
    "pending_records",
    "avoided_loss_count",
    "missed_rebound_count",
    "risk_control_help_rate",
    "missed_rebound_rate",
    "avg_return_1d",
    "avg_return_3d",
    "avg_return_5d",
]

WATCHLIST_EXECUTION_LEDGER_COLUMNS = [
    "decision_date",
    "symbol",
    "stock_name",
    "reference_price",
    "defense_level",
    "opening_action",
    "allow_new_position",
    "suggested_new_position_pct",
    "outcome_status",
    "return_1d",
    "return_3d",
    "risk_triggered_after_decision",
    "execution_result_label",
]

WATCHLIST_LIVE_GATE_SCORECARD_COLUMNS = [
    "live_gate_action",
    "records",
    "settled_records",
    "pending_records",
    "avoided_loss_count",
    "missed_rebound_count",
    "confirmed_gain_count",
    "risk_control_help_rate",
    "missed_rebound_rate",
    "confirmed_gain_rate",
    "avg_return_1d",
    "avg_return_3d",
    "avg_return_5d",
]

WATCHLIST_LIVE_GATE_LEDGER_COLUMNS = [
    "decision_date",
    "symbol",
    "stock_name",
    "live_gate_action",
    "allow_intraday_execution",
    "allow_new_position",
    "max_position_cap",
    "reference_price",
    "outcome_status",
    "return_1d",
    "return_3d",
    "return_5d",
    "avoided_loss_flag",
    "missed_rebound_flag",
    "confirmed_gain_flag",
    "live_gate_result_label",
]

WATCHLIST_EXECUTION_INTRADAY_REVIEW_COLUMNS = [
    "generated_at",
    "decision_date",
    "quote_time",
    "symbol",
    "stock_name",
    "reference_price",
    "reference_price_source",
    "current_price",
    "low",
    "high",
    "defense_level",
    "reclaim_level",
    "opening_action_code",
    "same_day_return",
    "intraday_low_return_from_reference",
    "defense_broken_intraday",
    "reclaim_touched_intraday",
    "same_day_learning_label",
    "evidence",
]

WATCHLIST_TOMORROW_FEEDBACK_GATE_COLUMNS = [
    "generated_at",
    "gate_date",
    "symbol",
    "stock_name",
    "gate_level",
    "gate_action",
    "allow_new_position",
    "max_position_cap",
    "required_confirmation",
    "feedback_label",
    "feedback_score",
    "gate_reason",
    "evidence",
]

WATCHLIST_COMPOSITE_CONFIRMATION_GATE_COLUMNS = [
    "generated_at",
    "gate_date",
    "symbol",
    "stock_name",
    "composite_action",
    "allow_signal_upgrade",
    "allow_new_position",
    "max_position_cap",
    "required_confirmation",
    "confidence_score",
    "external_risk_level",
    "external_risk_score",
    "external_reliability_weight",
    "external_reliability_label",
    "market_volume_signal",
    "tomorrow_gate_action",
    "reason",
]

OVERNIGHT_US_SIGNAL_SCORECARD_COLUMNS = [
    "module_key",
    "external_risk_level",
    "suggested_gate_action",
    "records",
    "settled_records",
    "pending_records",
    "risk_warning_validated_count",
    "risk_warning_overcautious_count",
    "supportive_validated_count",
    "supportive_failed_count",
    "risk_warning_validation_rate",
    "risk_warning_overcautious_rate",
    "supportive_validation_rate",
    "supportive_failure_rate",
    "avg_return_1d",
    "avg_return_3d",
    "external_reliability_weight",
    "external_reliability_label",
    "external_reliability_reason",
]

OVERNIGHT_US_SIGNAL_LEDGER_COLUMNS = [
    "signal_date",
    "context_date",
    "symbol",
    "stock_name",
    "external_risk_level",
    "suggested_gate_action",
    "composite_action",
    "outcome_status",
    "return_1d",
    "return_3d",
    "return_5d",
    "signal_result_label",
]

WATCHLIST_LIVE_CONFIRMATION_GATE_COLUMNS = [
    "generated_at",
    "quote_time",
    "session_date",
    "symbol",
    "stock_name",
    "live_gate_action",
    "allow_intraday_execution",
    "allow_new_position",
    "max_position_cap",
    "required_confirmation",
    "confidence_score",
    "session_phase",
    "execution_mode",
    "composite_action",
    "opening_action_code",
    "current_price",
    "intraday_pct_change",
    "freshness_status",
    "reason",
]

WATCHLIST_PROFIT_RANK_COLUMNS = [
    "date",
    "rank",
    "symbol",
    "stock_name",
    "risk_adjusted_score",
    "rank_label",
    "action_label",
    "prob_up",
    "model_edge",
    "position_cap",
    "validation_score",
    "confidence_score",
    "confidence_grade",
    "bin_samples",
    "empirical_up_rate",
    "empirical_ci_low",
    "empirical_ci_high",
    "confidence_penalty",
    "empirical_ci_width",
    "current_vs_empirical_gap",
    "confidence_note",
    "sector_confirmation_score",
    "funding_alignment",
    "crowding_score",
    "execution_feedback_label",
    "execution_feedback_adjustment",
    "execution_feedback_note",
    "risk_flags",
    "score_reason",
]


def _frame_records(frame: pd.DataFrame, *, columns: list[str] | None = None, limit: int | None = None) -> list[dict[str, object]]:
    data = frame.copy()
    if columns is not None:
        keep = [column for column in columns if column in data.columns]
        data = data[keep]
    if limit is not None:
        data = data.head(limit)
    return json.loads(data.to_json(orient="records", force_ascii=False))


def _live_watchlist_payload(output_dir: Path) -> dict[str, object]:
    output_path = output_dir / "watchlist_intraday_snapshot.csv"
    try:
        frame = fetch_watchlist_intraday_snapshot(output_path=output_path)
        action_frame = build_watchlist_intraday_action(
            intraday_snapshot=frame,
            final_decisions=output_dir / "final_signal_decisions.csv",
            morning_plan=output_dir / "watchlist_morning_plan.csv",
            reversal_setup=output_dir / "watchlist_reversal_setup.csv",
            profit_rank=output_dir / "watchlist_profit_rank.csv",
            output_path=output_dir / "watchlist_intraday_action.csv",
        )
        gate_frame = build_session_signal_gate(
            output_path=output_dir / "session_signal_gate.csv",
            output_dir=output_dir,
            watchlist_intraday_snapshot=frame,
        )
        opening_frame = build_watchlist_opening_execution(
            output_path=output_dir / "watchlist_opening_execution.csv",
            intraday_snapshot=frame,
            morning_plan=output_dir / "watchlist_morning_plan.csv",
            intraday_action=action_frame,
            session_signal_gate=gate_frame,
        )
        sizing_frame = build_watchlist_position_sizing(
            output_path=output_dir / "watchlist_position_sizing.csv",
            opening_execution=opening_frame,
        )
        intraday_review_frame = build_watchlist_execution_intraday_review(
            output_path=output_dir / "watchlist_execution_intraday_review.csv",
            opening_execution=opening_frame,
            intraday_snapshot=frame,
            position_sizing=sizing_frame,
            generated_at=str(frame["generated_at"].iloc[0]) if not frame.empty and "generated_at" in frame.columns else _now_text(),
        )
        profit_rank_frame = build_watchlist_profit_rank(
            output_path=output_dir / "watchlist_profit_rank.csv",
            watchlist_path=output_dir / "watchlist_stock_focus.csv",
            final_decisions_path=output_dir / "final_signal_decisions.csv",
            focus_playbook_path=output_dir / "focus_stock_playbook.csv",
            prediction_confidence_path=output_dir / "prediction_confidence_intervals.csv",
            watchlist_symbol_model_selection_path=output_dir / "watchlist_symbol_model_selection.csv",
            live_scorecard_path=output_dir / "live_prediction_scorecard.csv",
            sector_confirmation_path=output_dir / "watchlist_sector_confirmation.csv",
            watchlist_execution_intraday_review_path=output_dir / "watchlist_execution_intraday_review.csv",
            generated_at=str(frame["generated_at"].iloc[0]) if not frame.empty and "generated_at" in frame.columns else _now_text(),
        )
        tomorrow_gate_frame = build_watchlist_tomorrow_feedback_gate(
            output_path=output_dir / "watchlist_tomorrow_feedback_gate.csv",
            agent_self_review=output_dir / "agent_daily_self_review.csv",
            watchlist_execution_intraday_review=intraday_review_frame,
            watchlist_execution_scorecard=output_dir / "watchlist_execution_scorecard.csv",
            watchlist_profit_rank=profit_rank_frame,
            generated_at=str(frame["generated_at"].iloc[0]) if not frame.empty and "generated_at" in frame.columns else _now_text(),
        )
        composite_gate_frame = build_watchlist_composite_confirmation_gate(
            output_path=output_dir / "watchlist_composite_confirmation_gate.csv",
            overnight_us_market_signal=output_dir / "overnight_us_market_signal.csv",
            overnight_signal_scorecard=output_dir / "overnight_us_signal_scorecard.csv",
            market_volume_signal=output_dir / "market_volume_signal.csv",
            watchlist_tomorrow_feedback_gate=tomorrow_gate_frame,
            watchlist_profit_rank=profit_rank_frame,
            watchlist_morning_plan=output_dir / "watchlist_morning_plan.csv",
            generated_at=str(frame["generated_at"].iloc[0]) if not frame.empty and "generated_at" in frame.columns else _now_text(),
        )
        live_gate_frame = build_watchlist_live_confirmation_gate(
            output_path=output_dir / "watchlist_live_confirmation_gate.csv",
            session_signal_gate=gate_frame,
            intraday_snapshot=frame,
            opening_execution=opening_frame,
            composite_confirmation_gate=composite_gate_frame,
            position_sizing=sizing_frame,
            generated_at=str(frame["generated_at"].iloc[0]) if not frame.empty and "generated_at" in frame.columns else _now_text(),
        )
        statuses = set(frame.get("quote_status", pd.Series(dtype=str)).dropna().astype(str)) if not frame.empty else set()
        source = "sina_live" if any(status == "live_sina" for status in statuses) else "eastmoney_live"
        fallback_reason = ""
        if "fallback_reason" in frame.columns and not frame["fallback_reason"].dropna().empty:
            fallback_reason = str(frame["fallback_reason"].dropna().iloc[0])
        return {
            "ok": True,
            "source": source,
            "generated_at": str(frame["generated_at"].iloc[0]) if not frame.empty and "generated_at" in frame.columns else _now_text(),
            "error": fallback_reason,
            "records": _frame_records(frame, columns=WATCHLIST_INTRADAY_COLUMNS, limit=12),
            "actions": _frame_records(action_frame, columns=WATCHLIST_INTRADAY_ACTION_COLUMNS, limit=12),
            "session_signal_gate": _frame_records(gate_frame, limit=4),
            "opening_execution": _frame_records(opening_frame, columns=WATCHLIST_OPENING_EXECUTION_COLUMNS, limit=12),
            "position_sizing": _frame_records(sizing_frame, columns=WATCHLIST_POSITION_SIZING_COLUMNS, limit=12),
            "intraday_execution_review": _frame_records(intraday_review_frame, columns=WATCHLIST_EXECUTION_INTRADAY_REVIEW_COLUMNS, limit=12),
            "tomorrow_feedback_gate": _frame_records(tomorrow_gate_frame, columns=WATCHLIST_TOMORROW_FEEDBACK_GATE_COLUMNS, limit=12),
            "composite_confirmation_gate": _frame_records(composite_gate_frame, columns=WATCHLIST_COMPOSITE_CONFIRMATION_GATE_COLUMNS, limit=12),
            "live_confirmation_gate": _frame_records(live_gate_frame, columns=WATCHLIST_LIVE_CONFIRMATION_GATE_COLUMNS, limit=12),
            "profit_rank": _frame_records(profit_rank_frame, columns=WATCHLIST_PROFIT_RANK_COLUMNS, limit=12),
        }
    except Exception as exc:  # pragma: no cover - network dependent
        cached = _records_from_csv(output_path, columns=WATCHLIST_INTRADAY_COLUMNS, limit=12, sort_by_date="quote_time")
        cached_actions = _records_from_csv(
            output_dir / "watchlist_intraday_action.csv",
            columns=WATCHLIST_INTRADAY_ACTION_COLUMNS,
            limit=12,
            sort_by_date="quote_time",
        )
        cached_opening = _records_from_csv(
            output_dir / "watchlist_opening_execution.csv",
            columns=WATCHLIST_OPENING_EXECUTION_COLUMNS,
            limit=12,
            sort_by_date="quote_time",
        )
        cached_sizing = _records_from_csv(
            output_dir / "watchlist_position_sizing.csv",
            columns=WATCHLIST_POSITION_SIZING_COLUMNS,
            limit=12,
            sort_by_date="quote_time",
        )
        cached_intraday_review = _records_from_csv(
            output_dir / "watchlist_execution_intraday_review.csv",
            columns=WATCHLIST_EXECUTION_INTRADAY_REVIEW_COLUMNS,
            limit=12,
            sort_by_date="quote_time",
        )
        cached_tomorrow_gate = _records_from_csv(output_dir / "watchlist_tomorrow_feedback_gate.csv", columns=WATCHLIST_TOMORROW_FEEDBACK_GATE_COLUMNS, limit=12)
        cached_composite_gate = _records_from_csv(output_dir / "watchlist_composite_confirmation_gate.csv", columns=WATCHLIST_COMPOSITE_CONFIRMATION_GATE_COLUMNS, limit=12)
        cached_live_gate = _records_from_csv(
            output_dir / "watchlist_live_confirmation_gate.csv",
            columns=WATCHLIST_LIVE_CONFIRMATION_GATE_COLUMNS,
            limit=12,
            sort_by_date="quote_time",
        )
        return {
            "ok": False,
            "source": "cache",
            "generated_at": cached[0].get("generated_at", "") if cached else "",
            "error": f"{type(exc).__name__}: {exc}",
            "records": cached,
            "actions": cached_actions,
            "opening_execution": cached_opening,
            "position_sizing": cached_sizing,
            "intraday_execution_review": cached_intraday_review,
            "tomorrow_feedback_gate": cached_tomorrow_gate,
            "composite_confirmation_gate": cached_composite_gate,
            "live_confirmation_gate": cached_live_gate,
        }


def _artifact_info(path: Path) -> dict[str, object]:
    return {
        "name": path.name,
        "url": f"/artifacts/{quote(path.name)}",
        "exists": path.exists(),
        "size": int(path.stat().st_size) if path.exists() else 0,
        "modified_at": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S") if path.exists() else "",
    }


def _format_stock_symbols(items: Iterable[str] | None) -> list[str]:
    if not items:
        return list(f"{symbol}:{name}" for symbol, name in DEFAULT_WATCHLIST_STOCKS.items())
    return list(items)


def _coerce_bool(value: object, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


@dataclass
class RefreshRuntime:
    output_dir: Path
    index_symbols: list[str] = field(default_factory=lambda: list(DEFAULT_INDEX_SYMBOLS))
    stock_symbols: list[str] = field(default_factory=lambda: list(f"{symbol}:{name}" for symbol, name in DEFAULT_WATCHLIST_STOCKS.items()))
    index_start_date: str | None = None
    stock_start_date: str = "20150101"
    end_date: str | None = None
    model_type: str = "logistic"
    run_validation_by_default: bool = False
    recency_weight_halflife_days: float | None = None
    recency_weight_min: float = 0.05
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _running: bool = field(default=False, init=False, repr=False)
    _last_message: str = field(default="System idle, waiting for refresh task...", init=False, repr=False)
    _last_error: str | None = field(default=None, init=False, repr=False)
    _last_traceback: str | None = field(default=None, init=False, repr=False)
    _last_started_at: str | None = field(default=None, init=False, repr=False)
    _last_finished_at: str | None = field(default=None, init=False, repr=False)
    _last_validation_mode: bool = field(default=False, init=False, repr=False)
    _events: list[str] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._append_event(self._last_message)

    def _append_event(self, message: str) -> None:
        timestamped = f"{_now_text()} {message}"
        self._events.append(timestamped)
        self._events = self._events[-80:]
        self._last_message = message

    def _progress(self, message: str) -> None:
        with self._lock:
            self._append_event(message)

    def trigger_refresh(self, *, run_validation: bool | None = None) -> tuple[bool, str]:
        with self._lock:
            if self._running:
                return False, "A refresh task is already running."
            selected_validation = self.run_validation_by_default if run_validation is None else bool(run_validation)
            self._running = True
            self._last_error = None
            self._last_traceback = None
            self._last_started_at = _now_text()
            self._last_finished_at = None
            self._last_validation_mode = selected_validation
            self._append_event("Refresh started by user.")
            self._thread = threading.Thread(
                target=self._run_refresh,
                kwargs={"run_validation": selected_validation},
                daemon=True,
                name="a-share-refresh-thread",
            )
            self._thread.start()
        return True, "Refresh triggered successfully."

    def _run_refresh(self, *, run_validation: bool) -> None:
        try:
            self._progress("Running full refresh task.")
            from .workflow import run_full_refresh
            run_full_refresh(
                output_dir=self.output_dir,
                index_symbols=self.index_symbols,
                stock_symbols=self.stock_symbols,
                index_start_date=self.index_start_date,
                stock_start_date=self.stock_start_date,
                end_date=self.end_date,
                model_type=self.model_type,
                run_validation=run_validation,
                recency_weight_halflife_days=self.recency_weight_halflife_days,
                recency_weight_min=self.recency_weight_min,
                progress_callback=self._progress,
            )
        except Exception as exc:  # pragma: no cover - exercised in runtime
            traceback_text = traceback.format_exc()
            print(traceback_text, file=sys.stderr, flush=True)
            with self._lock:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._last_traceback = traceback_text
                self._append_event(f"Refresh failed: {self._last_error}")
                self._last_finished_at = _now_text()
                self._running = False
                self._thread = None
            return

        with self._lock:
            self._append_event("Refresh completed successfully.")
            self._last_finished_at = _now_text()
            self._running = False
            self._thread = None

    def status_payload(self) -> dict[str, object]:
        with self._lock:
            runtime = {
                "running": self._running,
                "last_message": self._last_message,
                "last_error": self._last_error,
                "last_traceback": self._last_traceback,
                "last_started_at": self._last_started_at,
                "last_finished_at": self._last_finished_at,
                "last_validation_mode": self._last_validation_mode,
                "events": list(self._events),
            }

        manifest_path = self.output_dir / "system_manifest.json"
        manifest = _read_json(manifest_path)
        outputs = {
            "dashboard": _artifact_info(self.output_dir / "dashboard.html"),
            "report": _artifact_info(self.output_dir / "a_share_trend_report.txt"),
            "package": _artifact_info(self.output_dir / "a_share_prediction_package.zip"),
            "watchlist_stock_focus": _artifact_info(self.output_dir / "watchlist_stock_focus.csv"),
            "watchlist_stock_predictions_latest": _artifact_info(self.output_dir / "watchlist_stock_predictions_latest.csv"),
            "prediction_trade_gate": _artifact_info(self.output_dir / "prediction_trade_gate.csv"),
            "institution_holding_summary": _artifact_info(self.output_dir / "institution_holding_summary.csv"),
            "institution_holding_detail": _artifact_info(self.output_dir / "institution_holding_detail.csv"),
            "delivery_note": _artifact_info(self.output_dir / "DELIVERY_NOTE.md"),
            "email_subject": _artifact_info(self.output_dir / "a_share_email_subject.txt"),
            "email_summary": _artifact_info(self.output_dir / "a_share_email_summary.md"),
            "project_doc": _artifact_info(self.output_dir / "椤圭洰璇存槑鏂囨。.md"),
            "project_doc_record": _artifact_info(self.output_dir / "椤圭洰鏂囨。璁板綍.md"),
            "project_guide": _artifact_info(self.output_dir / "PROJECT_GUIDE.md"),
            "system_doc": _artifact_info(self.output_dir / "SYSTEM_DOCUMENTATION.md"),
            "model_accuracy_notes": _artifact_info(self.output_dir / "MODEL_ACCURACY_NOTES.md"),
            "quant_agent_optimization_plan": _artifact_info(self.output_dir / "QUANT_AGENT_OPTIMIZATION_PLAN.md"),
            "launcher_script": _artifact_info(self.output_dir / "start_a_share_system.ps1"),
            "health_check_script": _artifact_info(self.output_dir / "check_a_share_system.ps1"),
            "scheduled_refresh_runner": _artifact_info(self.output_dir / "run_a_share_refresh.ps1"),
            "scheduled_refresh_installer": _artifact_info(self.output_dir / "install_a_share_daily_task.ps1"),
            "scheduled_refresh_uninstaller": _artifact_info(self.output_dir / "uninstall_a_share_daily_task.ps1"),
            "scheduled_refresh_status_file": _artifact_info(self.output_dir / "scheduled_refresh_status.json"),
            "scheduled_refresh_log": _artifact_info(self.output_dir / "scheduled_refresh.log"),
            "data_health": _artifact_info(self.output_dir / "data_health.csv"),
            "data_freshness_audit": _artifact_info(self.output_dir / "data_freshness_audit.csv"),
            "agent_daily_self_review": _artifact_info(self.output_dir / "agent_daily_self_review.csv"),
            "session_signal_gate": _artifact_info(self.output_dir / "session_signal_gate.csv"),
            "quant_agent_state": _artifact_info(self.output_dir / "quant_agent_state.json"),
            "quant_agent_state_csv": _artifact_info(self.output_dir / "quant_agent_state.csv"),
            "industry_model_diagnostics": _artifact_info(self.output_dir / "industry_model_diagnostics.json"),
            "industry_model_diagnostics_csv": _artifact_info(self.output_dir / "industry_model_diagnostics.csv"),
            "market_volume_signal": _artifact_info(self.output_dir / "market_volume_signal.json"),
            "market_volume_signal_csv": _artifact_info(self.output_dir / "market_volume_signal.csv"),
            "watchlist_intraday_snapshot": _artifact_info(self.output_dir / "watchlist_intraday_snapshot.csv"),
            "watchlist_intraday_action": _artifact_info(self.output_dir / "watchlist_intraday_action.csv"),
            "watchlist_opening_execution": _artifact_info(self.output_dir / "watchlist_opening_execution.csv"),
            "watchlist_position_sizing": _artifact_info(self.output_dir / "watchlist_position_sizing.csv"),
            "watchlist_live_confirmation_gate": _artifact_info(self.output_dir / "watchlist_live_confirmation_gate.csv"),
            "watchlist_live_gate_ledger": _artifact_info(self.output_dir / "watchlist_live_gate_ledger.csv"),
            "watchlist_live_gate_scorecard": _artifact_info(self.output_dir / "watchlist_live_gate_scorecard.csv"),
            "watchlist_execution_intraday_review": _artifact_info(self.output_dir / "watchlist_execution_intraday_review.csv"),
            "watchlist_tomorrow_feedback_gate": _artifact_info(self.output_dir / "watchlist_tomorrow_feedback_gate.csv"),
            "watchlist_composite_confirmation_gate": _artifact_info(self.output_dir / "watchlist_composite_confirmation_gate.csv"),
            "overnight_us_signal_ledger": _artifact_info(self.output_dir / "overnight_us_signal_ledger.csv"),
            "overnight_us_signal_scorecard": _artifact_info(self.output_dir / "overnight_us_signal_scorecard.csv"),
            "watchlist_execution_ledger": _artifact_info(self.output_dir / "watchlist_execution_ledger.csv"),
            "watchlist_execution_scorecard": _artifact_info(self.output_dir / "watchlist_execution_scorecard.csv"),
            "runtime_dependency_health": _artifact_info(self.output_dir / "runtime_dependency_health.json"),
            "runtime_dependency_health_csv": _artifact_info(self.output_dir / "runtime_dependency_health.csv"),
            "market_regime_validation": _artifact_info(self.output_dir / "market_regime_validation.csv"),
            "market_regime_daily": _artifact_info(self.output_dir / "market_regime_daily.csv"),
            "market_regime_trade_gate": _artifact_info(self.output_dir / "market_regime_trade_gate.csv"),
            "market_regime_threshold_delta_lookup": _artifact_info(self.output_dir / "market_regime_threshold_delta_lookup.csv"),
            "market_regime_threshold_stability": _artifact_info(self.output_dir / "market_regime_threshold_stability.csv"),
            "model_selection": _artifact_info(self.output_dir / "model_selection_scorecard.csv"),
            "model_health": _artifact_info(self.output_dir / "model_health.csv"),
            "prediction_reliability_alerts": _artifact_info(self.output_dir / "prediction_reliability_alerts.csv"),
            "final_signal_decisions": _artifact_info(self.output_dir / "final_signal_decisions.csv"),
            "prediction_confidence_intervals": _artifact_info(self.output_dir / "prediction_confidence_intervals.csv"),
            "daily_decision_snapshot": _artifact_info(self.output_dir / "daily_decision_snapshot.csv"),
            "model_feature_importance": _artifact_info(self.output_dir / "model_feature_importance.csv"),
            "latest_signal_explanations": _artifact_info(self.output_dir / "latest_signal_explanations.csv"),
            "probability_calibration_summary": _artifact_info(self.output_dir / "probability_calibration_summary.csv"),
            "probability_calibration_application": _artifact_info(self.output_dir / "probability_calibration_application.csv"),
            "probability_calibration_method_comparison": _artifact_info(self.output_dir / "probability_calibration_method_comparison.csv"),
            "probability_calibration_bins": _artifact_info(self.output_dir / "probability_calibration_bins.csv"),
            "index_symbol_model_selection": _artifact_info(self.output_dir / "index_symbol_model_selection.csv"),
            "watchlist_symbol_model_selection": _artifact_info(self.output_dir / "watchlist_symbol_model_selection.csv"),
            "market_context_snapshot": _artifact_info(self.output_dir / "international_context_latest.csv"),
            "overnight_us_market_signal": _artifact_info(self.output_dir / "overnight_us_market_signal.csv"),
            "overnight_us_signal_ledger": _artifact_info(self.output_dir / "overnight_us_signal_ledger.csv"),
            "overnight_us_signal_scorecard": _artifact_info(self.output_dir / "overnight_us_signal_scorecard.csv"),
            "market_context_history": _artifact_info(self.output_dir / "international_market_context.csv"),
            "policy_international_matrix": _artifact_info(self.output_dir / "policy_international_matrix.csv"),
            "focus_stock_playbook": _artifact_info(self.output_dir / "focus_stock_playbook.csv"),
            "watchlist_profit_rank": _artifact_info(self.output_dir / "watchlist_profit_rank.csv"),
            "watchlist_sector_confirmation": _artifact_info(self.output_dir / "watchlist_sector_confirmation.csv"),
            "watchlist_reversal_setup": _artifact_info(self.output_dir / "watchlist_reversal_setup.csv"),
            "watchlist_morning_plan": _artifact_info(self.output_dir / "watchlist_morning_plan.csv"),
            "watchlist_move_attribution": _artifact_info(self.output_dir / "watchlist_move_attribution.csv"),
            "watchlist_event_evidence": _artifact_info(self.output_dir / "watchlist_event_evidence.csv"),
            "watchlist_event_impact": _artifact_info(self.output_dir / "watchlist_event_impact.csv"),
            "ledger": _artifact_info(self.output_dir / "live_prediction_ledger.csv"),
            "scorecard": _artifact_info(self.output_dir / "live_prediction_scorecard.csv"),
            "pending": _artifact_info(self.output_dir / "live_prediction_pending.csv"),
        }
        recent_artifacts = [
            _artifact_info(path)
            for path in sorted(self.output_dir.glob("*"), key=lambda item: item.stat().st_mtime if item.exists() else 0, reverse=True)
            if path.is_file()
        ][:12]
        return {
            "runtime": runtime,
            "manifest": manifest,
            "outputs": outputs,
            "scheduled_refresh_status": _read_json(self.output_dir / "scheduled_refresh_status.json"),
            "quant_agent_state": _read_json(self.output_dir / "quant_agent_state.json"),
            "quant_agent_state_csv": _records_from_csv(self.output_dir / "quant_agent_state.csv", limit=100),
            "industry_model_diagnostics": _read_json(self.output_dir / "industry_model_diagnostics.json"),
            "industry_model_diagnostics_csv": _records_from_csv(
                self.output_dir / "industry_model_diagnostics.csv",
                columns=[
                    "diagnostic_code",
                    "severity",
                    "status",
                    "evidence",
                    "metric_value",
                    "threshold",
                    "recommended_action",
                    "owner_stage",
                ],
                limit=12,
            ),
            "market_volume_signal": _read_json(self.output_dir / "market_volume_signal.json"),
            "market_volume_signal_csv": _records_from_csv(self.output_dir / "market_volume_signal.csv", limit=20),
            "session_signal_gate": _records_from_csv(
                self.output_dir / "session_signal_gate.csv",
                columns=[
                    "generated_at",
                    "session_date",
                    "session_phase",
                    "daily_model_date",
                    "live_reference_date",
                    "daily_signal_scope",
                    "current_day_live_available",
                    "execution_mode",
                    "blocks_current_day_confirmation",
                    "recommended_action",
                    "evidence",
                ],
                limit=4,
            ),
            "runtime_dependency_health": _read_json(self.output_dir / "runtime_dependency_health.json"),
            "runtime_dependency_health_csv": _records_from_csv(
                self.output_dir / "runtime_dependency_health.csv",
                columns=["package", "available", "version", "purpose", "error"],
                limit=12,
            ),
            "recent_artifacts": recent_artifacts,
            "latest_index_predictions": _records_from_csv(
                self.output_dir / "a_share_index_predictions_latest.csv",
                columns=["date", "symbol", "index_name", "close", "prob_up", "threshold", "signal_text"],
                limit=8,
            ),
            "watchlist_priority_view": _build_watchlist_priority_view(self.output_dir),
            "watchlist_intraday_snapshot": _records_from_csv(
                self.output_dir / "watchlist_intraday_snapshot.csv",
                columns=WATCHLIST_INTRADAY_COLUMNS,
                limit=12,
                sort_by_date="quote_time",
            ),
            "watchlist_intraday_action": _records_from_csv(
                self.output_dir / "watchlist_intraday_action.csv",
                columns=WATCHLIST_INTRADAY_ACTION_COLUMNS,
                limit=12,
                sort_by_date="quote_time",
            ),
            "watchlist_opening_execution": _records_from_csv(
                self.output_dir / "watchlist_opening_execution.csv",
                columns=WATCHLIST_OPENING_EXECUTION_COLUMNS,
                limit=12,
                sort_by_date="quote_time",
            ),
            "watchlist_position_sizing": _records_from_csv(
                self.output_dir / "watchlist_position_sizing.csv",
                columns=WATCHLIST_POSITION_SIZING_COLUMNS,
                limit=12,
                sort_by_date="quote_time",
            ),
            "watchlist_live_confirmation_gate": _records_from_csv(
                self.output_dir / "watchlist_live_confirmation_gate.csv",
                columns=WATCHLIST_LIVE_CONFIRMATION_GATE_COLUMNS,
                limit=12,
                sort_by_date="quote_time",
            ),
            "watchlist_live_gate_scorecard": _records_from_csv(
                self.output_dir / "watchlist_live_gate_scorecard.csv",
                columns=WATCHLIST_LIVE_GATE_SCORECARD_COLUMNS,
                limit=12,
            ),
            "watchlist_live_gate_ledger": _records_from_csv(
                self.output_dir / "watchlist_live_gate_ledger.csv",
                columns=WATCHLIST_LIVE_GATE_LEDGER_COLUMNS,
                limit=16,
                sort_by_date="decision_date",
            ),
            "watchlist_execution_intraday_review": _records_from_csv(
                self.output_dir / "watchlist_execution_intraday_review.csv",
                columns=WATCHLIST_EXECUTION_INTRADAY_REVIEW_COLUMNS,
                limit=12,
                sort_by_date="quote_time",
            ),
            "watchlist_tomorrow_feedback_gate": _records_from_csv(
                self.output_dir / "watchlist_tomorrow_feedback_gate.csv",
                columns=WATCHLIST_TOMORROW_FEEDBACK_GATE_COLUMNS,
                limit=12,
            ),
            "watchlist_composite_confirmation_gate": _records_from_csv(
                self.output_dir / "watchlist_composite_confirmation_gate.csv",
                columns=WATCHLIST_COMPOSITE_CONFIRMATION_GATE_COLUMNS,
                limit=12,
            ),
            "overnight_us_signal_scorecard": _records_from_csv(
                self.output_dir / "overnight_us_signal_scorecard.csv",
                columns=OVERNIGHT_US_SIGNAL_SCORECARD_COLUMNS,
                limit=12,
            ),
            "overnight_us_signal_ledger": _records_from_csv(
                self.output_dir / "overnight_us_signal_ledger.csv",
                columns=OVERNIGHT_US_SIGNAL_LEDGER_COLUMNS,
                limit=16,
                sort_by_date="signal_date",
            ),
            "watchlist_execution_scorecard": _records_from_csv(
                self.output_dir / "watchlist_execution_scorecard.csv",
                columns=WATCHLIST_EXECUTION_SCORECARD_COLUMNS,
                limit=12,
            ),
            "watchlist_execution_ledger": _records_from_csv(
                self.output_dir / "watchlist_execution_ledger.csv",
                columns=WATCHLIST_EXECUTION_LEDGER_COLUMNS,
                limit=16,
                sort_by_date="decision_date",
            ),
            "watchlist_focus": _records_from_csv(
                self.output_dir / "watchlist_stock_focus.csv",
                columns=[
                    "date",
                    "symbol",
                    "stock_name",
                    "close",
                    "pct_change",
                    "prob_up",
                    "threshold",
                    "signal_text",
                    "technical_state",
                    "risk_level",
                ],
                limit=12,
            ),
            "market_context": _records_from_csv(
                self.output_dir / "international_context_latest.csv",
                columns=["context_name", "date", "return_1d", "return_5d", "return_20d", "view"],
                limit=8,
            ),
            "overnight_us_market_signal": _records_from_csv(
                self.output_dir / "overnight_us_market_signal.csv",
                columns=[
                    "context_date",
                    "primary_context",
                    "return_1d",
                    "return_5d",
                    "external_risk_level",
                    "external_risk_score",
                    "overnight_bias",
                    "suggested_gate_action",
                    "affected_themes",
                    "evidence",
                ],
                limit=4,
            ),
            "policy_international_matrix": _records_from_csv(
                self.output_dir / "policy_international_matrix.csv",
                columns=[
                    "layer",
                    "theme",
                    "item",
                    "stance",
                    "priority",
                    "score",
                    "market_evidence",
                    "international_basis",
                    "risk_note",
                    "action",
                ],
                limit=24,
            ),
            "focus_stock_playbook": _records_from_csv(
                self.output_dir / "focus_stock_playbook.csv",
                columns=[
                    "generated_at",
                    "as_of",
                    "symbol",
                    "stock_name",
                    "final_decision",
                    "prob_up",
                    "position_cap",
                    "confidence_grade",
                    "entry_condition",
                    "invalidation_condition",
                    "risk_controls",
                    "top_positive_factors",
                    "top_negative_factors",
                ],
                limit=8,
            ),
            "watchlist_profit_rank": _records_from_csv(
                self.output_dir / "watchlist_profit_rank.csv",
                columns=WATCHLIST_PROFIT_RANK_COLUMNS,
                limit=12,
            ),
            "watchlist_sector_confirmation": _records_from_csv(
                self.output_dir / "watchlist_sector_confirmation.csv",
                columns=[
                    "generated_at",
                    "as_of",
                    "symbol",
                    "stock_name",
                    "confirmation_score",
                    "confirmation_label",
                    "funding_alignment",
                    "matched_industries",
                    "matched_concepts",
                    "industry_flow_view",
                    "concept_flow_view",
                    "divergence_flags",
                    "score_reason",
                ],
                limit=12,
            ),
            "watchlist_reversal_setup": _records_from_csv(
                self.output_dir / "watchlist_reversal_setup.csv",
                columns=[
                    "stock_name",
                    "move_setup",
                    "pct_change",
                    "historical_reversal_prob",
                    "blended_next_day_up_prob",
                    "expected_next_return",
                    "evidence_grade",
                    "setup_label",
                    "action_label",
                    "key_levels",
                    "risk_note",
                    "analog_summary",
                ],
                limit=12,
            ),
            "watchlist_morning_plan": _records_from_csv(
                self.output_dir / "watchlist_morning_plan.csv",
                columns=[
                    "as_of",
                    "stock_name",
                    "morning_bias_score",
                    "morning_stance",
                    "primary_action",
                    "defense_level",
                    "reclaim_level",
                    "pressure_level",
                    "gap_up_plan",
                    "flat_open_plan",
                    "gap_down_plan",
                    "confirmation_trigger",
                    "risk_trigger",
                    "position_guidance",
                    "tomorrow_gate_level",
                    "tomorrow_gate_action",
                    "tomorrow_allow_new_position",
                    "tomorrow_max_position_cap",
                    "tomorrow_required_confirmation",
                    "tomorrow_gate_reason",
                    "reason",
                ],
                limit=12,
            ),
            "watchlist_move_attribution": _records_from_csv(
                self.output_dir / "watchlist_move_attribution.csv",
                columns=[
                    "generated_at",
                    "date",
                    "symbol",
                    "stock_name",
                    "pct_change",
                    "move_label",
                    "primary_driver",
                    "event_severity",
                    "turnover",
                    "amount_billion",
                    "amount_ratio_vs_20d",
                    "volume_price_view",
                    "crowding_view",
                    "model_view",
                    "event_evidence_count",
                    "top_event_titles",
                    "attribution_summary",
                ],
                limit=12,
            ),
            "watchlist_event_evidence": _records_from_csv(
                self.output_dir / "watchlist_event_evidence.csv",
                columns=[
                    "stock_name",
                    "event_time",
                    "event_source",
                    "event_type",
                    "event_title",
                    "event_tags",
                    "sentiment_tag",
                    "relevance_score",
                    "publisher",
                    "url",
                ],
                limit=24,
            ),
            "watchlist_event_impact": _records_from_csv(
                self.output_dir / "watchlist_event_impact.csv",
                columns=[
                    "stock_name",
                    "event_time",
                    "event_title",
                    "event_scope",
                    "base_trade_date",
                    "base_day_pct_change",
                    "return_1d",
                    "return_3d",
                    "return_5d",
                    "impact_status",
                    "event_impact_score",
                    "impact_label",
                ],
                limit=24,
            ),
            "prediction_trade_gate": _records_from_csv(
                self.output_dir / "prediction_trade_gate.csv",
                columns=[
                    "module_name",
                    "trade_gate",
                    "tradable_ratio",
                    "tradable_count",
                    "blocked_count",
                    "avg_prob_up",
                    "avg_prob_edge",
                    "alert_level",
                    "alert_score",
                    "recommended_action",
                    "trade_gate_note",
                ],
                limit=12,
            ),
            "institution_holding_summary": _records_from_csv(
                self.output_dir / "institution_holding_summary.csv",
                columns=[
                    "institution_profile",
                    "stock_count",
                    "tradable_stock_count",
                    "blocked_stock_count",
                    "tradable_ratio",
                    "avg_pct_change",
                    "avg_return_5d",
                    "avg_return_20d",
                    "avg_return_60d",
                    "avg_prob_up",
                    "trend_bias",
                    "top_stocks",
                    "blocked_tickers",
                    "avg_position_cap",
                    "max_position_cap",
                ],
                limit=12,
            ),
            "institution_holding_detail": _records_from_csv(
                self.output_dir / "institution_holding_detail.csv",
                columns=[
                    "stock_name",
                    "institution_profiles",
                    "primary_institution_profile",
                    "position_cap",
                    "prob_up",
                    "return_5d",
                    "return_20d",
                    "return_60d",
                    "trend_hint",
                    "final_decision",
                    "risk_level",
                    "technical_state",
                ],
                limit=18,
            ),
            "model_health": _records_from_csv(
                self.output_dir / "model_health.csv",
                columns=["module_name", "model_type", "health_score", "health_level", "signal_permission", "reason"],
                limit=12,
            ),
            "market_regime_validation": _records_from_csv(self.output_dir / "market_regime_validation.csv", limit=30),
            "market_regime_daily": _records_from_csv(self.output_dir / "market_regime_daily.csv", limit=30, sort_by_date="date"),
            "market_regime_trade_gate": _records_from_csv(self.output_dir / "market_regime_trade_gate.csv", limit=10),
            "market_regime_threshold_delta_lookup": _records_from_csv(self.output_dir / "market_regime_threshold_delta_lookup.csv", limit=30),
            "market_regime_threshold_stability": _records_from_csv(
                self.output_dir / "market_regime_threshold_stability.csv",
                columns=[
                    "module_key",
                    "regime_dimension",
                    "regime",
                    "threshold_delta",
                    "window",
                    "passed_windows",
                    "required_windows",
                    "promotion_passed_windows",
                    "promotion_required_windows",
                    "promotion_missing_windows",
                    "stability_score",
                    "promotion_status",
                    "promotion_reason",
                ],
                limit=30,
            ),
            "data_freshness_audit": _records_from_csv(
                self.output_dir / "data_freshness_audit.csv",
                columns=[
                    "artifact_name",
                    "module_key",
                    "freshness_scope",
                    "entity_name",
                    "symbol",
                    "source_date",
                    "reference_date",
                    "lag_days",
                    "observed_reference_date",
                    "observed_lag_days",
                    "observed_freshness_level",
                    "freshness_level",
                    "blocks_prediction",
                    "issue",
                    "recommended_action",
                ],
                limit=36,
            ),
            "watchlist_freshness_summary": _build_watchlist_freshness_summary(self.output_dir),
            "watchlist_dependency_freshness_gate": _build_watchlist_dependency_freshness_gate(self.output_dir),
            "agent_daily_self_review": _records_from_csv(
                self.output_dir / "agent_daily_self_review.csv",
                columns=[
                    "review_type",
                    "priority",
                    "subject",
                    "status",
                    "priority_score",
                    "evidence",
                    "failure_or_risk",
                    "tomorrow_action",
                    "source_files",
                ],
                limit=48,
            ),
            "data_health": _records_from_csv(
                self.output_dir / "data_health.csv",
                columns=[
                    "artifact_name",
                    "category",
                    "health_level",
                    "health_score",
                    "latest_date",
                    "days_since_latest",
                    "row_count",
                    "min_rows",
                    "blocks_prediction",
                    "issue",
                    "recommended_action",
                ],
                limit=18,
            ),
            "prediction_reliability_alerts": _records_from_csv(
                self.output_dir / "prediction_reliability_alerts.csv",
                columns=[
                    "module_name",
                    "model_type",
                    "alert_score",
                    "alert_level",
                    "recommended_action",
                    "health_score",
                    "calibration_level",
                    "live_settled_records",
                    "live_accuracy",
                    "evidence",
                ],
                limit=12,
            ),
            "final_signal_decisions": _records_from_csv(
                self.output_dir / "final_signal_decisions.csv",
                columns=[
                    "module_name",
                    "symbol",
                    "entity_name",
                    "prob_up",
                    "raw_threshold_before_regime",
                    "threshold",
                    "regime_threshold_delta",
                    "regime_threshold_action",
                    "threshold_before_overnight",
                    "overnight_threshold_delta",
                    "overnight_external_risk_score",
                    "overnight_gate_action",
                    "overnight_risk_sensitive",
                    "prob_edge",
                    "current_market_regime",
                    "regime_gate",
                    "regime_position_multiplier",
                    "alert_level",
                    "freshness_source_date",
                    "freshness_reference_date",
                    "freshness_lag_days",
                    "freshness_gate",
                    "final_decision",
                    "position_cap",
                    "recommended_action",
                ],
                limit=18,
            ),
            "prediction_confidence_intervals": _records_from_csv(
                self.output_dir / "prediction_confidence_intervals.csv",
                columns=[
                    "module_name",
                    "symbol",
                    "entity_name",
                    "final_decision",
                    "current_prob_up",
                    "prob_bin",
                    "bin_samples",
                    "empirical_up_rate",
                    "empirical_ci_low",
                    "empirical_ci_high",
                    "current_vs_empirical_gap",
                    "confidence_grade",
                    "confidence_note",
                ],
                limit=18,
            ),
            "daily_decision_snapshot": _records_from_csv(
                self.output_dir / "daily_decision_snapshot.csv",
                columns=[
                    "generated_at",
                    "as_of",
                    "section",
                    "priority",
                    "item",
                    "symbol",
                    "stance",
                    "action",
                    "priority_score",
                    "prob_up",
                    "confidence",
                    "evidence",
                    "risk_note",
                ],
                limit=24,
            ),
            "model_feature_importance": _records_from_csv(
                self.output_dir / "model_feature_importance.csv",
                columns=[
                    "module_name",
                    "model_type",
                    "selected_symbols",
                    "feature_rank",
                    "feature_label",
                    "feature_group",
                    "importance",
                    "signed_sensitivity",
                    "direction_if_feature_rises",
                ],
                limit=24,
            ),
            "latest_signal_explanations": _records_from_csv(
                self.output_dir / "latest_signal_explanations.csv",
                columns=[
                    "module_name",
                    "entity_name",
                    "prob_up",
                    "threshold",
                    "final_decision",
                    "feature_rank",
                    "feature_label",
                    "feature_group",
                    "standardized_value",
                    "contribution",
                    "contribution_direction",
                    "explanation_note",
                ],
                limit=36,
            ),
            "probability_calibration": _records_from_csv(
                self.output_dir / "probability_calibration_summary.csv",
                columns=[
                    "module_name",
                    "model_type",
                    "samples",
                    "ece",
                    "brier_score",
                    "prob_std",
                    "calibration_level",
                    "calibration_note",
                ],
                limit=12,
            ),
            "probability_calibration_application": _records_from_csv(
                self.output_dir / "probability_calibration_application.csv",
                columns=[
                    "module_name",
                    "model_type",
                    "method",
                    "validation_samples",
                    "prediction_rows",
                    "raw_prob_mean",
                    "calibrated_prob_mean",
                    "mean_abs_delta",
                    "signal_changes",
                    "reason",
                ],
                limit=12,
            ),
            "probability_calibration_method_comparison": _records_from_csv(
                self.output_dir / "probability_calibration_method_comparison.csv",
                columns=[
                    "module_name",
                    "model_type",
                    "method",
                    "method_rank",
                    "evaluation_samples",
                    "ece",
                    "brier_score",
                    "log_loss",
                    "auc",
                    "ece_lift_vs_raw",
                    "brier_lift_vs_raw",
                    "is_best_method",
                    "passes_promotion_guard",
                    "recommended_action",
                    "module_promotion_status",
                ],
                limit=18,
            ),
            "system_health": build_system_health(output_dir=self.output_dir, check_api=False),
            "live_scorecard": _records_from_csv(
                self.output_dir / "live_prediction_scorecard.csv",
                columns=[
                    "module_name",
                    "model_type",
                    "window",
                    "total_records",
                    "pending_records",
                    "settled_records",
                    "accuracy",
                    "auc",
                    "signal_total_return",
                ],
                limit=12,
            ),
        }


def _render_app_html(status: dict[str, object], *, host: str, port: int) -> str:
    initial_status = json.dumps(status, ensure_ascii=False)
    title = "A-Share Local Control Room"
    iframe_url = status.get("outputs", {}).get("dashboard", {}).get("url", "/artifacts/dashboard.html")
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      --bg: #f5f5f7;
      --paper: rgba(255, 255, 255, 0.82);
      --paper-strong: #ffffff;
      --ink: #1d1d1f;
      --muted: #6e6e73;
      --line: rgba(0, 0, 0, 0.08);
      --accent: #0071e3;
      --accent-strong: #0057b8;
      --warn: #bf6a02;
      --danger: #d70015;
      --shadow: 0 18px 55px rgba(0, 0, 0, 0.08);
      --soft-shadow: 0 8px 30px rgba(0, 0, 0, 0.06);
      --radius: 18px;
      --mono: "Cascadia Code", "SFMono-Regular", Consolas, monospace;
      --serif: "Noto Serif SC", "Source Han Serif SC", "Songti SC", serif;
      --sans: "Noto Sans SC", "Microsoft YaHei UI", sans-serif;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      color: var(--ink);
      font-family: var(--sans);
      background: var(--bg);
      -webkit-font-smoothing: antialiased;
    }}
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 40;
      backdrop-filter: saturate(180%) blur(20px);
      background: rgba(251, 251, 253, 0.78);
      border-bottom: 1px solid var(--line);
    }}
    .topbar-inner {{
      width: min(1440px, calc(100vw - 32px));
      min-height: 46px;
      margin: 0 auto;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      font-size: 12px;
      color: var(--muted);
    }}
    .brand-mark {{
      color: var(--ink);
      font-size: 13px;
      font-weight: 700;
      letter-spacing: 0;
      white-space: nowrap;
    }}
    .topbar nav {{
      display: flex;
      align-items: center;
      gap: 22px;
      overflow: auto;
      white-space: nowrap;
    }}
    .topbar a {{
      color: var(--muted);
      text-decoration: none;
      transition: color 160ms ease;
    }}
    .topbar a:hover {{ color: var(--ink); }}
    .shell {{
      width: min(1440px, calc(100vw - 32px));
      margin: 18px auto 28px;
      display: grid;
      gap: 16px;
    }}
    .hero {{
      background: linear-gradient(180deg, rgba(255, 255, 255, 0.94), rgba(255, 255, 255, 0.78));
      border: 1px solid var(--line);
      border-radius: 28px;
      box-shadow: var(--shadow);
      padding: 36px;
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(340px, 0.85fr);
      gap: 28px;
      overflow: hidden;
    }}
    .eyebrow {{
      font-size: 12px;
      letter-spacing: 0;
      text-transform: uppercase;
      color: var(--muted);
      margin-bottom: 12px;
      font-weight: 700;
    }}
    h1 {{
      font-family: var(--sans);
      font-size: clamp(34px, 4vw, 58px);
      line-height: 1.03;
      margin: 0 0 14px;
      letter-spacing: 0;
    }}
    .hero p {{
      margin: 0;
      color: var(--muted);
      line-height: 1.7;
      font-size: 15px;
      max-width: 760px;
    }}
    .hero-meta {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      align-content: start;
    }}
    .meta-card, .panel {{
      background: var(--paper);
      border: 1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--soft-shadow);
      backdrop-filter: saturate(150%) blur(18px);
    }}
    .meta-card {{ padding: 16px 18px; }}
    .meta-card strong {{
      display: block;
      font-size: 12px;
      letter-spacing: 0;
      color: var(--muted);
      margin-bottom: 8px;
      text-transform: uppercase;
    }}
    .meta-card span {{
      display: block;
      font-size: 19px;
      font-weight: 700;
      overflow-wrap: anywhere;
    }}
    .controls {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-top: 22px;
    }}
    button, .link-btn {{
      border: 0;
      border-radius: 999px;
      padding: 12px 18px;
      font-size: 14px;
      font-weight: 700;
      cursor: pointer;
      transition: transform 160ms ease, box-shadow 160ms ease, opacity 160ms ease, background 160ms ease;
      text-decoration: none;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }}
    button:hover, .link-btn:hover {{ transform: translateY(-1px); }}
    button:disabled {{ cursor: wait; opacity: 0.58; }}
    .primary {{
      color: white;
      background: var(--accent);
      box-shadow: 0 12px 24px rgba(0, 113, 227, 0.22);
    }}
    .secondary {{
      color: var(--ink);
      background: rgba(255, 255, 255, 0.72);
      border: 1px solid var(--line);
    }}
    .grid {{ display: grid; gap: 16px; }}
    .grid.two {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    .panel {{
      padding: 22px;
      overflow: hidden;
    }}
    .panel h2 {{
      font-family: var(--sans);
      margin: 0 0 12px;
      font-size: 21px;
      letter-spacing: 0;
    }}
    .panel p {{
      color: var(--muted);
      line-height: 1.65;
      margin: 0 0 12px;
    }}
    .status-pill {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 700;
      background: rgba(0, 113, 227, 0.10);
      color: var(--accent-strong);
    }}
    .status-pill.warn {{
      background: rgba(191, 106, 2, 0.12);
      color: var(--warn);
    }}
    .status-pill.danger {{
      background: rgba(215, 0, 21, 0.10);
      color: var(--danger);
    }}
    .kv {{
      display: grid;
      grid-template-columns: 110px 1fr;
      gap: 8px 14px;
      font-size: 14px;
      line-height: 1.6;
    }}
    .kv dt {{ color: var(--muted); font-weight: 700; }}
    .kv dd {{ margin: 0; overflow-wrap: anywhere; }}
    .artifact-list {{ display: grid; gap: 10px; }}
    .artifact-item {{
      display: flex;
      justify-content: space-between;
      gap: 12px;
      padding: 12px 14px;
      border-radius: 14px;
      background: rgba(255, 255, 255, 0.68);
      border: 1px solid var(--line);
    }}
    .artifact-item a {{
      color: var(--ink);
      font-weight: 700;
      text-decoration: none;
    }}
    .artifact-item small {{
      color: var(--muted);
      font-family: var(--mono);
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      font-size: 12px;
      letter-spacing: 0;
      text-transform: uppercase;
      color: var(--muted);
      white-space: nowrap;
    }}
    tr:hover td {{ background: rgba(0, 113, 227, 0.035); }}
    .log {{
      min-height: 180px;
      max-height: 320px;
      overflow: auto;
      border-radius: 18px;
      padding: 14px;
      background: #1d1d1f;
      color: #f5f5f7;
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.65;
      white-space: pre-wrap;
    }}
    iframe {{
      width: 100%;
      min-height: 980px;
      border: 0;
      border-radius: 20px;
      background: white;
    }}
    .muted {{ color: var(--muted); }}
    .freshness-strip {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin: 12px 0 16px;
    }}
    .freshness-card {{
      min-height: 104px;
      padding: 12px 14px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: rgba(255, 255, 255, 0.66);
    }}
    .freshness-card.warn {{
      border-color: rgba(191, 106, 2, 0.28);
      background: rgba(191, 106, 2, 0.08);
    }}
    .freshness-card.ok {{
      border-color: rgba(0, 113, 227, 0.20);
      background: rgba(0, 113, 227, 0.06);
    }}
    .freshness-card .label {{
      color: var(--muted);
      font-size: 12px;
      font-weight: 700;
      margin-bottom: 6px;
    }}
    .freshness-card strong {{
      display: block;
      font-size: 17px;
      line-height: 1.35;
      overflow-wrap: anywhere;
    }}
    .freshness-card small {{
      display: block;
      margin-top: 8px;
      color: var(--muted);
      line-height: 1.45;
    }}
    [id$="-table"], #artifact-list {{ overflow-x: auto; }}
    @media (max-width: 1100px) {{
      .hero, .grid.two, .freshness-strip {{ grid-template-columns: 1fr; }}
      .hero-meta {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 720px) {{
      .shell {{ width: min(100vw - 20px, 1440px); }}
      .topbar-inner {{ width: min(100vw - 20px, 1440px); }}
      .topbar nav {{ gap: 14px; }}
      .hero, .panel {{ padding: 18px; }}
      .hero-meta {{ grid-template-columns: 1fr; }}
      .controls {{ flex-direction: column; }}
      button, .link-btn {{ width: 100%; }}
      iframe {{ min-height: 720px; }}
    }}
  </style>
</head>
<body>
  <header class="topbar">
    <div class="topbar-inner">
      <a class="brand-mark" href="#">A-Share Quant</a>
      <nav aria-label="涓昏鍖哄煙">
        <a href="#watchlist-section">涓偂</a>
        <a href="#market-section">甯傚満</a>
        <a href="#risk-section">椋庢帶</a>
        <a href="#status-section">鐘舵€?/a>
        <a href="#dashboard-section">Dashboard</a>
      </nav>
    </div>
  </header>
  <div class="shell">
    <section class="hero">
      <div>
        <div class="eyebrow">A-Share Local Control Room</div>
        <h1>鏈湴閲忓寲棰勬祴绯荤粺</h1>
        <p>杩欎笉鏄崟绾殑闈欐€佹姤鍛婇〉锛岃€屾槸涓€涓彲杩愯鐨勬湰鍦版帶鍒跺彴銆備綘鍙互鍦ㄨ繖閲屽彂璧风郴缁熷埛鏂般€佹煡鐪嬭繍琛岀姸鎬併€佹墦寮€浠〃鐩樸€佷笅杞戒氦浠樺寘锛屽苟璺熻釜閲嶇偣鑲＄エ姹犱互鍙婃澘鍧楀弽寮?椋庨櫓淇″彿銆?/p>
        <div class="controls">
          <button class="primary" id="quick-refresh-btn" onclick="triggerRefresh(false)">蹇€熷埛鏂?/button>
          <button class="secondary" id="full-refresh-btn" onclick="triggerRefresh(true)">瀹屾暣鍒锋柊锛堝惈楠岃瘉锛?/button>
          <a class="link-btn secondary" href="/artifacts/dashboard.html" target="_blank" rel="noopener">鍗曠嫭鎵撳紑 Dashboard</a>
          <a class="link-btn secondary" href="/artifacts/a_share_prediction_package.zip">涓嬭浇浜や粯鍖?/a>
        </div>
      </div>
      <div class="hero-meta">
        <div class="meta-card"><strong>鏈嶅姟鍦板潃</strong><span>{html.escape(f"http://{host}:{port}")}</span></div>
        <div class="meta-card"><strong>榛樿妯″瀷</strong><span id="model-type-card">-</span></div>
        <div class="meta-card"><strong>鏈€鏂扮敓鎴愭椂闂?/strong><span id="generated-at-card">-</span></div>
        <div class="meta-card"><strong>褰撳墠鐘舵€?/strong><span id="running-card">寰呭懡</span></div>
      </div>
    </section>

    <section class="panel" id="watchlist-section">
        <h2>閲嶇偣鑲＄エ瑙傚療</h2>
        <p>鍏堢湅閲嶇偣鑲℃棩绾裤€佺洏涓墽琛屽拰鏁版嵁鏃ユ湡鍙ｅ緞锛涙棫鐨勮涓氭垨澶栫洏婧愬彧浣滀负闄嶆潈鍙傝€冿紝涓嶅啋鍏呬粖鏃ヤ釜鑲′俊鍙枫€?/p>
        <div id="watchlist-freshness-summary"></div>
        <div id="watchlist-opening-execution-table"></div>
        <div id="watchlist-position-sizing-table"></div>
        <h3>褰撴棩鎵ц鍙嶉</h3>
        <div id="watchlist-execution-intraday-review-table"></div>
        <h3>閲嶇偣鑲℃墽琛屽缓璁瘎鍒?/h3>
        <div id="watchlist-execution-scorecard-table"></div>
        <h3>閲嶇偣鑲℃墽琛屽缓璁彴璐?/h3>
        <div id="watchlist-execution-ledger-table"></div>
        <div id="watchlist-intraday-table"></div>
        <p class="note" id="watchlist-intraday-status">Live quote cache is loading.</p>
        <div id="watchlist-intraday-action-table"></div>
<div id="watchlist-table"></div>
    </section>
    <section class="panel">
      <h2>閲嶇偣鑲＄泩鍒╂帓搴?/h2>
      <p>鎸夋ā鍨嬭竟闄呫€侀獙璇佹垚缁┿€佺疆淇″害銆佸疄鐩樺彴璐﹀拰鎷ユ尋鎯╃綒缁欓噸鐐硅偂绁ㄦ睜鎺掑簭锛岀敤鏉ュ洖绛斿摢涓爣鐨勬洿閫傚悎缁х画鎸佹湁鎴栬瀵熴€?/p>
      <div id="watchlist-profit-rank-table"></div>
    </section>
    <section class="panel">
      <h2>閲嶇偣鑲＄エ鎿嶄綔鍓ф湰</h2>
      <p>鎶婇噸鐐硅偂绁ㄦ睜鐨勬ā鍨嬩俊鍙枫€佷粨浣嶄笂闄愩€佽瀵熸潯浠躲€佸け鏁堟潯浠跺拰鍏抽敭瑙ｉ噴鍥犲瓙鍚堝湪涓€寮犺〃閲岋紝渚夸簬鐩樺墠鎴栫洏鍚庡揩閫熷鐩樸€?/p>
      <div id="focus-playbook-table"></div>
    </section>
    <section class="panel">
      <h2>Watchlist Morning Plan</h2>
      <p>Scenario-based next-session open plan with defense, reclaim, and pressure levels.</p>
      <div id="watchlist-morning-plan-table"></div>
    </section>
    <section class="panel">
      <h2>閲嶇偣鑲″紓鍔ㄥ綊鍥?/h2>
      <p>鎶婂綋鏃ユ定璺屾媶鎴愰噺浠枫€佹嫢鎸ゃ€佹ā鍨嬨€佷富棰樺拰甯傚満閲忚兘鍑犱釜瑙嗚锛岀敤浜庡鐩樹负浠€涔堜粖澶╁姩銆?/p>
      <div id="watchlist-move-attribution-table"></div>
    </section>
    <section class="panel">
      <h2>Watchlist Reversal Setup</h2>
      <p>Estimate next-day rebound or continuation odds from historical analogs after large watchlist moves.</p>
      <div id="watchlist-reversal-setup-table"></div>
    </section>
    <section class="panel">
      <h2>Watchlist Sector Confirmation</h2>
      <p>Cross-check watchlist signals against matched industry and concept fund-flow support.</p>
      <div id="watchlist-sector-confirmation-table"></div>
    </section>
    <section class="panel">
      <h2>閲嶇偣鑲′簨浠惰瘉鎹?/h2>
      <p>鏉ヨ嚜涓偂鍏憡鍜屾柊闂荤殑杩戞湡浜嬩欢锛岀敤鏉ユ敮鎾戝紓鍔ㄥ綊鍥犲拰鎸佽偂姣旇緝銆?/p>
      <div id="watchlist-event-evidence-table"></div>
    </section>
    <section class="panel">
      <h2>閲嶇偣鑲′簨浠跺奖鍝?/h2>
      <p>灏嗗叕鍛?鏂伴椈涓庡悗缁?1/3/5 涓氦鏄撴棩鏀剁泭瀵归綈锛岀敤鏉ユ楠屼簨浠舵槸鍚︾湡鏈夎窡闅忔晥鏋溿€?/p>
      <div id="watchlist-event-impact-table"></div>
    </section>
    <section class="grid two" id="market-section">
      <article class="panel">
        <h2>淇″彿鏃ユ湡鍙ｅ緞</h2>
        <p>鍖哄垎鏄ㄦ敹鏃ョ嚎妯″瀷銆佷粖鏃ュ疄鏃惰瀵熷拰鏀剁洏鍚庢ā鍨嬶紝閬垮厤鎶婃棫鏃ョ嚎淇″彿璇綋鎴愪粖鏃ョ‘璁ゃ€?/p>
        <div id="session-signal-gate-table"></div>
      </article>
      <article class="panel">
        <h2>瀹藉熀鎸囨暟鏈€鏂伴娴?/h2>
        <div id="index-table"></div>
      </article>
      <article class="panel">
        <h2>甯傚満閲忚兘</h2>
        <p>璺熻釜娌繁甯傚満鎴愪氦棰濇槸鍚︾浉瀵规槰鏃ュ拰杩戞湡鍧囬噺鏀惧ぇ锛岀敤浜庡垽鏂粖鏃ヤ俊鍙锋槸鍚︽湁璧勯噾纭銆?/p>
        <div id="market-volume-table"></div>
      </article>
      <article class="panel">
        <h2>Overnight US Market Signal</h2>
        <p>鎶婅垂鍩庡崐瀵间綋鍜屾捣澶栭闄╁亸濂藉帇缂╂垚闅斿澶栭儴椋庨櫓鍙傝€冿紝鐢ㄤ簬绉戞妧鎴愰暱鏂瑰悜鐨勯棬鎺х‘璁ゃ€?/p>
        <div id="overnight-us-market-signal-table"></div>
      </article>
      <article class="panel">
        <h2>Overnight Signal Learning</h2>
        <p>Tracks whether overnight US risk references recently helped or over-tightened A-share watchlist gates.</p>
        <div id="overnight-us-signal-scorecard-table"></div>
      </article>
      <article class="panel">
        <h2>姣忔棩鍐崇瓥鎽樿</h2>
        <p>鎶婇噸鐐硅偂绁ㄣ€佹澘鍧楀弽寮广€侀珮浣嶉闄┿€佸浗闄呰仈鍔ㄥ拰妯″瀷娌荤悊鍘嬬缉鎴愪竴寮犱紭鍏堢骇琛紝閫傚悎鍏堟壂涓€鐪煎啀鎵撳紑鏄庣粏銆?/p>
        <div id="decision-snapshot-table"></div>
      </article>
      <article class="panel">
        <h2>鏀跨瓥/鍥介檯缁煎悎鐮斿垽鐭╅樀</h2>
        <p>闆嗕腑灞曠ず鏀跨瓥涓婚銆佸浗闄呴闄╁亸濂姐€佹澘鍧楄祫閲戣瘉鎹€侀珮浣嶉闄╁拰鍔ㄤ綔寤鸿銆傚畠鐢ㄤ簬瑙ｉ噴涓庨鎺э紝涓嶆槸鏀跨瓥棰勬祴鎴栨姇璧勫缓璁€?/p>
        <div id="policy-matrix-table"></div>
      </article>
    </section>
    <section class="panel" id="agent-review-section">
      <h2>Agent 姣忔棩鑷</h2>
      <p>鎶婃暟鎹柊椴滃害銆佸競鍦洪噺鑳姐€佹ā鍨嬪彲闈犳€с€佸疄鏃堕噸鐐硅偂鍔ㄤ綔鍜屾槑鏃ラ檷鏉冮」鍚堟垚涓€寮犺嚜瀹¤〃銆?/p>
      <div id="agent-self-review-table"></div>
    </section>
    <section class="grid two" id="status-section">
      <article class="panel">
        <h2>杩愯鐘舵€?/h2>
        <div id="status-pill" class="status-pill">璇诲彇涓?/div>
        <dl class="kv" style="margin-top:14px">
          <dt>鏈€杩戞秷鎭?/dt><dd id="last-message">-</dd>
          <dt>涓婃鍚姩</dt><dd id="last-started">-</dd>
          <dt>涓婃瀹屾垚</dt><dd id="last-finished">-</dd>
          <dt>閿欒淇℃伅</dt><dd id="last-error">-</dd>
        </dl>
      </article>
      <article class="panel">
        <h2>瀹氭椂鍒锋柊鐘舵€?/h2>
        <dl class="kv" style="margin-top:14px">
          <dt>鏈€杩戝紑濮?/dt><dd id="scheduled-started">-</dd>
          <dt>鏈€杩戝畬鎴?/dt><dd id="scheduled-finished">-</dd>
          <dt>鏄惁鎴愬姛</dt><dd id="scheduled-success">-</dd>
          <dt>鑰楁椂绉掓暟</dt><dd id="scheduled-duration">-</dd>
          <dt>鍒锋柊鐘舵€?/dt><dd id="scheduled-state">-</dd>
          <dt>鏈€鍚庡績璺?/dt><dd id="scheduled-last-event">-</dd>
          <dt>杩涚▼鍙?/dt><dd id="scheduled-process">-</dd>
        </dl>
      </article>
      <article class="panel">
        <h2>浜や粯鍏ュ彛涓庢枃妗ｈ褰?/h2>
        <p>杩欓噷浼氬浐瀹氬睍绀轰氦浠樿鏄庛€侀偖浠舵憳瑕併€侀」鐩鏄庢枃妗ｃ€侀」鐩枃妗ｈ褰曞拰杩愯娓呭崟锛屾柟渚跨洿鎺ュ綊妗ｃ€佸彂閫佷笌鏌ラ槄銆?/p>
        <div class="artifact-list" id="artifact-list"></div>
      </article>
    </section>

    <section class="grid two" id="risk-section">
      <article class="panel">
        <h2>浜ゆ槗闂ㄧ姹囨€?/h2>
        <div id="trade-gate-table"></div>
      </article>
      <article class="panel">
        <h2>鏈烘瀯鐢诲儚姹囨€?/h2>
        <div id="institution-summary-table"></div>
      </article>
      <article class="panel">
        <h2>鏈烘瀯鎸佷粨鏄庣粏</h2>
        <div id="institution-detail-table"></div>
      </article>
      <article class="panel">
        <h2>鏁版嵁鍋ュ悍闂ㄧ</h2>
        <div id="data-health-table"></div>
      </article>
      <article class="panel">
        <h2>Data Freshness Audit</h2>
        <p>Flags module/entity-level date lag so stale industry or index inputs cannot masquerade as current data.</p>
        <div id="data-freshness-audit-table"></div>
      </article>
      <article class="panel">
        <h2>閲忓寲 Agent 鐘舵€?/h2>
        <p>姹囨€绘暟鎹柊椴滃害銆佸彲琛屽姩淇″彿銆侀鎺ф嫤鎴ā鍧楀拰妯″瀷鍋ュ悍锛岀敤浜庡垽鏂綋鍓嶉娴嬫槸鍚﹀彲杩涘叆鎵ц瑙傚療銆?/p>
        <div id="quant-agent-state-table"></div>
      </article>
      <article class="panel">
        <h2>Threshold Stability</h2>
        <p>Rolling-window checks decide whether learned regime threshold deltas can become primary gate inputs.</p>
        <div id="market-regime-threshold-stability-table"></div>
      </article>
      <article class="panel">
        <h2>杩愯鏃朵緷璧?/h2>
        <p>妫€鏌ュ畬鏁村埛鏂般€佽缁冦€侀獙璇佹墍闇€ Python 鍖呮槸鍚﹀彲瀵煎叆锛岄槻姝㈠埛鏂颁换鍔″洜涓虹幆澧冮棶棰橀潤榛樺け璐ャ€?/p>
        <div id="runtime-dependency-table"></div>
      </article>
      <article class="panel">
        <h2>琛屼笟妯″瀷璇婃柇</h2>
        <p>姹囨€昏涓氭ā鍨嬭繎鏈熼獙璇併€佹牎鍑嗐€佸€欓€夋睜鍜屼氦鏄撻椄闂紝浼樺厛鏆撮湶鏆傚仠鍘熷洜鍜屼笅涓€姝ヤ慨澶嶅姩浣溿€?/p>
        <div id="industry-diagnostics-table"></div>
      </article>
      <article class="panel">
        <h2>绯荤粺鑷</h2>
        <p>鑷姩妫€鏌ユ湰鍦版湇鍔°€佸叧閿骇鐗┿€侀」鐩鏄庢枃妗ｃ€佹暟鎹仴搴枫€侀噸鐐硅偂绁ㄨ鐩栧拰 ZIP 瀹屾暣鎬с€?/p>
        <div id="system-health-table"></div>
      </article>
      <article class="panel">
        <h2>妯″瀷鍋ュ悍搴﹂棬绂?/h2>
        <div id="health-table"></div>
      </article>
      <article class="panel">
        <h2>棰勬祴鍙潬鎬ч璀?/h2>
        <div id="reliability-alert-table"></div>
      </article>
      <article class="panel">
        <h2>鏈€缁堜俊鍙峰喅绛?/h2>
        <div id="final-decision-table"></div>
      </article>
      <article class="panel">
        <h2>棰勬祴缃俊鍖洪棿</h2>
        <div id="prediction-confidence-table"></div>
      </article>
      <article class="panel">
        <h2>妯″瀷鐗瑰緛閲嶈鎬?/h2>
        <div id="feature-importance-table"></div>
      </article>
      <article class="panel">
        <h2>鏈€鏂颁俊鍙疯В閲?/h2>
        <div id="signal-explanation-table"></div>
      </article>
      <article class="panel">
        <h2>姒傜巼鏍″噯璇婃柇</h2>
        <div id="calibration-table"></div>
      </article>
      <article class="panel">
        <h2>鏍″噯鍚庢鐜囧簲鐢?/h2>
        <div id="calibration-application-table"></div>
      </article>
      <article class="panel">
        <h2>Calibration Method Compare</h2>
        <div id="calibration-method-comparison-table"></div>
      </article>
      <article class="panel">
        <h2>鐪熷疄杩愯鍙拌处姒傝</h2>
        <div id="ledger-table"></div>
      </article>
      <article class="panel">
        <h2>鍒锋柊鏃ュ織</h2>
        <div id="event-log" class="log"></div>
      </article>
    </section>

    <section class="panel">
      <h2>宓屽叆寮?Dashboard</h2>
      <p>涓嬮潰鐩存帴宓屽叆褰撳墠鏈€鏂扮殑鏈湴 dashboard銆傚埛鏂版垚鍔熷悗锛岃繖涓唴宓岄〉闈篃浼氳嚜鍔ㄦ洿鏂般€?/p>
      <iframe id="dashboard-frame" src="{html.escape(str(iframe_url))}"></iframe>
    </section>
  </div>

  <script>
    const initialStatus = {initial_status};
    let dashboardStamp = "";

    function escapeHtml(value) {{
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
         .replaceAll('"', "&quot;")";
    }}

    function formatNumber(value, digits = 2) {{
      if (value === null || value === undefined || value === "" || Number.isNaN(Number(value))) {{
        return "-";
      }}
      return Number(value).toLocaleString("zh-CN", {{
        minimumFractionDigits: digits,
        maximumFractionDigits: digits
      }});
    }}

    function formatPct(value, digits = 2) {{
      if (value === null || value === undefined || value === "" || Number.isNaN(Number(value))) {{
        return "-";
      }}
      return `${{(Number(value) * 100).toFixed(digits)}}%`;
    }}

    function renderTable(records, columns, formatters = {{}}) {{
      if (!records || records.length === 0) {{
        return '<p class="muted">褰撳墠杩樻病鏈夊彲灞曠ず鐨勬暟鎹紝璇峰厛鎵ц涓€娆″埛鏂般€?/p>';
      }}
      const thead = `<thead><tr>${{columns.map((column) => `<th>${{escapeHtml(column.label)}}</th>`).join("")}}</tr></thead>`;
      const rows = records.map((record) => {{
        const cells = columns.map((column) => {{
          const formatter = formatters[column.key];
          const value = formatter ? formatter(record[column.key], record) : record[column.key];
          return `<td>${{escapeHtml(value ?? "-")}}</td>`;
        }}).join("");
        return `<tr>${{cells}}</tr>`;
      }}).join("");
      return `<table>${{thead}}<tbody>${{rows}}</tbody></table>`;
    }}

    function updateDashboardFrame(outputs, manifest) {{
      const frame = document.getElementById("dashboard-frame");
      if (!outputs?.dashboard?.exists) {{
        frame.removeAttribute("src");
        return;
      }}
      const nextStamp = outputs.dashboard.modified_at || manifest?.generated_at || "";
      if (nextStamp && nextStamp !== dashboardStamp) {{
        dashboardStamp = nextStamp;
        frame.src = `/artifacts/dashboard.html?ts=${{encodeURIComponent(nextStamp)}}`;
      }}
    }}

    function textValue(value) {{
      return value === null || value === undefined ? "" : String(value);
    }}

    function datePart(value) {{
      const text = textValue(value);
      return text.length >= 10 ? text.slice(0, 10) : text;
    }}

    function maxField(records, key) {{
      const values = (records || [])
        .map((record) => textValue(record?.[key]))
        .filter(Boolean)
        .sort();
      return values.length ? values[values.length - 1] : "";
    }}

    function freshnessSummary(payload, artifactName) {{
      const rows = (payload.data_freshness_audit || []).filter((row) => row.artifact_name === artifactName);
      const sourceDate = maxField(rows, "source_date");
      const referenceDate = maxField(rows, "reference_date");
      const staleRows = rows.filter((row) => !["", "current"].includes(textValue(row.freshness_level)));
      const blocks = rows.filter((row) => row.blocks_prediction === true || row.blocks_prediction === "True").length;
      return {{
        sourceDate,
        referenceDate,
        staleCount: staleRows.length,
        blocks,
        label: staleRows.length ? `${{staleRows.length}} 椤规粸鍚巂 : "current"
      }};
    }}

    function watchlistFreshnessSummary(payload, artifactName) {{
      const row = (payload.watchlist_freshness_summary || []).find((item) => item.artifact_name === artifactName);
      if (!row) {{
        return freshnessSummary(payload, artifactName);
      }}
      const staleCount = Number(row.stale_count || 0);
      return {{
        sourceDate: datePart(row.source_date || row.artifact_latest_date),
        referenceDate: datePart(row.reference_date),
        staleCount,
        blocks: Number(row.blocks_count || 0),
        label: staleCount ? `${{staleCount}} stale` : "current"
      }};
    }}

    function renderWatchlistFreshnessSummary(payload) {{
      const outputs = payload.outputs || {};
      const watchDate = datePart(maxField(payload.watchlist_focus, "date"));
      const focusModelDate = datePart((payload.quant_agent_state || {}).latest_dates?.watchlist || "");
      const focusFile = outputs.watchlist_stock_focus || {};
      const focusFileUpdated = focusFile.modified_at || "";
      const focusStale = (focusModelDate && watchDate && watchDate < focusModelDate) || (watchlistFreshnessSummary(payload, "watchlist_stock_focus.csv").staleCount > 0);
      const liveStamp = maxField(payload.watchlist_intraday_snapshot, "generated_at")
        || maxField(payload.watchlist_opening_execution, "generated_at")
        || maxField(payload.watchlist_intraday_snapshot, "quote_time");
      const sectorAsOf = datePart(maxField(payload.watchlist_sector_confirmation, "as_of")
        || maxField(payload.watchlist_sector_confirmation, "generated_at"));
      const watchFocus = watchlistFreshnessSummary(payload, "watchlist_stock_focus.csv");
      const watchPredictions = watchlistFreshnessSummary(payload, "watchlist_stock_predictions_latest.csv");
      const watchlistStaleCount = (watchFocus.staleCount || 0) + (watchPredictions.staleCount || 0);
      const industry = watchlistFreshnessSummary(payload, "industry_predictions_latest.csv");
      const contextDate = datePart(maxField(payload.market_context, "date"));
      const cards = [
        {{
          label: "重点观察数据",
          value: watchDate || watchFocus.sourceDate || watchPredictions.sourceDate || "-",
          note: focusStale
            ? `数据日期早于模型/参考日期：${{focusModelDate || "-"}}`
            : focusModelDate
              ? `焦点日期与模型日期一致（${{focusModelDate}}）`
              : "未读取到模型日期",
          tone: focusStale || watchlistStaleCount ? "warn" : "ok"
        }},
        {{
          label: "重点观察文件更新时间",
          value: focusFileUpdated || "-",
          note: focusStale ? "文件落后，建议立即刷新" : "文件时间与模型一致",
          tone: focusStale ? "warn" : "ok"
        }},
        {{
          label: "直播/执行",
          value: liveStamp || "-",
          note: "用于盘中执行相关的快照时间",
          tone: "ok"
        }},
        {{
          label: "行业/板块校验",
          value: `行业 ${{industry.sourceDate || "-"}} / 板块 ${{sectorAsOf || "-"}}`,
          note: industry.staleCount
            ? `行业数据落后 ${industry.referenceDate || "-"}，${{industry.label}}`
            : "行业与板块在时间上与 watchlist 口径一致",
          tone: industry.staleCount ? "warn" : "ok"
        }},
        {{
          label: "市场环境",
          value: contextDate || "-",
          note: contextDate && watchDate && contextDate < watchDate ? "市场上下文未到最新日期" : "市场上下文与重点观察可对齐",
          tone: contextDate && watchDate && contextDate < watchDate ? "warn" : "ok"
        }}
      ];
      document.getElementById("watchlist-freshness-summary").innerHTML = `
        <div class="freshness-strip">
          ${{cards.map((card) => `
            <div class="freshness-card ${{card.tone}}">
              <div class="label">${{escapeHtml(card.label)}}</div>
              <strong>${{escapeHtml(card.value)}}</strong>
              <small>${{escapeHtml(card.note)}}</small>
            </div>
          `).join("")}
        </div>
      `;
    }}

    function renderStatus(payload) {{
      const runtime = payload.runtime || {{}};
      const manifest = payload.manifest || {{}};
      const outputs = payload.outputs || {{}};

      document.getElementById("model-type-card").textContent = manifest.index_model_type || "鏈垵濮嬪寲";
       document.getElementById("generated-at-card").textContent = manifest.generated_at || "鏈敓鎴?";
       document.getElementById("running-card").textContent = runtime.running ? "杩愯涓? : "绌洪棽"";
      document.getElementById("last-message").textContent = runtime.last_message || "-";
      document.getElementById("last-started").textContent = runtime.last_started_at || "-";
      document.getElementById("last-finished").textContent = runtime.last_finished_at || "-";
      document.getElementById("last-error").textContent = runtime.last_error || "-";

      const scheduled = payload.scheduled_refresh_status || {{}};
      const scheduledRunning = scheduled.state === "running";
      document.getElementById("scheduled-started").textContent = scheduled.started_at || "-";
      document.getElementById("scheduled-finished").textContent = scheduled.finished_at || "-";
      document.getElementById("scheduled-success").textContent = scheduledRunning
         ? "杩愯涓?"
        : (scheduled.success === true ? "鎴愬姛" : (scheduled.success === false ? "澶辫触" : "灏氭湭杩愯"));
      document.getElementById("scheduled-duration").textContent =
        scheduled.duration_seconds === undefined || scheduled.duration_seconds === null ? "-" : formatNumber(scheduled.duration_seconds, 2);
      document.getElementById("scheduled-state").textContent = scheduled.state || "-";
      document.getElementById("scheduled-last-event").textContent = scheduled.last_event_at || "-";
      document.getElementById("scheduled-process").textContent = scheduled.process_id || "-";

      const pill = document.getElementById("status-pill");
      pill.className = "status-pill";
      if (runtime.last_error) {{
        pill.classList.add("danger");
         pill.textContent = "鏈€杩戜竴娆″埛鏂板け璐?";
      }} else if (runtime.running || scheduledRunning) {{
        pill.classList.add("warn");
         pill.textContent = "绯荤粺鍒锋柊杩涜涓?";
      }} else {{
        pill.textContent = "绯荤粺寰呭懡锛屽彲闅忔椂鍒锋柊";
      }}

      document.getElementById("quick-refresh-btn").disabled = Boolean(runtime.running || scheduledRunning);
      document.getElementById("full-refresh-btn").disabled = Boolean(runtime.running || scheduledRunning);

        const artifactEntries = [
        outputs.dashboard,
        outputs.report,
        outputs.package,
        outputs.prediction_trade_gate,
        outputs.institution_holding_summary,
        outputs.institution_holding_detail,
        outputs.delivery_note,
        outputs.email_subject,
        outputs.email_summary,
        outputs.project_doc,
        outputs.project_doc_record,
        outputs.project_guide,
        outputs.system_doc,
        outputs.model_accuracy_notes,
        outputs.quant_agent_optimization_plan,
        outputs.launcher_script,
        outputs.health_check_script,
        outputs.scheduled_refresh_runner,
        outputs.scheduled_refresh_installer,
        outputs.scheduled_refresh_uninstaller,
        outputs.scheduled_refresh_status_file,
        outputs.scheduled_refresh_log,
        outputs.data_health,
        outputs.data_freshness_audit,
        outputs.agent_daily_self_review,
        outputs.session_signal_gate,
        outputs.quant_agent_state,
        outputs.quant_agent_state_csv,
        outputs.industry_model_diagnostics,
        outputs.industry_model_diagnostics_csv,
        outputs.market_volume_signal,
        outputs.market_volume_signal_csv,
        outputs.watchlist_intraday_snapshot,
        outputs.watchlist_intraday_action,
        outputs.watchlist_opening_execution,
        outputs.watchlist_position_sizing,
        outputs.watchlist_live_confirmation_gate,
        outputs.watchlist_live_gate_ledger,
        outputs.watchlist_live_gate_scorecard,
        outputs.watchlist_execution_ledger,
        outputs.watchlist_execution_scorecard,
        outputs.runtime_dependency_health,
        outputs.runtime_dependency_health_csv,
        outputs.market_regime_validation,
        outputs.market_regime_daily,
        outputs.market_regime_trade_gate,
        outputs.market_regime_threshold_delta_lookup,
        outputs.market_regime_threshold_stability,
        outputs.model_selection,
        outputs.model_health,
        outputs.prediction_reliability_alerts,
        outputs.final_signal_decisions,
        outputs.prediction_confidence_intervals,
        outputs.daily_decision_snapshot,
        outputs.model_feature_importance,
        outputs.latest_signal_explanations,
        outputs.probability_calibration_summary,
        outputs.probability_calibration_application,
        outputs.probability_calibration_method_comparison,
        outputs.probability_calibration_bins,
        outputs.index_symbol_model_selection,
        outputs.watchlist_symbol_model_selection,
        outputs.market_context_snapshot,
        outputs.overnight_us_market_signal,
        outputs.market_context_history,
        outputs.policy_international_matrix,
        outputs.focus_stock_playbook,
        outputs.watchlist_profit_rank,
        outputs.watchlist_sector_confirmation,
        outputs.watchlist_reversal_setup,
        outputs.watchlist_morning_plan,
        outputs.watchlist_move_attribution,
        outputs.watchlist_event_evidence,
        outputs.watchlist_event_impact,
        outputs.ledger,
        outputs.scorecard,
        outputs.pending
      ].filter(Boolean);
      document.getElementById("artifact-list").innerHTML = artifactEntries.map((item) => `
        <div class="artifact-item">
          <div>
            <a href="${{escapeHtml(item.url)}}" target="_blank" rel="noopener">${{escapeHtml(item.name)}}</a><br>
             <small>${{escapeHtml(item.modified_at || "鏈敓鎴?")}}</small>
          </div>
          <small>${{item.exists ? formatNumber(item.size / 1024, 1) + " KB" : "缂哄け"}}</small>
        </div>
      `).join("");

      document.getElementById("index-table").innerHTML = renderTable(
        payload.latest_index_predictions || [],
        [
          {{ key: "date", label: "Date" }},
          {{ key: "index_name", label: "鎸囨暟" }},
          {{ key: "close", label: "鏀剁洏" }},
          {{ key: "prob_up", label: "涓婃定姒傜巼" }},
           {{ key: "threshold", label: "闃堝€? }},
          {{ key: "signal_text", label: "淇″彿" }}
        ],
        {{
          close: (value) => formatNumber(value, 2),
          prob_up: (value) => formatPct(value, 2),
          threshold: (value) => formatNumber(value, 2)
        }}
      );

      renderWatchlistFreshnessSummary(payload);

      document.getElementById("watchlist-table").innerHTML = renderTable(
        payload.watchlist_focus || [],
        [
          {{ key: "date", label: "Date" }},
          {{ key: "stock_name", label: "鑲＄エ" }},
          {{ key: "close", label: "鏀剁洏" }},
           {{ key: "pct_change", label: "娑ㄨ穼骞? }},
          {{ key: "prob_up", label: "涓婃定姒傜巼" }},
          {{ key: "signal_text", label: "淇″彿" }},
           {{ key: "technical_state", label: "鎶€鏈姸鎬? }},
          {{ key: "risk_level", label: "椋庨櫓鏍囩" }}
        ],
        {{
          close: (value) => formatNumber(value, 2),
          pct_change: (value) => `${{formatNumber(value, 2)}}%`,
          prob_up: (value) => formatPct(value, 2)
        }}
      );


      renderWatchlistIntraday(payload.watchlist_intraday_snapshot || [], {{
        source: "cache",
        generated_at: (payload.watchlist_intraday_snapshot || [{{}}])[0]?.generated_at || ""
      }});
      renderWatchlistIntradayAction(payload.watchlist_intraday_action || []);
      renderWatchlistOpeningExecution(payload.watchlist_opening_execution || []);
      renderWatchlistPositionSizing(payload.watchlist_position_sizing || []);
      renderWatchlistExecutionIntradayReview(payload.watchlist_execution_intraday_review || []);
      document.getElementById("watchlist-execution-scorecard-table").innerHTML = renderTable(
        payload.watchlist_execution_scorecard || [],
        [
          {{ key: "action_code", label: "鍔ㄤ綔绫诲瀷" }},
          {{ key: "records", label: "璁板綍" }},
           {{ key: "settled_records", label: "宸插洖濉? }},
           {{ key: "pending_records", label: "寰呭洖濉? }},
          {{ key: "avoided_loss_count", label: "閬块櫓鏈夋晥" }},
          {{ key: "missed_rebound_count", label: "閿欒繃鍙嶅脊" }},
           {{ key: "risk_control_help_rate", label: "閬块櫓鐜? }},
           {{ key: "missed_rebound_rate", label: "閿欒繃鐜? }},
          {{ key: "avg_return_1d", label: "1D" }},
          {{ key: "avg_return_3d", label: "3D" }}
        ],
        {{
          risk_control_help_rate: (value) => formatPct(value, 2),
          missed_rebound_rate: (value) => formatPct(value, 2),
          avg_return_1d: (value) => formatPct(value, 2),
          avg_return_3d: (value) => formatPct(value, 2)
        }}
      );
      document.getElementById("watchlist-execution-ledger-table").innerHTML = renderTable(
        payload.watchlist_execution_ledger || [],
        [
          {{ key: "decision_date", label: "鏃ユ湡" }},
          {{ key: "stock_name", label: "鑲＄エ" }},
          {{ key: "reference_price", label: "鍙傝€冧环" }},
           {{ key: "defense_level", label: "闃插畧浣? }},
          {{ key: "opening_action", label: "鏃╃洏鍔ㄤ綔" }},
          {{ key: "allow_new_position", label: "鍏佽鏂板" }},
          {{ key: "suggested_new_position_pct", label: "寤鸿鏂板" }},
           {{ key: "outcome_status", label: "鍥炲～鐘舵€? }},
          {{ key: "return_1d", label: "1D" }},
          {{ key: "return_3d", label: "3D" }},
          {{ key: "risk_triggered_after_decision", label: "瑙﹀彂闃插畧" }},
          {{ key: "execution_result_label", label: "缁撴灉鏍囩" }}
        ],
        {{
          reference_price: (value) => formatNumber(value, 2),
          defense_level: (value) => formatNumber(value, 2),
          suggested_new_position_pct: (value) => formatPct(value, 2),
          return_1d: (value) => formatPct(value, 2),
          return_3d: (value) => formatPct(value, 2)
        }}
      );

      document.getElementById("watchlist-profit-rank-table").innerHTML = renderTable(
        payload.watchlist_profit_rank || [],
        [
          {{ key: "date", label: "Date" }},
          {{ key: "rank", label: "鎺掑悕" }},
          {{ key: "symbol", label: "Code" }},
          {{ key: "stock_name", label: "鑲＄エ" }},
           {{ key: "risk_adjusted_score", label: "椋庨櫓璋冩暣鍒? }},
          {{ key: "rank_label", label: "鎺掑簭鏍囩" }},
          {{ key: "action_label", label: "鍔ㄤ綔" }},
          {{ key: "prob_up", label: "涓婃定姒傜巼" }},
          {{ key: "model_edge", label: "妯″瀷杈归檯" }},
          {{ key: "position_cap", label: "浠撲綅涓婇檺" }},
           {{ key: "validation_score", label: "楠岃瘉鍒? }},
          {{ key: "confidence_penalty", label: "Confidence Penalty" }},
          {{ key: "empirical_ci_width", label: "CI Width" }},
          {{ key: "current_vs_empirical_gap", label: "Prob Gap" }},
          {{ key: "sector_confirmation_score", label: "鏉垮潡纭" }},
           {{ key: "funding_alignment", label: "璧勯噾涓€鑷存€? }},
          {{ key: "crowding_score", label: "鎷ユ尋鎯╃綒" }},
          {{ key: "execution_feedback_label", label: "鎵ц鍙嶉" }},
          {{ key: "execution_feedback_adjustment", label: "鎵ц璋冩暣" }},
          {{ key: "execution_feedback_note", label: "鎵ц璇存槑" }},
          {{ key: "confidence_note", label: "Confidence Note" }},
          {{ key: "risk_flags", label: "椋庨櫓瑙﹀彂" }},
          {{ key: "score_reason", label: "鎺掑簭鍘熷洜" }}
        ],
        {{
          risk_adjusted_score: (value) => formatNumber(value, 2),
          prob_up: (value) => formatPct(value, 2),
          model_edge: (value) => formatPct(value, 2),
          position_cap: (value) => formatPct(value, 2),
          validation_score: (value) => formatNumber(value, 2),
          confidence_score: (value) => formatNumber(value, 2),
          bin_samples: (value) => formatNumber(value, 0),
          confidence_penalty: (value) => formatNumber(value, 2),
          empirical_ci_width: (value) => formatPct(value, 2),
          current_vs_empirical_gap: (value) => formatPct(value, 2),
          sector_confirmation_score: (value) => formatNumber(value, 2),
          crowding_score: (value) => formatNumber(value, 2),
          execution_feedback_adjustment: (value) => formatNumber(value, 2)
        }}
      );


      document.getElementById("watchlist-sector-confirmation-table").innerHTML = renderTable(
        payload.watchlist_sector_confirmation || [],
        [
          {{ key: "as_of", label: "As Of" }},
          {{ key: "stock_name", label: "鑲＄エ" }},
           {{ key: "confirmation_score", label: "纭鍒? }},
          {{ key: "confirmation_label", label: "纭鏍囩" }},
           {{ key: "funding_alignment", label: "璧勯噾涓€鑷存€? }},
          {{ key: "matched_industries", label: "鍖归厤琛屼笟" }},
          {{ key: "matched_concepts", label: "鍖归厤姒傚康" }},
          {{ key: "industry_flow_view", label: "琛屼笟璧勯噾" }},
          {{ key: "concept_flow_view", label: "姒傚康璧勯噾" }},
          {{ key: "divergence_flags", label: "鑳岀鎻愮ず" }},
          {{ key: "score_reason", label: "鍘熷洜" }}
        ],
        {{ confirmation_score: (value) => formatNumber(value, 2) }}
      );

      document.getElementById("watchlist-reversal-setup-table").innerHTML = renderTable(
        payload.watchlist_reversal_setup || [],
        [
          {{ key: "stock_name", label: "鑲＄エ" }},
           {{ key: "move_setup", label: "褰㈡€? }},
          {{ key: "pct_change", label: "褰撴棩娑ㄨ穼" }},
          {{ key: "historical_reversal_prob", label: "鍘嗗彶鍙嶅脊姒傜巼" }},
          {{ key: "blended_next_day_up_prob", label: "铻嶅悎涓婃定姒傜巼" }},
          {{ key: "expected_next_return", label: "鏈熸湜娆℃棩鏀剁泭" }},
          {{ key: "evidence_grade", label: "璇佹嵁绛夌骇" }},
           {{ key: "setup_label", label: "褰㈡€佹爣绛? }},
          {{ key: "action_label", label: "鍔ㄤ綔" }},
          {{ key: "key_levels", label: "鍏抽敭浠蜂綅" }},
          {{ key: "risk_note", label: "椋庨櫓鎻愮ず" }},
          {{ key: "analog_summary", label: "鍘嗗彶绫绘瘮" }}
        ],
        {{
          pct_change: (value) => `${{formatNumber(value, 2)}}%`,
          historical_reversal_prob: (value) => formatPct(value, 2),
          blended_next_day_up_prob: (value) => formatPct(value, 2),
          expected_next_return: (value) => formatPct(value, 2)
        }}
      );

      document.getElementById("watchlist-morning-plan-table").innerHTML = renderTable(
        payload.watchlist_morning_plan || [],
        [
          {{ key: "as_of", label: "As Of" }},
          {{ key: "stock_name", label: "鑲＄エ" }},
           {{ key: "morning_bias_score", label: "鐩樺墠鍊惧悜鍒? }},
          {{ key: "morning_stance", label: "鐩樺墠绔嬪満" }},
           {{ key: "primary_action", label: "涓诲姩浣? }},
           {{ key: "defense_level", label: "闃插畧浣? }},
           {{ key: "reclaim_level", label: "淇浣? }},
           {{ key: "pressure_level", label: "鍘嬪姏浣? }},
          {{ key: "gap_up_plan", label: "楂樺紑棰勬" }},
          {{ key: "flat_open_plan", label: "骞冲紑棰勬" }},
          {{ key: "gap_down_plan", label: "浣庡紑棰勬" }},
          {{ key: "confirmation_trigger", label: "纭瑙﹀彂" }},
          {{ key: "risk_trigger", label: "椋庨櫓瑙﹀彂" }},
          {{ key: "position_guidance", label: "浠撲綅" }},
          {{ key: "reason", label: "鍘熷洜" }}
        ],
        {{
          morning_bias_score: (value) => formatNumber(value, 2),
          defense_level: (value) => formatNumber(value, 2),
          reclaim_level: (value) => formatNumber(value, 2),
          pressure_level: (value) => formatNumber(value, 2)
        }}
      );
      document.getElementById("watchlist-move-attribution-table").innerHTML = renderTable(
        payload.watchlist_move_attribution || [],
        [
          {{ key: "date", label: "Date" }},
          {{ key: "stock_name", label: "鑲＄エ" }},
          {{ key: "pct_change", label: "褰撴棩娑ㄨ穼" }},
          {{ key: "move_label", label: "寮傚姩鏍囩" }},
          {{ key: "primary_driver", label: "涓诲洜褰掔被" }},
          {{ key: "event_severity", label: "浜嬩欢绾у埆" }},
           {{ key: "turnover", label: "鎹㈡墜鐜? }},
           {{ key: "amount_billion", label: "鎴愪氦棰?浜? }},
           {{ key: "amount_ratio_vs_20d", label: "鎴愪氦/20鏃? }},
          {{ key: "volume_price_view", label: "閲忎环瑙ｉ噴" }},
          {{ key: "crowding_view", label: "鎷ユ尋瑙ｉ噴" }},
          {{ key: "model_view", label: "妯″瀷瑙嗚" }},
          {{ key: "attribution_summary", label: "褰掑洜鎽樿" }}
        ],
        {{
          pct_change: (value) => `${{formatNumber(value, 2)}}%`,
          turnover: (value) => formatNumber(value, 2),
          amount_billion: (value) => formatNumber(value, 2),
          amount_ratio_vs_20d: (value) => formatNumber(value, 2)
        }}
      );

      document.getElementById("watchlist-event-evidence-table").innerHTML = renderTable(
        payload.watchlist_event_evidence || [],
        [
          {{ key: "stock_name", label: "鑲＄エ" }},
          {{ key: "event_time", label: "鏃堕棿" }},
          {{ key: "event_source", label: "鏉ユ簮" }},
          {{ key: "event_type", label: "绫诲瀷" }},
          {{ key: "event_title", label: "鏍囬" }},
          {{ key: "event_tags", label: "鏍囩" }},
          {{ key: "sentiment_tag", label: "鎯呯华" }},
           {{ key: "relevance_score", label: "鐩稿叧鍒? }},
           {{ key: "publisher", label: "鍙戝竷鏂? }}
        ],
        {{ relevance_score: (value) => formatNumber(value, 2) }}
      );

      document.getElementById("watchlist-event-impact-table").innerHTML = renderTable(
        payload.watchlist_event_impact || [],
        [
          {{ key: "stock_name", label: "鑲＄エ" }},
          {{ key: "event_time", label: "浜嬩欢鏃堕棿" }},
          {{ key: "event_title", label: "浜嬩欢" }},
          {{ key: "event_scope", label: "鑼冨洿" }},
          {{ key: "base_trade_date", label: "鍙氦鏄撴棩" }},
          {{ key: "base_day_pct_change", label: "褰撴棩娑ㄨ穼" }},
          {{ key: "return_1d", label: "1D" }},
          {{ key: "return_3d", label: "3D" }},
          {{ key: "return_5d", label: "5D" }},
           {{ key: "impact_status", label: "鐘舵€? }},
           {{ key: "event_impact_score", label: "褰卞搷鍒? }},
          {{ key: "impact_label", label: "褰卞搷鏍囩" }}
        ],
        {{
          base_day_pct_change: (value) => `${{formatNumber(value, 2)}}%`,
          return_1d: (value) => formatPct(value, 2),
          return_3d: (value) => formatPct(value, 2),
          return_5d: (value) => formatPct(value, 2),
          event_impact_score: (value) => formatNumber(value, 2)
        }}
      );

      document.getElementById("decision-snapshot-table").innerHTML = renderTable(
        payload.daily_decision_snapshot || [],
        [
          {{ key: "section", label: "鏉垮潡" }},
           {{ key: "priority", label: "浼樺厛绾? }},
          {{ key: "item", label: "瀵硅薄" }},
          {{ key: "symbol", label: "代码" }},
          {{ key: "stance", label: "鍒ゆ柇" }},
          {{ key: "action", label: "寤鸿鍔ㄤ綔" }},
          {{ key: "priority_score", label: "鍒嗘暟" }},
          {{ key: "prob_up", label: "涓婃定姒傜巼" }},
           {{ key: "confidence", label: "鍙俊搴? }},
          {{ key: "evidence", label: "璇佹嵁" }},
          {{ key: "risk_note", label: "椋庨櫓/鑳屾櫙" }}
        ],
        {{
          priority_score: (value) => formatNumber(value, 2),
          prob_up: (value) => formatPct(value, 2)
        }}
      );

      document.getElementById("agent-self-review-table").innerHTML = renderTable(
        payload.agent_daily_self_review || [],
        [
          {{ key: "review_type", label: "绫诲瀷" }},
           {{ key: "priority", label: "浼樺厛绾? }},
          {{ key: "subject", label: "瀵硅薄" }},
           {{ key: "status", label: "鐘舵€? }},
          {{ key: "priority_score", label: "鍒嗘暟" }},
          {{ key: "evidence", label: "璇佹嵁" }},
          {{ key: "failure_or_risk", label: "澶辫触/椋庨櫓" }},
          {{ key: "tomorrow_action", label: "鏄庢棩鍔ㄤ綔" }}
        ],
        {{
          priority_score: (value) => formatNumber(value, 2)
        }}
      );

      document.getElementById("session-signal-gate-table").innerHTML = renderTable(
        payload.session_signal_gate || [],
        [
          {{ key: "session_phase", label: "浜ゆ槗鏃舵" }},
          {{ key: "daily_model_date", label: "鏃ョ嚎妯″瀷鏃ユ湡" }},
           {{ key: "live_reference_date", label: "瀹炴椂鍙傝€冩棩鏈? }},
          {{ key: "daily_signal_scope", label: "鏃ョ嚎鍙ｅ緞" }},
          {{ key: "current_day_live_available", label: "浠婃棩瀹炴椂" }},
          {{ key: "execution_mode", label: "鎵ц鍙ｅ緞" }},
          {{ key: "blocks_current_day_confirmation", label: "闃绘柇浠婃棩纭" }},
          {{ key: "recommended_action", label: "寤鸿鍔ㄤ綔" }},
          {{ key: "evidence", label: "璇佹嵁" }}
        ]
      );


      document.getElementById("overnight-us-market-signal-table").innerHTML = renderTable(
        payload.overnight_us_market_signal || [],
        [
          {{ key: "context_date", label: "Date" }},
          {{ key: "primary_context", label: "Context" }},
          {{ key: "return_1d", label: "1D" }},
          {{ key: "external_risk_level", label: "Risk" }},
          {{ key: "external_risk_score", label: "Score" }},
          {{ key: "overnight_bias", label: "Bias" }},
          {{ key: "suggested_gate_action", label: "Gate" }},
          {{ key: "evidence", label: "Evidence" }}
        ],
        {{
          return_1d: (value) => formatPct(value, 2),
          external_risk_score: (value) => formatNumber(value, 0)
        }}
      );

      document.getElementById("overnight-us-signal-scorecard-table").innerHTML = renderTable(
        payload.overnight_us_signal_scorecard || [],
        [
          {{ key: "external_risk_level", label: "Risk" }},
          {{ key: "suggested_gate_action", label: "Gate" }},
          {{ key: "records", label: "Records" }},
          {{ key: "settled_records", label: "Settled" }},
          {{ key: "risk_warning_validation_rate", label: "Risk Valid" }},
          {{ key: "risk_warning_overcautious_rate", label: "Over Tight" }},
          {{ key: "supportive_validation_rate", label: "Support Valid" }},
          {{ key: "supportive_failure_rate", label: "Support Fail" }},
          {{ key: "external_reliability_weight", label: "Weight" }},
          {{ key: "external_reliability_label", label: "Reliability" }},
          {{ key: "external_reliability_reason", label: "Reason" }}
        ],
        {{
          risk_warning_validation_rate: (value) => formatPct(value, 2),
          risk_warning_overcautious_rate: (value) => formatPct(value, 2),
          supportive_validation_rate: (value) => formatPct(value, 2),
          supportive_failure_rate: (value) => formatPct(value, 2),
          external_reliability_weight: (value) => formatNumber(value, 2)
        }}
      );

      document.getElementById("policy-matrix-table").innerHTML = renderTable(
        payload.policy_international_matrix || [],
        [
          {{ key: "layer", label: "灞傜骇" }},
          {{ key: "theme", label: "鏀跨瓥/涓婚" }},
          {{ key: "item", label: "瀵硅薄" }},
          {{ key: "stance", label: "鍒ゆ柇" }},
           {{ key: "priority", label: "浼樺厛绾? }},
          {{ key: "score", label: "鍒嗘暟" }},
          {{ key: "market_evidence", label: "甯傚満璇佹嵁" }},
          {{ key: "international_basis", label: "鍥介檯鑳屾櫙" }},
          {{ key: "risk_note", label: "椋庨櫓璇存槑" }},
          {{ key: "action", label: "寤鸿鍔ㄤ綔" }}
        ],
        {{
          score: (value) => formatNumber(value, 2)
        }}
      );

      document.getElementById("focus-playbook-table").innerHTML = renderTable(
        payload.focus_stock_playbook || [],
        [
          {{ key: "as_of", label: "As Of" }},
          {{ key: "stock_name", label: "鑲＄エ" }},
           {{ key: "final_decision", label: "鏈€缁堝喅绛? }},
          {{ key: "prob_up", label: "涓婃定姒傜巼" }},
          {{ key: "position_cap", label: "浠撲綅涓婇檺" }},
           {{ key: "confidence_grade", label: "鍙俊搴? }},
          {{ key: "entry_condition", label: "瑙傚療鏉′欢" }},
          {{ key: "invalidation_condition", label: "澶辨晥鏉′欢" }},
          {{ key: "risk_controls", label: "椋庢帶" }},
          {{ key: "top_positive_factors", label: "鎺ㄩ珮鍥犲瓙" }},
          {{ key: "top_negative_factors", label: "鍘嬩綆鍥犲瓙" }}
        ],
        {{
          prob_up: (value) => formatPct(value, 2),
          position_cap: (value) => formatPct(value, 2)
        }}
      );

      document.getElementById("trade-gate-table").innerHTML = renderTable(
        payload.prediction_trade_gate || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "trade_gate", label: "闂ㄧ" }},
           {{ key: "tradable_ratio", label: "鍙氦鏄撳崰姣? }},
           {{ key: "tradable_count", label: "鍙氦鏄撴爣鐨? }},
          {{ key: "blocked_count", label: "鍙楅檺鏍囩殑" }},
          {{ key: "avg_prob_up", label: "骞冲潎涓婃定姒傜巼" }},
          {{ key: "avg_prob_edge", label: "骞冲潎浼樺娍" }},
          {{ key: "alert_level", label: "鍛婅绛夌骇" }},
           {{ key: "alert_score", label: "鍛婅鍒? }},
          {{ key: "recommended_action", label: "寤鸿鍔ㄤ綔" }},
          {{ key: "trade_gate_note", label: "璇存槑" }},
        ],
        {{
          tradable_ratio: (value) => formatPct(value, 2),
          avg_prob_up: (value) => formatPct(value, 2),
          avg_prob_edge: (value) => formatPct(value, 2),
          alert_score: (value) => formatNumber(value, 2),
          tradable_count: (value) => formatNumber(value, 0),
          blocked_count: (value) => formatNumber(value, 0),
        }}
      );

      document.getElementById("institution-summary-table").innerHTML = renderTable(
        payload.institution_holding_summary || [],
        [
          {{ key: "institution_profile", label: "鏈烘瀯鐢诲儚" }},
           {{ key: "stock_count", label: "瑕嗙洊鏍囩殑鏁? }},
          {{ key: "tradable_stock_count", label: "鍙氦鏄撴爣鐨勬暟" }},
           {{ key: "blocked_stock_count", label: "鍙楅檺鏍囩殑鏁? }},
           {{ key: "tradable_ratio", label: "鍙氦鏄撳崰姣? }},
          {{ key: "avg_pct_change", label: "鍧囧€兼定璺屽箙" }},
           {{ key: "avg_return_5d", label: "杩?鏃ユ敹鐩? }},
           {{ key: "avg_return_20d", label: "杩?0鏃ユ敹鐩? }},
           {{ key: "avg_return_60d", label: "杩?0鏃ユ敹鐩? }},
          {{ key: "avg_prob_up", label: "骞冲潎涓婅姒傜巼" }},
          {{ key: "trend_bias", label: "瓒嬪娍鍋忓悜" }},
          {{ key: "top_stocks", label: "浠ｈ〃鏍囩殑" }},
          {{ key: "blocked_tickers", label: "鍙楅檺鏍囩殑" }},
           {{ key: "avg_position_cap", label: "鍧囧€间粨浣嶄笂闄? }},
           {{ key: "max_position_cap", label: "鏈€澶т粨浣嶄笂闄? }},
        ],
        {{
          stock_count: (value) => formatNumber(value, 0),
          tradable_stock_count: (value) => formatNumber(value, 0),
          blocked_stock_count: (value) => formatNumber(value, 0),
          tradable_ratio: (value) => formatPct(value, 2),
          avg_pct_change: (value) => formatPct(value, 2),
          avg_return_5d: (value) => formatPct(value, 2),
          avg_return_20d: (value) => formatPct(value, 2),
          avg_return_60d: (value) => formatPct(value, 2),
          avg_prob_up: (value) => formatPct(value, 2),
          avg_position_cap: (value) => formatPct(value, 2),
          max_position_cap: (value) => formatPct(value, 2),
        }}
      );

      document.getElementById("institution-detail-table").innerHTML = renderTable(
        payload.institution_holding_detail || [],
        [
          {{ key: "stock_name", label: "鏍囩殑" }},
          {{ key: "institution_profiles", label: "鏈烘瀯鐢诲儚" }},
           {{ key: "primary_institution_profile", label: "涓荤敾鍍? }},
          {{ key: "position_cap", label: "浠撲綅涓婇檺" }},
          {{ key: "prob_up", label: "涓婅姒傜巼" }},
           {{ key: "return_5d", label: "5鏃ユ敹鐩? }},
           {{ key: "return_20d", label: "20鏃ユ敹鐩? }},
           {{ key: "return_60d", label: "60鏃ユ敹鐩? }},
          {{ key: "trend_hint", label: "瓒嬪娍鎻愮ず" }},
          {{ key: "final_decision", label: "浜ゆ槗鍐宠" }},
          {{ key: "risk_level", label: "椋庨櫓绛夌骇" }},
           {{ key: "technical_state", label: "鎶€鏈姸鎬? }},
        ],
        {{
          position_cap: (value) => formatPct(value, 2),
          prob_up: (value) => formatPct(value, 2),
          return_5d: (value) => formatPct(value, 2),
          return_20d: (value) => formatPct(value, 2),
          return_60d: (value) => formatPct(value, 2),
        }}
      );

      document.getElementById("data-health-table").innerHTML = renderTable(
        payload.data_health || [],
        [
          {{ key: "artifact_name", label: "浜х墿" }},
          {{ key: "category", label: "绫诲埆" }},
           {{ key: "health_level", label: "鐘舵€? }},
          {{ key: "health_score", label: "鍒嗘暟" }},
           {{ key: "latest_date", label: "鏈€鏂版棩鏈? }},
          {{ key: "days_since_latest", label: "璺濅粖澶╂暟" }},
          {{ key: "row_count", label: "琛屾暟" }},
           {{ key: "min_rows", label: "鏈€浣庤鏁? }},
          {{ key: "blocks_prediction", label: "闃绘柇" }},
          {{ key: "issue", label: "闂" }},
          {{ key: "recommended_action", label: "寤鸿" }}
        ],
        {{
          health_score: (value) => formatNumber(value, 0),
          days_since_latest: (value) => formatNumber(value, 0),
          row_count: (value) => formatNumber(value, 0),
          min_rows: (value) => formatNumber(value, 0)
        }}
      );



      document.getElementById("data-freshness-audit-table").innerHTML = renderTable(
        payload.data_freshness_audit || [],
        [
          {{ key: "artifact_name", label: "Artifact" }},
          {{ key: "module_key", label: "Module" }},
          {{ key: "freshness_scope", label: "Scope" }},
          {{ key: "entity_name", label: "Entity" }},
          {{ key: "source_date", label: "Source Date" }},
          {{ key: "reference_date", label: "Reference" }},
          {{ key: "lag_days", label: "Lag" }},
          {{ key: "freshness_level", label: "Freshness" }},
          {{ key: "blocks_prediction", label: "Blocks" }},
          {{ key: "issue", label: "Issue" }},
          {{ key: "recommended_action", label: "Action" }}
        ],
        {{
          lag_days: (value) => formatNumber(value, 0)
        }}
      );

      const quantAgent = payload.quant_agent_state || {{}};
      const quantLatest = quantAgent.latest_dates || {{}};
      const quantHealth = quantAgent.data_health || {{}};
      const quantGate = quantAgent.trade_gate || {{}};
      const quantModel = quantAgent.model_health || {{}};
      const quantReliability = quantAgent.reliability || {{}};
      const quantVolume = quantAgent.market_volume || payload.market_volume_signal || {{}};
      const quantRuntime = quantAgent.runtime_dependencies || payload.runtime_dependency_health || {{}};
      const quantSession = quantAgent.session_signal_gate || (payload.session_signal_gate || [{{}}])[0] || {{}};
      const quantExecution = quantAgent.watchlist_execution_learning || {{}};
      const quantIntradayExecution = quantAgent.watchlist_execution_intraday_learning || {{}};
      const quantReview = quantAgent.agent_self_review || {{}};
      const quantModuleUsability = quantReview.module_usability || [];
      const quantModuleUsabilityText = quantModuleUsability.length
        ? quantModuleUsability.map((item) => `${{item.subject || item.module_name || item.module_key || "-"}}:${{item.status || "-"}}`).join(" / ")
        : "-";
      const quantAgentRows = [
        {{ metric: "鐢熸垚鏃堕棿", value: quantAgent.generated_at || "-" }},
        {{ metric: "杩愯鑰楁椂", value: quantAgent.duration_seconds != null ? `${{formatNumber(quantAgent.duration_seconds, 2)}} 绉抈 : "-" }},
         {{ metric: "瀹藉熀鏁版嵁鏃?, value": quantLatest.index || "-" }},
         {{ metric: "琛屼笟鏁版嵁鏃?, value": quantLatest.industry || "-" }},
        {{ metric: "閲嶇偣鑲℃暟鎹棩", value: quantLatest.watchlist || "-" }},
        {{ metric: "鏃ョ嚎淇″彿鍙ｅ緞", value: quantSession.daily_signal_scope || "-" }},
        {{ metric: "鏃ョ嚎妯″瀷鏃ユ湡", value: quantSession.daily_model_date || "-" }},
         {{ metric: "瀹炴椂鍙傝€冩棩鏈?, value": quantSession.live_reference_date || "-" }},
        {{ metric: "鎵ц鍙ｅ緞", value: quantSession.execution_mode || "-" }},
         {{ metric: "鏁版嵁闃绘柇椤?, value": formatNumber(quantHealth.blockers || 0, 0) }},
         {{ metric: "鍙鍔ㄤ俊鍙?, value": formatNumber(quantGate.actionable_signal_count || 0, 0) }},
        {{ metric: "椋庢帶鎷︽埅妯″潡", value: (quantGate.blocked_modules || []).join("銆?) || "鏃? }},
        {{ metric: "鏈€浣庢ā鍨嬪仴搴峰垎", value: quantModel.min_health_score != null ? formatNumber(quantModel.min_health_score, 0) : "-" }},
         {{ metric: "鏈€楂樺彲闈犳€ч璀?, value: quantReliability.max_alert_score != null ? formatNumber(quantReliability.max_alert_score, 0) ": "-" }},
        {{ metric: "甯傚満閲忚兘", value: quantVolume.signal_text || "-" }},
        {{ metric: "鍒锋柊渚濊禆", value: quantRuntime.status || "-" }},
         {{ metric: "妯″潡鍙敤鎬?, value": quantModuleUsabilityText }},
        {{ metric: "褰撴棩鎵ц鍙嶉", value: quantIntradayExecution.status ? `${{quantIntradayExecution.status}} (${{
          formatNumber(quantIntradayExecution.risk_control_validated_count || 0, 0)
        }} 閬块櫓楠岃瘉 / ${{
          formatNumber(quantIntradayExecution.possible_missed_rebound_count || 0, 0)
        }} 鍙兘閿欒繃)` : "-" }},
        {{ metric: "鎵ц寤鸿瀛︿範", value: quantExecution.status || "-" }},
        {{ metric: "鎵ц瀛︿範鏍锋湰", value: `${{formatNumber(quantExecution.settled_records || 0, 0)}}/${{formatNumber(quantExecution.records || 0, 0)}} 宸插洖濉玚 }},
      ];
      document.getElementById("quant-agent-state-table").innerHTML = renderTable(
        quantAgentRows,
        [
          {{ key: "metric", label: "鎸囨爣" }},
           {{ key: "value", label: "鐘舵€? }}
        ]
      );

      const marketVolume = payload.market_volume_signal || quantVolume || {{}};
      const marketVolumeRows = [
         {{ metric: "閲忚兘鐘舵€?, value": marketVolume.signal_text || "-" }},
        {{ metric: "甯傚満鏃ユ湡", value: marketVolume.market_date || "-" }},
         {{ metric: "褰撳墠鎴愪氦棰?, value: marketVolume.current_amount_yi != null ? `${{formatNumber(marketVolume.current_amount_yi, 0)}} 浜縛 ": "-" }},
         {{ metric: "棰勮鍏ㄥぉ鎴愪氦棰?, value: marketVolume.projected_amount_yi != null ? `${{formatNumber(marketVolume.projected_amount_yi, 0)}} 浜縛 ": "-" }},
        {{ metric: "鐩稿鏄ㄦ棩", value: marketVolume.projected_vs_previous_pct != null ? formatPct(marketVolume.projected_vs_previous_pct, 2) : "-" }},
         {{ metric: "鐩稿5鏃ュ潎閲?, value: marketVolume.projected_vs_last5_pct != null ? formatPct(marketVolume.projected_vs_last5_pct, 2) ": "-" }},
        {{ metric: "鍙ｅ緞", value: marketVolume.status || "-" }},
      ];
      document.getElementById("market-volume-table").innerHTML = renderTable(
        marketVolumeRows,
        [
          {{ key: "metric", label: "鎸囨爣" }},
           {{ key: "value", label: "鐘舵€? }}
        ]
      );

      document.getElementById("market-regime-threshold-stability-table").innerHTML = renderTable(
        payload.market_regime_threshold_stability || [],
        [
          {{ key: "module_key", label: "Module" }},
          {{ key: "regime_dimension", label: "Regime Axis" }},
          {{ key: "regime", label: "Regime" }},
          {{ key: "threshold_delta", label: "Delta" }},
          {{ key: "window", label: "Window" }},
          {{ key: "passed_windows", label: "Passed" }},
          {{ key: "required_windows", label: "Required" }},
          {{ key: "promotion_passed_windows", label: "Key Passed" }},
          {{ key: "promotion_required_windows", label: "Key Required" }},
          {{ key: "promotion_missing_windows", label: "Missing Key Windows" }},
          {{ key: "stability_score", label: "Score" }},
          {{ key: "promotion_status", label: "Status" }},
          {{ key: "promotion_reason", label: "Reason" }}
        ],
        {{
          threshold_delta: (value) => formatNumber(value, 3),
          stability_score: (value) => formatNumber(value, 2),
          passed_windows: (value) => formatNumber(value, 0),
          required_windows: (value) => formatNumber(value, 0)
        }}
      );

      document.getElementById("runtime-dependency-table").innerHTML = renderTable(
        payload.runtime_dependency_health_csv || [],
        [
           {{ key: "package", label: "鍖? }},
          {{ key: "available", label: "鍙敤" }},
          {{ key: "version", label: "鐗堟湰" }},
           {{ key: "purpose", label: "鐢ㄩ€? }},
          {{ key: "error", label: "閿欒" }}
        ]
      );

      const industryDiag = payload.industry_model_diagnostics || {{}};
      const industryDiagRows = payload.industry_model_diagnostics_csv || industryDiag.issues || [];
      document.getElementById("industry-diagnostics-table").innerHTML = renderTable(
        industryDiagRows,
        [
           {{ key: "diagnostic_code", label: "璇婃柇椤? }},
          {{ key: "severity", label: "绾у埆" }},
           {{ key: "status", label: "鐘舵€? }},
          {{ key: "owner_stage", label: "鐜妭" }},
           {{ key: "metric_value", label: "褰撳墠鍊? }},
           {{ key: "threshold", label: "闃堝€? }},
          {{ key: "evidence", label: "璇佹嵁" }},
           {{ key: "recommended_action", label: "涓嬩竴姝? }}
        ],
        {{
          metric_value: (value) => Number.isNaN(Number(value)) ? (value ?? "-") : formatNumber(value, 4)
        }}
      );
      document.getElementById("system-health-table").innerHTML = renderTable(
        (payload.system_health?.checks || []).slice(0, 28),
        [
           {{ key: "status", label: "鐘舵€? }},
          {{ key: "name", label: "妫€鏌ラ」" }},
          {{ key: "detail", label: "鏄庣粏" }}
        ]
      );

      document.getElementById("health-table").innerHTML = renderTable(
        payload.model_health || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "model_type", label: "妯″瀷" }},
           {{ key: "health_score", label: "鍋ュ悍鍒? }},
           {{ key: "health_level", label: "鐘舵€? }},
          {{ key: "signal_permission", label: "淇″彿鏉冮檺" }},
          {{ key: "reason", label: "鍘熷洜" }}
        ],
        {{
          health_score: (value) => formatNumber(value, 0)
        }}
      );

      document.getElementById("reliability-alert-table").innerHTML = renderTable(
        payload.prediction_reliability_alerts || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "model_type", label: "妯″瀷" }},
           {{ key: "alert_score", label: "棰勮鍒? }},
          {{ key: "alert_level", label: "绾у埆" }},
          {{ key: "recommended_action", label: "寤鸿鍔ㄤ綔" }},
           {{ key: "health_score", label: "鍋ュ悍鍒? }},
          {{ key: "calibration_level", label: "鏍″噯" }},
           {{ key: "live_accuracy", label: "瀹炵洏鍑嗙‘鐜? }},
          {{ key: "evidence", label: "璇佹嵁" }}
        ],
        {{
          alert_score: (value) => formatNumber(value, 0),
          health_score: (value) => formatNumber(value, 0),
          live_accuracy: (value) => formatNumber(value, 4)
        }}
      );

      document.getElementById("final-decision-table").innerHTML = renderTable(
        payload.final_signal_decisions || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "symbol", label: "Code" }},
          {{ key: "entity_name", label: "鏍囩殑" }},
          {{ key: "prob_up", label: "姒傜巼" }},
          {{ key: "prob_edge", label: "浼樺娍" }},
           {{ key: "alert_level", label: "鍙潬鎬? }},
           {{ key: "freshness_source_date", label: "鏁版嵁鏃? }},
          {{ key: "freshness_lag_days", label: "婊炲悗" }},
           {{ key: "freshness_gate", label: "鏂伴矞搴? }},
          {{ key: "final_decision", label: "鍐崇瓥" }},
          {{ key: "position_cap", label: "浠撲綅涓婇檺" }},
          {{ key: "recommended_action", label: "寤鸿" }}
        ],
        {{
          prob_up: (value) => formatPct(value, 2),
          threshold: (value) => formatPct(value, 2),
          overnight_external_risk_score: (value) => formatNumber(value, 0),
          overnight_threshold_delta: (value) => formatPct(value, 2),
          prob_edge: (value) => formatPct(value, 2),
          freshness_lag_days: (value) => formatNumber(value, 0),
          position_cap: (value) => formatPct(value, 2)
        }}
      );

      document.getElementById("prediction-confidence-table").innerHTML = renderTable(
        payload.prediction_confidence_intervals || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "symbol", label: "Code" }},
          {{ key: "entity_name", label: "鏍囩殑" }},
           {{ key: "final_decision", label: "鏈€缁堝喅绛? }},
          {{ key: "current_prob_up", label: "褰撳墠姒傜巼" }},
          {{ key: "prob_bin", label: "鍘嗗彶鍖洪棿" }},
          {{ key: "bin_samples", label: "鏍锋湰" }},
           {{ key: "empirical_up_rate", label: "鍘嗗彶涓婃定鐜? }},
          {{ key: "empirical_ci_low", label: "95%涓嬬晫" }},
          {{ key: "empirical_ci_high", label: "95%涓婄晫" }},
          {{ key: "current_vs_empirical_gap", label: "褰撳墠-鍘嗗彶" }},
           {{ key: "confidence_grade", label: "鍙俊搴? }},
          {{ key: "confidence_note", label: "璇存槑" }}
        ],
        {{
          current_prob_up: (value) => formatPct(value, 2),
          bin_samples: (value) => formatNumber(value, 0),
          empirical_up_rate: (value) => formatPct(value, 2),
          empirical_ci_low: (value) => formatPct(value, 2),
          empirical_ci_high: (value) => formatPct(value, 2),
          current_vs_empirical_gap: (value) => formatPct(value, 2)
        }}
      );

      document.getElementById("feature-importance-table").innerHTML = renderTable(
        payload.model_feature_importance || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "model_type", label: "妯″瀷" }},
          {{ key: "selected_symbols", label: "瑕嗙洊鏍囩殑" }},
          {{ key: "feature_rank", label: "鎺掑悕" }},
          {{ key: "feature_label", label: "鍥犲瓙" }},
          {{ key: "feature_group", label: "绫诲埆" }},
           {{ key: "importance", label: "鏁忔劅搴? }},
          {{ key: "signed_sensitivity", label: "鏂瑰悜寮哄害" }},
          {{ key: "direction_if_feature_rises", label: "鍥犲瓙鍗囬珮褰卞搷" }}
        ],
        {{
          feature_rank: (value) => formatNumber(value, 0),
          importance: (value) => formatPct(value, 2),
          signed_sensitivity: (value) => formatPct(value, 2)
        }}
      );

      document.getElementById("signal-explanation-table").innerHTML = renderTable(
        payload.latest_signal_explanations || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "entity_name", label: "鏍囩殑" }},
          {{ key: "prob_up", label: "涓婃定姒傜巼" }},
           {{ key: "threshold", label: "闃堝€? }},
           {{ key: "final_decision", label: "鏈€缁堝喅绛? }},
          {{ key: "feature_rank", label: "鎺掑悕" }},
          {{ key: "feature_label", label: "鍏抽敭鍥犲瓙" }},
          {{ key: "feature_group", label: "绫诲埆" }},
           {{ key: "standardized_value", label: "鍋忕鍧囧€? }},
          {{ key: "contribution", label: "鏈褰卞搷" }},
          {{ key: "contribution_direction", label: "鏂瑰悜" }},
          {{ key: "explanation_note", label: "瑙ｉ噴" }}
        ],
        {{
          prob_up: (value) => formatPct(value, 2),
          threshold: (value) => formatNumber(value, 2),
          feature_rank: (value) => formatNumber(value, 0),
          standardized_value: (value) => formatNumber(value, 2),
          contribution: (value) => formatPct(value, 2)
        }}
      );

      document.getElementById("calibration-table").innerHTML = renderTable(
        payload.probability_calibration || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "model_type", label: "妯″瀷" }},
          {{ key: "samples", label: "鏍锋湰" }},
          {{ key: "ece", label: "ECE" }},
          {{ key: "brier_score", label: "Brier" }},
          {{ key: "prob_std", label: "姒傜巼娉㈠姩" }},
          {{ key: "calibration_level", label: "绛夌骇" }},
          {{ key: "calibration_note", label: "璇存槑" }}
        ],
        {{
          ece: (value) => formatNumber(value, 4),
          brier_score: (value) => formatNumber(value, 4),
          prob_std: (value) => formatNumber(value, 4)
        }}
      );

      document.getElementById("calibration-application-table").innerHTML = renderTable(
        payload.probability_calibration_application || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "model_type", label: "妯″瀷" }},
          {{ key: "method", label: "鏂规硶" }},
          {{ key: "validation_samples", label: "鏍锋湰" }},
           {{ key: "raw_prob_mean", label: "鍘熷鍧囧€? }},
           {{ key: "calibrated_prob_mean", label: "鏍″噯鍧囧€? }},
          {{ key: "mean_abs_delta", label: "骞冲潎璋冩暣" }},
          {{ key: "signal_changes", label: "淇″彿鍙樺寲" }}
        ],
        {{
          raw_prob_mean: (value) => formatPct(value, 2),
          calibrated_prob_mean: (value) => formatPct(value, 2),
          mean_abs_delta: (value) => formatPct(value, 2)
        }}
      );


      document.getElementById("calibration-method-comparison-table").innerHTML = renderTable(
        payload.probability_calibration_method_comparison || [],
        [
          {{ key: "module_name", label: "Module" }},
          {{ key: "method", label: "Method" }},
          {{ key: "method_rank", label: "Rank" }},
          {{ key: "evaluation_samples", label: "Samples" }},
          {{ key: "ece", label: "ECE" }},
          {{ key: "brier_score", label: "Brier" }},
          {{ key: "log_loss", label: "LogLoss" }},
          {{ key: "auc", label: "AUC" }},
          {{ key: "ece_lift_vs_raw", label: "ECE Lift" }},
          {{ key: "is_best_method", label: "Best" }},
          {{ key: "passes_promotion_guard", label: "Pass" }},
          {{ key: "recommended_action", label: "Action" }}
        ],
        {{
          method_rank: (value) => formatNumber(value, 0),
          evaluation_samples: (value) => formatNumber(value, 0),
          ece: (value) => formatNumber(value, 4),
          brier_score: (value) => formatNumber(value, 4),
          log_loss: (value) => formatNumber(value, 4),
          auc: (value) => formatNumber(value, 4),
          ece_lift_vs_raw: (value) => formatNumber(value, 4)
        }}
      );

      document.getElementById("ledger-table").innerHTML = renderTable(
        payload.live_scorecard || [],
        [
          {{ key: "module_name", label: "妯″潡" }},
          {{ key: "model_type", label: "妯″瀷" }},
          {{ key: "window", label: "绐楀彛" }},
          {{ key: "total_records", label: "绱璁板綍" }},
           {{ key: "pending_records", label: "寰呭洖濉? }},
           {{ key: "settled_records", label: "宸插洖濉? }},
           {{ key: "accuracy", label: "鍑嗙‘鐜? }},
          {{ key: "auc", label: "AUC" }},
           {{ key: "signal_total_return", label: "淇″彿鎬绘敹鐩? }}
        ],
        {{
          accuracy: (value) => formatNumber(value, 4),
          auc: (value) => formatNumber(value, 4),
          signal_total_return: (value) => formatPct(value, 2)
        }}
      );

      document.getElementById("event-log").textContent = (runtime.events || []).join("\\n");
      updateDashboardFrame(outputs, manifest);
    }}


    function renderWatchlistIntraday(records, meta = {{}}) {{
      document.getElementById("watchlist-intraday-table").innerHTML = renderTable(
        records || [],
        [
          {{ key: "stock_name", label: "鑲＄エ" }},
          {{ key: "current_price", label: "鐜颁环" }},
          {{ key: "pct_change", label: "浠婃棩娑ㄨ穼" }},
           {{ key: "change_amount", label: "娑ㄨ穼棰? }},
          {{ key: "amount_billion", label: "鎴愪氦棰?浜?" }},
          {{ key: "main_net_inflow_billion", label: "涓诲姏鍑€娴佸叆(浜?" }},
          {{ key: "main_net_inflow_pct", label: "涓诲姏鍑€鍗犳瘮" }},
           {{ key: "quote_status", label: "鐘舵€? }}
        ],
        {{
          current_price: (value) => formatNumber(value, 2),
          pct_change: (value) => `${{formatNumber(value, 2)}}%`,
          change_amount: (value) => formatNumber(value, 2),
          amount_billion: (value) => formatNumber(value, 2),
          main_net_inflow_billion: (value) => formatNumber(value, 2),
          main_net_inflow_pct: (value) => `${{formatNumber(value, 2)}}%`
        }}
      );
      const status = document.getElementById("watchlist-intraday-status");
      const generatedAt = meta.generated_at || (records && records[0] && records[0].generated_at) || "";
      const source = meta.source || "cache";
      const errorText = meta.error ? `; ${{meta.error}}` : "";
      status.textContent = `Intraday snapshot: ${{source}} ${{generatedAt}}${{errorText}}`;
    }}


    function renderWatchlistIntradayAction(records) {{
      document.getElementById("watchlist-intraday-action-table").innerHTML = renderTable(
        records || [],
        [
          {{ key: "stock_name", label: "Stock" }},
          {{ key: "current_price", label: "Price" }},
          {{ key: "intraday_pct_change", label: "Today" }},
          {{ key: "reclaim_level", label: "Reclaim" }},
          {{ key: "pressure_level", label: "Pressure" }},
          {{ key: "price_zone", label: "Zone" }},
          {{ key: "intraday_action", label: "Action" }},
          {{ key: "urgency_score", label: "Urgency" }},
          {{ key: "action_rationale", label: "Reason" }}
        ],
        {{
          current_price: (value) => formatNumber(value, 2),
          intraday_pct_change: (value) => `${{formatNumber(value, 2)}}%`,
          reclaim_level: (value) => formatNumber(value, 2),
          pressure_level: (value) => formatNumber(value, 2),
          urgency_score: (value) => formatNumber(value, 0)
        }}
      );
    }}

    function renderWatchlistOpeningExecution(records) {{
      document.getElementById("watchlist-opening-execution-table").innerHTML = renderTable(
        records || [],
        [
          {{ key: "stock_name", label: "鑲＄エ" }},
           {{ key: "opening_scenario", label: "寮€鐩樻儏鏅? }},
           {{ key: "gap_pct", label: "寮€鐩樼己鍙? }},
           {{ key: "opening_price_zone", label: "寮€鐩樹綅缃? }},
          {{ key: "current_price_zone", label: "褰撳墠浣嶇疆" }},
          {{ key: "execution_permission", label: "鎵ц璁稿彲" }},
          {{ key: "opening_action", label: "鏃╃洏鍔ㄤ綔" }},
          {{ key: "allow_new_position", label: "鍏佽鏂板" }},
          {{ key: "urgency_score", label: "绱ф€ュ害" }},
          {{ key: "action_rationale", label: "鍘熷洜" }}
        ],
        {{
          gap_pct: (value) => formatPct(value, 2),
          urgency_score: (value) => formatNumber(value, 0)
        }}
      );
    }}

    function renderWatchlistExecutionIntradayReview(records) {{
      document.getElementById("watchlist-execution-intraday-review-table").innerHTML = renderTable(
        records || [],
        [
          {{ key: "stock_name", label: "鑲＄エ" }},
          {{ key: "opening_action_code", label: "鏃╃洏鍔ㄤ綔" }},
          {{ key: "same_day_learning_label", label: "褰撴棩鍙嶉" }},
          {{ key: "reference_price", label: "鍙傝€冧环" }},
          {{ key: "reference_price_source", label: "鍙傝€冩簮" }},
          {{ key: "current_price", label: "鐜颁环" }},
          {{ key: "low", label: "鏃ュ唴浣庣偣" }},
           {{ key: "defense_level", label: "闃插畧浣? }},
          {{ key: "same_day_return", label: "褰撴棩鏀剁泭" }},
          {{ key: "intraday_low_return_from_reference", label: "浣庣偣鍋忕" }},
          {{ key: "defense_broken_intraday", label: "璺岀牬闃插畧" }},
          {{ key: "evidence", label: "璇佹嵁" }}
        ],
        {{
          reference_price: (value) => formatNumber(value, 2),
          current_price: (value) => formatNumber(value, 2),
          low: (value) => formatNumber(value, 2),
          defense_level: (value) => formatNumber(value, 2),
          same_day_return: (value) => formatPct(value, 2),
          intraday_low_return_from_reference: (value) => formatPct(value, 2)
        }}
      );
    }}

    function renderWatchlistPositionSizing(records) {{
      document.getElementById("watchlist-position-sizing-table").innerHTML = renderTable(
        records || [],
        [
          {{ key: "stock_name", label: "鑲＄エ" }},
          {{ key: "current_price", label: "鐜颁环" }},
           {{ key: "defense_level", label: "闃插畧浣? }},
          {{ key: "stop_distance_pct", label: "姝㈡崯璺濈" }},
          {{ key: "risk_budget_per_trade_pct", label: "鍗曠瑪椋庨櫓" }},
          {{ key: "model_position_cap", label: "妯″瀷涓婇檺" }},
          {{ key: "suggested_new_position_pct", label: "寤鸿鏂板" }},
          {{ key: "estimated_loss_at_stop_pct", label: "浼扮畻姝㈡崯鎹熷け" }},
          {{ key: "sizing_action_code", label: "Sizing" }},
          {{ key: "sizing_rationale", label: "鍘熷洜" }}
        ],
        {{
          current_price: (value) => formatNumber(value, 2),
          defense_level: (value) => formatNumber(value, 2),
          stop_distance_pct: (value) => formatPct(value, 2),
          risk_budget_per_trade_pct: (value) => formatPct(value, 2),
          model_position_cap: (value) => formatPct(value, 2),
          suggested_new_position_pct: (value) => formatPct(value, 2),
          estimated_loss_at_stop_pct: (value) => formatPct(value, 2)
        }}
      );
    }}

    function renderSessionSignalGate(records) {{
      document.getElementById("session-signal-gate-table").innerHTML = renderTable(
        records || [],
        [
          {{ key: "session_phase", label: "浜ゆ槗鏃舵" }},
          {{ key: "daily_model_date", label: "鏃ョ嚎妯″瀷鏃ユ湡" }},
           {{ key: "live_reference_date", label: "瀹炴椂鍙傝€冩棩鏈? }},
          {{ key: "daily_signal_scope", label: "鏃ョ嚎鍙ｅ緞" }},
          {{ key: "current_day_live_available", label: "浠婃棩瀹炴椂" }},
          {{ key: "execution_mode", label: "鎵ц鍙ｅ緞" }},
          {{ key: "blocks_current_day_confirmation", label: "闃绘柇浠婃棩纭" }},
          {{ key: "recommended_action", label: "寤鸿鍔ㄤ綔" }},
          {{ key: "evidence", label: "璇佹嵁" }}
        ]
      );
    }}

    async function refreshLiveWatchlist() {{
      const response = await fetch("/api/live-watchlist", {{ cache: "no-store" }});
      if (!response.ok) {{
        throw new Error(`Live watchlist failed ${{response.status}}`);
      }}
      const payload = await response.json();
      renderWatchlistIntraday(payload.records || [], payload);
      renderWatchlistIntradayAction(payload.actions || []);
      renderWatchlistOpeningExecution(payload.opening_execution || []);
      renderWatchlistPositionSizing(payload.position_sizing || []);
      renderWatchlistExecutionIntradayReview(payload.intraday_execution_review || []);
      if (payload.session_signal_gate) {{
        renderSessionSignalGate(payload.session_signal_gate || []);
      }}
    }}

    async function refreshStatus() {{
      const response = await fetch("/api/status", {{ cache: "no-store" }});
      if (!response.ok) {{
        throw new Error(`璇诲彇鐘舵€佸け璐? ${{response.status}}`);
      }}
      const payload = await response.json();
      renderStatus(payload);
    }}

    async function triggerRefresh(runValidation) {{
      const response = await fetch("/api/refresh", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ run_validation: runValidation }})
      }});
      const payload = await response.json();
      if (!response.ok) {{
        alert(payload.message || "鍒锋柊璇锋眰澶辫触");
        return;
      }}
      await refreshStatus();
    }}

    renderStatus(initialStatus);
    refreshLiveWatchlist().catch((error) => {{
      document.getElementById("watchlist-intraday-status").textContent = error.message;
    }});
    setInterval(() => {{
      refreshLiveWatchlist().catch((error) => {{
        document.getElementById("watchlist-intraday-status").textContent = error.message;
      }});
    }}, 60000);
    setInterval(() => {{
      refreshStatus().catch((error) => {{
        document.getElementById("last-error").textContent = error.message;
      }});
    }}, 5000);
  </script>
</body>
</html>
"""


def _render_app_html(status: dict[str, object], *, host: str, port: int) -> str:
    """Render a compact control room without depending on the legacy HTML block above."""
    initial_status = json.dumps(status, ensure_ascii=False)
    outputs = status.get("outputs", {}) if isinstance(status, dict) else {}
    dashboard_url = "/artifacts/dashboard.html"
    if isinstance(outputs, dict):
        dashboard_info = outputs.get("dashboard", {})
        if isinstance(dashboard_info, dict):
            dashboard_url = str(dashboard_info.get("url") or dashboard_url)
    title = "A-Share Quant Control Room"
    page = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>__TITLE__</title>
  <style>
    :root {
      --bg: #f5f5f7;
      --paper: #fff;
      --ink: #1d1d1f;
      --muted: #666b75;
      --line: rgba(0,0,0,.1);
      --warn: #b35c00;
      --ok: #137333;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--ink); font-family: Arial, "Microsoft YaHei", sans-serif; }
    header { position: sticky; top: 0; z-index: 10; background: rgba(255,255,255,.92); border-bottom: 1px solid var(--line); }
    .bar, .wrap { width: min(1280px, calc(100vw - 28px)); margin: 0 auto; }
    .bar { min-height: 46px; display: flex; align-items: center; gap: 18px; }
    .bar a { color: #333; text-decoration: none; font-size: 14px; }
    .wrap { display: grid; gap: 14px; padding: 14px 0 24px; }
    .card { background: var(--paper); border: 1px solid var(--line); border-radius: 8px; padding: 14px; overflow: hidden; }
    .hero { display: grid; grid-template-columns: 1fr 360px; gap: 14px; align-items: start; }
    h1, h2, h3 { margin: 0 0 10px; }
    h1 { font-size: 28px; }
    h2 { font-size: 20px; }
    p { color: var(--muted); line-height: 1.6; margin: 0 0 10px; }
    .meta { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .meta div { border: 1px solid var(--line); border-radius: 8px; padding: 9px; min-height: 56px; }
    .meta strong { display: block; font-size: 12px; color: var(--muted); margin-bottom: 4px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
    .full { grid-column: 1 / -1; }
    .ok { color: var(--ok); font-weight: 700; }
    .warn { color: var(--warn); font-weight: 700; }
    .note { color: var(--muted); font-size: 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { border-bottom: 1px solid var(--line); padding: 8px 6px; text-align: left; vertical-align: top; }
    th { color: var(--muted); font-size: 12px; white-space: nowrap; }
    button, .link-btn { border: 1px solid var(--line); border-radius: 8px; background: #fff; color: #111; padding: 9px 12px; text-decoration: none; cursor: pointer; }
    .actions { display: flex; gap: 8px; flex-wrap: wrap; }
    pre { white-space: pre-wrap; max-height: 220px; overflow: auto; border: 1px solid var(--line); border-radius: 8px; padding: 10px; background: #fafafa; }
    @media (max-width: 900px) { .hero, .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <div class="bar">
      <strong>__TITLE__</strong>
      <a href="#watchlist">重点股票</a>
      <a href="#market">市场</a>
      <a href="#runtime">运行状态</a>
      <a href="__DASHBOARD_URL__" target="_blank" rel="noopener">旧仪表盘</a>
    </div>
  </header>
  <main class="wrap">
    <section class="card hero">
      <div>
        <h1>重点股票和市场优先</h1>
        <p>这里先看重点股票、市场信号和数据日期。若重点观察文件不是今天生成，会直接提示，避免把旧日线误当成今日数据。</p>
        <div class="actions">
          <button onclick="triggerRefresh(false)">快速刷新</button>
          <button onclick="triggerRefresh(true)">完整刷新</button>
          <a class="link-btn" href="__DASHBOARD_URL__" target="_blank" rel="noopener">打开完整 dashboard</a>
        </div>
      </div>
      <div class="meta">
        <div><strong>服务地址</strong><span>__SERVER__</span></div>
        <div><strong>运行状态</strong><span id="running-card">-</span></div>
        <div><strong>生成时间</strong><span id="generated-at-card">-</span></div>
        <div><strong>模型类型</strong><span id="model-type-card">-</span></div>
        <div><strong>重点数据日期 / 模型日期</strong><span id="watchlist-date-pair">-</span></div>
        <div><strong>新鲜度</strong><span id="watchlist-freshness-summary">-</span></div>
      </div>
    </section>

    <section class="card grid" id="watchlist">
      <div class="full">
        <h2>今日盘中重点观察</h2>
        <p id="watchlist-note">读取当天重点观察层中。</p>
      </div>
      <div class="full" id="watchlist-priority-table"></div>
      <div class="full">
        <h3>日线模型基准</h3>
        <p class="note">这里保留日线模型文件日期，用来和当天实时观察层分开看。</p>
      </div>
      <div class="full" id="watchlist-table"></div>
      <div class="full">
        <h3>盘中快照</h3>
        <p class="note" id="watchlist-intraday-status">等待实时快照。</p>
        <div id="watchlist-intraday-table"></div>
      </div>
      <div class="full">
        <h3>当日执行反馈</h3>
        <div id="watchlist-execution-intraday-review-table"></div>
      </div>
      <div class="full">
        <h3>明日反馈门禁</h3>
        <div id="watchlist-tomorrow-feedback-gate-table"></div>
      </div>
      <div class="full">
        <h3>复合确认门禁</h3>
        <div id="watchlist-composite-confirmation-gate-table"></div>
      </div>
      <div class="full">
        <h3>盘中确认门禁</h3>
        <div id="watchlist-live-confirmation-gate-table"></div>
      </div>
      <div class="full">
        <h3>最终门禁学习评分</h3>
        <div id="watchlist-live-gate-scorecard-table"></div>
      </div>
      <div class="full">
        <h3>最终门禁回填台账</h3>
        <div id="watchlist-live-gate-ledger-table"></div>
      </div>
      <div class="full">
        <h3>执行建议学习</h3>
        <div id="watchlist-execution-scorecard-table"></div>
      </div>
      <div class="full">
        <h3>模块可用性</h3>
        <div id="agent-self-review-table"></div>
      </div>
    </section>

    <section class="card grid" id="market">
      <div class="full">
        <h2>市场</h2>
      </div>
      <div class="full">
        <h3>宽基指数</h3>
        <div id="index-table"></div>
      </div>
      <div class="full">
        <h3>交易口径</h3>
        <div id="session-gate-table"></div>
      </div>
      <div class="full">
        <h3>成交量</h3>
        <div id="market-volume-table"></div>
      </div>
      <div class="full">
        <h3>外盘学习评分</h3>
        <div id="overnight-us-signal-scorecard-table"></div>
      </div>
    </section>

    <section class="card" id="runtime">
      <h2>运行状态</h2>
      <div class="meta">
        <div><strong>最后消息</strong><span id="last-message">-</span></div>
        <div><strong>最后错误</strong><span id="last-error">-</span></div>
        <div><strong>开始时间</strong><span id="last-started">-</span></div>
        <div><strong>结束时间</strong><span id="last-finished">-</span></div>
      </div>
      <h3>文件更新时间</h3>
      <div id="artifact-list" class="note"></div>
      <h3>事件日志</h3>
      <pre id="event-log">-</pre>
    </section>
  </main>

  <script>
    const initialStatus = __INITIAL_STATUS__;
    const todayChina = "__TODAY__";
    const renderText = (value) => value === null || value === undefined || value === "" ? "-" : String(value);
    const escapeHtml = (value) => String(renderText(value))
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
    const formatNumber = (value, digits = 2) => {
      const num = Number(value);
      if (!Number.isFinite(num)) return "-";
      return num.toLocaleString("zh-CN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
    };
    const formatPct = (value, digits = 2) => {
      const num = Number(value);
      if (!Number.isFinite(num)) return "-";
      return `${formatNumber(num * 100, digits)}%`;
    };
    const renderTable = (records, columns) => {
      const rows = Array.isArray(records) ? records : [];
      const head = `<thead><tr>${columns.map((column) => `<th>${escapeHtml(column.label)}</th>`).join("")}</tr></thead>`;
      const body = rows.length
        ? `<tbody>${rows.map((row) => `<tr>${columns.map((column) => `<td>${escapeHtml(column.format ? column.format(row[column.key], row) : row[column.key])}</td>`).join("")}</tr>`).join("")}</tbody>`
        : `<tbody><tr><td colspan="${columns.length}" class="note">暂无数据。</td></tr></tbody>`;
      return `<table>${head}${body}</table>`;
    };
    const dateOnly = (value) => renderText(value).slice(0, 10);
    const maxDate = (records, key) => {
      const values = (Array.isArray(records) ? records : []).map((row) => dateOnly(row[key])).filter((value) => value !== "-");
      return values.length ? values.sort().at(-1) : "-";
    };

    function renderFreshness(payload) {
      const focusDate = maxDate(payload.watchlist_focus, "date");
      const priorityDate = maxDate(payload.watchlist_priority_view, "display_date");
      const priorityModelDate = maxDate(payload.watchlist_priority_view, "model_date");
      const modelDate = priorityModelDate !== "-" ? priorityModelDate : dateOnly(payload.quant_agent_state?.latest_dates?.watchlist);
      const fileUpdated = payload.outputs?.watchlist_stock_focus?.modified_at || payload.outputs?.watchlist_stock_focus?.updated_at || "-";
      const visibleDate = priorityDate !== "-" ? priorityDate : focusDate;
      const dependencyGate = payload.watchlist_dependency_freshness_gate || {};
      const dependencyLagged = ["blocked", "warn"].includes(String(dependencyGate.status || ""));
      const dependencyText = dependencyLagged ? `重点依赖滞后：${dependencyGate.evidence || dependencyGate.action || "-"}` : "";
      const isToday = visibleDate === todayChina;
      const lagsModel = focusDate !== "-" && modelDate !== "-" && focusDate < modelDate;
      const message = isToday
        ? `今日盘中观察已更新；日线模型基准是 ${modelDate}。`
        : `当前重点观察日期是 ${visibleDate}，不是今天 ${todayChina}。`;
      document.getElementById("watchlist-date-pair").textContent = `${visibleDate} / ${modelDate}`;
      document.getElementById("watchlist-freshness-summary").className = isToday && !lagsModel && !dependencyLagged ? "ok" : "warn";
      document.getElementById("watchlist-freshness-summary").textContent = lagsModel
        ? `${message} 数据日期早于模型/参考日期：${modelDate}。`
        : dependencyLagged
          ? `${message} ${dependencyText}`
          : message;
      document.getElementById("watchlist-note").textContent = `实时观察日期：${visibleDate}；日线模型文件更新时间：${fileUpdated}${dependencyLagged ? `；${dependencyGate.action || dependencyText}` : ""}`;
    }

    function renderWatchlist(payload) {
      document.getElementById("watchlist-priority-table").innerHTML = renderTable(payload.watchlist_priority_view || [], [
        { key: "display_date", label: "观察日期" },
        { key: "model_date", label: "模型基准" },
        { key: "symbol", label: "代码" },
        { key: "stock_name", label: "股票" },
        { key: "current_price", label: "现价", format: (value) => formatNumber(value, 2) },
        { key: "intraday_pct_change", label: "今日涨跌", format: (value) => `${formatNumber(value, 2)}%` },
        { key: "rank", label: "排序" },
        { key: "risk_adjusted_score", label: "评分", format: (value) => formatNumber(value, 2) },
        { key: "action_label", label: "建议" },
        { key: "intraday_action", label: "盘中动作" },
        { key: "tomorrow_gate_action", label: "明日门禁" },
        { key: "composite_action", label: "复合门禁" },
        { key: "live_gate_action", label: "盘中门禁" },
        { key: "allow_intraday_execution", label: "允许执行" },
        { key: "live_max_position_cap", label: "执行上限", format: (value) => formatPct(value, 2) },
        { key: "urgency_score", label: "紧急度" },
        { key: "action_rationale", label: "依据" },
      ]);
      document.getElementById("watchlist-table").innerHTML = renderTable(payload.watchlist_focus || [], [
        { key: "date", label: "日期" },
        { key: "symbol", label: "代码" },
        { key: "stock_name", label: "股票" },
        { key: "close", label: "收盘", format: (value) => formatNumber(value, 2) },
        { key: "pct_change", label: "涨跌", format: (value) => `${formatNumber(value, 2)}%` },
        { key: "prob_up", label: "上涨概率", format: (value) => formatPct(value, 2) },
        { key: "signal_text", label: "信号" },
        { key: "technical_state", label: "技术状态" },
        { key: "risk_level", label: "风险" },
      ]);
      document.getElementById("watchlist-execution-intraday-review-table").innerHTML = renderTable(payload.watchlist_execution_intraday_review || [], [
        { key: "stock_name", label: "股票" },
        { key: "same_day_learning_label", label: "反馈" },
        { key: "same_day_return", label: "当日收益", format: (value) => formatPct(value, 2) },
        { key: "defense_broken_intraday", label: "跌破防守" },
        { key: "evidence", label: "证据" },
      ]);
      document.getElementById("watchlist-tomorrow-feedback-gate-table").innerHTML = renderTable(payload.watchlist_tomorrow_feedback_gate || [], [
        { key: "gate_date", label: "门禁日期" },
        { key: "stock_name", label: "股票" },
        { key: "gate_action", label: "明日动作" },
        { key: "allow_new_position", label: "允许新增" },
        { key: "max_position_cap", label: "仓位上限", format: (value) => formatPct(value, 2) },
        { key: "required_confirmation", label: "确认条件" },
        { key: "feedback_label", label: "反馈标签" },
        { key: "gate_reason", label: "原因" },
      ]);
      document.getElementById("watchlist-composite-confirmation-gate-table").innerHTML = renderTable(payload.watchlist_composite_confirmation_gate || [], [
        { key: "gate_date", label: "门禁日期" },
        { key: "stock_name", label: "股票" },
        { key: "composite_action", label: "复合动作" },
        { key: "allow_signal_upgrade", label: "允许升级" },
        { key: "allow_new_position", label: "允许新增" },
        { key: "max_position_cap", label: "仓位上限", format: (value) => formatPct(value, 2) },
        { key: "required_confirmation", label: "确认条件" },
        { key: "confidence_score", label: "确认分", format: (value) => formatNumber(value, 1) },
        { key: "external_risk_level", label: "外盘" },
        { key: "market_volume_signal", label: "量能" },
        { key: "reason", label: "原因" },
      ]);
      document.getElementById("watchlist-live-confirmation-gate-table").innerHTML = renderTable(payload.watchlist_live_confirmation_gate || [], [
        { key: "quote_time", label: "报价时间" },
        { key: "stock_name", label: "股票" },
        { key: "live_gate_action", label: "盘中动作" },
        { key: "allow_intraday_execution", label: "允许执行" },
        { key: "allow_new_position", label: "允许新增" },
        { key: "max_position_cap", label: "执行上限", format: (value) => formatPct(value, 2) },
        { key: "required_confirmation", label: "确认条件" },
        { key: "confidence_score", label: "确认分", format: (value) => formatNumber(value, 1) },
        { key: "composite_action", label: "复合门禁" },
        { key: "opening_action_code", label: "开盘动作" },
        { key: "reason", label: "原因" },
      ]);
      document.getElementById("watchlist-live-gate-scorecard-table").innerHTML = renderTable(payload.watchlist_live_gate_scorecard || [], [
        { key: "live_gate_action", label: "门禁动作" },
        { key: "records", label: "记录" },
        { key: "settled_records", label: "已回填" },
        { key: "pending_records", label: "待回填" },
        { key: "avoided_loss_count", label: "避险有效" },
        { key: "missed_rebound_count", label: "错过反弹" },
        { key: "confirmed_gain_count", label: "确认盈利" },
        { key: "risk_control_help_rate", label: "避险率", format: (value) => formatPct(value, 2) },
        { key: "missed_rebound_rate", label: "错过率", format: (value) => formatPct(value, 2) },
        { key: "confirmed_gain_rate", label: "盈利率", format: (value) => formatPct(value, 2) },
        { key: "avg_return_3d", label: "3D", format: (value) => formatPct(value, 2) },
      ]);
      document.getElementById("watchlist-live-gate-ledger-table").innerHTML = renderTable(payload.watchlist_live_gate_ledger || [], [
        { key: "decision_date", label: "日期" },
        { key: "stock_name", label: "股票" },
        { key: "live_gate_action", label: "门禁动作" },
        { key: "allow_intraday_execution", label: "允许执行" },
        { key: "max_position_cap", label: "上限", format: (value) => formatPct(value, 2) },
        { key: "reference_price", label: "参考价", format: (value) => formatNumber(value, 2) },
        { key: "outcome_status", label: "回填状态" },
        { key: "return_1d", label: "1D", format: (value) => formatPct(value, 2) },
        { key: "return_3d", label: "3D", format: (value) => formatPct(value, 2) },
        { key: "return_5d", label: "5D", format: (value) => formatPct(value, 2) },
        { key: "live_gate_result_label", label: "结果" },
      ]);
      document.getElementById("watchlist-execution-scorecard-table").innerHTML = renderTable(payload.watchlist_execution_scorecard || [], [
        { key: "action_code", label: "动作类型" },
        { key: "records", label: "记录" },
        { key: "settled_records", label: "已回填" },
        { key: "pending_records", label: "待回填" },
        { key: "avoided_loss_count", label: "避险有效" },
        { key: "missed_rebound_count", label: "错过反弹" },
        { key: "risk_control_help_rate", label: "避险率", format: (value) => formatPct(value, 2) },
        { key: "missed_rebound_rate", label: "错过率", format: (value) => formatPct(value, 2) },
        { key: "avg_return_1d", label: "1D", format: (value) => formatPct(value, 2) },
        { key: "avg_return_3d", label: "3D", format: (value) => formatPct(value, 2) },
        { key: "avg_return_5d", label: "5D", format: (value) => formatPct(value, 2) },
      ]);
      document.getElementById("agent-self-review-table").innerHTML = renderTable(payload.agent_daily_self_review || [], [
        { key: "review_type", label: "类型" },
        { key: "priority", label: "优先级" },
        { key: "subject", label: "对象" },
        { key: "status", label: "状态" },
        { key: "tomorrow_action", label: "下一步" },
      ]);
    }

    function renderMarket(payload) {
      document.getElementById("index-table").innerHTML = renderTable(payload.latest_index_predictions || [], [
        { key: "date", label: "日期" },
        { key: "symbol", label: "代码" },
        { key: "index_name", label: "指数" },
        { key: "close", label: "收盘", format: (value) => formatNumber(value, 2) },
        { key: "prob_up", label: "上涨概率", format: (value) => formatPct(value, 2) },
        { key: "signal_text", label: "信号" },
      ]);
      document.getElementById("session-gate-table").innerHTML = renderTable(payload.session_signal_gate || [], [
        { key: "session_date", label: "交易日" },
        { key: "session_phase", label: "阶段" },
        { key: "daily_model_date", label: "日线模型日期" },
        { key: "live_reference_date", label: "实时参考日期" },
        { key: "execution_mode", label: "执行口径" },
        { key: "recommended_action", label: "建议" },
      ]);
      document.getElementById("market-volume-table").innerHTML = renderTable(payload.market_volume_signal_csv || [], [
        { key: "metric", label: "指标" },
        { key: "value", label: "数值" },
        { key: "note", label: "备注" },
      ]);
      document.getElementById("overnight-us-signal-scorecard-table").innerHTML = renderTable(payload.overnight_us_signal_scorecard || [], [
        { key: "external_risk_level", label: "外盘状态" },
        { key: "suggested_gate_action", label: "门禁动作" },
        { key: "records", label: "记录" },
        { key: "settled_records", label: "已回填" },
        { key: "risk_warning_validation_rate", label: "风险有效率", format: (value) => formatPct(value, 2) },
        { key: "risk_warning_overcautious_rate", label: "过度谨慎率", format: (value) => formatPct(value, 2) },
        { key: "external_reliability_weight", label: "权重", format: (value) => formatNumber(value, 2) },
        { key: "external_reliability_label", label: "可靠性" },
        { key: "external_reliability_reason", label: "原因" },
      ]);
    }

    function renderRuntime(payload) {
      const runtime = payload.runtime || {};
      const outputs = payload.outputs || {};
      document.getElementById("running-card").textContent = runtime.running ? "运行中" : "空闲";
      document.getElementById("generated-at-card").textContent = payload.manifest?.generated_at || outputs.dashboard?.modified_at || "-";
      document.getElementById("model-type-card").textContent = payload.manifest?.index_model_type || "-";
      document.getElementById("last-message").textContent = runtime.last_message || "-";
      document.getElementById("last-error").textContent = runtime.last_error || "-";
      document.getElementById("last-started").textContent = runtime.last_started_at || "-";
      document.getElementById("last-finished").textContent = runtime.last_finished_at || "-";
      document.getElementById("event-log").textContent = (runtime.events || []).join("\\n") || "-";
      const important = [
        "watchlist_stock_focus",
        "watchlist_stock_predictions_latest",
        "watchlist_intraday_snapshot",
        "session_signal_gate",
        "market_volume_signal",
        "watchlist_tomorrow_feedback_gate",
        "watchlist_composite_confirmation_gate",
        "overnight_us_signal_scorecard",
        "watchlist_live_confirmation_gate",
        "watchlist_live_gate_scorecard",
        "watchlist_live_gate_ledger",
        "quant_agent_state",
      ];
      document.getElementById("artifact-list").innerHTML = important.map((key) => {
        const item = outputs[key] || {};
        return `<div>${escapeHtml(key)}: ${escapeHtml(item.modified_at || item.updated_at || item.state || "-")}</div>`;
      }).join("");
    }

    function renderAll(payload) {
      renderFreshness(payload);
      renderWatchlist(payload);
      renderMarket(payload);
      renderRuntime(payload);
    }

    async function refreshStatus() {
      const response = await fetch("/api/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`status ${response.status}`);
      const payload = await response.json();
      renderAll(payload);
    }

    async function refreshLiveWatchlist() {
      const response = await fetch("/api/live-watchlist", { cache: "no-store" });
      if (!response.ok) throw new Error(`live-watchlist ${response.status}`);
      const payload = await response.json();
      document.getElementById("watchlist-intraday-status").textContent = `${payload.source || "cache"} ${payload.generated_at || ""}`;
      document.getElementById("watchlist-intraday-table").innerHTML = renderTable(payload.records || [], [
        { key: "symbol", label: "代码" },
        { key: "stock_name", label: "股票" },
        { key: "current_price", label: "现价", format: (value) => formatNumber(value, 2) },
        { key: "pct_change", label: "今日涨跌", format: (value) => `${formatNumber(value, 2)}%` },
        { key: "amount_billion", label: "成交额(亿)", format: (value) => formatNumber(value, 2) },
        { key: "quote_status", label: "状态" },
      ]);
      document.getElementById("watchlist-live-confirmation-gate-table").innerHTML = renderTable(payload.live_confirmation_gate || [], [
        { key: "quote_time", label: "报价时间" },
        { key: "stock_name", label: "股票" },
        { key: "live_gate_action", label: "盘中动作" },
        { key: "allow_intraday_execution", label: "允许执行" },
        { key: "allow_new_position", label: "允许新增" },
        { key: "max_position_cap", label: "执行上限", format: (value) => formatPct(value, 2) },
        { key: "required_confirmation", label: "确认条件" },
        { key: "confidence_score", label: "确认分", format: (value) => formatNumber(value, 1) },
        { key: "reason", label: "原因" },
      ]);
    }

    async function triggerRefresh(runValidation) {
      const response = await fetch("/api/refresh", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_validation: runValidation }),
      });
      const payload = await response.json();
      if (!response.ok) {
        alert(payload.message || "刷新请求失败");
        return;
      }
      await refreshStatus();
    }

    renderAll(initialStatus);
    refreshStatus().catch((error) => { document.getElementById("last-error").textContent = error.message; });
    refreshLiveWatchlist().catch((error) => { document.getElementById("watchlist-intraday-status").textContent = error.message; });
    setInterval(() => refreshStatus().catch((error) => { document.getElementById("last-error").textContent = error.message; }), 5000);
    setInterval(() => refreshLiveWatchlist().catch((error) => { document.getElementById("watchlist-intraday-status").textContent = error.message; }), 60000);
  </script>
</body>
</html>
"""
    return (
        page.replace("__TITLE__", html.escape(title))
        .replace("__SERVER__", html.escape(f"http://{host}:{port}"))
        .replace("__DASHBOARD_URL__", html.escape(dashboard_url))
        .replace("__INITIAL_STATUS__", initial_status)
        .replace("__TODAY__", _now_text()[:10])
    )


def serve_system(
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    output_dir: str | Path = "artifacts",
    index_symbols: Iterable[str] = DEFAULT_INDEX_SYMBOLS,
    stock_symbols: Iterable[str] | None = None,
    index_start_date: str | None = None,
    stock_start_date: str = "20150101",
    end_date: str | None = None,
    model_type: str = "logistic",
    recency_weight_halflife_days: float | None = None,
    recency_weight_min: float = 0.05,
    refresh_on_start: bool = False,
    run_validation_on_start: bool = False,
    open_browser: bool = False,
) -> None:
    output = Path(output_dir)
    runtime = RefreshRuntime(
        output_dir=output,
        index_symbols=list(index_symbols),
        stock_symbols=_format_stock_symbols(stock_symbols),
        index_start_date=index_start_date,
        stock_start_date=stock_start_date,
        end_date=end_date,
        model_type=model_type if model_type in MODEL_TYPES else "logistic",
        run_validation_by_default=run_validation_on_start,
        recency_weight_halflife_days=recency_weight_halflife_days,
        recency_weight_min=recency_weight_min,
    )

    class Handler(BaseHTTPRequestHandler):
        server_version = "AShareQuantServer/1.0"

        def _send_json(self, payload: dict[str, object], status_code: int = HTTPStatus.OK) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def _send_text(self, text: str, *, content_type: str = "text/html; charset=utf-8", status_code: int = HTTPStatus.OK) -> None:
            encoded = text.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(encoded)

        def _resolve_output_file(self, request_path: str) -> Path | None:
            rel = request_path.removeprefix("/artifacts/").strip("/")
            if not rel:
                return None
            safe_rel = Path(unquote(rel))
            target = (output / safe_rel).resolve()
            try:
                target.relative_to(output.resolve())
            except ValueError:
                return None
            return target

        def _serve_file(self, target: Path) -> None:
            if not target.exists() or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            content = target.read_bytes()
            mime_type, _ = mimetypes.guess_type(target.name)
            if mime_type is None:
                mime_type = "application/octet-stream"
            if mime_type.startswith("text/") or mime_type in {
                "application/json",
                "application/javascript",
                "application/xml",
            }:
                mime_type = f"{mime_type}; charset=utf-8"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_text(_render_app_html(runtime.status_payload(), host=host, port=port))
                return
            if parsed.path == "/api/status":
                self._send_json(runtime.status_payload())
                return
            if parsed.path == "/api/live-watchlist":
                self._send_json(_live_watchlist_payload(runtime.output_dir))
                return
            if parsed.path == "/health":
                self._send_json({"ok": True, "time": _now_text()})
                return
            if parsed.path.startswith("/artifacts/"):
                target = self._resolve_output_file(parsed.path)
                if target is None:
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid path")
                    return
                self._serve_file(target)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/refresh":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            raw_length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(raw_length) if raw_length else b""
            payload = json.loads(body.decode("utf-8") or "{}") if body else {}
            ok, message = runtime.trigger_refresh(run_validation=_coerce_bool(payload.get("run_validation"), default=False))
            self._send_json({"ok": ok, "message": message}, status_code=HTTPStatus.ACCEPTED if ok else HTTPStatus.CONFLICT)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A003
            return

    with ThreadingHTTPServer((host, port), Handler) as server:
        if open_browser:
            webbrowser.open(f"http://{host}:{port}/")
        if refresh_on_start:
            runtime.trigger_refresh(run_validation=run_validation_on_start)
        print(f"A-share local system is running at http://{host}:{port}/")
        print(f"Artifacts directory: {output.resolve()}")
        print("Press Ctrl+C to stop the server.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")

