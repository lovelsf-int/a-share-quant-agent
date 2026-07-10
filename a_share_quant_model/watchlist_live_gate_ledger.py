from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class WatchlistLiveGateLedgerArtifacts:
    ledger_path: Path
    scorecard_path: Path | None
    ledger: pd.DataFrame
    scorecard: pd.DataFrame


LEDGER_COLUMNS = [
    "generated_at",
    "decision_date",
    "session_date",
    "quote_time",
    "symbol",
    "stock_name",
    "live_gate_action",
    "allow_intraday_execution",
    "allow_new_position",
    "max_position_cap",
    "reference_price",
    "required_confirmation",
    "confidence_score",
    "session_phase",
    "execution_mode",
    "composite_action",
    "opening_action_code",
    "quote_status",
    "freshness_status",
    "outcome_status",
    "next_1d_date",
    "next_3d_date",
    "next_5d_date",
    "return_1d",
    "return_3d",
    "return_5d",
    "min_low_after_decision",
    "avoided_loss_flag",
    "missed_rebound_flag",
    "confirmed_gain_flag",
    "live_gate_result_label",
    "reason",
    "source_files",
    "note",
]


DEFENSIVE_ACTIONS = {
    "blocked_missing_live_quote",
    "do_not_chase",
    "observe_only_stale_session",
    "risk_control_first",
    "wait_for_live_reclaim",
}


def _read_frame(data: pd.DataFrame | str | Path | None) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data.copy()
    path = Path(data)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"symbol": "string"})


def _symbol(value: Any) -> str:
    text = str(value or "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else text


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None or pd.isna(value):
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _number(value: Any) -> float:
    parsed = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return float(parsed) if pd.notna(parsed) else float("nan")


def _text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _first_number(row: pd.Series, *columns: str) -> float:
    for column in columns:
        if column in row.index:
            value = _number(row.get(column))
            if pd.notna(value):
                return value
    return float("nan")


def _date_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(pd.NaT, index=frame.index)
    return pd.to_datetime(frame[column], errors="coerce")


def _prepare_live_gate(live_gate: pd.DataFrame, *, fallback_generated_at: str) -> pd.DataFrame:
    frame = live_gate.copy()
    if frame.empty:
        return frame
    if "symbol" not in frame.columns:
        return pd.DataFrame(columns=["symbol"])

    frame["symbol"] = frame["symbol"].map(_symbol)
    if "generated_at" not in frame.columns:
        frame["generated_at"] = fallback_generated_at
    frame["generated_at"] = frame["generated_at"].fillna(fallback_generated_at).replace("", fallback_generated_at)

    quote_time = _date_series(frame, "quote_time")
    generated_at = pd.to_datetime(frame["generated_at"], errors="coerce")
    quote_time = quote_time.fillna(generated_at)
    session_date = _date_series(frame, "session_date").dt.normalize()
    decision_date = session_date.fillna(quote_time.dt.normalize())

    frame["quote_time"] = quote_time
    frame["session_date"] = session_date
    frame["decision_date"] = decision_date

    for column in ("current_price", "reference_price", "max_position_cap", "confidence_score"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in ("allow_intraday_execution", "allow_new_position"):
        if column in frame.columns:
            frame[column] = frame[column].map(_bool)

    return frame.dropna(subset=["decision_date"]).reset_index(drop=True)


def _prepare_stock_panel(stock_panel: pd.DataFrame) -> pd.DataFrame:
    frame = stock_panel.copy()
    if frame.empty:
        return frame
    frame["symbol"] = frame["symbol"].map(_symbol)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    for column in ("close", "low"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "low" not in frame.columns:
        frame["low"] = frame["close"]
    return frame.sort_values(["symbol", "date"]).reset_index(drop=True)


def _future_row(history: pd.DataFrame, offset: int) -> pd.Series | None:
    if len(history) <= offset:
        return None
    return history.iloc[offset]


def _status_from_offsets(rows: dict[int, pd.Series | None]) -> str:
    if rows.get(3) is not None:
        return "settled_3d"
    if rows.get(1) is not None:
        return "settled_1d"
    return "pending"


def _label_row(row: dict[str, Any]) -> tuple[bool, bool, bool, str]:
    if row.get("outcome_status") == "pending":
        return False, False, False, "pending"

    action = str(row.get("live_gate_action", "") or "")
    allow_execute = bool(row.get("allow_intraday_execution"))
    allow_new = bool(row.get("allow_new_position"))
    cap = _number(row.get("max_position_cap"))
    ret_1d = row.get("return_1d")
    ret_3d = row.get("return_3d")
    ret_5d = row.get("return_5d")

    adverse = (pd.notna(ret_1d) and float(ret_1d) <= -0.03) or (pd.notna(ret_3d) and float(ret_3d) <= -0.05)
    strong_rebound = (pd.notna(ret_1d) and float(ret_1d) >= 0.03) or (pd.notna(ret_3d) and float(ret_3d) >= 0.05)
    confirmed_profit = (
        (pd.notna(ret_1d) and float(ret_1d) >= 0.015)
        or (pd.notna(ret_3d) and float(ret_3d) >= 0.02)
        or (pd.notna(ret_5d) and float(ret_5d) >= 0.03)
    )
    defensive = action in DEFENSIVE_ACTIONS or (not allow_execute) or (not allow_new) or (pd.notna(cap) and cap <= 0)
    confirmed = action == "confirmed_small_position_watch" or (allow_execute and allow_new and pd.notna(cap) and cap > 0)

    if defensive and adverse:
        return True, False, False, "avoided_loss"
    if defensive and strong_rebound:
        return False, True, False, "missed_rebound"
    if confirmed and confirmed_profit:
        return False, False, True, "confirmed_gain"
    if confirmed and adverse:
        return False, False, False, "confirmed_loss_review"
    if defensive:
        return False, False, False, "neutral_defense"
    return False, False, False, "neutral"


def _build_new_ledger(
    *,
    live_gate: pd.DataFrame,
    stock_panel: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    if live_gate.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS)

    rows: list[dict[str, Any]] = []
    for _, source in live_gate.iterrows():
        symbol = _symbol(source.get("symbol"))
        decision_date = pd.Timestamp(source.get("decision_date")).normalize()
        history = stock_panel.loc[(stock_panel["symbol"] == symbol) & (stock_panel["date"] >= decision_date)].copy()
        history = history.sort_values("date").reset_index(drop=True)
        reference_price = _first_number(source, "reference_price", "current_price")
        future = {offset: _future_row(history, offset) for offset in (1, 3, 5)}
        returns: dict[int, float] = {}
        future_dates: dict[int, str] = {}
        for offset, future_bar in future.items():
            if future_bar is None or pd.isna(reference_price) or reference_price == 0:
                returns[offset] = float("nan")
                future_dates[offset] = ""
            else:
                returns[offset] = float(future_bar.get("close") / reference_price - 1.0)
                future_dates[offset] = pd.Timestamp(future_bar.get("date")).date().isoformat()

        future_window = history.iloc[1:6].copy() if len(history) > 1 else pd.DataFrame()
        min_low = float(future_window["low"].min()) if not future_window.empty else float("nan")
        quote_time = source.get("quote_time")
        session_date = source.get("session_date")
        row = {
            "generated_at": generated_at,
            "decision_date": decision_date.date().isoformat(),
            "session_date": pd.Timestamp(session_date).date().isoformat() if pd.notna(session_date) else "",
            "quote_time": str(quote_time) if pd.notna(quote_time) else "",
            "symbol": symbol,
            "stock_name": _text(source.get("stock_name")),
            "live_gate_action": _text(source.get("live_gate_action")),
            "allow_intraday_execution": _bool(source.get("allow_intraday_execution")),
            "allow_new_position": _bool(source.get("allow_new_position")),
            "max_position_cap": _number(source.get("max_position_cap")),
            "reference_price": reference_price,
            "required_confirmation": _text(source.get("required_confirmation")),
            "confidence_score": _number(source.get("confidence_score")),
            "session_phase": _text(source.get("session_phase")),
            "execution_mode": _text(source.get("execution_mode")),
            "composite_action": _text(source.get("composite_action")),
            "opening_action_code": _text(source.get("opening_action_code")),
            "quote_status": _text(source.get("quote_status")),
            "freshness_status": _text(source.get("freshness_status")),
            "outcome_status": _status_from_offsets(future),
            "next_1d_date": future_dates[1],
            "next_3d_date": future_dates[3],
            "next_5d_date": future_dates[5],
            "return_1d": returns[1],
            "return_3d": returns[3],
            "return_5d": returns[5],
            "min_low_after_decision": min_low,
            "reason": _text(source.get("reason")),
            "source_files": "watchlist_live_confirmation_gate.csv;watchlist_stock_panel.csv",
            "note": "Live gate ledger is for outcome learning and risk review, not investment advice.",
        }
        avoided, missed, confirmed, label = _label_row(row)
        row["avoided_loss_flag"] = avoided
        row["missed_rebound_flag"] = missed
        row["confirmed_gain_flag"] = confirmed
        row["live_gate_result_label"] = label
        rows.append(row)

    return pd.DataFrame(rows, columns=LEDGER_COLUMNS)


def _merge_existing(existing: pd.DataFrame, new_rows: pd.DataFrame) -> pd.DataFrame:
    if existing.empty:
        return new_rows
    merged = pd.concat([existing, new_rows], ignore_index=True, sort=False)
    merged["symbol"] = merged["symbol"].map(_symbol)
    merged = merged.sort_values(["decision_date", "symbol", "generated_at"]).drop_duplicates(
        subset=["decision_date", "symbol", "live_gate_action"],
        keep="last",
    )
    return merged.reset_index(drop=True)


def _build_scorecard(ledger: pd.DataFrame) -> pd.DataFrame:
    if ledger.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for action, group in ledger.groupby("live_gate_action", dropna=False):
        settled = group.loc[group["outcome_status"].astype(str) != "pending"].copy()
        settled_count = int(len(settled))
        avoided = int(group["avoided_loss_flag"].fillna(False).astype(bool).sum())
        missed = int(group["missed_rebound_flag"].fillna(False).astype(bool).sum())
        confirmed = int(group["confirmed_gain_flag"].fillna(False).astype(bool).sum())
        rows.append(
            {
                "module_key": "watchlist_live_gate",
                "live_gate_action": str(action),
                "records": int(len(group)),
                "settled_records": settled_count,
                "pending_records": int((group["outcome_status"].astype(str) == "pending").sum()),
                "avoided_loss_count": avoided,
                "missed_rebound_count": missed,
                "confirmed_gain_count": confirmed,
                "risk_control_help_rate": float(avoided / settled_count) if settled_count else float("nan"),
                "missed_rebound_rate": float(missed / settled_count) if settled_count else float("nan"),
                "confirmed_gain_rate": float(confirmed / settled_count) if settled_count else float("nan"),
                "avg_return_1d": float(pd.to_numeric(settled["return_1d"], errors="coerce").mean()) if settled_count else float("nan"),
                "avg_return_3d": float(pd.to_numeric(settled["return_3d"], errors="coerce").mean()) if settled_count else float("nan"),
                "avg_return_5d": float(pd.to_numeric(settled["return_5d"], errors="coerce").mean()) if settled_count else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(["settled_records", "records", "live_gate_action"], ascending=[False, False, True]).reset_index(drop=True)


def build_watchlist_live_gate_ledger(
    *,
    output_path: str | Path,
    scorecard_output_path: str | Path | None = None,
    live_confirmation_gate: pd.DataFrame | str | Path | None = None,
    stock_panel: pd.DataFrame | str | Path | None = None,
    existing_ledger: pd.DataFrame | str | Path | None = None,
    generated_at: str | None = None,
) -> WatchlistLiveGateLedgerArtifacts:
    output = Path(output_path)
    generated = generated_at or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    live_gate = _prepare_live_gate(_read_frame(live_confirmation_gate), fallback_generated_at=generated)
    panel = _prepare_stock_panel(_read_frame(stock_panel))
    existing = _read_frame(existing_ledger if existing_ledger is not None else (output if output.exists() else None))
    new_rows = _build_new_ledger(live_gate=live_gate, stock_panel=panel, generated_at=generated)
    ledger = _merge_existing(existing, new_rows)
    scorecard = _build_scorecard(ledger)

    output.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(output, index=False, encoding="utf-8-sig")
    scorecard_path = Path(scorecard_output_path) if scorecard_output_path is not None else None
    if scorecard_path is not None:
        scorecard_path.parent.mkdir(parents=True, exist_ok=True)
        scorecard.to_csv(scorecard_path, index=False, encoding="utf-8-sig")

    return WatchlistLiveGateLedgerArtifacts(
        ledger_path=output,
        scorecard_path=scorecard_path,
        ledger=ledger,
        scorecard=scorecard,
    )
