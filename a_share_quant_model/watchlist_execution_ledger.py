from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class WatchlistExecutionLedgerArtifacts:
    ledger_path: Path
    scorecard_path: Path | None
    ledger: pd.DataFrame
    scorecard: pd.DataFrame


LEDGER_COLUMNS = [
    "generated_at",
    "decision_date",
    "quote_time",
    "symbol",
    "stock_name",
    "reference_price",
    "defense_level",
    "reclaim_level",
    "pressure_level",
    "opening_action_code",
    "opening_action",
    "allow_new_position",
    "urgency_score",
    "suggested_new_position_pct",
    "sizing_action_code",
    "risk_budget_per_trade_pct",
    "stop_distance_pct",
    "outcome_status",
    "next_1d_date",
    "next_3d_date",
    "next_5d_date",
    "return_1d",
    "return_3d",
    "return_5d",
    "min_low_after_decision",
    "risk_triggered_after_decision",
    "avoided_loss_flag",
    "missed_rebound_flag",
    "execution_result_label",
    "source_files",
]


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


def _prepare_opening(opening_execution: pd.DataFrame) -> pd.DataFrame:
    frame = opening_execution.copy()
    if frame.empty:
        return frame
    frame["symbol"] = frame["symbol"].map(_symbol)
    quote_time = pd.to_datetime(frame["quote_time"], errors="coerce")
    if "generated_at" in frame.columns:
        generated_at = pd.to_datetime(frame["generated_at"], errors="coerce")
        quote_time = quote_time.fillna(generated_at)
    frame["quote_time"] = quote_time
    frame["decision_date"] = frame["quote_time"].dt.normalize()
    for col in ("current_price", "defense_level", "reclaim_level", "pressure_level", "urgency_score"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def _prepare_sizing(position_sizing: pd.DataFrame) -> pd.DataFrame:
    frame = position_sizing.copy()
    if frame.empty or "symbol" not in frame.columns:
        return pd.DataFrame(columns=["symbol"])
    frame["symbol"] = frame["symbol"].map(_symbol)
    keep = [
        "symbol",
        "suggested_new_position_pct",
        "sizing_action_code",
        "risk_budget_per_trade_pct",
        "stop_distance_pct",
    ]
    keep = [col for col in keep if col in frame.columns]
    frame = frame[keep].drop_duplicates(subset=["symbol"], keep="last")
    for col in ("suggested_new_position_pct", "risk_budget_per_trade_pct", "stop_distance_pct"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def _prepare_stock_panel(stock_panel: pd.DataFrame) -> pd.DataFrame:
    frame = stock_panel.copy()
    if frame.empty:
        return frame
    frame["symbol"] = frame["symbol"].map(_symbol)
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    for col in ("close", "low"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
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


def _outcome_fields(
    *,
    stock_panel: pd.DataFrame,
    symbol: str,
    decision_date: pd.Timestamp,
    reference_price: float,
    defense: float,
) -> dict[str, Any]:
    if stock_panel.empty or pd.isna(decision_date):
        history = pd.DataFrame()
    else:
        history = stock_panel.loc[(stock_panel["symbol"] == symbol) & (stock_panel["date"] >= decision_date)].copy()
        history = history.sort_values("date").reset_index(drop=True)
    future = {offset: _future_row(history, offset) for offset in (1, 3, 5)}
    returns: dict[int, float] = {}
    future_dates: dict[int, str] = {}
    for offset, future_row in future.items():
        if future_row is None or pd.isna(reference_price) or reference_price == 0:
            returns[offset] = float("nan")
            future_dates[offset] = ""
        else:
            returns[offset] = float(future_row.get("close") / reference_price - 1.0)
            future_dates[offset] = pd.Timestamp(future_row.get("date")).date().isoformat()

    future_window = history.iloc[1:6].copy() if len(history) > 1 else pd.DataFrame()
    min_low = float(future_window["low"].min()) if not future_window.empty else float("nan")
    risk_triggered = bool(pd.notna(min_low) and pd.notna(defense) and min_low < defense)
    return {
        "outcome_status": _status_from_offsets(future),
        "next_1d_date": future_dates[1],
        "next_3d_date": future_dates[3],
        "next_5d_date": future_dates[5],
        "return_1d": returns[1],
        "return_3d": returns[3],
        "return_5d": returns[5],
        "min_low_after_decision": min_low,
        "risk_triggered_after_decision": risk_triggered,
    }


def _label_row(row: dict[str, Any]) -> tuple[bool, bool, str]:
    action = str(row.get("opening_action_code", "") or "")
    sizing = str(row.get("sizing_action_code", "") or "")
    allow_new = bool(row.get("allow_new_position"))
    ret_1d = row.get("return_1d")
    ret_3d = row.get("return_3d")
    risk_triggered = bool(row.get("risk_triggered_after_decision"))
    adverse = (pd.notna(ret_1d) and float(ret_1d) <= -0.03) or risk_triggered
    strong_rebound = (pd.notna(ret_1d) and float(ret_1d) >= 0.03) or (pd.notna(ret_3d) and float(ret_3d) >= 0.05)
    defensive = (not allow_new) or action in {"risk_first", "weak_recovery_watch", "plan_observe"} or sizing == "no_new_position"

    if row.get("outcome_status") == "pending":
        return False, False, "pending"
    if defensive and adverse:
        return True, False, "risk_control_helped"
    if defensive and strong_rebound:
        return False, True, "missed_rebound"
    if allow_new and pd.notna(ret_3d) and float(ret_3d) > 0:
        return False, False, "position_sizing_worked"
    if allow_new and pd.notna(ret_3d) and float(ret_3d) < -0.03:
        return False, False, "needs_review"
    return False, False, "neutral"


def _build_new_ledger(
    *,
    opening: pd.DataFrame,
    sizing: pd.DataFrame,
    stock_panel: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    if opening.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS)

    sizing_cols = [col for col in sizing.columns if col != "symbol"]
    merged = opening.merge(sizing, on="symbol", how="left") if not sizing.empty else opening.copy()
    rows: list[dict[str, Any]] = []
    for _, source in merged.iterrows():
        symbol = _symbol(source.get("symbol"))
        decision_date = pd.Timestamp(source.get("decision_date")).normalize()
        reference_price = _number(source.get("current_price"))
        defense = _number(source.get("defense_level"))
        outcome = _outcome_fields(
            stock_panel=stock_panel,
            symbol=symbol,
            decision_date=decision_date,
            reference_price=reference_price,
            defense=defense,
        )
        row = {
            "generated_at": generated_at,
            "decision_date": decision_date.date().isoformat(),
            "quote_time": str(source.get("quote_time", "")),
            "symbol": symbol,
            "stock_name": str(source.get("stock_name", "")),
            "reference_price": reference_price,
            "defense_level": defense,
            "reclaim_level": _number(source.get("reclaim_level")),
            "pressure_level": _number(source.get("pressure_level")),
            "opening_action_code": str(source.get("opening_action_code", "")),
            "opening_action": str(source.get("opening_action", "")),
            "allow_new_position": _bool(source.get("allow_new_position")),
            "urgency_score": _number(source.get("urgency_score")),
            "suggested_new_position_pct": _number(source.get("suggested_new_position_pct")) if "suggested_new_position_pct" in sizing_cols else float("nan"),
            "sizing_action_code": str(source.get("sizing_action_code", "")),
            "risk_budget_per_trade_pct": _number(source.get("risk_budget_per_trade_pct")) if "risk_budget_per_trade_pct" in sizing_cols else float("nan"),
            "stop_distance_pct": _number(source.get("stop_distance_pct")) if "stop_distance_pct" in sizing_cols else float("nan"),
            "source_files": "watchlist_opening_execution.csv;watchlist_position_sizing.csv;watchlist_stock_panel.csv",
        }
        row.update(outcome)
        avoided, missed, label = _label_row(row)
        row["avoided_loss_flag"] = avoided
        row["missed_rebound_flag"] = missed
        row["execution_result_label"] = label
        rows.append(row)

    return pd.DataFrame(rows, columns=LEDGER_COLUMNS)


def _backfill_pending_rows(ledger: pd.DataFrame, stock_panel: pd.DataFrame) -> pd.DataFrame:
    if ledger.empty or stock_panel.empty:
        return ledger
    result = ledger.copy()
    result["symbol"] = result["symbol"].map(_symbol)
    for index, row in result.iterrows():
        if str(row.get("outcome_status", "") or "") != "pending":
            continue
        decision_date = pd.to_datetime(row.get("decision_date"), errors="coerce")
        if pd.isna(decision_date):
            continue
        reference_price = _number(row.get("reference_price"))
        defense = _number(row.get("defense_level"))
        outcome = _outcome_fields(
            stock_panel=stock_panel,
            symbol=_symbol(row.get("symbol")),
            decision_date=pd.Timestamp(decision_date).normalize(),
            reference_price=reference_price,
            defense=defense,
        )
        if outcome["outcome_status"] == "pending":
            continue
        updated = row.to_dict()
        updated.update(outcome)
        avoided, missed, label = _label_row(updated)
        outcome["avoided_loss_flag"] = avoided
        outcome["missed_rebound_flag"] = missed
        outcome["execution_result_label"] = label
        for column, value in outcome.items():
            result.at[index, column] = value
    return result


def _merge_existing(existing: pd.DataFrame, new_rows: pd.DataFrame) -> pd.DataFrame:
    if existing.empty:
        return new_rows
    if new_rows.empty:
        return existing.reset_index(drop=True)
    merged = pd.concat([existing, new_rows], ignore_index=True, sort=False)
    merged["symbol"] = merged["symbol"].map(_symbol)
    merged = merged.sort_values(["decision_date", "symbol", "generated_at"]).drop_duplicates(
        subset=["decision_date", "symbol", "opening_action_code"],
        keep="last",
    )
    return merged.reset_index(drop=True)


def _build_scorecard(ledger: pd.DataFrame) -> pd.DataFrame:
    if ledger.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for action_code, group in ledger.groupby("opening_action_code", dropna=False):
        settled = group.loc[group["outcome_status"].astype(str) != "pending"].copy()
        settled_count = int(len(settled))
        avoided = int(group["avoided_loss_flag"].apply(_bool).sum())
        missed = int(group["missed_rebound_flag"].apply(_bool).sum())
        rows.append(
            {
                "module_key": "watchlist_execution",
                "action_code": str(action_code),
                "records": int(len(group)),
                "settled_records": settled_count,
                "pending_records": int((group["outcome_status"].astype(str) == "pending").sum()),
                "avoided_loss_count": avoided,
                "missed_rebound_count": missed,
                "risk_control_help_rate": float(avoided / settled_count) if settled_count else float("nan"),
                "missed_rebound_rate": float(missed / settled_count) if settled_count else float("nan"),
                "avg_return_1d": float(pd.to_numeric(settled["return_1d"], errors="coerce").mean()) if settled_count else float("nan"),
                "avg_return_3d": float(pd.to_numeric(settled["return_3d"], errors="coerce").mean()) if settled_count else float("nan"),
                "avg_return_5d": float(pd.to_numeric(settled["return_5d"], errors="coerce").mean()) if settled_count else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(["settled_records", "records", "action_code"], ascending=[False, False, True]).reset_index(drop=True)


def build_watchlist_execution_ledger(
    *,
    output_path: str | Path,
    scorecard_output_path: str | Path | None = None,
    opening_execution: pd.DataFrame | str | Path | None = None,
    position_sizing: pd.DataFrame | str | Path | None = None,
    stock_panel: pd.DataFrame | str | Path | None = None,
    existing_ledger: pd.DataFrame | str | Path | None = None,
    generated_at: str | None = None,
) -> WatchlistExecutionLedgerArtifacts:
    output = Path(output_path)
    generated = generated_at or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    opening = _prepare_opening(_read_frame(opening_execution))
    sizing = _prepare_sizing(_read_frame(position_sizing))
    panel = _prepare_stock_panel(_read_frame(stock_panel))
    existing = _read_frame(existing_ledger if existing_ledger is not None else (output if output.exists() else None))
    new_rows = _build_new_ledger(opening=opening, sizing=sizing, stock_panel=panel, generated_at=generated)
    ledger = _merge_existing(existing, new_rows)
    ledger = _backfill_pending_rows(ledger, panel)
    scorecard = _build_scorecard(ledger)

    output.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(output, index=False, encoding="utf-8-sig")
    scorecard_path = Path(scorecard_output_path) if scorecard_output_path is not None else None
    if scorecard_path is not None:
        scorecard_path.parent.mkdir(parents=True, exist_ok=True)
        scorecard.to_csv(scorecard_path, index=False, encoding="utf-8-sig")

    return WatchlistExecutionLedgerArtifacts(
        ledger_path=output,
        scorecard_path=scorecard_path,
        ledger=ledger,
        scorecard=scorecard,
    )
