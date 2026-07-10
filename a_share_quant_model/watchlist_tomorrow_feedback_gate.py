from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "gate_date",
    "symbol",
    "stock_name",
    "original_position_cap",
    "model_edge",
    "risk_adjusted_score",
    "gate_level",
    "gate_action",
    "allow_new_position",
    "max_position_cap",
    "required_confirmation",
    "feedback_label",
    "feedback_score",
    "gate_reason",
    "evidence",
    "source_files",
    "note",
]


def _read_frame(value: pd.DataFrame | str | Path | None, *, dtype: dict[str, object] | None = None) -> pd.DataFrame:
    if value is None:
        return pd.DataFrame()
    if isinstance(value, pd.DataFrame):
        return value.copy()
    path = Path(value)
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype=dtype, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, dtype=dtype)


def _normalize_symbol(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if "." in text and text.replace(".", "", 1).isdigit():
        text = text.split(".", 1)[0]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else text


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if pd.isna(number):
        return default
    return number


def _truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _latest_by_symbol(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "symbol" not in frame.columns:
        return frame.copy()
    data = frame.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    sort_columns = [
        column
        for column in ["date", "decision_date", "quote_time", "generated_at"]
        if column in data.columns
    ]
    if sort_columns:
        for column in sort_columns:
            data[f"_{column}_sort"] = pd.to_datetime(data[column], errors="coerce", format="mixed")
        data = data.sort_values(["symbol", *[f"_{column}_sort" for column in sort_columns]])
        data = data.drop(columns=[f"_{column}_sort" for column in sort_columns], errors="ignore")
    return data.drop_duplicates("symbol", keep="last")


def _rows_by_symbol(frame: pd.DataFrame) -> dict[str, pd.Series]:
    if frame.empty or "symbol" not in frame.columns:
        return {}
    latest = _latest_by_symbol(frame)
    return {str(row["symbol"]): row for _, row in latest.iterrows()}


def _rows_by_stock_name(frame: pd.DataFrame) -> dict[str, pd.Series]:
    if frame.empty or "stock_name" not in frame.columns:
        return {}
    data = frame.copy()
    sort_columns = [column for column in ["date", "decision_date", "quote_time", "generated_at"] if column in data.columns]
    if sort_columns:
        for column in sort_columns:
            data[f"_{column}_sort"] = pd.to_datetime(data[column], errors="coerce", format="mixed")
        data = data.sort_values(["stock_name", *[f"_{column}_sort" for column in sort_columns]])
        data = data.drop(columns=[f"_{column}_sort" for column in sort_columns], errors="ignore")
    data = data.drop_duplicates("stock_name", keep="last")
    return {str(row["stock_name"]): row for _, row in data.iterrows()}


def _source_names(items: Iterable[pd.DataFrame | str | Path | None]) -> str:
    names: list[str] = []
    for item in items:
        if isinstance(item, (str, Path)):
            path = Path(item)
            if path.exists():
                names.append(path.name)
    return ";".join(names)


def _review_rows_by_subject(agent_self_review: pd.DataFrame) -> dict[str, pd.Series]:
    if agent_self_review.empty or "review_type" not in agent_self_review.columns:
        return {}
    rows = agent_self_review.loc[
        agent_self_review["review_type"].astype(str).eq("tomorrow_downweight")
    ].copy()
    if rows.empty or "subject" not in rows.columns:
        return {}
    if "priority_score" in rows.columns:
        rows["_priority_sort"] = pd.to_numeric(rows["priority_score"], errors="coerce")
        rows = rows.sort_values("_priority_sort")
    return {str(row["subject"]): row for _, row in rows.iterrows()}


def _scorecard_state(scorecard: pd.DataFrame) -> tuple[str, str]:
    if scorecard.empty:
        return "", ""
    settled = int(pd.to_numeric(scorecard.get("settled_records"), errors="coerce").fillna(0).sum())
    avoided = int(pd.to_numeric(scorecard.get("avoided_loss_count"), errors="coerce").fillna(0).sum())
    missed = int(pd.to_numeric(scorecard.get("missed_rebound_count"), errors="coerce").fillna(0).sum())
    if settled <= 0:
        return "pending_learning", f"settled={settled}; pending feedback still filling"
    help_rate = avoided / settled
    missed_rate = missed / settled
    if missed >= 2 and missed_rate >= 0.35:
        return "missed_rebound_warning", f"settled={settled}; missed_rebound_rate={missed_rate:.2%}"
    if avoided >= 2 and help_rate >= 0.50:
        return "risk_control_helpful", f"settled={settled}; risk_control_help_rate={help_rate:.2%}"
    return "neutral_watch", f"settled={settled}; risk_control_help_rate={help_rate:.2%}; missed_rebound_rate={missed_rate:.2%}"


def _ordered_symbols(*frames: pd.DataFrame) -> list[str]:
    ordered: list[str] = []
    for frame in frames:
        if frame.empty or "symbol" not in frame.columns:
            continue
        data = frame.copy()
        if "rank" in data.columns:
            data["_rank_sort"] = pd.to_numeric(data["rank"], errors="coerce")
            data = data.sort_values("_rank_sort", na_position="last")
        for raw_symbol in data["symbol"]:
            symbol = _normalize_symbol(raw_symbol)
            if symbol and symbol not in ordered:
                ordered.append(symbol)
    return ordered


def build_watchlist_tomorrow_feedback_gate(
    *,
    output_path: str | Path,
    agent_self_review: pd.DataFrame | str | Path | None = None,
    watchlist_execution_intraday_review: pd.DataFrame | str | Path | None = None,
    watchlist_execution_scorecard: pd.DataFrame | str | Path | None = None,
    watchlist_profit_rank: pd.DataFrame | str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Convert same-day and settled execution feedback into a next-session gate."""

    output = Path(output_path)
    base_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)

    agent_source = agent_self_review if agent_self_review is not None else base_dir / "agent_daily_self_review.csv"
    intraday_source = (
        watchlist_execution_intraday_review
        if watchlist_execution_intraday_review is not None
        else base_dir / "watchlist_execution_intraday_review.csv"
    )
    scorecard_source = (
        watchlist_execution_scorecard
        if watchlist_execution_scorecard is not None
        else base_dir / "watchlist_execution_scorecard.csv"
    )
    rank_source = watchlist_profit_rank if watchlist_profit_rank is not None else base_dir / "watchlist_profit_rank.csv"

    self_review = _read_frame(agent_source, dtype={"symbol": str})
    intraday = _read_frame(intraday_source, dtype={"symbol": str})
    scorecard = _read_frame(scorecard_source, dtype={"symbol": str})
    rank = _read_frame(rank_source, dtype={"symbol": str})

    rank_by_symbol = _rows_by_symbol(rank)
    intraday_by_symbol = _rows_by_symbol(intraday)
    intraday_by_name = _rows_by_stock_name(intraday)
    review_by_subject = _review_rows_by_subject(self_review)
    scorecard_label, scorecard_evidence = _scorecard_state(scorecard)

    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gate_date = generated[:10]
    source_files = _source_names([agent_source, intraday_source, scorecard_source, rank_source])
    symbols = _ordered_symbols(rank, intraday)

    rows: list[dict[str, object]] = []
    for symbol in symbols:
        rank_row = rank_by_symbol.get(symbol, pd.Series(dtype=object))
        stock_name = str(rank_row.get("stock_name", "") or "")
        intraday_row = intraday_by_symbol.get(symbol, pd.Series(dtype=object))
        if intraday_row.empty and stock_name:
            intraday_row = intraday_by_name.get(stock_name, pd.Series(dtype=object))
        if not stock_name:
            stock_name = str(intraday_row.get("stock_name", symbol) or symbol)

        review_row = review_by_subject.get(stock_name)
        if review_row is None:
            review_row = review_by_subject.get(symbol)
        if review_row is None:
            review_row = pd.Series(dtype=object)

        original_cap = _as_float(rank_row.get("position_cap"), 0.0)
        model_edge = _as_float(rank_row.get("model_edge"), 0.0)
        risk_adjusted_score = _as_float(rank_row.get("risk_adjusted_score"), 0.0)
        intraday_label = str(intraday_row.get("same_day_learning_label", "") or "")
        has_downweight = not review_row.empty
        defense_broken = _truthy(intraday_row.get("defense_broken_intraday", False))
        low_return = _as_float(intraday_row.get("intraday_low_return_from_reference"), 0.0)

        feedback_labels = [label for label in [intraday_label, scorecard_label] if label]
        evidence_parts: list[str] = []
        if has_downweight:
            evidence_parts.append(f"self_review={review_row.get('evidence', '')}")
        if intraday_label:
            evidence_parts.append(
                "intraday="
                f"{intraday_label}; defense_broken={defense_broken}; low_return={low_return:.2%}; "
                f"{intraday_row.get('evidence', '')}"
            )
        if scorecard_label:
            evidence_parts.append(f"scorecard={scorecard_label}; {scorecard_evidence}")

        gate_level = "neutral"
        gate_action = "follow_existing_plan"
        allow_new = original_cap > 0
        max_cap = max(original_cap, 0.0)
        required_confirmation = "follow morning plan confirmation"
        gate_reason = "No adverse execution feedback requiring an extra gate."
        feedback_score = 0.0

        if intraday_label == "possible_missed_rebound" and original_cap > 0 and model_edge > 0:
            gate_level = "confirmation_required"
            gate_action = "conditional_reclaim_only"
            allow_new = True
            max_cap = min(original_cap, 0.05)
            required_confirmation = "reclaim_level_and_sector_confirmation"
            gate_reason = "Same-day review suggests the defensive gate may have missed a rebound; only a small confirmed reclaim trade is allowed."
            feedback_score = 55.0

        if scorecard_label == "missed_rebound_warning" and original_cap > 0 and model_edge > 0:
            gate_level = "confirmation_required"
            gate_action = "conditional_reclaim_only"
            allow_new = True
            max_cap = min(original_cap, 0.05)
            required_confirmation = "reclaim_level_and_sector_confirmation"
            gate_reason = "Settled ledger shows missed-rebound risk; require reclaim and sector confirmation before any small add."
            feedback_score = max(feedback_score, 60.0)

        if has_downweight or original_cap <= 0 or model_edge < 0:
            gate_level = "block_new_position"
            gate_action = "risk_control_first"
            allow_new = False
            max_cap = 0.0
            required_confirmation = "model_edge_positive_and_reclaim_level_confirmation"
            gate_reason = "Self-review or rank model says next-session exposure must stay downweighted."
            feedback_score = max(feedback_score, _as_float(review_row.get("priority_score"), 65.0) if has_downweight else 65.0)

        if intraday_label == "risk_control_validated" or defense_broken:
            gate_level = "block_new_position"
            gate_action = "risk_control_first"
            allow_new = False
            max_cap = 0.0
            required_confirmation = "reclaim_level_and_volume_confirmation"
            gate_reason = "Same-day execution feedback validated risk control; block new exposure until reclaim and volume confirm."
            feedback_score = max(feedback_score, 80.0)

        if scorecard_label == "risk_control_helpful":
            gate_level = "block_new_position"
            gate_action = "risk_control_first"
            allow_new = False
            max_cap = 0.0
            required_confirmation = "reclaim_level_and_volume_confirmation"
            gate_reason = "Settled ledger shows risk-control actions helped; keep next-session gate defensive."
            feedback_score = max(feedback_score, 75.0)

        rows.append(
            {
                "generated_at": generated,
                "gate_date": gate_date,
                "symbol": symbol,
                "stock_name": stock_name,
                "original_position_cap": round(original_cap, 6),
                "model_edge": round(model_edge, 6),
                "risk_adjusted_score": round(risk_adjusted_score, 4),
                "gate_level": gate_level,
                "gate_action": gate_action,
                "allow_new_position": bool(allow_new),
                "max_position_cap": round(max_cap, 6),
                "required_confirmation": required_confirmation,
                "feedback_label": ";".join(feedback_labels),
                "feedback_score": round(feedback_score, 2),
                "gate_reason": gate_reason,
                "evidence": " | ".join(str(part) for part in evidence_parts if str(part).strip()),
                "source_files": source_files,
                "note": "Next-session feedback gate for risk control; not investment advice.",
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
