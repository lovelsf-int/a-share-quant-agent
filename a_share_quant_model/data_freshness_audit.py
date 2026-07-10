from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class FreshnessSource:
    artifact_name: str
    module_key: str
    date_col: str
    entity_col: str | None = None
    symbol_col: str | None = "symbol"
    blocks_prediction_when_stale: bool = False
    reference_scope: str = "daily"


SOURCES = (
    FreshnessSource("watchlist_stock_focus.csv", "watchlist", "date", entity_col="stock_name", blocks_prediction_when_stale=True),
    FreshnessSource("watchlist_stock_predictions_latest.csv", "watchlist_predictions", "date", entity_col="stock_name", blocks_prediction_when_stale=True),
    FreshnessSource("final_signal_decisions.csv", "final_decisions", "date", entity_col="entity_name", blocks_prediction_when_stale=True),
    FreshnessSource("watchlist_morning_plan.csv", "morning_plan", "as_of", entity_col="stock_name", blocks_prediction_when_stale=True),
    FreshnessSource("watchlist_tomorrow_feedback_gate.csv", "tomorrow_feedback_gate", "gate_date", entity_col="stock_name", blocks_prediction_when_stale=False),
    FreshnessSource("watchlist_composite_confirmation_gate.csv", "composite_confirmation_gate", "gate_date", entity_col="stock_name", blocks_prediction_when_stale=False),
    FreshnessSource("watchlist_intraday_snapshot.csv", "intraday_snapshot", "quote_time", entity_col="stock_name", blocks_prediction_when_stale=False, reference_scope="live"),
    FreshnessSource("watchlist_intraday_action.csv", "intraday_action", "quote_time", entity_col="stock_name", blocks_prediction_when_stale=False, reference_scope="live"),
    FreshnessSource("watchlist_opening_execution.csv", "opening_execution", "quote_time", entity_col="stock_name", blocks_prediction_when_stale=False, reference_scope="live"),
    FreshnessSource("watchlist_position_sizing.csv", "position_sizing", "quote_time", entity_col="stock_name", blocks_prediction_when_stale=False, reference_scope="live"),
    FreshnessSource("watchlist_live_confirmation_gate.csv", "live_confirmation_gate", "quote_time", entity_col="stock_name", blocks_prediction_when_stale=False, reference_scope="live"),
    FreshnessSource("watchlist_live_gate_ledger.csv", "live_gate_ledger", "decision_date", entity_col="stock_name", blocks_prediction_when_stale=False, reference_scope="live"),
    FreshnessSource("watchlist_execution_intraday_review.csv", "execution_intraday_review", "quote_time", entity_col="stock_name", blocks_prediction_when_stale=False, reference_scope="live"),
    FreshnessSource("watchlist_execution_ledger.csv", "execution_ledger", "decision_date", entity_col="stock_name", blocks_prediction_when_stale=False, reference_scope="live"),
    FreshnessSource("a_share_index_predictions_latest.csv", "index", "date", entity_col="index_name", blocks_prediction_when_stale=True),
    FreshnessSource("industry_predictions_latest.csv", "industry", "date", entity_col="industry_name", blocks_prediction_when_stale=True),
    FreshnessSource("international_context_latest.csv", "international_context", "date", entity_col="context_name", blocks_prediction_when_stale=False, reference_scope="context"),
    FreshnessSource("overnight_us_market_signal.csv", "overnight_us_market_signal", "context_date", entity_col="primary_context", blocks_prediction_when_stale=False, reference_scope="context"),
    FreshnessSource("overnight_us_signal_ledger.csv", "overnight_us_signal_ledger", "signal_date", entity_col="stock_name", blocks_prediction_when_stale=False, reference_scope="context"),
    FreshnessSource("market_volume_signal.csv", "market_volume", "market_date", entity_col=None, symbol_col=None, blocks_prediction_when_stale=False, reference_scope="live"),
)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if {"metric", "value"}.issubset(frame.columns):
        return pd.DataFrame([{str(row["metric"]): row["value"] for _, row in frame.iterrows()}])
    return frame


def _as_date(value: object) -> pd.Timestamp | None:
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed).normalize()


def _source_date(row: pd.Series, source: FreshnessSource) -> pd.Timestamp | None:
    date = _as_date(row.get(source.date_col))
    if date is not None:
        return date
    if "generated_at" in row.index:
        return _as_date(row.get("generated_at"))
    return None


def _symbol(value: object) -> str:
    text = str(value or "").strip()
    if text.endswith(".0"):
        text = text[:-2]
    digits = "".join(ch for ch in text if ch.isdigit())
    return digits.zfill(6) if digits else text


def _collect_reference_date(output_dir: Path, sources: tuple[FreshnessSource, ...]) -> pd.Timestamp | None:
    dates: list[pd.Timestamp] = []
    for source in sources:
        frame = _read_csv(output_dir / source.artifact_name)
        if frame.empty or (source.date_col not in frame.columns and "generated_at" not in frame.columns):
            continue
        for _, row in frame.iterrows():
            date = _source_date(row, source)
            if date is not None:
                dates.append(date)
    return max(dates) if dates else None


def _level_for_lag(lag_days: object) -> str:
    if pd.isna(lag_days):
        return "unknown_date"
    if lag_days <= 0:
        return "current"
    if lag_days == 1:
        return "stale_1d"
    return "stale"


def _observed_level_for_lag(lag_days: object) -> str:
    if pd.isna(lag_days):
        return "unknown_date"
    if lag_days <= 0:
        return "current"
    if lag_days == 1:
        return "lags_observed_1d"
    return "lags_observed"


def build_data_freshness_audit(
    *,
    output_dir: str | Path,
    output_path: str | Path | None = None,
    sources: tuple[FreshnessSource, ...] = SOURCES,
) -> pd.DataFrame:
    """Audit artifact dates against the freshest observed date for the same data cadence."""

    base = Path(output_dir)
    scopes = sorted({source.reference_scope for source in sources})
    reference_dates = {
        scope: _collect_reference_date(base, tuple(source for source in sources if source.reference_scope == scope))
        for scope in scopes
    }
    observed_reference_date = _collect_reference_date(base, sources)
    rows: list[dict[str, object]] = []
    for source in sources:
        reference_date = reference_dates.get(source.reference_scope)
        path = base / source.artifact_name
        frame = _read_csv(path)
        if frame.empty or (source.date_col not in frame.columns and "generated_at" not in frame.columns):
            rows.append(
                {
                    "artifact_name": source.artifact_name,
                    "module_key": source.module_key,
                    "freshness_scope": source.reference_scope,
                    "entity_name": "",
                    "symbol": "",
                    "source_date": "",
                    "reference_date": str(reference_date.date()) if reference_date is not None else "",
                    "lag_days": float("nan"),
                    "observed_reference_date": str(observed_reference_date.date()) if observed_reference_date is not None else "",
                    "observed_lag_days": float("nan"),
                    "observed_freshness_level": "unknown_date",
                    "freshness_level": "missing",
                    "blocks_prediction": bool(source.blocks_prediction_when_stale),
                    "issue": "artifact missing, empty, or missing date column",
                    "recommended_action": "refresh source artifact and inspect upstream data provider",
                }
            )
            continue

        for _, row in frame.iterrows():
            source_date = _source_date(row, source)
            lag_days = (reference_date - source_date).days if reference_date is not None and source_date is not None else float("nan")
            observed_lag_days = (
                (observed_reference_date - source_date).days
                if observed_reference_date is not None and source_date is not None
                else float("nan")
            )
            level = _level_for_lag(lag_days)
            observed_level = _observed_level_for_lag(observed_lag_days)

            blocks = bool(source.blocks_prediction_when_stale and pd.notna(lag_days) and lag_days > 0)
            entity = str(row.get(source.entity_col, "") if source.entity_col else "")
            symbol = _symbol(row.get(source.symbol_col, "")) if source.symbol_col and source.symbol_col in frame.columns else ""
            issue = ""
            action = "no action needed"
            if level == "stale_1d":
                issue = f"source lags freshest observed {source.reference_scope} date by 1 day"
                action = "treat this module as lower freshness until provider catches up or refresh succeeds"
            elif level == "stale":
                issue = f"source lags freshest observed {source.reference_scope} date by {int(lag_days)} days"
                action = "refresh data source; do not promote stale signals"
            elif level in {"missing", "unknown_date"}:
                issue = "source date could not be parsed"
                action = "inspect artifact schema and upstream data"

            rows.append(
                {
                    "artifact_name": source.artifact_name,
                    "module_key": source.module_key,
                    "freshness_scope": source.reference_scope,
                    "entity_name": entity,
                    "symbol": symbol,
                    "source_date": str(source_date.date()) if source_date is not None else "",
                    "reference_date": str(reference_date.date()) if reference_date is not None else "",
                    "lag_days": lag_days,
                    "observed_reference_date": str(observed_reference_date.date()) if observed_reference_date is not None else "",
                    "observed_lag_days": observed_lag_days,
                    "observed_freshness_level": observed_level,
                    "freshness_level": level,
                    "blocks_prediction": blocks,
                    "issue": issue,
                    "recommended_action": action,
                }
            )

    result = pd.DataFrame(rows)
    if not result.empty:
        order = {"missing": 0, "unknown_date": 1, "stale": 2, "stale_1d": 3, "current": 4}
        scope_order = {"live": 0, "daily": 1, "context": 2}
        result["_order"] = result["freshness_level"].map(order).fillna(9)
        result["_scope_order"] = result["freshness_scope"].map(scope_order).fillna(9)
        result = result.sort_values(
            ["_order", "blocks_prediction", "_scope_order", "lag_days", "artifact_name", "entity_name"],
            ascending=[True, False, True, False, True, True],
        ).drop(columns=["_order", "_scope_order"]).reset_index(drop=True)

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
