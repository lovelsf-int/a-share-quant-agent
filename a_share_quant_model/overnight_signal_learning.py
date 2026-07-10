from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class OvernightSignalLearningArtifacts:
    ledger_path: Path
    scorecard_path: Path | None
    ledger: pd.DataFrame
    scorecard: pd.DataFrame


LEDGER_COLUMNS = [
    "generated_at",
    "signal_date",
    "context_date",
    "primary_context",
    "symbol",
    "stock_name",
    "external_risk_level",
    "external_risk_score",
    "suggested_gate_action",
    "composite_action",
    "allow_new_position",
    "max_position_cap",
    "reference_price",
    "outcome_status",
    "next_1d_date",
    "next_3d_date",
    "next_5d_date",
    "return_1d",
    "return_3d",
    "return_5d",
    "min_low_after_signal",
    "risk_warning_validated_flag",
    "risk_warning_overcautious_flag",
    "supportive_validated_flag",
    "supportive_failed_flag",
    "signal_result_label",
    "evidence",
    "source_files",
    "note",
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


def _text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value)


def _first_row(frame: pd.DataFrame) -> pd.Series:
    return frame.iloc[0] if not frame.empty else pd.Series(dtype=object)


def _date_value(row: pd.Series, *columns: str) -> pd.Timestamp | pd.NaT:
    for column in columns:
        if column in row.index:
            parsed = pd.to_datetime(row.get(column), errors="coerce")
            if pd.notna(parsed):
                return pd.Timestamp(parsed).normalize()
    return pd.NaT


def _prepare_composite(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if data.empty or "symbol" not in data.columns:
        return pd.DataFrame(columns=["symbol"])
    data["symbol"] = data["symbol"].map(_symbol)
    data["signal_date"] = pd.to_datetime(data.get("gate_date"), errors="coerce").dt.normalize()
    if data["signal_date"].isna().all() and "generated_at" in data.columns:
        data["signal_date"] = pd.to_datetime(data["generated_at"], errors="coerce").dt.normalize()
    return data.dropna(subset=["signal_date"]).reset_index(drop=True)


def _prepare_stock_panel(frame: pd.DataFrame) -> pd.DataFrame:
    data = frame.copy()
    if data.empty or not {"symbol", "date"}.issubset(data.columns):
        return pd.DataFrame(columns=["symbol", "date", "close", "low"])
    data["symbol"] = data["symbol"].map(_symbol)
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    for column in ("close", "low"):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    if "low" not in data.columns:
        data["low"] = data["close"]
    return data.dropna(subset=["date"]).sort_values(["symbol", "date"]).reset_index(drop=True)


def _future_row(history: pd.DataFrame, offset: int) -> pd.Series | None:
    if len(history) <= offset:
        return None
    return history.iloc[offset]


def _outcome_status(future: dict[int, pd.Series | None]) -> str:
    if future.get(3) is not None:
        return "settled_3d"
    if future.get(1) is not None:
        return "settled_1d"
    return "pending"


def _label_signal(level: str, ret_1d: float, ret_3d: float, status: str) -> tuple[bool, bool, bool, bool, str]:
    if status == "pending":
        return False, False, False, False, "pending"

    adverse = (pd.notna(ret_1d) and ret_1d <= -0.03) or (pd.notna(ret_3d) and ret_3d <= -0.05)
    rebound = (pd.notna(ret_1d) and ret_1d >= 0.03) or (pd.notna(ret_3d) and ret_3d >= 0.05)
    positive = (pd.notna(ret_1d) and ret_1d >= 0.015) or (pd.notna(ret_3d) and ret_3d >= 0.025)
    risk_level = level in {"high_external_risk", "elevated_external_risk"}
    supportive_level = level == "supportive_external_risk"

    if risk_level and adverse:
        return True, False, False, False, "risk_warning_validated"
    if risk_level and rebound:
        return False, True, False, False, "risk_warning_overcautious"
    if supportive_level and positive:
        return False, False, True, False, "supportive_validated"
    if supportive_level and adverse:
        return False, False, False, True, "supportive_failed"
    return False, False, False, False, "neutral"


def _build_new_rows(
    *,
    overnight: pd.DataFrame,
    composite: pd.DataFrame,
    stock_panel: pd.DataFrame,
    generated_at: str,
) -> pd.DataFrame:
    if composite.empty:
        return pd.DataFrame(columns=LEDGER_COLUMNS)

    overnight_row = _first_row(overnight)
    context_date = _date_value(overnight_row, "context_date", "date")
    primary_context = _text(overnight_row.get("primary_context"))
    default_level = _text(overnight_row.get("external_risk_level")) or "unknown"
    default_score = _number(overnight_row.get("external_risk_score"))
    default_action = _text(overnight_row.get("suggested_gate_action"))
    evidence = _text(overnight_row.get("evidence"))

    rows: list[dict[str, Any]] = []
    for _, source in composite.iterrows():
        symbol = _symbol(source.get("symbol"))
        signal_date = pd.Timestamp(source.get("signal_date")).normalize()
        history = stock_panel.loc[(stock_panel["symbol"] == symbol) & (stock_panel["date"] >= signal_date)].copy()
        history = history.sort_values("date").reset_index(drop=True)
        current_bar = history.iloc[0] if not history.empty else pd.Series(dtype=object)
        reference_price = _number(current_bar.get("close"))
        future = {offset: _future_row(history, offset) for offset in (1, 3, 5)}

        returns: dict[int, float] = {}
        dates: dict[int, str] = {}
        for offset, future_bar in future.items():
            if future_bar is None or pd.isna(reference_price) or reference_price == 0:
                returns[offset] = float("nan")
                dates[offset] = ""
            else:
                returns[offset] = float(future_bar.get("close") / reference_price - 1.0)
                dates[offset] = pd.Timestamp(future_bar.get("date")).date().isoformat()

        future_window = history.iloc[1:6].copy() if len(history) > 1 else pd.DataFrame()
        min_low = float(future_window["low"].min()) if not future_window.empty else float("nan")
        level = _text(source.get("external_risk_level")) or default_level
        score = _number(source.get("external_risk_score"))
        if pd.isna(score):
            score = default_score
        action = _text(source.get("external_gate_action")) or default_action
        status = _outcome_status(future)
        validated, overcautious, supportive, failed, label = _label_signal(level, returns[1], returns[3], status)
        rows.append(
            {
                "generated_at": generated_at,
                "signal_date": signal_date.date().isoformat(),
                "context_date": context_date.date().isoformat() if pd.notna(context_date) else "",
                "primary_context": primary_context,
                "symbol": symbol,
                "stock_name": _text(source.get("stock_name")),
                "external_risk_level": level,
                "external_risk_score": score,
                "suggested_gate_action": action,
                "composite_action": _text(source.get("composite_action")),
                "allow_new_position": _bool(source.get("allow_new_position")),
                "max_position_cap": _number(source.get("max_position_cap")),
                "reference_price": reference_price,
                "outcome_status": status,
                "next_1d_date": dates[1],
                "next_3d_date": dates[3],
                "next_5d_date": dates[5],
                "return_1d": returns[1],
                "return_3d": returns[3],
                "return_5d": returns[5],
                "min_low_after_signal": min_low,
                "risk_warning_validated_flag": validated,
                "risk_warning_overcautious_flag": overcautious,
                "supportive_validated_flag": supportive,
                "supportive_failed_flag": failed,
                "signal_result_label": label,
                "evidence": evidence,
                "source_files": "overnight_us_market_signal.csv;watchlist_composite_confirmation_gate.csv;watchlist_stock_panel.csv",
                "note": "Overnight US signal learning is a reliability overlay, not investment advice.",
            }
        )

    return pd.DataFrame(rows, columns=LEDGER_COLUMNS)


def _merge_existing(existing: pd.DataFrame, new_rows: pd.DataFrame) -> pd.DataFrame:
    if existing.empty:
        return new_rows
    merged = pd.concat([existing, new_rows], ignore_index=True, sort=False)
    merged["symbol"] = merged["symbol"].map(_symbol)
    merged = merged.sort_values(["signal_date", "symbol", "generated_at"]).drop_duplicates(
        subset=["signal_date", "symbol", "suggested_gate_action"],
        keep="last",
    )
    return merged.reset_index(drop=True)


def _reliability_from_group(group: pd.DataFrame, settled_count: int) -> tuple[float, str, str]:
    if settled_count < 5:
        return 1.0, "insufficient_evidence", f"settled_records={settled_count} below 5"

    validated = int(group["risk_warning_validated_flag"].fillna(False).astype(bool).sum())
    overcautious = int(group["risk_warning_overcautious_flag"].fillna(False).astype(bool).sum())
    supportive = int(group["supportive_validated_flag"].fillna(False).astype(bool).sum())
    failed = int(group["supportive_failed_flag"].fillna(False).astype(bool).sum())
    level = str(group.iloc[0].get("external_risk_level", ""))

    if level in {"high_external_risk", "elevated_external_risk"}:
        if overcautious > validated:
            return 0.5, "downweight_external_risk", f"overcautious={overcautious} exceeds validated={validated}"
        if validated >= max(3, overcautious * 2):
            return 1.1, "promote_external_risk", f"validated={validated} dominates overcautious={overcautious}"
    if level == "supportive_external_risk":
        if failed > supportive:
            return 0.5, "downweight_supportive_signal", f"supportive_failed={failed} exceeds supportive_validated={supportive}"
        if supportive >= max(3, failed * 2):
            return 1.1, "promote_supportive_signal", f"supportive_validated={supportive} dominates supportive_failed={failed}"
    return 1.0, "neutral_reliability", "settled evidence is mixed"


def _build_scorecard(ledger: pd.DataFrame) -> pd.DataFrame:
    if ledger.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []
    for (level, action), group in ledger.groupby(["external_risk_level", "suggested_gate_action"], dropna=False):
        settled = group.loc[group["outcome_status"].astype(str) != "pending"].copy()
        settled_count = int(len(settled))
        validated = int(group["risk_warning_validated_flag"].fillna(False).astype(bool).sum())
        overcautious = int(group["risk_warning_overcautious_flag"].fillna(False).astype(bool).sum())
        supportive = int(group["supportive_validated_flag"].fillna(False).astype(bool).sum())
        failed = int(group["supportive_failed_flag"].fillna(False).astype(bool).sum())
        neutral = int((group["signal_result_label"].astype(str) == "neutral").sum())
        weight, label, reason = _reliability_from_group(group, settled_count)
        rows.append(
            {
                "module_key": "overnight_us_signal",
                "external_risk_level": str(level),
                "suggested_gate_action": str(action),
                "records": int(len(group)),
                "settled_records": settled_count,
                "pending_records": int((group["outcome_status"].astype(str) == "pending").sum()),
                "risk_warning_validated_count": validated,
                "risk_warning_overcautious_count": overcautious,
                "supportive_validated_count": supportive,
                "supportive_failed_count": failed,
                "neutral_count": neutral,
                "risk_warning_validation_rate": float(validated / settled_count) if settled_count else float("nan"),
                "risk_warning_overcautious_rate": float(overcautious / settled_count) if settled_count else float("nan"),
                "supportive_validation_rate": float(supportive / settled_count) if settled_count else float("nan"),
                "supportive_failure_rate": float(failed / settled_count) if settled_count else float("nan"),
                "avg_return_1d": float(pd.to_numeric(settled["return_1d"], errors="coerce").mean()) if settled_count else float("nan"),
                "avg_return_3d": float(pd.to_numeric(settled["return_3d"], errors="coerce").mean()) if settled_count else float("nan"),
                "avg_return_5d": float(pd.to_numeric(settled["return_5d"], errors="coerce").mean()) if settled_count else float("nan"),
                "external_reliability_weight": weight,
                "external_reliability_label": label,
                "external_reliability_reason": reason,
            }
        )

    return pd.DataFrame(rows).sort_values(["settled_records", "records"], ascending=[False, False]).reset_index(drop=True)


def build_overnight_signal_learning(
    *,
    output_path: str | Path,
    scorecard_output_path: str | Path | None = None,
    overnight_signal: pd.DataFrame | str | Path | None = None,
    composite_confirmation_gate: pd.DataFrame | str | Path | None = None,
    stock_panel: pd.DataFrame | str | Path | None = None,
    existing_ledger: pd.DataFrame | str | Path | None = None,
    generated_at: str | None = None,
) -> OvernightSignalLearningArtifacts:
    output = Path(output_path)
    generated = generated_at or pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    overnight = _read_frame(overnight_signal)
    composite = _prepare_composite(_read_frame(composite_confirmation_gate))
    panel = _prepare_stock_panel(_read_frame(stock_panel))
    existing = _read_frame(existing_ledger if existing_ledger is not None else (output if output.exists() else None))

    new_rows = _build_new_rows(overnight=overnight, composite=composite, stock_panel=panel, generated_at=generated)
    ledger = _merge_existing(existing, new_rows)
    scorecard = _build_scorecard(ledger)

    output.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(output, index=False, encoding="utf-8-sig")
    scorecard_path = Path(scorecard_output_path) if scorecard_output_path is not None else None
    if scorecard_path is not None:
        scorecard_path.parent.mkdir(parents=True, exist_ok=True)
        scorecard.to_csv(scorecard_path, index=False, encoding="utf-8-sig")

    return OvernightSignalLearningArtifacts(
        ledger_path=output,
        scorecard_path=scorecard_path,
        ledger=ledger,
        scorecard=scorecard,
    )
