from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .backtest import binary_auc


@dataclass
class LivePredictionLedgerArtifacts:
    ledger_path: Path
    scorecard_path: Path
    pending_path: Path
    settled_path: Path
    ledger: pd.DataFrame
    scorecard: pd.DataFrame
    pending: pd.DataFrame
    recent_settled: pd.DataFrame


def _normalize_symbol(series: pd.Series, *, zero_pad: bool = False) -> pd.Series:
    out = series.astype(str).str.replace(r"\.0$", "", regex=True)
    if zero_pad:
        out = out.str.zfill(6)
    return out


def _prepare_latest_frame(
    frame: pd.DataFrame,
    *,
    module_key: str,
    module_name: str,
    model_type: str,
    generated_at: str,
    entity_col: str,
    zero_pad_symbol: bool = False,
) -> pd.DataFrame:
    data = frame.copy()
    data["date"] = pd.to_datetime(data["date"])
    data["symbol"] = _normalize_symbol(data["symbol"], zero_pad=zero_pad_symbol)
    data["entity_name"] = data[entity_col].astype(str)
    data["generated_at"] = generated_at
    data["module_key"] = module_key
    data["module_name"] = module_name
    data["model_type"] = model_type
    data["prediction_date"] = data["date"]
    data["horizon_days"] = 1
    data["close"] = data["close"].astype(float)
    data["prob_up"] = data["prob_up"].astype(float)
    data["threshold"] = data["threshold"].astype(float)
    data["signal"] = data["signal"].astype(int)
    if "signal_text" not in data.columns:
        data["signal_text"] = np.where(data["signal"] == 1, "偏多", "谨慎")
    keep = [
        "generated_at",
        "module_key",
        "module_name",
        "model_type",
        "prediction_date",
        "horizon_days",
        "symbol",
        "entity_name",
        "close",
        "prob_up",
        "threshold",
        "signal",
        "signal_text",
    ]
    return data[keep].copy()


def _prepare_panel(frame: pd.DataFrame, *, zero_pad_symbol: bool = False) -> pd.DataFrame:
    panel = frame.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel["symbol"] = _normalize_symbol(panel["symbol"], zero_pad=zero_pad_symbol)
    panel["close"] = pd.to_numeric(panel["close"], errors="coerce")
    panel = panel.sort_values(["symbol", "date"]).reset_index(drop=True)
    panel["next_date"] = panel.groupby("symbol")["date"].shift(-1)
    panel["next_close"] = panel.groupby("symbol")["close"].shift(-1)
    panel["realized_return"] = panel["next_close"] / panel["close"] - 1.0
    panel["realized_target"] = np.where(panel["realized_return"].notna(), (panel["realized_return"] > 0).astype(int), np.nan)
    return panel[["symbol", "date", "next_date", "next_close", "realized_return", "realized_target"]].copy()


def _load_existing_ledger(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()

    ledger = pd.read_csv(path)
    if ledger.empty:
        return ledger

    ledger["prediction_date"] = pd.to_datetime(ledger["prediction_date"])
    if "next_date" in ledger.columns:
        ledger["next_date"] = pd.to_datetime(ledger["next_date"], errors="coerce")
    for col in (
        "close",
        "prob_up",
        "threshold",
        "next_close",
        "realized_return",
        "realized_signal_return",
    ):
        if col in ledger.columns:
            ledger[col] = pd.to_numeric(ledger[col], errors="coerce")
    for col in ("signal", "realized_target", "realized_hit"):
        if col in ledger.columns:
            ledger[col] = pd.to_numeric(ledger[col], errors="coerce")
    ledger["symbol"] = ledger["symbol"].astype(str)
    return ledger


def _merge_and_dedupe(existing: pd.DataFrame, new_records: pd.DataFrame) -> pd.DataFrame:
    ledger = pd.concat([existing, new_records], ignore_index=True, sort=False)
    if ledger.empty:
        return ledger
    ledger["generated_at"] = ledger["generated_at"].astype(str)
    ledger = ledger.sort_values(["module_key", "symbol", "prediction_date", "generated_at"]).drop_duplicates(
        subset=["module_key", "symbol", "prediction_date"],
        keep="last",
    )
    return ledger.reset_index(drop=True)


def _apply_realized_outcomes(
    ledger: pd.DataFrame,
    *,
    panel_lookup: Mapping[str, pd.DataFrame],
    transaction_cost_bps: float,
) -> pd.DataFrame:
    if ledger.empty:
        return ledger

    updated_parts: list[pd.DataFrame] = []
    cost_rate = transaction_cost_bps / 10_000.0

    for module_key, group in ledger.groupby("module_key", sort=False):
        panel = panel_lookup.get(module_key)
        if panel is None or panel.empty:
            updated_parts.append(group.copy())
            continue

        stale_cols = [
            "next_date",
            "next_close",
            "realized_return",
            "realized_target",
            "status",
            "realized_signal_return",
            "realized_hit",
        ]
        base = group.drop(columns=[col for col in stale_cols if col in group.columns], errors="ignore")

        merged = base.merge(
            panel,
            left_on=["symbol", "prediction_date"],
            right_on=["symbol", "date"],
            how="left",
        ).drop(columns=["date"], errors="ignore")

        merged["status"] = np.where(merged["next_close"].notna(), "settled", "pending")
        merged["realized_signal_return"] = np.where(
            merged["status"] == "settled",
            merged["signal"].astype(float) * merged["realized_return"].astype(float) - merged["signal"].astype(float) * cost_rate,
            np.nan,
        )
        merged["realized_hit"] = np.where(
            merged["status"] == "settled",
            (merged["signal"].astype(int) == merged["realized_target"].fillna(-1).astype(int)).astype(float),
            np.nan,
        )
        updated_parts.append(merged)

    updated = pd.concat(updated_parts, ignore_index=True) if updated_parts else pd.DataFrame()
    return updated.sort_values(["prediction_date", "module_key", "symbol"], ascending=[False, True, True]).reset_index(drop=True)


def _signal_total_return(frame: pd.DataFrame) -> tuple[float, float]:
    if frame.empty:
        return float("nan"), float("nan")

    daily = frame.groupby("prediction_date")["realized_signal_return"].mean().to_numpy(dtype=float)
    if len(daily) == 0:
        return float("nan"), float("nan")

    equity = np.cumprod(1.0 + daily)
    total_return = float(equity[-1] - 1.0)
    vol = float(np.std(daily, ddof=0))
    sharpe = float((np.mean(daily) / vol) * sqrt(252.0)) if vol else float("nan")
    return total_return, sharpe


def _scorecard_for_window(frame: pd.DataFrame, *, module_key: str, module_name: str, model_type: str, window: str, total_records: int, pending_records: int) -> dict[str, object]:
    row: dict[str, object] = {
        "module_key": module_key,
        "module_name": module_name,
        "model_type": model_type,
        "window": window,
        "total_records": total_records,
        "pending_records": pending_records,
        "settled_records": int(len(frame)),
        "prediction_dates": int(frame["prediction_date"].nunique()) if not frame.empty else 0,
    }

    if frame.empty:
        row.update(
            {
                "date_start": "",
                "date_end": "",
                "accuracy": float("nan"),
                "precision": float("nan"),
                "recall": float("nan"),
                "auc": float("nan"),
                "coverage": float("nan"),
                "signal_hit_rate": float("nan"),
                "avg_prob_up": float("nan"),
                "avg_realized_return": float("nan"),
                "signal_total_return": float("nan"),
                "signal_sharpe": float("nan"),
            }
        )
        return row

    y_true = frame["realized_target"].astype(int).to_numpy(dtype=int)
    signal = frame["signal"].astype(int).to_numpy(dtype=int)
    prob = frame["prob_up"].to_numpy(dtype=float)
    tp = int(((signal == 1) & (y_true == 1)).sum())
    fp = int(((signal == 1) & (y_true == 0)).sum())
    fn = int(((signal == 0) & (y_true == 1)).sum())
    total_return, sharpe = _signal_total_return(frame)
    row.update(
        {
            "date_start": frame["prediction_date"].min().date().isoformat(),
            "date_end": frame["prediction_date"].max().date().isoformat(),
            "accuracy": float((signal == y_true).mean()),
            "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
            "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
            "auc": float(binary_auc(y_true, prob)) if binary_auc(y_true, prob) is not None else float("nan"),
            "coverage": float(frame["signal"].mean()),
            "signal_hit_rate": float(frame.loc[frame["signal"] == 1, "realized_target"].mean()) if (frame["signal"] == 1).any() else float("nan"),
            "avg_prob_up": float(frame["prob_up"].mean()),
            "avg_realized_return": float(frame["realized_return"].mean()),
            "signal_total_return": total_return,
            "signal_sharpe": sharpe,
        }
    )
    return row


def _build_scorecard(ledger: pd.DataFrame) -> pd.DataFrame:
    if ledger.empty:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []
    for module_key, group in ledger.groupby("module_key", sort=False):
        settled = group.loc[group["status"] == "settled"].copy()
        total_records = int(len(group))
        pending_records = int((group["status"] == "pending").sum())
        module_name = str(group["module_name"].iloc[0])
        model_type = str(group["model_type"].iloc[0])

        window_specs = [("overall", None), ("recent_60d", 60), ("recent_20d", 20)]
        for window_label, window_days in window_specs:
            window_frame = settled
            if window_days is not None and not settled.empty:
                unique_dates = pd.Index(settled["prediction_date"].drop_duplicates().sort_values())
                keep_dates = unique_dates[-window_days:]
                window_frame = settled.loc[settled["prediction_date"].isin(keep_dates)].copy()
            rows.append(
                _scorecard_for_window(
                    window_frame,
                    module_key=module_key,
                    module_name=module_name,
                    model_type=model_type,
                    window=window_label,
                    total_records=total_records,
                    pending_records=pending_records,
                )
            )

    scorecard = pd.DataFrame(rows)
    if not scorecard.empty:
        scorecard["_window_order"] = pd.Categorical(
            scorecard["window"],
            categories=["overall", "recent_60d", "recent_20d"],
            ordered=True,
        )
        scorecard = scorecard.sort_values(["module_key", "_window_order"]).drop(columns="_window_order").reset_index(drop=True)
    return scorecard


def build_live_prediction_ledger(
    *,
    output_dir: str | Path,
    generated_at: str,
    latest_sources: Mapping[str, Mapping[str, object]],
    panel_sources: Mapping[str, pd.DataFrame],
    transaction_cost_bps: float = 2.0,
) -> LivePredictionLedgerArtifacts:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    ledger_path = output / "live_prediction_ledger.csv"
    scorecard_path = output / "live_prediction_scorecard.csv"
    pending_path = output / "live_prediction_pending.csv"
    settled_path = output / "live_prediction_recent_settled.csv"

    existing = _load_existing_ledger(ledger_path)
    new_records = []
    for module_key, config in latest_sources.items():
        latest_frame = pd.read_csv(config["latest_path"])
        if latest_frame.empty:
            continue
        new_records.append(
            _prepare_latest_frame(
                latest_frame,
                module_key=module_key,
                module_name=str(config["module_name"]),
                model_type=str(config["model_type"]),
                generated_at=generated_at,
                entity_col=str(config["entity_col"]),
                zero_pad_symbol=bool(config.get("zero_pad_symbol", False)),
            )
        )

    new = pd.concat(new_records, ignore_index=True) if new_records else pd.DataFrame()
    merged = _merge_and_dedupe(existing, new)

    panel_lookup = {
        module_key: _prepare_panel(panel, zero_pad_symbol=bool(latest_sources[module_key].get("zero_pad_symbol", False)))
        for module_key, panel in panel_sources.items()
    }
    ledger = _apply_realized_outcomes(merged, panel_lookup=panel_lookup, transaction_cost_bps=transaction_cost_bps)
    scorecard = _build_scorecard(ledger)
    pending = ledger.loc[ledger["status"] == "pending"].sort_values(
        ["prediction_date", "module_key", "prob_up"],
        ascending=[False, True, False],
    )
    recent_settled = ledger.loc[ledger["status"] == "settled"].sort_values(
        ["prediction_date", "module_key", "prob_up"],
        ascending=[False, True, False],
    ).head(200)

    ledger_to_save = ledger.copy()
    for col in ("prediction_date", "next_date"):
        if col in ledger_to_save.columns:
            ledger_to_save[col] = pd.to_datetime(ledger_to_save[col], errors="coerce").dt.date.astype("string")
    ledger_to_save.to_csv(ledger_path, index=False, encoding="utf-8-sig")
    scorecard.to_csv(scorecard_path, index=False, encoding="utf-8-sig")
    pending.to_csv(pending_path, index=False, encoding="utf-8-sig")
    recent_settled.to_csv(settled_path, index=False, encoding="utf-8-sig")

    return LivePredictionLedgerArtifacts(
        ledger_path=ledger_path,
        scorecard_path=scorecard_path,
        pending_path=pending_path,
        settled_path=settled_path,
        ledger=ledger,
        scorecard=scorecard,
        pending=pending,
        recent_settled=recent_settled,
    )
