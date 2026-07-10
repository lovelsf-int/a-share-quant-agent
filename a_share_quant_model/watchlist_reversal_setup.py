from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "as_of",
    "symbol",
    "stock_name",
    "close",
    "pct_change",
    "turnover",
    "amount_billion",
    "return_5d",
    "return_20d",
    "return_60d",
    "distance_ma20",
    "distance_ma60",
    "volume_ratio_5_20",
    "move_setup",
    "model_prob_up",
    "model_threshold",
    "model_edge",
    "sector_confirmation_score",
    "funding_alignment",
    "same_symbol_samples",
    "same_symbol_up_rate",
    "same_symbol_median_next_return",
    "peer_samples",
    "peer_up_rate",
    "peer_median_next_return",
    "historical_reversal_prob",
    "blended_next_day_up_prob",
    "expected_next_return",
    "downside_p10",
    "upside_p90",
    "evidence_grade",
    "setup_label",
    "action_label",
    "key_levels",
    "risk_note",
    "analog_summary",
    "source_files",
    "note",
]


FEATURE_COLUMNS = [
    "pct_change",
    "turnover",
    "return_5d",
    "return_20d",
    "return_60d",
    "distance_ma20",
    "distance_ma60",
    "volume_ratio_5_20",
    "volatility_20",
]


FEATURE_SCALE = {
    "pct_change": 5.0,
    "turnover": 6.0,
    "return_5d": 0.16,
    "return_20d": 0.35,
    "return_60d": 0.70,
    "distance_ma20": 0.18,
    "distance_ma60": 0.35,
    "volume_ratio_5_20": 0.90,
    "volatility_20": 0.04,
}


FEATURE_WEIGHT = {
    "pct_change": 0.30,
    "turnover": 0.13,
    "return_5d": 0.12,
    "return_20d": 0.10,
    "return_60d": 0.10,
    "distance_ma20": 0.09,
    "distance_ma60": 0.07,
    "volume_ratio_5_20": 0.06,
    "volatility_20": 0.03,
}


def _read_csv(path: str | Path | None, *, dtype: dict[str, object] | None = None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    resolved = Path(path)
    if not resolved.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(resolved, dtype=dtype)
    except UnicodeDecodeError:
        return pd.read_csv(resolved, dtype=dtype, encoding="utf-8-sig")


def _normalize_symbol(value: object) -> str:
    if pd.isna(value):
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


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _latest_by_symbol(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "symbol" not in frame.columns:
        return frame.copy()
    data = frame.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    if "date" in data.columns:
        data["_sort_date"] = pd.to_datetime(data["date"], errors="coerce", format="mixed")
        data = data.sort_values(["symbol", "_sort_date"]).drop(columns=["_sort_date"])
    if "as_of" in data.columns:
        data["_sort_date"] = pd.to_datetime(data["as_of"], errors="coerce", format="mixed")
        data = data.sort_values(["symbol", "_sort_date"]).drop(columns=["_sort_date"])
    return data.drop_duplicates("symbol", keep="last")


def _indexed(frame: pd.DataFrame) -> dict[str, pd.Series]:
    if frame.empty or "symbol" not in frame.columns:
        return {}
    data = _latest_by_symbol(frame)
    return {str(row["symbol"]): row for _, row in data.iterrows()}


def _safe_pct(current: float, base: float) -> float:
    if base == 0 or pd.isna(base) or pd.isna(current):
        return np.nan
    return float(current / base - 1.0)


def _series_return(close: pd.Series, periods: int) -> pd.Series:
    return close / close.shift(periods) - 1.0


def _build_history(panel: pd.DataFrame) -> pd.DataFrame:
    if panel.empty:
        return pd.DataFrame()
    data = panel.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    data["date"] = pd.to_datetime(data["date"], errors="coerce", format="mixed")
    data = data.dropna(subset=["date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    data["close"] = pd.to_numeric(data["close"], errors="coerce")
    data["pct_change"] = pd.to_numeric(data.get("pct_change"), errors="coerce")
    data["turnover"] = pd.to_numeric(data.get("turnover"), errors="coerce")
    data["amount_billion"] = pd.to_numeric(data.get("amount"), errors="coerce") / 100_000_000.0

    frames: list[pd.DataFrame] = []
    for _, group in data.groupby("symbol", sort=False):
        g = group.sort_values("date").copy()
        close = g["close"].astype(float)
        volume = pd.to_numeric(g.get("volume"), errors="coerce").astype(float)
        g["return_5d"] = _series_return(close, 5)
        g["return_20d"] = _series_return(close, 20)
        g["return_60d"] = _series_return(close, 60)
        ma20 = close.rolling(20, min_periods=10).mean()
        ma60 = close.rolling(60, min_periods=30).mean()
        g["distance_ma20"] = close / ma20 - 1.0
        g["distance_ma60"] = close / ma60 - 1.0
        g["drawdown_20d"] = close / close.rolling(20, min_periods=10).max() - 1.0
        g["drawdown_60d"] = close / close.rolling(60, min_periods=30).max() - 1.0
        g["volatility_20"] = close.pct_change().rolling(20, min_periods=10).std(ddof=0)
        g["volume_ratio_5_20"] = volume.rolling(5, min_periods=3).mean() / volume.rolling(20, min_periods=10).mean()
        g["next_date"] = g["date"].shift(-1)
        g["next_close"] = close.shift(-1)
        g["next_return"] = g["next_close"] / close - 1.0
        frames.append(g)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _move_setup(row: pd.Series) -> str:
    pct = _as_float(row.get("pct_change"), 0.0)
    ret20 = _as_float(row.get("return_20d"), 0.0)
    dist60 = _as_float(row.get("distance_ma60"), 0.0)
    turnover = _as_float(row.get("turnover"), 0.0)
    crowded = ret20 >= 0.20 or dist60 >= 0.20 or turnover >= 6.0
    if pct <= -5.0 and crowded:
        return "large_drop_after_crowded_rally"
    if pct <= -5.0:
        return "large_drop"
    if pct <= -2.0 and crowded:
        return "pullback_after_rally"
    if pct >= 5.0 and crowded:
        return "large_rise_crowded"
    if pct >= 2.0:
        return "positive_momentum"
    return "normal"


def _similarity_frame(history: pd.DataFrame, target: pd.Series, *, symbol: str | None = None) -> pd.DataFrame:
    if history.empty:
        return pd.DataFrame()
    data = history.loc[history["next_return"].notna()].copy()
    if symbol is not None:
        data = data.loc[data["symbol"] == symbol].copy()
    if data.empty:
        return data

    target_date = pd.to_datetime(target.get("date", target.get("as_of")), errors="coerce")
    if pd.notna(target_date):
        data = data.loc[data["date"] < target_date].copy()
    if data.empty:
        return data

    distance = np.zeros(len(data), dtype=float)
    for feature in FEATURE_COLUMNS:
        target_value = _as_float(target.get(feature), np.nan)
        if pd.isna(target_value) or feature not in data.columns:
            continue
        values = pd.to_numeric(data[feature], errors="coerce")
        scale = FEATURE_SCALE[feature]
        weight = FEATURE_WEIGHT[feature]
        diff = (values - target_value).abs().fillna(scale * 1.5) / scale
        distance += weight * np.minimum(diff.to_numpy(dtype=float), 3.0)
    data["_similarity"] = np.exp(-distance)
    data = data.sort_values(["_similarity", "date"], ascending=[False, False])
    similar = data.loc[data["_similarity"] >= 0.48].head(160).copy()
    if len(similar) < 12:
        similar = data.head(80).copy()
    return similar


def _weighted_stats(matches: pd.DataFrame) -> dict[str, float]:
    if matches.empty:
        return {
            "samples": 0,
            "up_rate": 0.5,
            "median_next_return": 0.0,
            "mean_next_return": 0.0,
            "downside_p10": 0.0,
            "upside_p90": 0.0,
        }
    returns = pd.to_numeric(matches["next_return"], errors="coerce").dropna()
    if returns.empty:
        return {
            "samples": 0,
            "up_rate": 0.5,
            "median_next_return": 0.0,
            "mean_next_return": 0.0,
            "downside_p10": 0.0,
            "upside_p90": 0.0,
        }
    aligned = matches.loc[returns.index]
    weights = pd.to_numeric(aligned.get("_similarity"), errors="coerce").fillna(1.0).to_numpy(dtype=float)
    values = returns.to_numpy(dtype=float)
    weight_sum = float(weights.sum())
    up_rate = float((weights * (values > 0)).sum() / weight_sum) if weight_sum > 0 else float((values > 0).mean())
    mean_next_return = float((weights * values).sum() / weight_sum) if weight_sum > 0 else float(values.mean())
    return {
        "samples": int(len(values)),
        "up_rate": _clip(up_rate),
        "median_next_return": float(np.median(values)),
        "mean_next_return": mean_next_return,
        "downside_p10": float(np.quantile(values, 0.10)),
        "upside_p90": float(np.quantile(values, 0.90)),
    }


def _evidence_grade(same_samples: int, peer_samples: int) -> str:
    if same_samples >= 24 and peer_samples >= 60:
        return "strong"
    if same_samples >= 12 and peer_samples >= 40:
        return "medium"
    if peer_samples >= 25:
        return "weak"
    return "thin"


def _setup_label(blended_prob: float, setup: str, sector_score: float) -> str:
    if blended_prob >= 0.58 and sector_score >= 0.50:
        return "reversal_candidate"
    if blended_prob >= 0.54:
        return "weak_rebound_only"
    if blended_prob <= 0.46:
        return "continuation_risk"
    if "large_drop" in setup:
        return "uncertain_after_drop"
    return "neutral"


def _action_label(label: str, model_edge: float, sector_score: float) -> str:
    if label == "reversal_candidate" and model_edge > 0:
        return "watch_for_confirmed_rebound"
    if label == "weak_rebound_only":
        return "avoid_chasing_rebound"
    if label == "continuation_risk":
        return "control_downside_first"
    if sector_score < 0.44:
        return "wait_for_sector_confirmation"
    return "observe"


def _key_levels(row: pd.Series) -> str:
    close = _as_float(row.get("close"), 0.0)
    ma20 = _as_float(row.get("ma20"), 0.0)
    ma60 = _as_float(row.get("ma60"), 0.0)
    low_buffer = close * 0.98 if close else 0.0
    reclaim = close * 1.025 if close else 0.0
    levels = [f"close={close:.2f}", f"reclaim={reclaim:.2f}", f"near_stop={low_buffer:.2f}"]
    if ma20:
        levels.append(f"ma20={ma20:.2f}")
    if ma60:
        levels.append(f"ma60={ma60:.2f}")
    return "; ".join(levels)


def _risk_note(row: pd.Series, setup: str, label: str, sector_score: float) -> str:
    notes: list[str] = []
    if "large_drop" in setup:
        notes.append("large down day")
    if _as_float(row.get("turnover"), 0.0) >= 6.0:
        notes.append("high turnover")
    if _as_float(row.get("return_60d"), 0.0) >= 0.35:
        notes.append("extended 60d rally")
    if sector_score < 0.44:
        notes.append("weak sector confirmation")
    if label == "continuation_risk":
        notes.append("historical analogs lean down")
    return "; ".join(notes) if notes else "no major reversal-specific warning"


def _source_names(paths: Iterable[Path]) -> str:
    return ";".join(path.name for path in paths if path.exists())


def build_watchlist_reversal_setup(
    *,
    output_path: str | Path,
    stock_panel_path: str | Path | None = None,
    watchlist_path: str | Path | None = None,
    profit_rank_path: str | Path | None = None,
    sector_confirmation_path: str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Estimate next-day reversal/continuation odds from historical analogs."""

    output = Path(output_path)
    base_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)

    stock_panel_path = Path(stock_panel_path or base_dir / "watchlist_stock_panel.csv")
    watchlist_path = Path(watchlist_path or base_dir / "watchlist_stock_focus.csv")
    profit_rank_path = Path(profit_rank_path or base_dir / "watchlist_profit_rank.csv")
    sector_confirmation_path = Path(sector_confirmation_path or base_dir / "watchlist_sector_confirmation.csv")

    panel = _read_csv(stock_panel_path, dtype={"symbol": str})
    watchlist = _latest_by_symbol(_read_csv(watchlist_path, dtype={"symbol": str}))
    profit_rank = _latest_by_symbol(_read_csv(profit_rank_path, dtype={"symbol": str}))
    sector_confirmation = _latest_by_symbol(_read_csv(sector_confirmation_path, dtype={"symbol": str}))
    history = _build_history(panel)
    rank_by_symbol = _indexed(profit_rank)
    sector_by_symbol = _indexed(sector_confirmation)
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source_files = _source_names([stock_panel_path, watchlist_path, profit_rank_path, sector_confirmation_path])

    if watchlist.empty or history.empty:
        result = pd.DataFrame(columns=OUTPUT_COLUMNS)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        return result

    rows: list[dict[str, object]] = []
    for _, row in watchlist.iterrows():
        symbol = _normalize_symbol(row.get("symbol"))
        rank_row = rank_by_symbol.get(symbol, pd.Series(dtype=object))
        sector_row = sector_by_symbol.get(symbol, pd.Series(dtype=object))
        setup = _move_setup(row)

        same_matches = _similarity_frame(history, row, symbol=symbol)
        peer_matches = _similarity_frame(history, row, symbol=None)
        same_stats = _weighted_stats(same_matches)
        peer_stats = _weighted_stats(peer_matches)

        same_samples = int(same_stats["samples"])
        peer_samples = int(peer_stats["samples"])
        if same_samples >= 18:
            historical_prob = 0.62 * same_stats["up_rate"] + 0.38 * peer_stats["up_rate"]
            expected_next_return = 0.62 * same_stats["mean_next_return"] + 0.38 * peer_stats["mean_next_return"]
        elif same_samples >= 8:
            historical_prob = 0.45 * same_stats["up_rate"] + 0.55 * peer_stats["up_rate"]
            expected_next_return = 0.45 * same_stats["mean_next_return"] + 0.55 * peer_stats["mean_next_return"]
        else:
            historical_prob = peer_stats["up_rate"]
            expected_next_return = peer_stats["mean_next_return"]

        model_prob = _as_float(row.get("prob_up"), _as_float(rank_row.get("prob_up"), 0.50))
        model_threshold = _as_float(row.get("threshold"), _as_float(rank_row.get("threshold"), 0.50))
        model_edge = _as_float(rank_row.get("model_edge"), model_prob - model_threshold)
        sector_score = _clip(_as_float(sector_row.get("confirmation_score"), _as_float(rank_row.get("sector_confirmation_score"), 0.50)))
        blended_prob = _clip(0.55 * historical_prob + 0.35 * model_prob + 0.10 * sector_score)
        downside_p10 = min(same_stats["downside_p10"], peer_stats["downside_p10"])
        upside_p90 = max(same_stats["upside_p90"], peer_stats["upside_p90"])
        evidence = _evidence_grade(same_samples, peer_samples)
        setup_label = _setup_label(blended_prob, setup, sector_score)
        action = _action_label(setup_label, model_edge, sector_score)
        analog_summary = (
            f"same={same_samples}, up={same_stats['up_rate']:.2f}, med={same_stats['median_next_return']:.4f}; "
            f"peers={peer_samples}, up={peer_stats['up_rate']:.2f}, med={peer_stats['median_next_return']:.4f}"
        )

        rows.append(
            {
                "generated_at": generated,
                "as_of": row.get("date", ""),
                "symbol": symbol,
                "stock_name": row.get("stock_name", symbol),
                "close": _as_float(row.get("close"), 0.0),
                "pct_change": _as_float(row.get("pct_change"), 0.0),
                "turnover": _as_float(row.get("turnover"), 0.0),
                "amount_billion": _as_float(row.get("amount_billion"), 0.0),
                "return_5d": _as_float(row.get("return_5d"), 0.0),
                "return_20d": _as_float(row.get("return_20d"), 0.0),
                "return_60d": _as_float(row.get("return_60d"), 0.0),
                "distance_ma20": _as_float(row.get("distance_ma20"), 0.0),
                "distance_ma60": _as_float(row.get("distance_ma60"), 0.0),
                "volume_ratio_5_20": _as_float(row.get("volume_ratio_5_20"), 0.0),
                "move_setup": setup,
                "model_prob_up": model_prob,
                "model_threshold": model_threshold,
                "model_edge": model_edge,
                "sector_confirmation_score": sector_score,
                "funding_alignment": sector_row.get("funding_alignment", rank_row.get("funding_alignment", "")),
                "same_symbol_samples": same_samples,
                "same_symbol_up_rate": round(same_stats["up_rate"], 4),
                "same_symbol_median_next_return": round(same_stats["median_next_return"], 4),
                "peer_samples": peer_samples,
                "peer_up_rate": round(peer_stats["up_rate"], 4),
                "peer_median_next_return": round(peer_stats["median_next_return"], 4),
                "historical_reversal_prob": round(historical_prob, 4),
                "blended_next_day_up_prob": round(blended_prob, 4),
                "expected_next_return": round(expected_next_return, 4),
                "downside_p10": round(downside_p10, 4),
                "upside_p90": round(upside_p90, 4),
                "evidence_grade": evidence,
                "setup_label": setup_label,
                "action_label": action,
                "key_levels": _key_levels(row),
                "risk_note": _risk_note(row, setup, setup_label, sector_score),
                "analog_summary": analog_summary,
                "source_files": source_files,
                "note": "Historical analog reversal setup is a decision-support artifact, not investment advice.",
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    result = result.sort_values(
        ["blended_next_day_up_prob", "historical_reversal_prob", "sector_confirmation_score"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
