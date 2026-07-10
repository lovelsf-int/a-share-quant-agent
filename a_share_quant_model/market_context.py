from __future__ import annotations

from pathlib import Path

import pandas as pd


MARKET_CONTEXT_LABELS = {
    "ctx_hsi": "恒生指数",
    "ctx_hscei": "恒生国企指数",
    "ctx_sox": "费城半导体",
}

MARKET_CONTEXT_FEATURE_COLUMNS = [
    "ctx_hsi_return_1",
    "ctx_hsi_return_5",
    "ctx_hsi_return_20",
    "ctx_hsi_vol_20",
    "ctx_hsi_drawdown_20",
    "ctx_hscei_return_1",
    "ctx_hscei_return_5",
    "ctx_hscei_return_20",
    "ctx_hscei_vol_20",
    "ctx_hscei_drawdown_20",
    "ctx_sox_return_1",
    "ctx_sox_return_5",
    "ctx_sox_return_20",
    "ctx_sox_vol_20",
    "ctx_sox_drawdown_20",
    "ctx_global_risk_mean_1",
    "ctx_global_risk_mean_5",
    "ctx_global_risk_mean_20",
    "ctx_global_vol_mean_20",
    "ctx_global_risk_dispersion_1",
]


def _ensure_ns(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values).astype("datetime64[ns]")


def _load_akshare():
    try:
        import akshare as ak
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise ImportError("AKShare is required for market context features. Install it with `pip install akshare`.") from exc
    return ak


def _derive_context_features(frame: pd.DataFrame, *, prefix: str) -> pd.DataFrame:
    out = frame.copy()
    out["date"] = _ensure_ns(out["date"])
    out["close"] = pd.to_numeric(out["close"], errors="coerce")
    out = out.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)

    out[f"{prefix}_return_1"] = out["close"].pct_change()
    out[f"{prefix}_return_5"] = out["close"].pct_change(5)
    out[f"{prefix}_return_20"] = out["close"].pct_change(20)
    out[f"{prefix}_vol_20"] = out[f"{prefix}_return_1"].rolling(20, min_periods=10).std(ddof=0)
    rolling_high_20 = out["close"].rolling(20, min_periods=10).max()
    out[f"{prefix}_drawdown_20"] = out["close"] / rolling_high_20 - 1.0

    columns = [
        "date",
        f"{prefix}_return_1",
        f"{prefix}_return_5",
        f"{prefix}_return_20",
        f"{prefix}_vol_20",
        f"{prefix}_drawdown_20",
    ]
    return out[columns].copy()


def _fetch_hk_index_context(symbol: str, *, prefix: str) -> pd.DataFrame:
    ak = _load_akshare()
    frame = ak.stock_hk_index_daily_sina(symbol=symbol).copy()
    if frame.empty:
        raise ValueError(f"No HK index history returned for {symbol}")
    return _derive_context_features(frame[["date", "close"]], prefix=prefix)


def _fetch_sox_context(*, prefix: str = "ctx_sox") -> pd.DataFrame:
    ak = _load_akshare()
    frame = ak.macro_global_sox_index().copy()
    if frame.empty:
        raise ValueError("No SOX history returned")
    date_col, close_col = frame.columns[:2]
    base = frame[[date_col, close_col]].copy()
    base.columns = ["date", "close"]
    return _derive_context_features(base, prefix=prefix)


def build_market_context(
    *,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    context = _fetch_hk_index_context("HSI", prefix="ctx_hsi")
    context = context.merge(_fetch_hk_index_context("HSCEI", prefix="ctx_hscei"), on="date", how="outer")
    context = context.merge(_fetch_sox_context(prefix="ctx_sox"), on="date", how="outer")
    context = context.sort_values("date").reset_index(drop=True)

    context["ctx_global_risk_mean_1"] = context[["ctx_hsi_return_1", "ctx_hscei_return_1", "ctx_sox_return_1"]].mean(axis=1)
    context["ctx_global_risk_mean_5"] = context[["ctx_hsi_return_5", "ctx_hscei_return_5", "ctx_sox_return_5"]].mean(axis=1)
    context["ctx_global_risk_mean_20"] = context[["ctx_hsi_return_20", "ctx_hscei_return_20", "ctx_sox_return_20"]].mean(axis=1)
    context["ctx_global_vol_mean_20"] = context[["ctx_hsi_vol_20", "ctx_hscei_vol_20", "ctx_sox_vol_20"]].mean(axis=1)
    context["ctx_global_risk_dispersion_1"] = context[["ctx_hsi_return_1", "ctx_hscei_return_1", "ctx_sox_return_1"]].std(
        axis=1,
        ddof=0,
    )

    if start_date is not None:
        context = context.loc[context["date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        context = context.loc[context["date"] <= pd.Timestamp(end_date)]

    return context.sort_values("date").reset_index(drop=True)


def ensure_market_context_for_frame(
    frame: pd.DataFrame,
    *,
    context: pd.DataFrame | None = None,
    date_col: str = "date",
) -> pd.DataFrame:
    dates = _ensure_ns(frame[date_col])
    start = pd.Timestamp(dates.min())
    end = pd.Timestamp(dates.max())

    if context is None or context.empty:
        return build_market_context(start_date=start, end_date=end)

    existing = context.copy()
    existing["date"] = _ensure_ns(existing["date"])
    existing = existing.sort_values("date").reset_index(drop=True)
    if existing["date"].min() > start or existing["date"].max() < end:
        return build_market_context(start_date=start, end_date=end)
    return existing


def augment_with_market_context(
    frame: pd.DataFrame,
    *,
    context: pd.DataFrame | None = None,
    date_col: str = "date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = frame.copy()
    raw[date_col] = _ensure_ns(raw[date_col])
    context_frame = ensure_market_context_for_frame(raw, context=context, date_col=date_col)
    context_frame = context_frame.sort_values("date").reset_index(drop=True)

    drop_cols = [col for col in MARKET_CONTEXT_FEATURE_COLUMNS if col in raw.columns]
    if drop_cols:
        raw = raw.drop(columns=drop_cols)

    merged = pd.merge_asof(
        raw.sort_values(date_col),
        context_frame,
        left_on=date_col,
        right_on="date",
        direction="backward",
    )
    return merged, context_frame


def _context_view(return_1d: float | None, return_5d: float | None, return_20d: float | None) -> str:
    score = 0
    for value in (return_1d, return_5d, return_20d):
        if pd.isna(value):
            continue
        if float(value) > 0.0:
            score += 1
        elif float(value) < 0.0:
            score -= 1
    if score >= 2:
        return "风险偏好回暖"
    if score <= -2:
        return "外部扰动偏强"
    return "震荡分化"


def build_market_context_snapshot(context: pd.DataFrame) -> pd.DataFrame:
    if context.empty:
        return pd.DataFrame()

    latest = context.sort_values("date").iloc[-1]
    latest_date = pd.Timestamp(latest["date"]).date().isoformat()
    rows: list[dict[str, object]] = []

    for prefix, label in MARKET_CONTEXT_LABELS.items():
        rows.append(
            {
                "context_name": label,
                "date": latest_date,
                "return_1d": latest.get(f"{prefix}_return_1"),
                "return_5d": latest.get(f"{prefix}_return_5"),
                "return_20d": latest.get(f"{prefix}_return_20"),
                "vol_20d": latest.get(f"{prefix}_vol_20"),
                "drawdown_20d": latest.get(f"{prefix}_drawdown_20"),
                "view": _context_view(
                    latest.get(f"{prefix}_return_1"),
                    latest.get(f"{prefix}_return_5"),
                    latest.get(f"{prefix}_return_20"),
                ),
            }
        )

    rows.append(
        {
            "context_name": "国际风险偏好",
            "date": latest_date,
            "return_1d": latest.get("ctx_global_risk_mean_1"),
            "return_5d": latest.get("ctx_global_risk_mean_5"),
            "return_20d": latest.get("ctx_global_risk_mean_20"),
            "vol_20d": latest.get("ctx_global_vol_mean_20"),
            "drawdown_20d": pd.NA,
            "view": _context_view(
                latest.get("ctx_global_risk_mean_1"),
                latest.get("ctx_global_risk_mean_5"),
                latest.get("ctx_global_risk_mean_20"),
            ),
        }
    )
    return pd.DataFrame(rows)


def save_market_context_artifacts(
    *,
    output_dir: str | Path,
    start_date: str | pd.Timestamp | None = None,
    end_date: str | pd.Timestamp | None = None,
) -> tuple[Path, Path, pd.DataFrame, pd.DataFrame]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    context = build_market_context(start_date=start_date, end_date=end_date)
    snapshot = build_market_context_snapshot(context)
    context_path = output / "international_market_context.csv"
    snapshot_path = output / "international_context_latest.csv"
    context.to_csv(context_path, index=False, encoding="utf-8-sig")
    snapshot.to_csv(snapshot_path, index=False, encoding="utf-8-sig")
    return context_path, snapshot_path, context, snapshot
