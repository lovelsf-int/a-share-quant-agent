from __future__ import annotations

from datetime import datetime, time
from pathlib import Path

import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "as_of",
    "symbol",
    "stock_name",
    "event_source",
    "event_time",
    "event_date",
    "event_type",
    "event_title",
    "event_tags",
    "sentiment_tag",
    "materiality_score",
    "relevance_score",
    "event_scope",
    "base_trade_date",
    "base_close",
    "base_day_pct_change",
    "return_1d",
    "settled_1d",
    "return_3d",
    "settled_3d",
    "return_5d",
    "settled_5d",
    "best_available_horizon",
    "best_available_return",
    "realized_direction",
    "event_impact_score",
    "impact_label",
    "impact_status",
    "impact_note",
    "source_files",
    "note",
]


COMPANY_KEYWORDS = (
    "公司",
    "公告",
    "业绩",
    "净利润",
    "股东",
    "董事",
    "H股",
    "境外发行",
    "备案",
    "投资者关系",
    "龙虎榜",
    "机构净买入",
)
SECTOR_KEYWORDS = (
    "概念",
    "行业",
    "板块",
    "资金流入",
    "半导体",
    "存储芯片",
    "光模块",
    "AI",
    "算力",
    "国家大基金",
)


def _read_csv(path: str | Path | None, *, dtype: dict[str, object] | None = None) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame()
    resolved = Path(path)
    if not resolved.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(resolved, dtype=dtype or {"symbol": str})
    except UnicodeDecodeError:
        return pd.read_csv(resolved, dtype=dtype or {"symbol": str}, encoding="utf-8-sig")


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


def _parse_time(value: object) -> pd.Timestamp | None:
    parsed = pd.to_datetime(value, errors="coerce", format="mixed")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed)


def _event_scope(title: object, summary: object, event_type: object) -> str:
    text = f"{title or ''} {summary or ''} {event_type or ''}"
    company_hits = sum(1 for key in COMPANY_KEYWORDS if key.lower() in text.lower())
    sector_hits = sum(1 for key in SECTOR_KEYWORDS if key.lower() in text.lower())
    if company_hits and sector_hits:
        return "company_and_sector"
    if company_hits:
        return "company"
    if sector_hits:
        return "sector"
    return "unknown"


def _impact_label(score: float, status: str) -> str:
    if status == "pending":
        return "pending"
    if score >= 0.65:
        return "positive_follow_through"
    if score <= -0.35:
        return "negative_follow_through"
    return "mixed_or_flat"


def _direction(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "pending"
    if value > 0.005:
        return "up"
    if value < -0.005:
        return "down"
    return "flat"


def _source_names(paths: list[Path]) -> str:
    return ";".join(path.name for path in paths if path.exists())


def _prepare_panel(panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if panel.empty or "symbol" not in panel.columns or "date" not in panel.columns:
        return {}
    data = panel.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    data["date"] = pd.to_datetime(data["date"], errors="coerce", format="mixed")
    data = data.dropna(subset=["date"]).sort_values(["symbol", "date"])
    return {symbol: group.reset_index(drop=True) for symbol, group in data.groupby("symbol")}


def _base_index_for_event(panel: pd.DataFrame, event_ts: pd.Timestamp | None) -> int | None:
    if panel.empty or event_ts is None:
        return None
    event_day = event_ts.normalize()
    dates = panel["date"].dt.normalize()
    if event_ts.time() >= time(15, 0):
        candidates = panel.index[dates > event_day].tolist()
    else:
        candidates = panel.index[dates >= event_day].tolist()
    if not candidates:
        return None
    return int(candidates[0])


def _future_return(panel: pd.DataFrame, base_idx: int | None, horizon: int) -> tuple[float | None, bool]:
    if base_idx is None or base_idx >= len(panel):
        return None, False
    target_idx = base_idx + horizon
    if target_idx >= len(panel):
        return None, False
    base_close = _as_float(panel.iloc[base_idx].get("close"), 0.0)
    target_close = _as_float(panel.iloc[target_idx].get("close"), 0.0)
    if base_close <= 0 or target_close <= 0:
        return None, False
    return target_close / base_close - 1.0, True


def _best_available(returns: dict[int, tuple[float | None, bool]]) -> tuple[int, float | None]:
    for horizon in (5, 3, 1):
        value, settled = returns[horizon]
        if settled and value is not None:
            return horizon, value
    return 0, None


def _impact_score(
    *,
    base_day_pct_change: float | None,
    returns: dict[int, tuple[float | None, bool]],
    relevance_score: float,
    materiality_score: float,
    sentiment_tag: str,
) -> float:
    score = 0.0
    if base_day_pct_change is not None and not pd.isna(base_day_pct_change):
        score += max(-0.25, min(0.35, base_day_pct_change / 10.0))
    weights = {1: 0.28, 3: 0.24, 5: 0.18}
    for horizon, weight in weights.items():
        value, settled = returns[horizon]
        if settled and value is not None:
            score += weight * max(-1.0, min(1.0, value / 0.08))
    score += 0.10 * max(0.0, min(1.0, relevance_score))
    score += 0.08 * max(0.0, min(1.0, materiality_score))
    if sentiment_tag == "positive":
        score += 0.05
    elif sentiment_tag == "negative":
        score -= 0.08
    return round(max(-1.0, min(1.0, score)), 4)


def build_watchlist_event_impact(
    *,
    output_path: str | Path,
    event_evidence_path: str | Path | None = None,
    stock_panel_path: str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    output = Path(output_path)
    base_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)

    event_evidence_path = Path(event_evidence_path or base_dir / "watchlist_event_evidence.csv")
    stock_panel_path = Path(stock_panel_path or base_dir / "watchlist_stock_panel.csv")
    events = _read_csv(event_evidence_path, dtype={"symbol": str})
    panel_by_symbol = _prepare_panel(_read_csv(stock_panel_path, dtype={"symbol": str}))
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source_files = _source_names([event_evidence_path, stock_panel_path])

    if events.empty:
        result = pd.DataFrame(columns=OUTPUT_COLUMNS)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        return result

    rows: list[dict[str, object]] = []
    for _, event in events.iterrows():
        symbol = _normalize_symbol(event.get("symbol"))
        if str(event.get("source_status", "ok")) != "ok":
            continue
        panel = panel_by_symbol.get(symbol, pd.DataFrame())
        event_ts = _parse_time(event.get("event_time") or event.get("event_date"))
        base_idx = _base_index_for_event(panel, event_ts)
        base_row = panel.iloc[base_idx] if base_idx is not None and base_idx < len(panel) else pd.Series(dtype=object)
        returns = {horizon: _future_return(panel, base_idx, horizon) for horizon in (1, 3, 5)}
        best_horizon, best_return = _best_available(returns)
        base_day_pct_change = _as_float(base_row.get("pct_change"), float("nan"))
        relevance = _as_float(event.get("relevance_score"), 0.0)
        materiality = _as_float(event.get("materiality_score"), 0.0)
        sentiment = str(event.get("sentiment_tag", "") or "")
        score = _impact_score(
            base_day_pct_change=base_day_pct_change,
            returns=returns,
            relevance_score=relevance,
            materiality_score=materiality,
            sentiment_tag=sentiment,
        )
        settled_any = any(settled for _, settled in returns.values())
        status = "settled" if settled_any else "pending"
        direction = _direction(best_return)
        scope = _event_scope(event.get("event_title"), event.get("event_summary"), event.get("event_type"))
        note = (
            "impact settled with available post-event trading days"
            if settled_any
            else "pending: not enough later trading days in stock panel"
        )
        rows.append(
            {
                "generated_at": generated,
                "as_of": event.get("as_of", ""),
                "symbol": symbol,
                "stock_name": event.get("stock_name", symbol),
                "event_source": event.get("event_source", ""),
                "event_time": event.get("event_time", ""),
                "event_date": event.get("event_date", ""),
                "event_type": event.get("event_type", ""),
                "event_title": event.get("event_title", ""),
                "event_tags": event.get("event_tags", ""),
                "sentiment_tag": sentiment,
                "materiality_score": materiality,
                "relevance_score": relevance,
                "event_scope": scope,
                "base_trade_date": base_row.get("date").date().isoformat() if not base_row.empty and pd.notna(base_row.get("date")) else "",
                "base_close": _as_float(base_row.get("close"), 0.0),
                "base_day_pct_change": base_day_pct_change,
                "return_1d": returns[1][0],
                "settled_1d": returns[1][1],
                "return_3d": returns[3][0],
                "settled_3d": returns[3][1],
                "return_5d": returns[5][0],
                "settled_5d": returns[5][1],
                "best_available_horizon": best_horizon,
                "best_available_return": best_return,
                "realized_direction": direction,
                "event_impact_score": score,
                "impact_label": _impact_label(score, status),
                "impact_status": status,
                "impact_note": note,
                "source_files": source_files,
                "note": "Event impact is a post-event verification aid, not investment advice.",
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if not result.empty:
        result = result.sort_values(
            ["impact_status", "event_impact_score", "relevance_score"],
            ascending=[True, False, False],
        ).reset_index(drop=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
