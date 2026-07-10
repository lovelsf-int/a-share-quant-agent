from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "as_of",
    "symbol",
    "stock_name",
    "event_source",
    "event_time",
    "event_date",
    "recency_days",
    "event_type",
    "event_title",
    "event_summary",
    "publisher",
    "url",
    "event_tags",
    "sentiment_tag",
    "materiality_score",
    "relevance_score",
    "source_status",
    "source_error",
    "note",
]


POSITIVE_KEYWORDS = (
    "业绩预增",
    "预增",
    "净利润",
    "增长",
    "订单",
    "中标",
    "机构净买入",
    "净买入",
    "备案",
    "上市",
    "涨停",
    "创新高",
    "回购",
)
NEGATIVE_KEYWORDS = (
    "减持",
    "亏损",
    "预亏",
    "下滑",
    "立案",
    "问询",
    "风险提示",
    "终止",
    "停牌核查",
    "解禁",
    "处罚",
)
HIGH_MATERIALITY_KEYWORDS = (
    "业绩预告",
    "业绩预增",
    "净利润",
    "重大事项",
    "资产重组",
    "风险提示",
    "融资公告",
    "持股变动",
    "龙虎榜",
    "机构净买入",
    "H股",
    "境外发行",
    "备案",
    "涨停",
    "停牌核查",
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


def _parse_time(value: object) -> pd.Timestamp | None:
    parsed = pd.to_datetime(value, errors="coerce", format="mixed")
    if pd.isna(parsed):
        return None
    return pd.Timestamp(parsed)


def _as_of_date(watchlist: pd.DataFrame, as_of: str | None) -> pd.Timestamp:
    if as_of:
        parsed = _parse_time(as_of)
        if parsed is not None:
            return parsed.normalize()
    if not watchlist.empty and "date" in watchlist.columns:
        parsed = pd.to_datetime(watchlist["date"], errors="coerce", format="mixed").dropna()
        if not parsed.empty:
            return pd.Timestamp(parsed.max()).normalize()
    return pd.Timestamp(datetime.now().date())


def _load_akshare() -> Any:
    import akshare as ak  # type: ignore

    return ak


def _text(value: object, limit: int | None = None) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = " ".join(text.split())
    if limit is not None and len(text) > limit:
        return text[: max(0, limit - 1)] + "…"
    return text


def _tags_and_sentiment(title: str, summary: str, event_type: str) -> tuple[str, str, float]:
    text = f"{title} {summary} {event_type}"
    tags: list[str] = []
    pos_hits = [key for key in POSITIVE_KEYWORDS if key.lower() in text.lower()]
    neg_hits = [key for key in NEGATIVE_KEYWORDS if key.lower() in text.lower()]
    material_hits = [key for key in HIGH_MATERIALITY_KEYWORDS if key.lower() in text.lower()]
    tags.extend(material_hits[:4])
    if pos_hits:
        tags.append("正向")
    if neg_hits:
        tags.append("风险")
    if "龙虎榜" in text:
        tags.append("资金异动")
    if "公告" in event_type:
        tags.append("公告")
    if "新闻" in event_type:
        tags.append("新闻")
    if neg_hits and not pos_hits:
        sentiment = "negative"
    elif pos_hits and not neg_hits:
        sentiment = "positive"
    elif pos_hits and neg_hits:
        sentiment = "mixed"
    else:
        sentiment = "neutral"
    materiality = 0.35 + 0.12 * min(len(material_hits), 4) + 0.08 * min(len(pos_hits) + len(neg_hits), 3)
    if "公告" in event_type:
        materiality += 0.08
    return "；".join(dict.fromkeys(tags)), sentiment, min(materiality, 1.0)


def _relevance_score(recency_days: int, materiality: float, title: str, stock_name: str) -> float:
    recency_score = max(0.0, 1.0 - max(recency_days, 0) / 14.0)
    name_bonus = 0.12 if stock_name and stock_name in title else 0.0
    return round(min(1.0, 0.58 * recency_score + 0.34 * materiality + name_bonus), 4)


def _row(
    *,
    generated: str,
    as_of: pd.Timestamp,
    symbol: str,
    stock_name: str,
    event_source: str,
    event_time: object,
    event_type: str,
    event_title: object,
    event_summary: object,
    publisher: object,
    url: object,
    source_status: str = "ok",
    source_error: str = "",
) -> dict[str, object]:
    parsed = _parse_time(event_time)
    event_date = parsed.normalize() if parsed is not None else pd.NaT
    recency = int((as_of - event_date).days) if parsed is not None else 9999
    title = _text(event_title, 180)
    summary = _text(event_summary, 260)
    tags, sentiment, materiality = _tags_and_sentiment(title, summary, event_type)
    relevance = _relevance_score(recency, materiality, title, stock_name) if source_status == "ok" else 0.0
    return {
        "generated_at": generated,
        "as_of": as_of.date().isoformat(),
        "symbol": symbol,
        "stock_name": stock_name,
        "event_source": event_source,
        "event_time": parsed.strftime("%Y-%m-%d %H:%M:%S") if parsed is not None else "",
        "event_date": event_date.date().isoformat() if parsed is not None else "",
        "recency_days": recency,
        "event_type": event_type,
        "event_title": title,
        "event_summary": summary,
        "publisher": _text(publisher, 80),
        "url": _text(url),
        "event_tags": tags,
        "sentiment_tag": sentiment,
        "materiality_score": round(materiality, 4) if source_status == "ok" else 0.0,
        "relevance_score": relevance,
        "source_status": source_status,
        "source_error": source_error,
        "note": "事件证据用于解释异动和辅助复盘，不构成投资建议。",
    }


def _fetch_notice_rows(
    *,
    ak: Any,
    generated: str,
    as_of: pd.Timestamp,
    symbol: str,
    stock_name: str,
    begin_date: str,
    end_date: str,
) -> tuple[list[dict[str, object]], str]:
    rows: list[dict[str, object]] = []
    try:
        notice = ak.stock_individual_notice_report(
            security=symbol,
            symbol="全部",
            begin_date=begin_date,
            end_date=end_date,
        )
        for _, item in notice.iterrows():
            rows.append(
                _row(
                    generated=generated,
                    as_of=as_of,
                    symbol=symbol,
                    stock_name=stock_name,
                    event_source="eastmoney_notice",
                    event_time=item.get("公告日期"),
                    event_type=f"公告:{_text(item.get('公告类型'), 80)}",
                    event_title=item.get("公告标题"),
                    event_summary="",
                    publisher="东方财富公告",
                    url=item.get("网址"),
                )
            )
        return rows, ""
    except Exception as exc:
        return rows, f"eastmoney_notice: {type(exc).__name__}: {exc}"


def _fetch_news_rows(
    *,
    ak: Any,
    generated: str,
    as_of: pd.Timestamp,
    symbol: str,
    stock_name: str,
) -> tuple[list[dict[str, object]], str]:
    rows: list[dict[str, object]] = []
    try:
        news = ak.stock_news_em(symbol=symbol)
        for _, item in news.iterrows():
            rows.append(
                _row(
                    generated=generated,
                    as_of=as_of,
                    symbol=symbol,
                    stock_name=stock_name,
                    event_source="eastmoney_news",
                    event_time=item.get("发布时间"),
                    event_type="新闻",
                    event_title=item.get("新闻标题"),
                    event_summary=item.get("新闻内容"),
                    publisher=item.get("文章来源"),
                    url=item.get("新闻链接"),
                )
            )
        return rows, ""
    except Exception as exc:
        return rows, f"eastmoney_news: {type(exc).__name__}: {exc}"


def _status_row(
    *,
    generated: str,
    as_of: pd.Timestamp,
    symbol: str,
    stock_name: str,
    source_error: str,
) -> dict[str, object]:
    return _row(
        generated=generated,
        as_of=as_of,
        symbol=symbol,
        stock_name=stock_name,
        event_source="event_fetch",
        event_time="",
        event_type="状态",
        event_title="事件源拉取失败或无近期事件",
        event_summary="",
        publisher="",
        url="",
        source_status="missing" if not source_error else "error",
        source_error=source_error,
    )


def build_watchlist_event_evidence(
    *,
    output_path: str | Path,
    watchlist_path: str | Path | None = None,
    generated_at: str | None = None,
    as_of: str | None = None,
    lookback_days: int = 30,
    max_events_per_symbol: int = 12,
) -> pd.DataFrame:
    output = Path(output_path)
    base_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)
    watchlist_path = Path(watchlist_path or base_dir / "watchlist_stock_focus.csv")

    watchlist = _read_csv(watchlist_path, dtype={"symbol": str})
    if watchlist.empty:
        result = pd.DataFrame(columns=OUTPUT_COLUMNS)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        return result

    watchlist["symbol"] = watchlist["symbol"].map(_normalize_symbol)
    as_of_ts = _as_of_date(watchlist, as_of)
    begin = (as_of_ts - timedelta(days=lookback_days)).strftime("%Y%m%d")
    end = (as_of_ts + timedelta(days=1)).strftime("%Y%m%d")
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        ak = _load_akshare()
    except Exception as exc:
        rows = [
            _status_row(
                generated=generated,
                as_of=as_of_ts,
                symbol=str(item.get("symbol")),
                stock_name=_text(item.get("stock_name")) or str(item.get("symbol")),
                source_error=f"akshare_import: {type(exc).__name__}: {exc}",
            )
            for _, item in watchlist.iterrows()
        ]
        result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        return result

    all_rows: list[dict[str, object]] = []
    for _, item in watchlist.iterrows():
        symbol = str(item.get("symbol"))
        stock_name = _text(item.get("stock_name")) or symbol
        rows: list[dict[str, object]] = []
        errors: list[str] = []
        notice_rows, notice_error = _fetch_notice_rows(
            ak=ak,
            generated=generated,
            as_of=as_of_ts,
            symbol=symbol,
            stock_name=stock_name,
            begin_date=begin,
            end_date=end,
        )
        news_rows, news_error = _fetch_news_rows(
            ak=ak,
            generated=generated,
            as_of=as_of_ts,
            symbol=symbol,
            stock_name=stock_name,
        )
        rows.extend(notice_rows)
        rows.extend(news_rows)
        if notice_error:
            errors.append(notice_error)
        if news_error:
            errors.append(news_error)

        data = pd.DataFrame(rows)
        if not data.empty:
            data = data.loc[
                (pd.to_numeric(data["recency_days"], errors="coerce") >= 0)
                & (pd.to_numeric(data["recency_days"], errors="coerce") <= lookback_days)
            ].copy()
        if data.empty:
            all_rows.append(
                _status_row(
                    generated=generated,
                    as_of=as_of_ts,
                    symbol=symbol,
                    stock_name=stock_name,
                    source_error="; ".join(errors),
                )
            )
            continue

        data = data.sort_values(
            ["relevance_score", "materiality_score", "event_time"],
            ascending=[False, False, False],
        )
        data = data.drop_duplicates(["event_source", "event_title", "event_date"], keep="first")
        all_rows.extend(data.head(max_events_per_symbol).to_dict(orient="records"))

    result = pd.DataFrame(all_rows, columns=OUTPUT_COLUMNS)
    if not result.empty:
        result = result.sort_values(
            ["symbol", "relevance_score", "materiality_score", "event_time"],
            ascending=[True, False, False, False],
        ).reset_index(drop=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
