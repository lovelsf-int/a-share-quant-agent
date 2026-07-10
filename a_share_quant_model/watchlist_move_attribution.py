from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "date",
    "symbol",
    "stock_name",
    "close",
    "pct_change",
    "move_label",
    "move_direction",
    "primary_driver",
    "event_severity",
    "turnover",
    "turnover_20d_avg",
    "turnover_delta_vs_20d",
    "amount_billion",
    "amount_20d_avg_billion",
    "amount_ratio_vs_20d",
    "amplitude",
    "range_position_20d",
    "return_5d",
    "return_20d",
    "return_60d",
    "distance_ma20",
    "distance_ma60",
    "volume_ratio_5_20",
    "risk_level",
    "technical_state",
    "rank",
    "risk_adjusted_score",
    "model_edge",
    "position_cap",
    "action_label",
    "volume_price_view",
    "crowding_view",
    "model_view",
    "event_evidence_count",
    "top_event_titles",
    "event_context",
    "sector_context",
    "market_volume_context",
    "top_positive_factors",
    "top_negative_factors",
    "attribution_summary",
    "event_data_status",
    "source_files",
    "note",
]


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
    return data.drop_duplicates("symbol", keep="last")


def _indexed(frame: pd.DataFrame) -> dict[str, pd.Series]:
    if frame.empty or "symbol" not in frame.columns:
        return {}
    data = _latest_by_symbol(frame)
    return {str(row["symbol"]): row for _, row in data.iterrows()}


def _move_label(pct_change: float) -> tuple[str, str]:
    if pct_change >= 9.5:
        return "接近涨停", "up"
    if pct_change >= 5.0:
        return "大涨", "up"
    if pct_change >= 3.0:
        return "明显上涨", "up"
    if pct_change <= -9.5:
        return "接近跌停", "down"
    if pct_change <= -5.0:
        return "大跌", "down"
    if pct_change <= -3.0:
        return "明显下跌", "down"
    return "正常波动", "flat"


def _event_severity(pct_change: float, turnover: float, amount_billion: float, crowding_score: float) -> str:
    abs_move = abs(pct_change)
    if abs_move >= 7.0 or (abs_move >= 4.0 and (turnover >= 10.0 or amount_billion >= 120.0 or crowding_score >= 0.8)):
        return "high"
    if abs_move >= 3.0 or turnover >= 6.0 or amount_billion >= 80.0 or crowding_score >= 0.6:
        return "medium"
    return "low"


def _primary_driver(
    *,
    direction: str,
    pct_change: float,
    turnover: float,
    amount_ratio: float,
    crowding_score: float,
    model_edge: float,
    risk_level: object,
) -> str:
    risk_text = str(risk_level or "")
    high_crowding = crowding_score >= 0.7 or "高位" in risk_text or "拥挤" in risk_text
    unusual_volume = turnover >= 8.0 or amount_ratio >= 1.30
    if direction == "down" and high_crowding and unusual_volume:
        return "高位拥挤兑现"
    if direction == "down" and high_crowding:
        return "高位风险释放"
    if direction == "up" and high_crowding and unusual_volume:
        return "高位放量博弈"
    if direction == "up" and model_edge < 0:
        return "技术反弹但模型未确认"
    if direction == "up":
        return "趋势修复"
    if abs(pct_change) < 3.0 and high_crowding:
        return "高位震荡"
    return "常规波动"


def _volume_price_view(pct_change: float, turnover: float, amount_ratio: float, amplitude: float) -> str:
    parts: list[str] = []
    if pct_change >= 3.0 and (turnover >= 8.0 or amount_ratio >= 1.25):
        parts.append("放量上涨，资金分歧和追涨情绪同时存在")
    elif pct_change >= 3.0:
        parts.append("价格上涨但量能未明显失控")
    elif pct_change <= -3.0 and (turnover >= 8.0 or amount_ratio >= 1.25):
        parts.append("放量下跌，短线兑现压力偏强")
    elif pct_change <= -3.0:
        parts.append("价格回落，量能没有显著放大")
    else:
        parts.append("价格处于常规波动区间")
    if amplitude >= 8.0:
        parts.append("日内振幅较大")
    if turnover >= 10.0:
        parts.append("换手率大于10%")
    if amount_ratio >= 1.5:
        parts.append("成交额显著高于20日均值")
    return "；".join(parts)


def _crowding_view(risk_level: object, return_60d: float, distance_ma60: float, crowding_score: float) -> str:
    flags: list[str] = []
    risk_text = str(risk_level or "")
    if "高位" in risk_text or "拥挤" in risk_text:
        flags.append("系统风险标签为高位拥挤")
    if return_60d >= 1.0:
        flags.append("60日涨幅超过100%")
    elif return_60d >= 0.35:
        flags.append("60日涨幅较大")
    if distance_ma60 >= 0.5:
        flags.append("大幅偏离60日线")
    elif distance_ma60 >= 0.25:
        flags.append("明显偏离60日线")
    if crowding_score >= 0.8:
        flags.append("拥挤惩罚很高")
    elif crowding_score >= 0.5:
        flags.append("拥挤惩罚偏高")
    return "；".join(flags) if flags else "未触发明显拥挤归因"


def _model_view(rank_row: pd.Series) -> str:
    model_edge = _as_float(rank_row.get("model_edge"), 0.0)
    action = str(rank_row.get("action_label", "") or "")
    risk_score = _as_float(rank_row.get("risk_adjusted_score"), 0.0)
    cap = _as_float(rank_row.get("position_cap"), 0.0)
    return f"模型边际{model_edge:.4f}，风险调整分{risk_score:.2f}，仓位上限{cap:.2%}，动作={action or '未生成'}"


def _market_volume_context(market_volume: pd.DataFrame) -> str:
    if market_volume.empty or not {"metric", "value"}.issubset(market_volume.columns):
        return "市场量能信号缺失"
    values = {str(row["metric"]): row["value"] for _, row in market_volume.iterrows()}
    signal = str(values.get("signal_text", values.get("signal", "")))
    current = _as_float(values.get("current_amount_yi"), 0.0)
    prev_delta = _as_float(values.get("projected_vs_previous_pct"), 0.0)
    last5_delta = _as_float(values.get("projected_vs_last5_pct"), 0.0)
    return f"全市场量能={signal or '未识别'}，成交额约{current:.0f}亿，较前日{prev_delta:.2%}，较5日均值{last5_delta:.2%}"


def _sector_context(row: pd.Series, policy_matrix: pd.DataFrame) -> str:
    if policy_matrix.empty:
        return str(row.get("sector_theme", "") or "")
    sector_text = f"{row.get('sector_theme', '')} {row.get('policy_theme', '')}"
    matches: list[str] = []
    for _, policy_row in policy_matrix.iterrows():
        item = str(policy_row.get("item", "") or "")
        theme = str(policy_row.get("theme", "") or "")
        if not item and not theme:
            continue
        if (item and item in sector_text) or any(token and token in sector_text for token in theme.replace("、", " ").split()):
            stance = str(policy_row.get("stance", "") or "")
            action = str(policy_row.get("action", "") or "")
            matches.append(f"{item or theme}: {stance}，{action}")
        if len(matches) >= 2:
            break
    if matches:
        return "；".join(matches)
    return str(row.get("sector_theme", "") or "")


def _event_context(event_evidence: pd.DataFrame, symbol: str, limit: int = 3) -> tuple[int, str, str, str]:
    if event_evidence.empty or "symbol" not in event_evidence.columns:
        return 0, "", "event evidence source missing", "missing"
    data = event_evidence.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    data = data.loc[data["symbol"] == symbol].copy()
    if data.empty:
        return 0, "", "no recent matched event evidence", "missing"
    if "source_status" in data.columns:
        ok = data.loc[data["source_status"].astype(str) == "ok"].copy()
        if ok.empty:
            status = "; ".join(data["source_status"].astype(str).dropna().unique().tolist())
            errors = "; ".join(data.get("source_error", pd.Series(dtype=str)).astype(str).dropna().unique().tolist())
            return 0, "", f"event source status={status or 'missing'}; {errors}".strip("; "), status or "missing"
        data = ok
    data["relevance_score"] = pd.to_numeric(data.get("relevance_score", pd.Series(0.0, index=data.index)), errors="coerce").fillna(0.0)
    data["_time"] = pd.to_datetime(data.get("event_time", pd.Series(dtype=str)), errors="coerce", format="mixed")
    data = data.sort_values(["relevance_score", "_time"], ascending=[False, False])
    top = data.head(limit)
    titles = " | ".join(str(item) for item in top.get("event_title", pd.Series(dtype=str)).fillna("").astype(str).tolist() if item)
    contexts = []
    for _, event_row in top.iterrows():
        title = str(event_row.get("event_title", "") or "")
        tags = str(event_row.get("event_tags", "") or "")
        sentiment = str(event_row.get("sentiment_tag", "") or "")
        source = str(event_row.get("event_source", "") or "")
        if title:
            contexts.append(f"{title}({source},{sentiment},{tags})")
    return int(len(data)), titles, " | ".join(contexts), "ok"

def _top_factors(explanations: pd.DataFrame, symbol: str, direction: str, limit: int = 3) -> str:
    if explanations.empty or "symbol" not in explanations.columns:
        return ""
    data = explanations.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    data = data.loc[(data["symbol"] == symbol) & (data.get("module_key", "") == "watchlist")]
    if data.empty:
        return ""
    direction_text = "推高" if direction == "positive" else "压低"
    if "contribution_direction" in data.columns:
        data = data.loc[data["contribution_direction"].astype(str).str.contains(direction_text, na=False)]
    if data.empty:
        return ""
    if "contribution_strength" in data.columns:
        data = data.sort_values("contribution_strength", ascending=False)
    labels = []
    for _, row in data.head(limit).iterrows():
        label = str(row.get("feature_label", row.get("feature_name", "")) or "")
        contribution = _as_float(row.get("contribution"), 0.0)
        labels.append(f"{label}({contribution:+.4f})")
    return "；".join(labels)


def _history_stats(panel: pd.DataFrame, symbol: str, date_text: str) -> dict[str, float]:
    if panel.empty or "symbol" not in panel.columns:
        return {}
    data = panel.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    data = data.loc[data["symbol"] == symbol].copy()
    if data.empty:
        return {}
    data["date"] = pd.to_datetime(data["date"], errors="coerce", format="mixed")
    latest_date = pd.to_datetime(date_text, errors="coerce")
    if pd.notna(latest_date):
        data = data.loc[data["date"] <= latest_date]
    data = data.sort_values("date")
    if data.empty:
        return {}
    current = data.iloc[-1]
    prev20 = data.iloc[:-1].tail(20)
    high20 = _as_float(data.tail(20)["high"].max(), _as_float(current.get("close"), 0.0))
    low20 = _as_float(data.tail(20)["low"].min(), _as_float(current.get("close"), 0.0))
    close = _as_float(current.get("close"), 0.0)
    range_position = _clip((close - low20) / (high20 - low20), 0.0, 1.0) if high20 > low20 else 0.5
    turnover_20d = _as_float(prev20["turnover"].mean(), _as_float(current.get("turnover"), 0.0)) if not prev20.empty else 0.0
    amount_20d = _as_float(prev20["amount"].mean(), _as_float(current.get("amount"), 0.0)) if not prev20.empty else 0.0
    amount = _as_float(current.get("amount"), 0.0)
    return {
        "turnover_20d_avg": turnover_20d,
        "turnover_delta_vs_20d": _as_float(current.get("turnover"), 0.0) - turnover_20d,
        "amount_20d_avg_billion": amount_20d / 100_000_000,
        "amount_ratio_vs_20d": amount / amount_20d if amount_20d > 0 else 0.0,
        "amplitude": _as_float(current.get("amplitude"), 0.0),
        "range_position_20d": range_position,
    }


def _source_names(paths: list[Path]) -> str:
    return ";".join(path.name for path in paths if path.exists())


def build_watchlist_move_attribution(
    *,
    output_path: str | Path,
    watchlist_path: str | Path | None = None,
    stock_panel_path: str | Path | None = None,
    watchlist_profit_rank_path: str | Path | None = None,
    signal_explanations_path: str | Path | None = None,
    event_evidence_path: str | Path | None = None,
    policy_matrix_path: str | Path | None = None,
    market_volume_path: str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    output = Path(output_path)
    base_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)

    watchlist_path = Path(watchlist_path or base_dir / "watchlist_stock_focus.csv")
    stock_panel_path = Path(stock_panel_path or base_dir / "watchlist_stock_panel.csv")
    watchlist_profit_rank_path = Path(watchlist_profit_rank_path or base_dir / "watchlist_profit_rank.csv")
    signal_explanations_path = Path(signal_explanations_path or base_dir / "latest_signal_explanations.csv")
    event_evidence_path = Path(event_evidence_path or base_dir / "watchlist_event_evidence.csv")
    policy_matrix_path = Path(policy_matrix_path or base_dir / "policy_international_matrix.csv")
    market_volume_path = Path(market_volume_path or base_dir / "market_volume_signal.csv")

    watchlist = _latest_by_symbol(_read_csv(watchlist_path, dtype={"symbol": str}))
    panel = _read_csv(stock_panel_path, dtype={"symbol": str})
    rank = _latest_by_symbol(_read_csv(watchlist_profit_rank_path, dtype={"symbol": str}))
    explanations = _read_csv(signal_explanations_path, dtype={"symbol": str})
    event_evidence = _read_csv(event_evidence_path, dtype={"symbol": str})
    policy_matrix = _read_csv(policy_matrix_path)
    market_volume = _read_csv(market_volume_path)

    if watchlist.empty:
        result = pd.DataFrame(columns=OUTPUT_COLUMNS)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        return result

    rank_by_symbol = _indexed(rank)
    market_view = _market_volume_context(market_volume)
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source_files = _source_names(
        [
            watchlist_path,
            stock_panel_path,
            watchlist_profit_rank_path,
            signal_explanations_path,
            event_evidence_path,
            policy_matrix_path,
            market_volume_path,
        ]
    )

    rows: list[dict[str, object]] = []
    for _, row in watchlist.iterrows():
        symbol = _normalize_symbol(row.get("symbol"))
        date_text = str(row.get("date", ""))
        rank_row = rank_by_symbol.get(symbol, pd.Series(dtype=object))
        stats = _history_stats(panel, symbol, date_text)
        pct_change = _as_float(row.get("pct_change"), 0.0)
        move_label, direction = _move_label(pct_change)
        turnover = _as_float(row.get("turnover"), 0.0)
        amount_billion = _as_float(row.get("amount_billion"), 0.0)
        crowding_score = _as_float(rank_row.get("crowding_score"), 0.0)
        model_edge = _as_float(rank_row.get("model_edge"), 0.0)
        amount_ratio = _as_float(stats.get("amount_ratio_vs_20d"), 0.0)
        primary = _primary_driver(
            direction=direction,
            pct_change=pct_change,
            turnover=turnover,
            amount_ratio=amount_ratio,
            crowding_score=crowding_score,
            model_edge=model_edge,
            risk_level=row.get("risk_level"),
        )
        severity = _event_severity(pct_change, turnover, amount_billion, crowding_score)
        volume_view = _volume_price_view(
            pct_change,
            turnover,
            amount_ratio,
            _as_float(stats.get("amplitude"), 0.0),
        )
        crowding_view = _crowding_view(
            row.get("risk_level"),
            _as_float(row.get("return_60d"), 0.0),
            _as_float(row.get("distance_ma60"), 0.0),
            crowding_score,
        )
        model_view = _model_view(rank_row)
        sector_view = _sector_context(row, policy_matrix)
        event_count, event_titles, event_view, event_status = _event_context(event_evidence, symbol)
        positive = _top_factors(explanations, symbol, "positive")
        negative = _top_factors(explanations, symbol, "negative")
        attribution_summary = (
            f"{row.get('stock_name', symbol)}当日{move_label}({pct_change:+.2f}%)，"
            f"主因归类为{primary}；{volume_view}；{crowding_view}；{model_view}。"
        )

        if event_view and event_status == "ok":
            attribution_summary = attribution_summary.rstrip("?") + f"; recent events: {event_view}."

        rows.append(
            {
                "generated_at": generated,
                "date": date_text,
                "symbol": symbol,
                "stock_name": row.get("stock_name", symbol),
                "close": _as_float(row.get("close"), 0.0),
                "pct_change": pct_change,
                "move_label": move_label,
                "move_direction": direction,
                "primary_driver": primary,
                "event_severity": severity,
                "turnover": turnover,
                "turnover_20d_avg": round(_as_float(stats.get("turnover_20d_avg"), 0.0), 4),
                "turnover_delta_vs_20d": round(_as_float(stats.get("turnover_delta_vs_20d"), 0.0), 4),
                "amount_billion": amount_billion,
                "amount_20d_avg_billion": round(_as_float(stats.get("amount_20d_avg_billion"), 0.0), 4),
                "amount_ratio_vs_20d": round(amount_ratio, 4),
                "amplitude": _as_float(stats.get("amplitude"), 0.0),
                "range_position_20d": round(_as_float(stats.get("range_position_20d"), 0.0), 4),
                "return_5d": _as_float(row.get("return_5d"), 0.0),
                "return_20d": _as_float(row.get("return_20d"), 0.0),
                "return_60d": _as_float(row.get("return_60d"), 0.0),
                "distance_ma20": _as_float(row.get("distance_ma20"), 0.0),
                "distance_ma60": _as_float(row.get("distance_ma60"), 0.0),
                "volume_ratio_5_20": _as_float(row.get("volume_ratio_5_20"), 0.0),
                "risk_level": row.get("risk_level", ""),
                "technical_state": row.get("technical_state", ""),
                "rank": int(_as_float(rank_row.get("rank"), 0.0)),
                "risk_adjusted_score": _as_float(rank_row.get("risk_adjusted_score"), 0.0),
                "model_edge": model_edge,
                "position_cap": _as_float(rank_row.get("position_cap"), 0.0),
                "action_label": rank_row.get("action_label", ""),
                "volume_price_view": volume_view,
                "crowding_view": crowding_view,
                "model_view": model_view,
                "event_evidence_count": event_count,
                "top_event_titles": event_titles,
                "event_context": event_view,
                "sector_context": sector_view,
                "market_volume_context": market_view,
                "top_positive_factors": positive,
                "top_negative_factors": negative,
                "attribution_summary": attribution_summary,
                "event_data_status": "event evidence connected" if event_status == "ok" else event_view,
                "source_files": source_files,
                "note": "本表用于解释异动和复盘风险，不构成投资建议。",
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    severity_order = {"high": 0, "medium": 1, "low": 2}
    result["_severity_order"] = result["event_severity"].map(severity_order).fillna(3)
    result["_abs_move"] = result["pct_change"].abs()
    result = result.sort_values(["_severity_order", "_abs_move", "amount_billion"], ascending=[True, False, False])
    result = result.drop(columns=["_severity_order", "_abs_move"]).reset_index(drop=True)
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
