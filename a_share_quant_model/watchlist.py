from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


WATCHLIST_META = {
    "002415": {
        "stock_name": "海康威视",
        "sector_theme": "AI视觉、智能物联、公共安全数字化",
        "policy_theme": "人工智能+、数据要素、智能制造和安防数字化",
        "company_focus": "安防龙头，关注AI视觉和企业数字化需求修复。",
    },
    "000988": {
        "stock_name": "华工科技",
        "sector_theme": "光通信、激光制造、AI算力互联",
        "policy_theme": "新型信息基础设施、算力网络、国产高端制造",
        "company_focus": "光模块和激光装备弹性较高，关注AI算力链景气与估值拥挤。",
    },
    "300604": {
        "stock_name": "长川科技",
        "sector_theme": "半导体测试设备、先进封装、AI芯片设备",
        "policy_theme": "半导体国产替代、高端装备、新质生产力",
        "company_focus": "半导体测试设备龙头，业绩弹性强，关注订单兑现、估值消化和高位换手风险。",
    },
    "300223": {
        "stock_name": "北京君正",
        "sector_theme": "存储芯片、车规MCU、AIoT芯片",
        "policy_theme": "集成电路国产替代、智能汽车、端侧AI",
        "company_focus": "存储和车规芯片弹性较高，关注周期复苏、H股发行进展和短线资金兑现压力。",
    },
}


def _safe_pct(current: float, base: float) -> float:
    if base == 0 or pd.isna(base) or pd.isna(current):
        return np.nan
    return float(current / base - 1.0)


def _series_return(close: pd.Series, periods: int) -> float:
    if len(close) <= periods:
        return np.nan
    return _safe_pct(float(close.iloc[-1]), float(close.iloc[-1 - periods]))


def _latest_numeric(row: pd.Series, key: str) -> float:
    value = row.get(key, np.nan)
    return float(value) if pd.notna(value) else np.nan


def _risk_level(row: pd.Series) -> str:
    high_position = row.get("return_60d", np.nan) > 0.35 or row.get("distance_ma60", np.nan) > 0.28
    crowded = row.get("turnover", np.nan) >= 5.0 or row.get("amount_billion", np.nan) >= 80.0
    weak_trend = row.get("above_ma20") == "否" and row.get("above_ma60") == "否"
    volatile = row.get("volatility_20", np.nan) >= 0.04 or row.get("drawdown_60d", np.nan) <= -0.18

    if high_position and crowded:
        return "高位拥挤风险"
    if crowded or volatile:
        return "高波动风险"
    if weak_trend:
        return "趋势修复不足"
    return "正常观察"


def _technical_state(row: pd.Series) -> str:
    prob_up = row.get("prob_up", np.nan)
    threshold = row.get("threshold", 0.5)
    above_ma20 = row.get("above_ma20") == "是"
    above_ma60 = row.get("above_ma60") == "是"
    ret5 = row.get("return_5d", np.nan)

    if pd.notna(prob_up) and prob_up >= threshold and above_ma20 and ret5 >= 0:
        return "偏多关注"
    if pd.notna(prob_up) and prob_up >= threshold:
        return "反弹观察"
    if above_ma20 and above_ma60:
        return "趋势尚可但模型未确认"
    return "谨慎等待确认"


def _risk_note(row: pd.Series) -> str:
    notes = []
    if row.get("turnover", np.nan) >= 5.0:
        notes.append("换手率偏高，短线资金博弈强")
    if row.get("amount_billion", np.nan) >= 80.0:
        notes.append("成交额巨大，需防止情绪一致后的回撤")
    if row.get("return_60d", np.nan) > 0.35:
        notes.append("60日涨幅较大，高位追涨性价比下降")
    if row.get("distance_ma60", np.nan) > 0.28:
        notes.append("偏离60日均线较多，回撤弹性上升")
    if row.get("above_ma20") == "否":
        notes.append("尚未站稳20日均线")
    if row.get("drawdown_60d", np.nan) <= -0.18:
        notes.append("近60日回撤较深，波动管理优先")
    if not notes:
        notes.append("暂未触发明显高位或弱趋势警报")
    return "；".join(notes)


def _focus_view(row: pd.Series) -> str:
    symbol = str(row["symbol"])
    meta = WATCHLIST_META.get(symbol, {})
    base = meta.get("company_focus", "跟随模型和板块资金状态观察。")
    state = row.get("technical_state", "")
    risk = row.get("risk_level", "")
    return f"{base} 当前技术状态：{state}；风险标签：{risk}。"


def build_watchlist_focus(
    stock_panel: pd.DataFrame,
    predictions: pd.DataFrame | None = None,
    *,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Create the latest stock watchlist table with technical and risk context."""

    panel = stock_panel.copy()
    panel["date"] = pd.to_datetime(panel["date"])
    panel["symbol"] = panel["symbol"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)

    latest_predictions = None
    if predictions is not None and not predictions.empty:
        latest_predictions = predictions.copy()
        latest_predictions["date"] = pd.to_datetime(latest_predictions["date"])
        latest_predictions["symbol"] = latest_predictions["symbol"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(6)
        latest_predictions = latest_predictions.sort_values(["symbol", "date"]).groupby("symbol", as_index=False).tail(1)

    rows = []
    for symbol, group in panel.sort_values(["symbol", "date"]).groupby("symbol", sort=False):
        g = group.sort_values("date").reset_index(drop=True)
        close = g["close"].astype(float)
        volume = g["volume"].astype(float)
        latest = g.iloc[-1]
        meta = WATCHLIST_META.get(symbol, {})

        row = {
            "date": latest["date"].date().isoformat(),
            "symbol": symbol,
            "stock_name": latest.get("stock_name", meta.get("stock_name", symbol)),
            "close": _latest_numeric(latest, "close"),
            "pct_change": _latest_numeric(latest, "pct_change"),
            "turnover": _latest_numeric(latest, "turnover"),
            "amount_billion": _latest_numeric(latest, "amount") / 100_000_000.0,
            "return_3d": _series_return(close, 3),
            "return_5d": _series_return(close, 5),
            "return_20d": _series_return(close, 20),
            "return_60d": _series_return(close, 60),
            "ma5": float(close.rolling(5, min_periods=3).mean().iloc[-1]),
            "ma20": float(close.rolling(20, min_periods=10).mean().iloc[-1]),
            "ma60": float(close.rolling(60, min_periods=30).mean().iloc[-1]),
            "ma120": float(close.rolling(120, min_periods=60).mean().iloc[-1]),
            "volatility_20": float(close.pct_change().rolling(20, min_periods=10).std(ddof=0).iloc[-1]),
            "volume_ratio_5_20": float(
                volume.rolling(5, min_periods=3).mean().iloc[-1]
                / volume.rolling(20, min_periods=10).mean().iloc[-1]
            ),
            "drawdown_20d": _safe_pct(float(close.iloc[-1]), float(close.rolling(20, min_periods=10).max().iloc[-1])),
            "drawdown_60d": _safe_pct(float(close.iloc[-1]), float(close.rolling(60, min_periods=30).max().iloc[-1])),
            "sector_theme": meta.get("sector_theme", ""),
            "policy_theme": meta.get("policy_theme", ""),
        }
        row["above_ma20"] = "是" if row["close"] >= row["ma20"] else "否"
        row["above_ma60"] = "是" if row["close"] >= row["ma60"] else "否"
        row["distance_ma20"] = _safe_pct(row["close"], row["ma20"])
        row["distance_ma60"] = _safe_pct(row["close"], row["ma60"])
        rows.append(row)

    focus = pd.DataFrame(rows)
    if latest_predictions is not None:
        prediction_cols = ["symbol", "prob_up", "signal"]
        optional_cols = [
            "threshold",
            "raw_prob_up",
            "raw_threshold",
            "calibrated_prob_up",
            "calibrated_threshold",
            "calibration_delta",
            "calibration_method",
        ]
        prediction_cols.extend([col for col in optional_cols if col in latest_predictions.columns])
        focus = focus.merge(
            latest_predictions[prediction_cols],
            on="symbol",
            how="left",
        )
    if "threshold" not in focus.columns:
        focus["threshold"] = 0.5
    focus["signal_text"] = focus["signal"].map({1: "偏多", 0: "谨慎"}).fillna("未建模")
    focus["technical_state"] = focus.apply(_technical_state, axis=1)
    focus["risk_level"] = focus.apply(_risk_level, axis=1)
    focus["risk_note"] = focus.apply(_risk_note, axis=1)
    focus["focus_view"] = focus.apply(_focus_view, axis=1)

    ordered = [
        "date",
        "symbol",
        "stock_name",
        "close",
        "pct_change",
        "prob_up",
        "raw_prob_up",
        "calibrated_prob_up",
        "calibration_delta",
        "threshold",
        "signal_text",
        "technical_state",
        "risk_level",
        "turnover",
        "amount_billion",
        "return_3d",
        "return_5d",
        "return_20d",
        "return_60d",
        "ma20",
        "ma60",
        "above_ma20",
        "above_ma60",
        "distance_ma20",
        "distance_ma60",
        "drawdown_20d",
        "drawdown_60d",
        "volatility_20",
        "volume_ratio_5_20",
        "sector_theme",
        "policy_theme",
        "risk_note",
        "focus_view",
    ]
    focus = focus[[col for col in ordered if col in focus.columns]].sort_values("symbol").reset_index(drop=True)

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        focus.to_csv(output, index=False, encoding="utf-8-sig")

    return focus
