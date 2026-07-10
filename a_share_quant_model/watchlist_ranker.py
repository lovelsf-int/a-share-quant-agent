from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Iterable

import pandas as pd


OUTPUT_COLUMNS = [
    "generated_at",
    "date",
    "rank",
    "symbol",
    "stock_name",
    "final_decision",
    "recommended_action",
    "position_cap",
    "prob_up",
    "threshold",
    "model_edge",
    "confidence_grade",
    "empirical_up_rate",
    "empirical_ci_low",
    "empirical_ci_high",
    "bin_samples",
    "empirical_ci_width",
    "current_vs_empirical_gap",
    "confidence_penalty",
    "confidence_note",
    "selected_model",
    "selected_threshold",
    "validation_balanced_accuracy",
    "validation_auc",
    "validation_sharpe",
    "validation_total_return",
    "validation_coverage",
    "technical_state",
    "risk_level",
    "turnover",
    "amount_billion",
    "return_5d",
    "return_20d",
    "return_60d",
    "distance_ma20",
    "distance_ma60",
    "volatility_20",
    "volume_ratio_5_20",
    "edge_score",
    "validation_score",
    "confidence_score",
    "technical_score",
    "live_score",
    "sector_confirmation_score",
    "sector_confirmation_label",
    "funding_alignment",
    "crowding_score",
    "execution_feedback_label",
    "execution_feedback_adjustment",
    "execution_feedback_note",
    "risk_adjusted_score",
    "rank_label",
    "action_label",
    "risk_flags",
    "score_reason",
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


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    return text in {"1", "true", "yes", "y"}


def _latest_by_symbol(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "symbol" not in frame.columns:
        return frame.copy()
    data = frame.copy()
    data["symbol"] = data["symbol"].map(_normalize_symbol)
    if "date" in data.columns:
        data["_sort_date"] = pd.to_datetime(data["date"], errors="coerce", format="mixed")
        data = data.sort_values(["symbol", "_sort_date"]).drop(columns=["_sort_date"])
    return data.drop_duplicates("symbol", keep="last")


def _filter_watchlist_decisions(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    data = frame.copy()
    if "module_key" in data.columns:
        data = data.loc[data["module_key"].astype(str).str.lower() == "watchlist"].copy()
    return _latest_by_symbol(data)


def _score_validation(row: pd.Series) -> float:
    balanced = _clip((_as_float(row.get("balanced_accuracy"), 0.5) - 0.48) / 0.12)
    auc = _clip((_as_float(row.get("auc"), 0.5) - 0.48) / 0.14)
    sharpe = _clip((_as_float(row.get("strategy_sharpe"), 0.0) + 0.5) / 2.5)
    total_return = _clip((_as_float(row.get("strategy_total_return"), 0.0) + 0.05) / 0.45)
    coverage = _clip(_as_float(row.get("strategy_coverage"), 0.0) / 0.70)
    return _clip(0.28 * balanced + 0.22 * auc + 0.22 * sharpe + 0.18 * total_return + 0.10 * coverage)


def _confidence_score(grade: object) -> float:
    text = str(grade or "")
    if "强" in text:
        return 1.0
    if "中" in text:
        return 0.7
    if "弱" in text:
        return 0.4
    return 0.55


def _confidence_evidence_penalty(row: pd.Series) -> tuple[float, str]:
    if row.empty:
        return 0.0, ""
    penalty = 0.0
    notes: list[str] = []

    samples = _as_float(row.get("bin_samples"), float("nan"))
    if pd.notna(samples):
        if samples < 50:
            penalty += 0.055
            notes.append(f"low same-bin samples {samples:.0f}")
        elif samples < 200:
            penalty += 0.025
            notes.append(f"thin same-bin samples {samples:.0f}")

    ci_width = _as_float(row.get("empirical_ci_width"), float("nan"))
    if pd.isna(ci_width):
        ci_low = _as_float(row.get("empirical_ci_low"), float("nan"))
        ci_high = _as_float(row.get("empirical_ci_high"), float("nan"))
        if pd.notna(ci_low) and pd.notna(ci_high):
            ci_width = ci_high - ci_low
    if pd.notna(ci_width):
        if ci_width > 0.30:
            penalty += 0.050
            notes.append(f"wide empirical CI {ci_width:.2f}")
        elif ci_width > 0.18:
            penalty += 0.030
            notes.append(f"empirical CI {ci_width:.2f}")
        elif ci_width > 0.12:
            penalty += 0.015
            notes.append(f"moderate empirical CI {ci_width:.2f}")

    gap = _as_float(row.get("current_vs_empirical_gap"), float("nan"))
    if pd.notna(gap):
        abs_gap = abs(gap)
        if abs_gap > 0.16:
            penalty += 0.040
            notes.append(f"large current-vs-empirical gap {gap:+.2f}")
        elif abs_gap > 0.08:
            penalty += 0.025
            notes.append(f"current-vs-empirical gap {gap:+.2f}")

    penalty = min(0.12, penalty)
    if penalty <= 0:
        return 0.0, "confidence evidence passed numeric guards"
    return penalty, "confidence evidence penalty: " + "; ".join(notes)


def _technical_score(state: object) -> float:
    text = str(state or "")
    if "偏多" in text:
        return 0.78
    if "趋势尚可" in text:
        return 0.56
    if "谨慎" in text or "未确认" in text:
        return 0.36
    if "走弱" in text or "跌破" in text:
        return 0.18
    return 0.50


def _live_score(live_scorecard: pd.DataFrame) -> float:
    if live_scorecard.empty:
        return 0.55
    data = live_scorecard.copy()
    if "module_key" in data.columns:
        data = data.loc[data["module_key"].astype(str).str.lower() == "watchlist"]
    if "window" in data.columns and (data["window"].astype(str) == "recent_60d").any():
        data = data.loc[data["window"].astype(str) == "recent_60d"]
    if data.empty:
        return 0.55
    row = data.iloc[0]
    accuracy = _clip((_as_float(row.get("accuracy"), 0.50) - 0.45) / 0.25)
    hit_rate = _clip((_as_float(row.get("signal_hit_rate"), 0.50) - 0.40) / 0.30)
    signal_return = _clip((_as_float(row.get("signal_total_return"), 0.0) + 0.02) / 0.12)
    sharpe = _clip((_as_float(row.get("signal_sharpe"), 0.0) + 1.0) / 6.0)
    return _clip(0.35 * accuracy + 0.30 * hit_rate + 0.20 * signal_return + 0.15 * sharpe)


def _crowding_score(row: pd.Series) -> tuple[float, list[str]]:
    flags: list[str] = []
    score = 0.0

    risk = str(row.get("risk_level", "") or "")
    if "高位" in risk or "拥挤" in risk:
        score += 0.34
        flags.append("高位拥挤")

    turnover = _as_float(row.get("turnover"), 0.0)
    if turnover >= 10:
        score += 0.16
        flags.append("换手率大于10%")
    elif turnover >= 6:
        score += 0.08
        flags.append("换手偏高")

    amount = _as_float(row.get("amount_billion"), 0.0)
    if amount >= 120:
        score += 0.16
        flags.append("成交额巨大")
    elif amount >= 80:
        score += 0.08
        flags.append("成交额偏大")

    return_60d = _as_float(row.get("return_60d"), 0.0)
    if return_60d >= 1.0:
        score += 0.24
        flags.append("60日涨幅翻倍附近")
    elif return_60d >= 0.35:
        score += 0.12
        flags.append("60日涨幅较大")

    distance_ma60 = _as_float(row.get("distance_ma60"), 0.0)
    if distance_ma60 >= 0.50:
        score += 0.22
        flags.append("大幅偏离60日线")
    elif distance_ma60 >= 0.28:
        score += 0.10
        flags.append("偏离60日线")

    volatility = _as_float(row.get("volatility_20"), 0.0)
    if volatility >= 0.06:
        score += 0.08
        flags.append("20日波动偏高")

    if not flags:
        flags.append("未触发明显拥挤惩罚")
    return _clip(score), flags


def _rank_label(score: float) -> str:
    if score >= 70:
        return "优先观察"
    if score >= 55:
        return "小仓观察"
    if score >= 40:
        return "等待确认"
    return "仅跟踪"


def _action_label(final_decision: object, position_cap: float, risk_level: object, score: float) -> str:
    decision_text = str(final_decision or "")
    risk_text = str(risk_level or "")
    if position_cap <= 0 or "暂停" in decision_text or "规避" in decision_text:
        return "只观察，不新增"
    if ("高位" in risk_text or "拥挤" in risk_text) and score < 55:
        return "高位小仓观察"
    if score >= 70 and position_cap > 0:
        return "优先观察，仍按仓位上限"
    if score >= 55:
        return "小仓观察"
    return "等待回撤或确认"


def _indexed(frame: pd.DataFrame) -> dict[str, pd.Series]:
    if frame.empty or "symbol" not in frame.columns:
        return {}
    data = _latest_by_symbol(frame)
    return {str(row["symbol"]): row for _, row in data.iterrows()}


def _source_names(paths: Iterable[Path]) -> str:
    return ";".join(path.name for path in paths if path.exists())


def _execution_feedback_score(row: pd.Series) -> tuple[str, float, str]:
    if row.empty:
        return "", 0.0, ""
    label = str(row.get("same_day_learning_label", "") or "")
    defense_broken = _as_bool(row.get("defense_broken_intraday"))
    same_day_return = _as_float(row.get("same_day_return"), 0.0)
    low_return = _as_float(row.get("intraday_low_return_from_reference"), 0.0)
    adjustment = 0.0
    notes: list[str] = []

    if label == "risk_control_validated":
        adjustment -= 0.06
        notes.append("execution risk-control validated")
        if defense_broken:
            adjustment -= 0.02
            notes.append("defense broken intraday")
        if same_day_return < 0:
            adjustment -= min(0.04, abs(same_day_return) * 0.75)
            notes.append(f"same-day return {same_day_return:.2%}")
        if low_return <= -0.03:
            adjustment -= min(0.03, abs(low_return) * 0.50)
            notes.append(f"intraday low {low_return:.2%}")
        adjustment = max(-0.14, adjustment)
    elif label == "same_day_risk_review":
        adjustment = -0.04
        notes.append("same-day risk review")
    elif label == "possible_missed_rebound":
        adjustment = 0.02
        notes.append("possible missed rebound; watch reclaim strength")
    elif label == "same_day_position_worked":
        adjustment = 0.03
        notes.append("same-day position signal worked")
    elif label:
        notes.append(f"execution label {label}")

    return label, adjustment, "; ".join(notes)


def build_watchlist_profit_rank(
    *,
    output_path: str | Path,
    watchlist_path: str | Path | None = None,
    final_decisions_path: str | Path | None = None,
    focus_playbook_path: str | Path | None = None,
    prediction_confidence_path: str | Path | None = None,
    watchlist_symbol_model_selection_path: str | Path | None = None,
    live_scorecard_path: str | Path | None = None,
    sector_confirmation_path: str | Path | None = None,
    watchlist_execution_intraday_review_path: str | Path | None = None,
    generated_at: str | None = None,
) -> pd.DataFrame:
    output = Path(output_path)
    base_dir = output.parent
    output.parent.mkdir(parents=True, exist_ok=True)

    watchlist_path = Path(watchlist_path or base_dir / "watchlist_stock_focus.csv")
    final_decisions_path = Path(final_decisions_path or base_dir / "final_signal_decisions.csv")
    focus_playbook_path = Path(focus_playbook_path or base_dir / "focus_stock_playbook.csv")
    prediction_confidence_path = Path(prediction_confidence_path or base_dir / "prediction_confidence_intervals.csv")
    watchlist_symbol_model_selection_path = Path(
        watchlist_symbol_model_selection_path or base_dir / "watchlist_symbol_model_selection.csv"
    )
    live_scorecard_path = Path(live_scorecard_path or base_dir / "live_prediction_scorecard.csv")
    sector_confirmation_path = Path(sector_confirmation_path or base_dir / "watchlist_sector_confirmation.csv")
    execution_intraday_review_path = (
        Path(watchlist_execution_intraday_review_path)
        if watchlist_execution_intraday_review_path is not None
        else None
    )

    watchlist = _latest_by_symbol(_read_csv(watchlist_path, dtype={"symbol": str}))
    final_decisions = _filter_watchlist_decisions(_read_csv(final_decisions_path, dtype={"symbol": str}))
    focus_playbook = _latest_by_symbol(_read_csv(focus_playbook_path, dtype={"symbol": str}))
    confidence = _filter_watchlist_decisions(_read_csv(prediction_confidence_path, dtype={"symbol": str}))
    selection = _latest_by_symbol(_read_csv(watchlist_symbol_model_selection_path, dtype={"symbol": str}))
    live_scorecard = _read_csv(live_scorecard_path)
    sector_confirmation = _latest_by_symbol(_read_csv(sector_confirmation_path, dtype={"symbol": str}))
    execution_intraday_review = _latest_by_symbol(_read_csv(execution_intraday_review_path, dtype={"symbol": str}))

    if watchlist.empty:
        result = pd.DataFrame(columns=OUTPUT_COLUMNS)
        result.to_csv(output, index=False, encoding="utf-8-sig")
        return result

    final_by_symbol = _indexed(final_decisions)
    playbook_by_symbol = _indexed(focus_playbook)
    confidence_by_symbol = _indexed(confidence)
    selection_by_symbol = _indexed(selection)
    sector_by_symbol = _indexed(sector_confirmation)
    execution_by_symbol = _indexed(execution_intraday_review)
    live = _live_score(live_scorecard)
    generated = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    source_files = _source_names(
        [
            watchlist_path,
            final_decisions_path,
            focus_playbook_path,
            prediction_confidence_path,
            watchlist_symbol_model_selection_path,
            live_scorecard_path,
            sector_confirmation_path,
            *([execution_intraday_review_path] if execution_intraday_review_path is not None else []),
        ]
    )

    rows: list[dict[str, object]] = []
    for _, watch_row in watchlist.iterrows():
        symbol = _normalize_symbol(watch_row.get("symbol"))
        final_row = final_by_symbol.get(symbol, pd.Series(dtype=object))
        playbook_row = playbook_by_symbol.get(symbol, pd.Series(dtype=object))
        confidence_row = confidence_by_symbol.get(symbol, pd.Series(dtype=object))
        selection_row = selection_by_symbol.get(symbol, pd.Series(dtype=object))
        sector_row = sector_by_symbol.get(symbol, pd.Series(dtype=object))
        execution_row = execution_by_symbol.get(symbol, pd.Series(dtype=object))

        stock_name = (
            watch_row.get("stock_name")
            or final_row.get("entity_name")
            or playbook_row.get("stock_name")
            or selection_row.get("stock_name")
            or symbol
        )
        prob_up = _as_float(final_row.get("prob_up", watch_row.get("prob_up")), _as_float(watch_row.get("prob_up"), 0.0))
        threshold = _as_float(
            final_row.get("threshold", watch_row.get("threshold")),
            _as_float(watch_row.get("threshold"), 0.5),
        )
        model_edge = _as_float(final_row.get("prob_edge"), prob_up - threshold)
        position_cap = _as_float(final_row.get("position_cap", playbook_row.get("position_cap")), 0.0)
        final_decision = final_row.get("final_decision", playbook_row.get("final_decision", ""))
        recommended_action = final_row.get("recommended_action", playbook_row.get("recommended_action", ""))
        confidence_grade = confidence_row.get("confidence_grade", playbook_row.get("confidence_grade", ""))
        technical_state = watch_row.get("technical_state", final_row.get("technical_state", ""))
        risk_level = watch_row.get("risk_level", final_row.get("risk_level", ""))

        edge_score = _clip((model_edge + 0.01) / 0.05)
        validation_score = _score_validation(selection_row)
        confidence_score = _confidence_score(confidence_grade)
        confidence_penalty, confidence_note = _confidence_evidence_penalty(confidence_row)
        empirical_ci_low = _as_float(confidence_row.get("empirical_ci_low"), _as_float(playbook_row.get("empirical_ci_low"), 0.0))
        empirical_ci_high = _as_float(confidence_row.get("empirical_ci_high"), _as_float(playbook_row.get("empirical_ci_high"), 0.0))
        empirical_ci_width = _as_float(confidence_row.get("empirical_ci_width"), float("nan"))
        if pd.isna(empirical_ci_width) and empirical_ci_high and empirical_ci_low:
            empirical_ci_width = empirical_ci_high - empirical_ci_low
        current_vs_empirical_gap = _as_float(confidence_row.get("current_vs_empirical_gap"), float("nan"))
        technical_score = _technical_score(technical_state)
        sector_confirmation_score = _clip(_as_float(sector_row.get("confirmation_score"), 0.50))
        sector_confirmation_label = sector_row.get("confirmation_label", "")
        funding_alignment = sector_row.get("funding_alignment", "")
        crowding, risk_flags = _crowding_score(watch_row)
        execution_label, execution_adjustment, execution_note = _execution_feedback_score(execution_row)
        raw_score = (
            0.28 * edge_score
            + 0.18 * validation_score
            + 0.14 * confidence_score
            + 0.12 * technical_score
            + 0.18 * live
            + 0.10 * sector_confirmation_score
            - 0.34 * crowding
            - confidence_penalty
            + execution_adjustment
        )
        risk_adjusted_score = round(100.0 * _clip(raw_score), 2)
        label = _rank_label(risk_adjusted_score)
        action = _action_label(final_decision, position_cap, risk_level, risk_adjusted_score)
        score_reason = (
            f"模型边际{model_edge:.4f}，验证分{validation_score:.2f}，"
            f"置信分{confidence_score:.2f}，技术分{technical_score:.2f}，"
            f"live {live:.2f}, sector {sector_confirmation_score:.2f}, crowding {crowding:.2f}, "
            f"confidence evidence penalty {confidence_penalty:.2f}, execution {execution_adjustment:.2f}. "
            f"{confidence_note}"
        )

        rows.append(
            {
                "generated_at": generated,
                "date": watch_row.get("date", final_row.get("date", "")),
                "rank": 0,
                "symbol": symbol,
                "stock_name": stock_name,
                "final_decision": final_decision,
                "recommended_action": recommended_action,
                "position_cap": position_cap,
                "prob_up": prob_up,
                "threshold": threshold,
                "model_edge": model_edge,
                "confidence_grade": confidence_grade,
                "empirical_up_rate": _as_float(confidence_row.get("empirical_up_rate"), _as_float(playbook_row.get("empirical_up_rate"), 0.0)),
                "empirical_ci_low": empirical_ci_low,
                "empirical_ci_high": empirical_ci_high,
                "bin_samples": int(_as_float(confidence_row.get("bin_samples"), 0.0)),
                "empirical_ci_width": _as_float(empirical_ci_width, 0.0),
                "current_vs_empirical_gap": _as_float(current_vs_empirical_gap, 0.0),
                "confidence_penalty": round(confidence_penalty, 4),
                "confidence_note": confidence_note,
                "selected_model": selection_row.get("selected_model", ""),
                "selected_threshold": _as_float(selection_row.get("selected_threshold"), 0.0),
                "validation_balanced_accuracy": _as_float(selection_row.get("balanced_accuracy"), 0.0),
                "validation_auc": _as_float(selection_row.get("auc"), 0.0),
                "validation_sharpe": _as_float(selection_row.get("strategy_sharpe"), 0.0),
                "validation_total_return": _as_float(selection_row.get("strategy_total_return"), 0.0),
                "validation_coverage": _as_float(selection_row.get("strategy_coverage"), 0.0),
                "technical_state": technical_state,
                "risk_level": risk_level,
                "turnover": _as_float(watch_row.get("turnover"), 0.0),
                "amount_billion": _as_float(watch_row.get("amount_billion"), 0.0),
                "return_5d": _as_float(watch_row.get("return_5d"), 0.0),
                "return_20d": _as_float(watch_row.get("return_20d"), 0.0),
                "return_60d": _as_float(watch_row.get("return_60d"), 0.0),
                "distance_ma20": _as_float(watch_row.get("distance_ma20"), 0.0),
                "distance_ma60": _as_float(watch_row.get("distance_ma60"), 0.0),
                "volatility_20": _as_float(watch_row.get("volatility_20"), 0.0),
                "volume_ratio_5_20": _as_float(watch_row.get("volume_ratio_5_20"), 0.0),
                "edge_score": round(edge_score, 4),
                "validation_score": round(validation_score, 4),
                "confidence_score": round(confidence_score, 4),
                "technical_score": round(technical_score, 4),
                "live_score": round(live, 4),
                "sector_confirmation_score": round(sector_confirmation_score, 4),
                "sector_confirmation_label": sector_confirmation_label,
                "funding_alignment": funding_alignment,
                "crowding_score": round(crowding, 4),
                "execution_feedback_label": execution_label,
                "execution_feedback_adjustment": round(execution_adjustment, 4),
                "execution_feedback_note": execution_note,
                "risk_adjusted_score": risk_adjusted_score,
                "rank_label": label,
                "action_label": action,
                "risk_flags": "；".join(risk_flags),
                "score_reason": score_reason,
                "source_files": source_files,
                "note": "本表用于量化复盘和风控比较，不构成投资建议。",
            }
        )

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    result = result.sort_values(
        ["risk_adjusted_score", "position_cap", "model_edge", "validation_score"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    result["rank"] = result.index + 1
    result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
