from __future__ import annotations

from pathlib import Path

import pandas as pd


def _as_float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _window_value(frame: pd.DataFrame, window: str, column: str) -> float:
    if frame.empty or "window" not in frame.columns or column not in frame.columns:
        return float("nan")
    rows = frame.loc[frame["window"] == window]
    if rows.empty:
        return float("nan")
    return _as_float(rows.iloc[0].get(column))


def _score_threshold(value: float, bands: list[tuple[float, int]], missing: int = 0) -> int:
    if pd.isna(value):
        return missing
    for threshold, score in bands:
        if value >= threshold:
            return score
    return bands[-1][1]


def _level(score: int) -> tuple[str, str]:
    if score >= 75:
        return "强", "normal"
    if score >= 60:
        return "可用", "selective"
    if score >= 45:
        return "观察", "cautious"
    return "降级", "reduce"


def _reason(parts: list[str]) -> str:
    return "；".join(parts) if parts else "暂无明显异常"


def build_model_health(
    *,
    validation_monitor: pd.DataFrame | None,
    live_scorecard: pd.DataFrame | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Build a model health gate from validation and live monitoring evidence."""

    monitor = validation_monitor.copy() if validation_monitor is not None else pd.DataFrame()
    live = live_scorecard.copy() if live_scorecard is not None else pd.DataFrame()
    rows: list[dict[str, object]] = []

    if monitor.empty:
        result = pd.DataFrame()
        if output_path is not None:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            result.to_csv(output_path, index=False, encoding="utf-8-sig")
        return result

    for (module_key, module_name, model_type), group in monitor.groupby(
        ["module_key", "module_name", "model_type"],
        sort=True,
    ):
        recent60_ba = _window_value(group, "recent_60d", "balanced_accuracy")
        recent20_ba = _window_value(group, "recent_20d", "balanced_accuracy")
        recent60_auc = _window_value(group, "recent_60d", "auc")
        recent20_auc = _window_value(group, "recent_20d", "auc")
        recent20_sharpe = _window_value(group, "recent_20d", "signal_sharpe")
        recent20_return = _window_value(group, "recent_20d", "signal_total_return")
        coverage20 = _window_value(group, "recent_20d", "coverage")
        samples20 = _window_value(group, "recent_20d", "samples")

        score = 50
        reasons: list[str] = []

        score += _score_threshold(recent60_ba, [(0.56, 18), (0.53, 12), (0.50, 4), (-1.0, -12)])
        score += _score_threshold(recent20_ba, [(0.55, 16), (0.52, 9), (0.50, 2), (-1.0, -16)])
        score += _score_threshold(recent60_auc, [(0.58, 10), (0.55, 7), (0.52, 3), (0.50, 0), (-1.0, -8)])
        score += _score_threshold(recent20_auc, [(0.58, 8), (0.54, 5), (0.51, 2), (0.50, 0), (-1.0, -6)])

        if pd.notna(recent20_sharpe):
            if recent20_sharpe > 1:
                score += 8
            elif recent20_sharpe > 0:
                score += 3
            else:
                score -= 8
                reasons.append("近20日验证Sharpe为负")

        if pd.notna(recent20_return) and recent20_return < 0:
            score -= 4
            reasons.append("近20日验证信号收益为负")

        if pd.notna(recent20_ba) and recent20_ba < 0.5:
            reasons.append("近20日平衡准确率低于随机基准")
        if pd.notna(recent60_ba) and recent60_ba >= 0.56:
            reasons.append("近60日平衡准确率较强")
        if pd.notna(recent20_auc) and recent20_auc >= 0.58:
            reasons.append("近20日AUC较强")
        if pd.notna(samples20) and samples20 < 40:
            score -= 3
            reasons.append("近20日验证样本偏少")
        if pd.notna(coverage20) and coverage20 < 0.05:
            score -= 5
            reasons.append("近20日信号覆盖率偏低")

        live_rows = live.loc[
            (live.get("module_key", pd.Series(dtype=object)) == module_key)
            & (live.get("window", pd.Series(dtype=object)) == "overall")
        ] if not live.empty else pd.DataFrame()
        live_settled = 0
        live_accuracy = float("nan")
        live_signal_hit_rate = float("nan")
        live_signal_return = float("nan")
        if not live_rows.empty:
            live_row = live_rows.iloc[0]
            live_settled = int(_as_float(live_row.get("settled_records"), 0.0))
            live_accuracy = _as_float(live_row.get("accuracy"))
            live_signal_hit_rate = _as_float(live_row.get("signal_hit_rate"))
            live_signal_return = _as_float(live_row.get("signal_total_return"))
            if live_settled >= 30:
                if pd.notna(live_accuracy) and live_accuracy < 0.48:
                    score -= 10
                    reasons.append("真实运行准确率偏低")
                if pd.notna(live_signal_hit_rate) and live_signal_hit_rate < 0.5:
                    score -= 8
                    reasons.append("真实运行信号命中率偏低")
                if pd.notna(live_signal_return) and live_signal_return < 0:
                    score -= 6
                    reasons.append("真实运行信号收益为负")
            elif live_settled > 0:
                reasons.append("真实运行样本仍偏少，仅作观察")

        score = max(0, min(100, int(round(score))))
        health_level, signal_permission = _level(score)
        rows.append(
            {
                "module_key": module_key,
                "module_name": module_name,
                "model_type": model_type,
                "health_score": score,
                "health_level": health_level,
                "signal_permission": signal_permission,
                "reason": _reason(reasons),
                "recent_60d_balanced_accuracy": recent60_ba,
                "recent_20d_balanced_accuracy": recent20_ba,
                "recent_60d_auc": recent60_auc,
                "recent_20d_auc": recent20_auc,
                "recent_20d_signal_sharpe": recent20_sharpe,
                "recent_20d_signal_total_return": recent20_return,
                "recent_20d_coverage": coverage20,
                "recent_20d_samples": samples20,
                "live_settled_records": live_settled,
                "live_accuracy": live_accuracy,
                "live_signal_hit_rate": live_signal_hit_rate,
                "live_signal_total_return": live_signal_return,
            }
        )

    result = pd.DataFrame(rows).sort_values(["health_score", "module_key"], ascending=[False, True]).reset_index(drop=True)
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False, encoding="utf-8-sig")
    return result
