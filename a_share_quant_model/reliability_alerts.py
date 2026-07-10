from __future__ import annotations

from pathlib import Path

import pandas as pd


def _as_float(value: object, default: float = float("nan")) -> float:
    try:
        return float(value) if pd.notna(value) else default
    except (TypeError, ValueError):
        return default


def _first_row(frame: pd.DataFrame, module_key: str) -> pd.Series | None:
    if frame.empty or "module_key" not in frame.columns:
        return None
    rows = frame.loc[frame["module_key"].astype(str) == str(module_key)]
    if rows.empty:
        return None
    return rows.iloc[0]


def _live_row(frame: pd.DataFrame, module_key: str, window: str = "overall") -> pd.Series | None:
    if frame.empty or "module_key" not in frame.columns or "window" not in frame.columns:
        return None
    rows = frame.loc[
        (frame["module_key"].astype(str) == str(module_key))
        & (frame["window"].astype(str) == window)
    ]
    if rows.empty:
        return None
    return rows.iloc[0]


def _alert_level(score: int) -> tuple[str, str]:
    if score >= 70:
        return "暂停", "暂停新增偏多信号，仅保留观察和风控复核。"
    if score >= 45:
        return "预警", "降级使用，等待更多实盘回填或下一轮验证确认。"
    if score >= 25:
        return "观察", "降低权重参考，优先小仓位或只做方向观察。"
    return "正常", "可正常参考，但仍需结合仓位、止损和市场环境。"


def _module_keys(*frames: pd.DataFrame) -> list[str]:
    keys: set[str] = set()
    for frame in frames:
        if frame is not None and not frame.empty and "module_key" in frame.columns:
            keys.update(frame["module_key"].dropna().astype(str).tolist())
    preferred = ["index", "industry", "watchlist"]
    return [key for key in preferred if key in keys] + sorted(keys.difference(preferred))


def build_reliability_alerts(
    *,
    model_health: pd.DataFrame | None,
    calibration_summary: pd.DataFrame | None = None,
    calibration_application: pd.DataFrame | None = None,
    live_scorecard: pd.DataFrame | None = None,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Create a transparent reliability alert table for live prediction use."""

    health = model_health.copy() if model_health is not None else pd.DataFrame()
    calibration = calibration_summary.copy() if calibration_summary is not None else pd.DataFrame()
    application = calibration_application.copy() if calibration_application is not None else pd.DataFrame()
    live = live_scorecard.copy() if live_scorecard is not None else pd.DataFrame()

    rows: list[dict[str, object]] = []
    for module_key in _module_keys(health, calibration, application, live):
        health_row = _first_row(health, module_key)
        cal_row = _first_row(calibration, module_key)
        app_row = _first_row(application, module_key)
        live_overall = _live_row(live, module_key, "overall")

        module_name = ""
        model_type = ""
        for row in (health_row, cal_row, app_row, live_overall):
            if row is not None:
                module_name = module_name or str(row.get("module_name", ""))
                model_type = model_type or str(row.get("model_type", ""))

        score = 0
        reasons: list[str] = []

        health_score = _as_float(health_row.get("health_score")) if health_row is not None else float("nan")
        health_level = str(health_row.get("health_level", "")) if health_row is not None else ""
        signal_permission = str(health_row.get("signal_permission", "")) if health_row is not None else ""
        recent20_ba = _as_float(health_row.get("recent_20d_balanced_accuracy")) if health_row is not None else float("nan")
        recent20_sharpe = _as_float(health_row.get("recent_20d_signal_sharpe")) if health_row is not None else float("nan")
        recent20_return = _as_float(health_row.get("recent_20d_signal_total_return")) if health_row is not None else float("nan")

        if pd.isna(health_score):
            score += 20
            reasons.append("缺少模型健康度")
        elif health_score < 45:
            score += 45
            reasons.append("模型健康度低于45")
        elif health_score < 60:
            score += 25
            reasons.append("模型健康度处于观察区")
        elif health_score < 75:
            score += 10
            reasons.append("模型健康度未达到强信号区")

        if signal_permission == "reduce":
            score += 35
            reasons.append("健康门禁要求降级")
        elif signal_permission == "cautious":
            score += 20
            reasons.append("健康门禁要求谨慎观察")
        elif signal_permission == "selective":
            score += 10
            reasons.append("健康门禁要求选择性参考")

        if pd.notna(recent20_ba) and recent20_ba < 0.50:
            score += 20
            reasons.append("近20日平衡准确率低于随机基准")
        if pd.notna(recent20_sharpe) and recent20_sharpe < 0:
            score += 10
            reasons.append("近20日验证Sharpe为负")
        if pd.notna(recent20_return) and recent20_return < 0:
            score += 8
            reasons.append("近20日验证信号收益为负")

        calibration_level = str(cal_row.get("calibration_level", "")) if cal_row is not None else ""
        ece = _as_float(cal_row.get("ece")) if cal_row is not None else float("nan")
        if calibration_level == "失准":
            score += 35
            reasons.append("概率校准等级为失准")
        elif calibration_level == "偏弱":
            score += 20
            reasons.append("概率校准等级偏弱")
        elif calibration_level == "样本不足":
            score += 15
            reasons.append("概率校准样本不足")
        elif calibration_level == "可用":
            score += 5
            reasons.append("概率校准仅为可用")
        if pd.notna(ece) and ece > 0.06:
            score += 20
            reasons.append("ECE超过0.06")
        elif pd.notna(ece) and ece > 0.04:
            score += 8
            reasons.append("ECE略高，需要观察")

        mean_abs_delta = _as_float(app_row.get("mean_abs_delta")) if app_row is not None else float("nan")
        max_abs_delta = _as_float(app_row.get("max_abs_delta")) if app_row is not None else float("nan")
        signal_changes = _as_float(app_row.get("signal_changes"), 0.0) if app_row is not None else 0.0
        if pd.notna(mean_abs_delta) and mean_abs_delta > 0.03:
            score += 8
            reasons.append("平均概率校准调整偏大")
        if pd.notna(max_abs_delta) and max_abs_delta > 0.12:
            score += 8
            reasons.append("局部概率校准调整较大")
        if signal_changes > 0:
            score += 5
            reasons.append("校准映射改变了部分信号")

        live_settled = int(_as_float(live_overall.get("settled_records"), 0.0)) if live_overall is not None else 0
        live_accuracy = _as_float(live_overall.get("accuracy")) if live_overall is not None else float("nan")
        live_signal_hit_rate = _as_float(live_overall.get("signal_hit_rate")) if live_overall is not None else float("nan")
        live_signal_return = _as_float(live_overall.get("signal_total_return")) if live_overall is not None else float("nan")
        pending_records = int(_as_float(live_overall.get("pending_records"), 0.0)) if live_overall is not None else 0

        if live_settled == 0:
            score += 12
            reasons.append("真实运行尚无已回填样本")
        elif live_settled < 10:
            score += 8
            reasons.append("真实运行已回填样本偏少")
        else:
            if pd.notna(live_accuracy) and live_accuracy < 0.48:
                score += 25
                reasons.append("真实运行准确率低于48%")
            if pd.notna(live_signal_hit_rate) and live_signal_hit_rate < 0.45:
                score += 20
                reasons.append("真实运行偏多信号命中率低于45%")
            if pd.notna(live_signal_return) and live_signal_return < 0:
                score += 15
                reasons.append("真实运行信号收益为负")

        if pending_records > live_settled and pending_records >= 10:
            score += 5
            reasons.append("待回填样本较多")

        score = int(max(0, min(100, round(score))))
        alert_level, action = _alert_level(score)
        rows.append(
            {
                "module_key": module_key,
                "module_name": module_name,
                "model_type": model_type,
                "alert_score": score,
                "alert_level": alert_level,
                "recommended_action": action,
                "evidence": "；".join(reasons) if reasons else "未触发明显预警",
                "health_score": health_score,
                "health_level": health_level,
                "signal_permission": signal_permission,
                "recent_20d_balanced_accuracy": recent20_ba,
                "recent_20d_signal_sharpe": recent20_sharpe,
                "recent_20d_signal_total_return": recent20_return,
                "calibration_level": calibration_level,
                "ece": ece,
                "mean_abs_delta": mean_abs_delta,
                "max_abs_delta": max_abs_delta,
                "live_settled_records": live_settled,
                "live_accuracy": live_accuracy,
                "live_signal_hit_rate": live_signal_hit_rate,
                "live_signal_total_return": live_signal_return,
                "pending_records": pending_records,
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(["alert_score", "module_key"], ascending=[False, True]).reset_index(drop=True)
    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output, index=False, encoding="utf-8-sig")
    return result
