from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .features import build_feature_frame
from .pipeline import PerSymbolModelSelectorPipeline, PerSymbolTrendPipeline, TrendPipeline, load_pipeline


FEATURE_IMPORTANCE_COLUMNS = [
    "generated_at",
    "module_key",
    "module_name",
    "model_type",
    "selected_symbols",
    "feature_rank",
    "feature_name",
    "feature_label",
    "feature_group",
    "importance",
    "signed_sensitivity",
    "direction_if_feature_rises",
    "prob_at_mean",
    "prob_if_feature_plus_1sd",
    "prob_if_feature_minus_1sd",
    "native_importance",
    "method",
    "interpretation_note",
]


SIGNAL_EXPLANATION_COLUMNS = [
    "generated_at",
    "date",
    "module_key",
    "module_name",
    "model_type",
    "symbol",
    "entity_name",
    "close",
    "prob_up",
    "threshold",
    "signal_text",
    "final_decision",
    "feature_rank",
    "feature_name",
    "feature_label",
    "feature_group",
    "latest_feature_value",
    "standardized_value",
    "signed_sensitivity",
    "contribution",
    "contribution_direction",
    "contribution_strength",
    "explanation_note",
]


@dataclass(frozen=True)
class ModelExplainabilityArtifacts:
    feature_importance_path: Path
    signal_explanations_path: Path
    feature_importance: pd.DataFrame
    signal_explanations: pd.DataFrame


@dataclass(frozen=True)
class ModuleSpec:
    module_key: str
    module_name: str
    model_path: Path
    panel_path: Path
    latest_path: Path


def _clean_symbol(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = str(int(float(text)))
    return text


def _symbol_variants(value: object) -> set[str]:
    base = _clean_symbol(value)
    variants = {base} if base else set()
    if base.isdigit():
        variants.add(base.zfill(6))
        variants.add(str(int(base)))
    return variants


def _entity_name(row: pd.Series) -> str:
    for column in ("entity_name", "stock_name", "industry_name", "index_name", "name", "symbol"):
        value = row.get(column, "")
        if pd.notna(value) and str(value).strip():
            return str(value).strip()
    return ""


def _feature_group(feature_name: str) -> str:
    name = feature_name.lower()
    if name.startswith("ctx_"):
        return "国际联动"
    if "volume" in name or "vol_ratio" in name or "turnover" in name or "amount" in name:
        return "资金/量能"
    if "rsi" in name or "macd" in name or "ema" in name or "sma" in name or "ma" in name:
        return "技术趋势"
    if "std" in name or "volatility" in name or "atr" in name or "range" in name or "drawdown" in name:
        return "波动/风险"
    if "return" in name or "ret_" in name or "momentum" in name:
        return "收益/动量"
    if "break" in name or "position" in name or "gap" in name or "body" in name:
        return "形态/位置"
    if "breadth" in name or "cross_section" in name:
        return "市场宽度"
    return "其他"


def _ctx_label(feature_name: str) -> str | None:
    context_names = {
        "hsi": "恒生指数",
        "hscei": "恒生国企指数",
        "sox": "费城半导体指数",
        "global_risk_mean": "全球风险资产均值",
        "global_vol_mean": "全球波动均值",
        "global_risk_dispersion": "全球风险分化",
    }
    metric_names = {
        "return_1": "1日收益",
        "return_5": "5日收益",
        "return_20": "20日收益",
        "vol_20": "20日波动",
        "drawdown_20": "20日回撤",
    }
    if not feature_name.startswith("ctx_"):
        return None
    rest = feature_name[4:]
    for prefix, label in sorted(context_names.items(), key=lambda item: len(item[0]), reverse=True):
        if rest == prefix:
            return label
        if rest.startswith(prefix + "_"):
            metric = rest[len(prefix) + 1 :]
            return f"{label}{metric_names.get(metric, metric)}"
    return rest


def feature_label(feature_name: str) -> str:
    ctx = _ctx_label(feature_name)
    if ctx is not None:
        return ctx

    fixed = {
        "turnover": "换手率",
        "return_1": "1日收益",
        "log_return_1": "1日对数收益",
        "gap": "开盘跳空",
        "body": "K线实体",
        "intraday_range": "日内振幅",
        "close_position": "收盘位置",
        "volume_change_1": "1日量能变化",
        "atr_14": "14日真实波幅",
        "rsi_14": "14日RSI",
        "rsi_change_5": "5日RSI变化",
        "macd": "MACD",
        "macd_signal": "MACD信号线",
        "macd_hist": "MACD柱",
        "ema_fast_ratio": "短期EMA偏离",
        "ema_slow_ratio": "长期EMA偏离",
        "position_in_range_20": "20日区间位置",
        "position_in_range_60": "60日区间位置",
        "volatility_ratio_20_60": "20/60日波动比",
        "trend_strength_20_60": "20/60日趋势强度",
        "up_day_ratio_20": "20日上涨天数占比",
        "up_day_ratio_60": "60日上涨天数占比",
        "weekday_sin": "交易周周期因子",
        "weekday_cos": "交易周周期因子",
        "month_sin": "月份周期因子",
        "month_cos": "月份周期因子",
        "breadth_mean_return_1": "市场宽度1日平均收益",
        "breadth_mean_volume_change_1": "市场宽度1日量能变化",
        "breadth_cross_std_return_1": "市场宽度1日收益分化",
        "breadth_mean_momentum_5": "市场宽度5日动量",
        "breadth_mean_sma_ratio_20": "市场宽度20日均线偏离",
        "breadth_above_ma20_ratio": "站上20日均线比例",
        "breadth_above_ma60_ratio": "站上60日均线比例",
        "breadth_dispersion_5": "市场宽度5日分化",
        "breadth_trend_5": "市场宽度5日趋势",
        "breadth_volume_5": "市场宽度5日量能",
    }
    if feature_name in fixed:
        return fixed[feature_name]

    patterns = [
        (r"ret_mean_(\d+)", "{0}日平均收益"),
        (r"ret_std_(\d+)", "{0}日收益波动"),
        (r"ret_momentum_(\d+)", "{0}日动量"),
        (r"sma_ratio_(\d+)", "相对{0}日均线"),
        (r"vol_ratio_(\d+)", "{0}日量能比"),
        (r"high_break_(\d+)", "接近{0}日高点"),
        (r"low_break_(\d+)", "接近{0}日低点"),
        (r"breadth_return_mean_(\d+)", "市场宽度{0}日平均收益"),
        (r"breadth_positive_ratio_(\d+)", "市场宽度{0}日上涨占比"),
        (r"breadth_pos_ratio_(\d+)", "市场宽度{0}日上涨占比"),
    ]
    for pattern, template in patterns:
        match = re.fullmatch(pattern, feature_name)
        if match:
            return template.format(match.group(1))
    return feature_name


def _native_importance_vector(model: Any, n_features: int) -> np.ndarray | None:
    weights = getattr(model, "weights_", None)
    if weights is not None and len(weights) == n_features + 1:
        return np.asarray(weights[1:], dtype=float)

    estimator = getattr(model, "estimator_", None)
    native = getattr(estimator, "feature_importances_", None)
    if native is not None and len(native) == n_features:
        return np.asarray(native, dtype=float)

    logistic = getattr(model, "logistic_", None)
    hist_gb = getattr(model, "hist_gb_", None)
    logistic_weights = getattr(logistic, "weights_", None)
    hist_estimator = getattr(hist_gb, "estimator_", None)
    hist_native = getattr(hist_estimator, "feature_importances_", None)
    if logistic_weights is not None and len(logistic_weights) == n_features + 1:
        if hist_native is not None and len(hist_native) == n_features:
            weight = float(getattr(model, "hist_gb_weight_", 0.5))
            signed_hist = np.asarray(hist_native, dtype=float) * np.sign(logistic_weights[1:])
            return (1.0 - weight) * np.asarray(logistic_weights[1:], dtype=float) + weight * signed_hist
        return np.asarray(logistic_weights[1:], dtype=float)
    return None


def _predict_up_probability(model: Any, X: np.ndarray) -> np.ndarray:
    proba = model.predict_proba(np.asarray(X, dtype=float))
    if proba.ndim == 1:
        return np.asarray(proba, dtype=float)
    return np.asarray(proba[:, 1], dtype=float)


def _sensitivity_frame(pipeline: TrendPipeline) -> pd.DataFrame:
    feature_names = list(pipeline.feature_names)
    n_features = len(feature_names)
    if n_features == 0:
        return pd.DataFrame()

    base = np.zeros((1, n_features), dtype=float)
    plus = np.zeros((n_features, n_features), dtype=float)
    minus = np.zeros((n_features, n_features), dtype=float)
    plus[np.arange(n_features), np.arange(n_features)] = 1.0
    minus[np.arange(n_features), np.arange(n_features)] = -1.0

    base_prob = float(_predict_up_probability(pipeline.model, base)[0])
    plus_prob = _predict_up_probability(pipeline.model, plus)
    minus_prob = _predict_up_probability(pipeline.model, minus)
    signed_sensitivity = (plus_prob - minus_prob) / 2.0
    native = _native_importance_vector(pipeline.model, n_features)

    rows: list[dict[str, object]] = []
    for idx, feature_name in enumerate(feature_names):
        sensitivity = float(signed_sensitivity[idx])
        rows.append(
            {
                "feature_name": feature_name,
                "feature_label": feature_label(feature_name),
                "feature_group": _feature_group(feature_name),
                "importance": abs(sensitivity),
                "signed_sensitivity": sensitivity,
                "direction_if_feature_rises": "推高上涨概率" if sensitivity >= 0 else "压低上涨概率",
                "prob_at_mean": base_prob,
                "prob_if_feature_plus_1sd": float(plus_prob[idx]),
                "prob_if_feature_minus_1sd": float(minus_prob[idx]),
                "native_importance": float(native[idx]) if native is not None and np.isfinite(native[idx]) else np.nan,
                "method": "one_standard_deviation_probability_sensitivity",
                "interpretation_note": "在其他特征保持训练均值时，单个特征上下移动1个标准差后的概率敏感度；用于解释模型读数，不代表因果关系。",
            }
        )
    out = pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)
    out.insert(0, "feature_rank", np.arange(1, len(out) + 1))
    return out


def _feature_matrix(pipeline: TrendPipeline, panel: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    raw = pipeline._prepare_raw(panel)
    features = build_feature_frame(
        raw,
        horizon=pipeline.horizon,
        date_col=pipeline.date_col,
        symbol_col=pipeline.symbol_col,
        include_target=False,
    ).reset_index(drop=True)
    missing = [name for name in pipeline.feature_names if name not in features.columns]
    if missing:
        raise ValueError(f"Missing engineered features for explainability: {missing[:8]}")
    scaled = pipeline.scaler.transform(features[pipeline.feature_names].to_numpy(dtype=float))
    return features, scaled


def _decision_lookup(final_decisions: pd.DataFrame | None, module_key: str, symbol: object, entity_name: str) -> dict[str, object]:
    if final_decisions is None or final_decisions.empty:
        return {}
    module_frame = final_decisions.loc[final_decisions.get("module_key", "") == module_key].copy()
    if module_frame.empty:
        return {}
    variants = _symbol_variants(symbol)
    if variants and "symbol" in module_frame.columns:
        matched = module_frame.loc[module_frame["symbol"].map(_clean_symbol).isin(variants)]
        if not matched.empty:
            return matched.iloc[0].to_dict()
    if entity_name and "entity_name" in module_frame.columns:
        matched = module_frame.loc[module_frame["entity_name"].astype(str) == entity_name]
        if not matched.empty:
            return matched.iloc[0].to_dict()
    return {}


def _entity_feature_index(
    features: pd.DataFrame,
    *,
    date_col: str,
    symbol_col: str | None,
    symbol: object,
    entity_name: str,
) -> int | None:
    candidates = features
    variants = _symbol_variants(symbol)
    if symbol_col and symbol_col in features.columns and variants:
        candidates = features.loc[features[symbol_col].map(_clean_symbol).isin(variants)]
    if candidates.empty and entity_name:
        for column in ("stock_name", "industry_name", "index_name", "entity_name"):
            if column in features.columns:
                matched = features.loc[features[column].astype(str) == entity_name]
                if not matched.empty:
                    candidates = matched
                    break
    if candidates.empty:
        return None
    dates = pd.to_datetime(candidates[date_col], errors="coerce")
    if dates.notna().any():
        return int(candidates.loc[dates == dates.max()].index[-1])
    return int(candidates.index[-1])


def _contribution_note(label: str, standardized_value: float, contribution: float) -> str:
    if abs(contribution) < 0.001:
        return f"{label}当前接近训练均值或模型敏感度较低，对本次概率影响有限。"
    position = "高于" if standardized_value >= 0 else "低于"
    direction = "推高" if contribution >= 0 else "压低"
    return f"{label}当前{position}训练均值约 {abs(standardized_value):.2f} 个标准差，按模型敏感度{direction}本次上涨概率。"


def _append_feature_importance(
    rows: list[pd.DataFrame],
    *,
    generated_at: str,
    module_key: str,
    module_name: str,
    model_type: str,
    selected_symbols: str,
    pipeline: TrendPipeline,
) -> pd.DataFrame:
    importance = _sensitivity_frame(pipeline)
    if importance.empty:
        return importance
    importance.insert(0, "selected_symbols", selected_symbols)
    importance.insert(0, "model_type", model_type)
    importance.insert(0, "module_name", module_name)
    importance.insert(0, "module_key", module_key)
    importance.insert(0, "generated_at", generated_at)
    rows.append(importance[FEATURE_IMPORTANCE_COLUMNS])
    return importance


def _build_signal_explanations_for_trend(
    *,
    generated_at: str,
    module_key: str,
    module_name: str,
    model_type: str,
    pipeline: TrendPipeline,
    panel: pd.DataFrame,
    latest: pd.DataFrame,
    final_decisions: pd.DataFrame | None,
    top_features: int,
) -> pd.DataFrame:
    if latest.empty:
        return pd.DataFrame(columns=SIGNAL_EXPLANATION_COLUMNS)

    sensitivity = _sensitivity_frame(pipeline)
    if sensitivity.empty:
        return pd.DataFrame(columns=SIGNAL_EXPLANATION_COLUMNS)
    sensitivity_by_name = sensitivity.set_index("feature_name")
    features, scaled = _feature_matrix(pipeline, panel)
    rows: list[dict[str, object]] = []

    for _, entity in latest.iterrows():
        symbol = entity.get("symbol", "")
        name = _entity_name(entity)
        idx = _entity_feature_index(
            features,
            date_col=pipeline.date_col,
            symbol_col=pipeline.symbol_col,
            symbol=symbol,
            entity_name=name,
        )
        if idx is None:
            continue

        feature_row = features.loc[idx]
        scaled_values = scaled[idx]
        signed_sensitivities = sensitivity_by_name.loc[pipeline.feature_names, "signed_sensitivity"].to_numpy(dtype=float)
        contributions = scaled_values * signed_sensitivities
        ranked_idx = np.argsort(np.abs(contributions))[::-1][:top_features]
        decision = _decision_lookup(final_decisions, module_key, symbol, name)

        for rank, feature_idx in enumerate(ranked_idx, start=1):
            feature_name = pipeline.feature_names[int(feature_idx)]
            label = str(sensitivity_by_name.loc[feature_name, "feature_label"])
            contribution = float(contributions[int(feature_idx)])
            standardized_value = float(scaled_values[int(feature_idx)])
            rows.append(
                {
                    "generated_at": generated_at,
                    "date": str(feature_row.get(pipeline.date_col, entity.get("date", ""))),
                    "module_key": module_key,
                    "module_name": module_name,
                    "model_type": model_type,
                    "symbol": decision.get("symbol", symbol),
                    "entity_name": decision.get("entity_name", name),
                    "close": float(entity.get("close", feature_row.get("close", np.nan))) if pd.notna(entity.get("close", np.nan)) else np.nan,
                    "prob_up": float(entity.get("prob_up", np.nan)) if pd.notna(entity.get("prob_up", np.nan)) else np.nan,
                    "threshold": float(entity.get("threshold", np.nan)) if pd.notna(entity.get("threshold", np.nan)) else np.nan,
                    "signal_text": entity.get("signal_text", ""),
                    "final_decision": decision.get("final_decision", ""),
                    "feature_rank": rank,
                    "feature_name": feature_name,
                    "feature_label": label,
                    "feature_group": str(sensitivity_by_name.loc[feature_name, "feature_group"]),
                    "latest_feature_value": float(feature_row.get(feature_name, np.nan)) if pd.notna(feature_row.get(feature_name, np.nan)) else np.nan,
                    "standardized_value": standardized_value,
                    "signed_sensitivity": float(sensitivity_by_name.loc[feature_name, "signed_sensitivity"]),
                    "contribution": contribution,
                    "contribution_direction": "推高上涨概率" if contribution >= 0 else "压低上涨概率",
                    "contribution_strength": abs(contribution),
                    "explanation_note": _contribution_note(label, standardized_value, contribution),
                }
            )
    return pd.DataFrame(rows, columns=SIGNAL_EXPLANATION_COLUMNS)


def _explain_single_pipeline(
    *,
    generated_at: str,
    module_key: str,
    module_name: str,
    pipeline: TrendPipeline,
    panel: pd.DataFrame,
    latest: pd.DataFrame,
    final_decisions: pd.DataFrame | None,
    top_features: int,
    importance_rows: list[pd.DataFrame],
) -> pd.DataFrame:
    _append_feature_importance(
        importance_rows,
        generated_at=generated_at,
        module_key=module_key,
        module_name=module_name,
        model_type=pipeline.model_type,
        selected_symbols="ALL",
        pipeline=pipeline,
    )
    return _build_signal_explanations_for_trend(
        generated_at=generated_at,
        module_key=module_key,
        module_name=module_name,
        model_type=pipeline.model_type,
        pipeline=pipeline,
        panel=panel,
        latest=latest,
        final_decisions=final_decisions,
        top_features=top_features,
    )


def _explain_per_symbol_selector(
    *,
    generated_at: str,
    module_key: str,
    module_name: str,
    pipeline: PerSymbolModelSelectorPipeline,
    panel: pd.DataFrame,
    latest: pd.DataFrame,
    final_decisions: pd.DataFrame | None,
    top_features: int,
    importance_rows: list[pd.DataFrame],
) -> pd.DataFrame:
    signal_frames: list[pd.DataFrame] = []
    for model_type, model_pipeline in pipeline.model_pipelines.items():
        selected_symbols = sorted(symbol for symbol, selected in pipeline.model_by_symbol.items() if selected == model_type)
        _append_feature_importance(
            importance_rows,
            generated_at=generated_at,
            module_key=module_key,
            module_name=module_name,
            model_type=model_type,
            selected_symbols=",".join(selected_symbols),
            pipeline=model_pipeline,
        )

    for _, entity in latest.iterrows():
        symbol = entity.get("symbol", "")
        selected_model_type = None
        variants = _symbol_variants(symbol)
        for variant in variants:
            selected_model_type = pipeline.model_by_symbol.get(variant)
            if selected_model_type is not None:
                break
        if selected_model_type is None:
            continue
        model_pipeline = pipeline.model_pipelines.get(selected_model_type)
        if model_pipeline is None:
            continue
        entity_latest = pd.DataFrame([entity])
        signal_frames.append(
            _build_signal_explanations_for_trend(
                generated_at=generated_at,
                module_key=module_key,
                module_name=module_name,
                model_type=selected_model_type,
                pipeline=model_pipeline,
                panel=panel,
                latest=entity_latest,
                final_decisions=final_decisions,
                top_features=top_features,
            )
        )
    if not signal_frames:
        return pd.DataFrame(columns=SIGNAL_EXPLANATION_COLUMNS)
    return pd.concat(signal_frames, ignore_index=True)


def _explain_per_symbol_pipeline(
    *,
    generated_at: str,
    module_key: str,
    module_name: str,
    pipeline: PerSymbolTrendPipeline,
    panel: pd.DataFrame,
    latest: pd.DataFrame,
    final_decisions: pd.DataFrame | None,
    top_features: int,
    importance_rows: list[pd.DataFrame],
) -> pd.DataFrame:
    signal_frames: list[pd.DataFrame] = []
    for symbol, model_pipeline in pipeline.pipelines.items():
        _append_feature_importance(
            importance_rows,
            generated_at=generated_at,
            module_key=module_key,
            module_name=module_name,
            model_type=model_pipeline.model_type,
            selected_symbols=symbol,
            pipeline=model_pipeline,
        )
        variants = _symbol_variants(symbol)
        entity_latest = latest.loc[latest["symbol"].map(_clean_symbol).isin(variants)].copy() if "symbol" in latest.columns else latest
        if entity_latest.empty:
            continue
        panel_subset = panel.loc[panel[pipeline.symbol_col].map(_clean_symbol).isin(variants)].copy() if pipeline.symbol_col in panel.columns else panel
        signal_frames.append(
            _build_signal_explanations_for_trend(
                generated_at=generated_at,
                module_key=module_key,
                module_name=module_name,
                model_type=model_pipeline.model_type,
                pipeline=model_pipeline,
                panel=panel_subset,
                latest=entity_latest,
                final_decisions=final_decisions,
                top_features=top_features,
            )
        )
    if not signal_frames:
        return pd.DataFrame(columns=SIGNAL_EXPLANATION_COLUMNS)
    return pd.concat(signal_frames, ignore_index=True)


def _explain_module(
    *,
    generated_at: str,
    spec: ModuleSpec,
    final_decisions: pd.DataFrame | None,
    top_features: int,
    importance_rows: list[pd.DataFrame],
) -> pd.DataFrame:
    if not spec.model_path.exists() or not spec.panel_path.exists() or not spec.latest_path.exists():
        return pd.DataFrame(columns=SIGNAL_EXPLANATION_COLUMNS)

    pipeline = load_pipeline(spec.model_path)
    panel = pd.read_csv(spec.panel_path)
    latest = pd.read_csv(spec.latest_path)

    if isinstance(pipeline, PerSymbolModelSelectorPipeline):
        return _explain_per_symbol_selector(
            generated_at=generated_at,
            module_key=spec.module_key,
            module_name=spec.module_name,
            pipeline=pipeline,
            panel=panel,
            latest=latest,
            final_decisions=final_decisions,
            top_features=top_features,
            importance_rows=importance_rows,
        )
    if isinstance(pipeline, PerSymbolTrendPipeline):
        return _explain_per_symbol_pipeline(
            generated_at=generated_at,
            module_key=spec.module_key,
            module_name=spec.module_name,
            pipeline=pipeline,
            panel=panel,
            latest=latest,
            final_decisions=final_decisions,
            top_features=top_features,
            importance_rows=importance_rows,
        )
    return _explain_single_pipeline(
        generated_at=generated_at,
        module_key=spec.module_key,
        module_name=spec.module_name,
        pipeline=pipeline,
        panel=panel,
        latest=latest,
        final_decisions=final_decisions,
        top_features=top_features,
        importance_rows=importance_rows,
    )


def build_model_explainability(
    *,
    output_dir: str | Path,
    feature_importance_output_path: str | Path | None = None,
    signal_explanations_output_path: str | Path | None = None,
    final_decisions_path: str | Path | None = None,
    top_features: int = 8,
    generated_at: datetime | None = None,
) -> ModelExplainabilityArtifacts:
    """Build model-level and latest-signal explanations from fitted local pipelines.

    The explanation is a local approximation based on one-standard-deviation
    probability sensitivity. It is meant to make the model auditable; it is not
    a causal attribution of market movement.
    """

    base = Path(output_dir)
    feature_output = Path(feature_importance_output_path) if feature_importance_output_path else base / "model_feature_importance.csv"
    signal_output = Path(signal_explanations_output_path) if signal_explanations_output_path else base / "latest_signal_explanations.csv"
    stamp = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")

    final_decisions = None
    if final_decisions_path and Path(final_decisions_path).exists():
        final_decisions = pd.read_csv(final_decisions_path)

    specs = [
        ModuleSpec(
            "index",
            "宽基指数",
            base / "a_share_index_model.pkl",
            base / "a_share_index_panel.csv",
            base / "a_share_index_predictions_latest.csv",
        ),
        ModuleSpec(
            "industry",
            "行业趋势",
            base / "industry_model.pkl",
            base / "a_share_industry_panel.csv",
            base / "industry_predictions_latest.csv",
        ),
        ModuleSpec(
            "watchlist",
            "重点股票",
            base / "watchlist_stock_model.pkl",
            base / "watchlist_stock_panel.csv",
            base / "watchlist_stock_focus.csv",
        ),
    ]

    importance_rows: list[pd.DataFrame] = []
    signal_frames: list[pd.DataFrame] = []
    for spec in specs:
        signal_frames.append(
            _explain_module(
                generated_at=stamp,
                spec=spec,
                final_decisions=final_decisions,
                top_features=max(1, int(top_features)),
                importance_rows=importance_rows,
            )
        )

    feature_importance = (
        pd.concat(importance_rows, ignore_index=True)
        if importance_rows
        else pd.DataFrame(columns=FEATURE_IMPORTANCE_COLUMNS)
    )
    signal_explanations = (
        pd.concat(signal_frames, ignore_index=True)
        if signal_frames
        else pd.DataFrame(columns=SIGNAL_EXPLANATION_COLUMNS)
    )
    if not feature_importance.empty:
        feature_importance = feature_importance.sort_values(
            ["module_key", "model_type", "feature_rank"],
            ascending=[True, True, True],
        ).reset_index(drop=True)
    if not signal_explanations.empty:
        signal_explanations = signal_explanations.sort_values(
            ["module_key", "entity_name", "feature_rank"],
            ascending=[True, True, True],
        ).reset_index(drop=True)

    feature_output.parent.mkdir(parents=True, exist_ok=True)
    signal_output.parent.mkdir(parents=True, exist_ok=True)
    feature_importance.to_csv(feature_output, index=False, encoding="utf-8-sig")
    signal_explanations.to_csv(signal_output, index=False, encoding="utf-8-sig")

    return ModelExplainabilityArtifacts(
        feature_importance_path=feature_output,
        signal_explanations_path=signal_output,
        feature_importance=feature_importance,
        signal_explanations=signal_explanations,
    )
