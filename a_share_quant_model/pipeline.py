from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import ClassificationMetrics, StrategyMetrics, classification_metrics, strategy_metrics_from_frame
from .data import load_ohlcv_csv, normalize_ohlcv_frame, train_test_split_by_date
from .features import build_feature_frame, feature_columns
from .market_context import augment_with_market_context, build_market_context
from .model import Standardizer, create_probability_model
from .weights import recency_sample_weight


@dataclass
class TrainingResult:
    train_metrics: ClassificationMetrics
    test_metrics: ClassificationMetrics
    train_strategy: StrategyMetrics
    test_strategy: StrategyMetrics
    n_train: int
    n_test: int
    date_range: tuple[pd.Timestamp, pd.Timestamp]
    feature_names: list[str]
    top_positive_features: list[tuple[str, float]]
    top_negative_features: list[tuple[str, float]]


@dataclass
class TrendPipeline:
    """End-to-end A-share trend model."""

    horizon: int = 1
    date_col: str = "date"
    symbol_col: str | None = "symbol"
    test_ratio: float = 0.2
    decision_threshold: float = 0.5
    transaction_cost_bps: float = 2.0
    long_only: bool = True
    model_type: str = "logistic"
    use_market_context: bool = False
    recency_weight_halflife_days: float | None = None
    recency_weight_min: float = 0.05
    scaler: Standardizer = field(default_factory=Standardizer)
    model: Any | None = None
    feature_names: list[str] = field(default_factory=list)
    market_context_frame: pd.DataFrame | None = field(default=None, repr=False)
    trained_: bool = field(default=False, init=False)
    metadata_: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.model is None:
            self.model = create_probability_model(self.model_type)

    def _prepare_raw(self, frame: pd.DataFrame) -> pd.DataFrame:
        raw = normalize_ohlcv_frame(frame, date_col=self.date_col, symbol_col=self.symbol_col)
        if not self.use_market_context:
            return raw
        raw, self.market_context_frame = augment_with_market_context(
            raw,
            context=self.market_context_frame,
            date_col=self.date_col,
        )
        return raw

    def _sample_weight(self, frame: pd.DataFrame) -> np.ndarray | None:
        return recency_sample_weight(
            frame,
            date_col=self.date_col,
            half_life_days=self.recency_weight_halflife_days,
            min_weight=self.recency_weight_min,
        )

    def fit(self, frame: pd.DataFrame) -> TrainingResult:
        raw = self._prepare_raw(frame)
        features = build_feature_frame(
            raw,
            horizon=self.horizon,
            date_col=self.date_col,
            symbol_col=self.symbol_col,
        )

        self.feature_names = feature_columns(features)
        if not self.feature_names:
            raise ValueError("No numeric feature columns were generated")

        train_df, test_df = train_test_split_by_date(
            features,
            date_col=self.date_col,
            test_ratio=self.test_ratio,
            embargo=self.horizon,
        )
        # Missing sessions can make a symbol's label extend beyond the date gap.
        train_df = train_df.loc[
            train_df["target_end_date"] < test_df[self.date_col].min()
        ].copy()
        if train_df.empty:
            raise ValueError("No training labels end before the test period")

        X_train = train_df[self.feature_names].to_numpy(dtype=float)
        y_train = train_df["target"].to_numpy(dtype=int)
        X_test = test_df[self.feature_names].to_numpy(dtype=float)
        y_test = test_df["target"].to_numpy(dtype=int)

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        self.model.fit(X_train_scaled, y_train, sample_weight=self._sample_weight(train_df))
        train_prob = self.model.predict_proba(X_train_scaled)[:, 1]
        test_prob = self.model.predict_proba(X_test_scaled)[:, 1]

        train_cls = classification_metrics(y_train, train_prob, threshold=0.5)
        test_cls = classification_metrics(y_test, test_prob, threshold=0.5)

        train_strategy = strategy_metrics_from_frame(
            train_df,
            train_prob,
            date_col=self.date_col,
            symbol_col=self.symbol_col,
            threshold=self.decision_threshold,
            transaction_cost_bps=self.transaction_cost_bps,
            long_only=self.long_only,
        )
        test_strategy = strategy_metrics_from_frame(
            test_df,
            test_prob,
            date_col=self.date_col,
            symbol_col=self.symbol_col,
            threshold=self.decision_threshold,
            transaction_cost_bps=self.transaction_cost_bps,
            long_only=self.long_only,
        )

        top_positive: list[tuple[str, float]] = []
        top_negative: list[tuple[str, float]] = []
        weights = getattr(self.model, "weights_", None)
        if weights is not None:
            coefs = weights[1:]
            ranked = sorted(zip(self.feature_names, coefs), key=lambda item: abs(item[1]), reverse=True)
            top_positive = sorted(ranked, key=lambda item: item[1], reverse=True)[:8]
            top_negative = sorted(ranked, key=lambda item: item[1])[:8]

        self.trained_ = True
        self.metadata_ = {
            "horizon": self.horizon,
            "decision_threshold": self.decision_threshold,
            "transaction_cost_bps": self.transaction_cost_bps,
            "long_only": self.long_only,
            "model_type": self.model_type,
            "recency_weight_halflife_days": self.recency_weight_halflife_days,
            "recency_weight_min": self.recency_weight_min,
            "date_range": (
                pd.Timestamp(features[self.date_col].min()),
                pd.Timestamp(features[self.date_col].max()),
            ),
            "n_rows": int(len(features)),
        }

        return TrainingResult(
            train_metrics=train_cls,
            test_metrics=test_cls,
            train_strategy=train_strategy,
            test_strategy=test_strategy,
            n_train=int(len(train_df)),
            n_test=int(len(test_df)),
            date_range=self.metadata_["date_range"],
            feature_names=self.feature_names,
            top_positive_features=top_positive,
            top_negative_features=top_negative,
        )

    def _ensure_fitted(self) -> None:
        if not self.trained_:
            raise ValueError("Pipeline is not fitted")

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        self._ensure_fitted()
        raw = self._prepare_raw(frame)
        features = build_feature_frame(
            raw,
            horizon=self.horizon,
            date_col=self.date_col,
            symbol_col=self.symbol_col,
            include_target=False,
        )
        aligned = features[self.feature_names].to_numpy(dtype=float)
        scaled = self.scaler.transform(aligned)
        return self.model.predict_proba(scaled)[:, 1]

    def predict_frame(self, frame: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        self._ensure_fitted()
        raw = self._prepare_raw(frame)
        features = build_feature_frame(
            raw,
            horizon=self.horizon,
            date_col=self.date_col,
            symbol_col=self.symbol_col,
            include_target=False,
        )
        aligned = features[self.feature_names].to_numpy(dtype=float)
        scaled = self.scaler.transform(aligned)
        prob = self.model.predict_proba(scaled)[:, 1]
        base_cols = [self.date_col]
        if self.symbol_col and self.symbol_col in features.columns:
            base_cols.append(self.symbol_col)
        base_cols.append("close")
        for optional_col in ("future_return", "target"):
            if optional_col in features.columns:
                base_cols.append(optional_col)
        out = features[base_cols].copy()
        out["prob_up"] = prob
        cut = self.decision_threshold if threshold is None else threshold
        out["threshold"] = float(cut)
        out["signal"] = (out["prob_up"] >= cut).astype(int)
        return out

    def save(self, path: str | Path) -> None:
        self._ensure_fitted()
        payload = {
            "pipeline_mode": "single",
            "horizon": self.horizon,
            "date_col": self.date_col,
            "symbol_col": self.symbol_col,
            "test_ratio": self.test_ratio,
            "decision_threshold": self.decision_threshold,
            "transaction_cost_bps": self.transaction_cost_bps,
            "long_only": self.long_only,
            "scaler": self.scaler,
            "model": self.model,
            "model_type": self.model_type,
            "use_market_context": self.use_market_context,
            "recency_weight_halflife_days": self.recency_weight_halflife_days,
            "recency_weight_min": self.recency_weight_min,
            "feature_names": self.feature_names,
            "market_context_frame": self.market_context_frame,
            "metadata": self.metadata_,
        }
        with Path(path).open("wb") as handle:
            pickle.dump(payload, handle)

    def fit_final(self, frame: pd.DataFrame) -> "TrendPipeline":
        """Train the deployable model on every row with a known future label."""

        raw = self._prepare_raw(frame)
        features = build_feature_frame(
            raw,
            horizon=self.horizon,
            date_col=self.date_col,
            symbol_col=self.symbol_col,
            include_target=True,
        )
        self.feature_names = feature_columns(features)
        X = features[self.feature_names].to_numpy(dtype=float)
        y = features["target"].to_numpy(dtype=int)
        scaled = self.scaler.fit_transform(X)
        self.model.fit(scaled, y, sample_weight=self._sample_weight(features))
        self.trained_ = True
        self.metadata_ = {
            "horizon": self.horizon,
            "decision_threshold": self.decision_threshold,
            "transaction_cost_bps": self.transaction_cost_bps,
            "long_only": self.long_only,
            "model_type": self.model_type,
            "recency_weight_halflife_days": self.recency_weight_halflife_days,
            "recency_weight_min": self.recency_weight_min,
            "date_range": (
                pd.Timestamp(features[self.date_col].min()),
                pd.Timestamp(features[self.date_col].max()),
            ),
            "n_rows": int(len(features)),
            "fit_mode": "final_all_labeled_rows",
        }
        return self


@dataclass
class PerSymbolTrendPipeline:
    """Train and score one pipeline per symbol."""

    horizon: int = 1
    date_col: str = "date"
    symbol_col: str = "symbol"
    transaction_cost_bps: float = 2.0
    long_only: bool = True
    use_market_context: bool = False
    recency_weight_halflife_days: float | None = None
    recency_weight_min: float = 0.05
    model_by_symbol: dict[str, str] = field(default_factory=dict)
    threshold_by_symbol: dict[str, float] = field(default_factory=dict)
    pipelines: dict[str, TrendPipeline] = field(default_factory=dict)
    market_context_frame: pd.DataFrame | None = field(default=None, repr=False)
    trained_: bool = field(default=False, init=False)
    metadata_: dict[str, Any] = field(default_factory=dict, init=False)

    def _symbol_items(self, frame: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
        if self.symbol_col not in frame.columns:
            raise ValueError(f"Missing symbol column for per-symbol pipeline: {self.symbol_col}")
        return [(str(symbol), group.copy()) for symbol, group in frame.groupby(self.symbol_col, sort=True)]

    def fit_final(self, frame: pd.DataFrame) -> "PerSymbolTrendPipeline":
        raw = normalize_ohlcv_frame(frame, date_col=self.date_col, symbol_col=self.symbol_col)
        if self.use_market_context:
            raw_dates = pd.to_datetime(raw[self.date_col])
            self.market_context_frame = build_market_context(
                start_date=raw_dates.min(),
                end_date=raw_dates.max(),
            )
        self.pipelines = {}
        symbols_seen: list[str] = []
        for symbol, group in self._symbol_items(raw):
            model_type = self.model_by_symbol.get(symbol)
            if model_type is None:
                raise ValueError(f"Missing model selection for symbol {symbol}")
            threshold = float(self.threshold_by_symbol.get(symbol, 0.5))
            pipeline = TrendPipeline(
                horizon=self.horizon,
                date_col=self.date_col,
                symbol_col=self.symbol_col,
                decision_threshold=threshold,
                transaction_cost_bps=self.transaction_cost_bps,
                long_only=self.long_only,
                model_type=model_type,
                use_market_context=self.use_market_context,
                recency_weight_halflife_days=self.recency_weight_halflife_days,
                recency_weight_min=self.recency_weight_min,
                market_context_frame=self.market_context_frame,
            )
            pipeline.fit_final(group)
            self.pipelines[symbol] = pipeline
            symbols_seen.append(symbol)

        if not self.pipelines:
            raise ValueError("No symbol-specific pipelines were fitted")

        self.trained_ = True
        raw_dates = pd.to_datetime(raw[self.date_col])
        self.metadata_ = {
            "pipeline_mode": "per_symbol",
            "horizon": self.horizon,
            "transaction_cost_bps": self.transaction_cost_bps,
            "long_only": self.long_only,
            "use_market_context": self.use_market_context,
            "recency_weight_halflife_days": self.recency_weight_halflife_days,
            "recency_weight_min": self.recency_weight_min,
            "symbol_count": len(self.pipelines),
            "symbols": symbols_seen,
            "model_by_symbol": dict(self.model_by_symbol),
            "threshold_by_symbol": {key: float(value) for key, value in self.threshold_by_symbol.items()},
            "date_range": (
                pd.Timestamp(raw_dates.min()),
                pd.Timestamp(raw_dates.max()),
            ),
            "n_rows": int(len(raw)),
            "fit_mode": "final_all_labeled_rows",
        }
        return self

    def _ensure_fitted(self) -> None:
        if not self.trained_ or not self.pipelines:
            raise ValueError("PerSymbolTrendPipeline is not fitted")

    def predict_frame(self, frame: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        self._ensure_fitted()
        raw = normalize_ohlcv_frame(frame, date_col=self.date_col, symbol_col=self.symbol_col)
        prediction_frames: list[pd.DataFrame] = []
        for symbol, group in self._symbol_items(raw):
            pipeline = self.pipelines.get(symbol)
            if pipeline is None:
                raise ValueError(f"No fitted pipeline found for symbol {symbol}")
            pred = pipeline.predict_frame(group, threshold=threshold)
            pred[self.symbol_col] = pred[self.symbol_col].astype(str)
            pred["selected_model"] = pipeline.model_type
            prediction_frames.append(pred)
        out = pd.concat(prediction_frames, ignore_index=True)
        return out.sort_values([self.date_col, self.symbol_col]).reset_index(drop=True)

    def save(self, path: str | Path) -> None:
        self._ensure_fitted()
        payload = {
            "pipeline_mode": "per_symbol",
            "horizon": self.horizon,
            "date_col": self.date_col,
            "symbol_col": self.symbol_col,
            "transaction_cost_bps": self.transaction_cost_bps,
            "long_only": self.long_only,
            "use_market_context": self.use_market_context,
            "recency_weight_halflife_days": self.recency_weight_halflife_days,
            "recency_weight_min": self.recency_weight_min,
            "model_by_symbol": dict(self.model_by_symbol),
            "threshold_by_symbol": {key: float(value) for key, value in self.threshold_by_symbol.items()},
            "pipelines": self.pipelines,
            "market_context_frame": self.market_context_frame,
            "metadata": self.metadata_,
        }
        with Path(path).open("wb") as handle:
            pickle.dump(payload, handle)


@dataclass
class PerSymbolModelSelectorPipeline:
    """Train one pooled pipeline per model family, then dispatch by symbol."""

    horizon: int = 1
    date_col: str = "date"
    symbol_col: str = "symbol"
    transaction_cost_bps: float = 2.0
    long_only: bool = True
    use_market_context: bool = False
    recency_weight_halflife_days: float | None = None
    recency_weight_min: float = 0.05
    model_by_symbol: dict[str, str] = field(default_factory=dict)
    threshold_by_symbol: dict[str, float] = field(default_factory=dict)
    model_pipelines: dict[str, TrendPipeline] = field(default_factory=dict)
    market_context_frame: pd.DataFrame | None = field(default=None, repr=False)
    trained_: bool = field(default=False, init=False)
    metadata_: dict[str, Any] = field(default_factory=dict, init=False)

    def fit_final(self, frame: pd.DataFrame) -> "PerSymbolModelSelectorPipeline":
        raw = normalize_ohlcv_frame(frame, date_col=self.date_col, symbol_col=self.symbol_col)
        raw[self.symbol_col] = raw[self.symbol_col].astype(str)

        symbols = sorted(raw[self.symbol_col].dropna().unique().tolist())
        missing = [symbol for symbol in symbols if symbol not in self.model_by_symbol]
        if missing:
            raise ValueError(f"Missing selected model for symbols: {', '.join(missing)}")

        if self.use_market_context:
            raw_dates = pd.to_datetime(raw[self.date_col])
            self.market_context_frame = build_market_context(
                start_date=raw_dates.min(),
                end_date=raw_dates.max(),
            )

        self.model_pipelines = {}
        used_model_types = sorted({self.model_by_symbol[symbol] for symbol in symbols})
        for model_type in used_model_types:
            pipeline = TrendPipeline(
                horizon=self.horizon,
                date_col=self.date_col,
                symbol_col=self.symbol_col,
                decision_threshold=0.5,
                transaction_cost_bps=self.transaction_cost_bps,
                long_only=self.long_only,
                model_type=model_type,
                use_market_context=self.use_market_context,
                recency_weight_halflife_days=self.recency_weight_halflife_days,
                recency_weight_min=self.recency_weight_min,
                market_context_frame=self.market_context_frame,
            )
            pipeline.fit_final(raw)
            self.model_pipelines[model_type] = pipeline

        self.trained_ = True
        self.metadata_ = {
            "pipeline_mode": "per_symbol_selector",
            "horizon": self.horizon,
            "transaction_cost_bps": self.transaction_cost_bps,
            "long_only": self.long_only,
            "use_market_context": self.use_market_context,
            "recency_weight_halflife_days": self.recency_weight_halflife_days,
            "recency_weight_min": self.recency_weight_min,
            "symbol_count": len(symbols),
            "symbols": symbols,
            "model_by_symbol": dict(self.model_by_symbol),
            "threshold_by_symbol": {key: float(value) for key, value in self.threshold_by_symbol.items()},
            "model_types": used_model_types,
            "date_range": (
                pd.Timestamp(pd.to_datetime(raw[self.date_col]).min()),
                pd.Timestamp(pd.to_datetime(raw[self.date_col]).max()),
            ),
            "n_rows": int(len(raw)),
            "fit_mode": "full_panel_model_selector",
        }
        return self

    def _ensure_fitted(self) -> None:
        if not self.trained_ or not self.model_pipelines:
            raise ValueError("PerSymbolModelSelectorPipeline is not fitted")

    def predict_frame(self, frame: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
        self._ensure_fitted()
        raw = normalize_ohlcv_frame(frame, date_col=self.date_col, symbol_col=self.symbol_col)
        raw[self.symbol_col] = raw[self.symbol_col].astype(str)

        prediction_by_model: dict[str, pd.DataFrame] = {}
        for model_type, pipeline in self.model_pipelines.items():
            prediction_by_model[model_type] = pipeline.predict_frame(raw, threshold=0.5)

        selected_frames: list[pd.DataFrame] = []
        for symbol, model_type in self.model_by_symbol.items():
            pred = prediction_by_model.get(model_type)
            if pred is None:
                raise ValueError(f"Missing pooled pipeline predictions for model {model_type}")
            symbol_pred = pred.loc[pred[self.symbol_col].astype(str) == str(symbol)].copy()
            if symbol_pred.empty:
                continue
            symbol_pred["selected_model"] = model_type
            symbol_threshold = float(threshold) if threshold is not None else float(self.threshold_by_symbol.get(str(symbol), 0.5))
            symbol_pred["threshold"] = symbol_threshold
            symbol_pred["signal"] = (symbol_pred["prob_up"] >= symbol_threshold).astype(int)
            selected_frames.append(symbol_pred)

        if not selected_frames:
            raise ValueError("No predictions were produced for the configured symbol selection")

        out = pd.concat(selected_frames, ignore_index=True)
        return out.sort_values([self.date_col, self.symbol_col]).reset_index(drop=True)

    def save(self, path: str | Path) -> None:
        self._ensure_fitted()
        payload = {
            "pipeline_mode": "per_symbol_selector",
            "horizon": self.horizon,
            "date_col": self.date_col,
            "symbol_col": self.symbol_col,
            "transaction_cost_bps": self.transaction_cost_bps,
            "long_only": self.long_only,
            "use_market_context": self.use_market_context,
            "recency_weight_halflife_days": self.recency_weight_halflife_days,
            "recency_weight_min": self.recency_weight_min,
            "model_by_symbol": dict(self.model_by_symbol),
            "threshold_by_symbol": {key: float(value) for key, value in self.threshold_by_symbol.items()},
            "model_pipelines": self.model_pipelines,
            "market_context_frame": self.market_context_frame,
            "metadata": self.metadata_,
        }
        with Path(path).open("wb") as handle:
            pickle.dump(payload, handle)


def load_pipeline(path: str | Path) -> TrendPipeline | PerSymbolTrendPipeline | PerSymbolModelSelectorPipeline:
    with Path(path).open("rb") as handle:
        payload = pickle.load(handle)
    if payload.get("pipeline_mode") == "per_symbol_selector":
        pipeline = PerSymbolModelSelectorPipeline(
            horizon=payload["horizon"],
            date_col=payload["date_col"],
            symbol_col=payload["symbol_col"],
            transaction_cost_bps=payload["transaction_cost_bps"],
            long_only=payload["long_only"],
            use_market_context=payload.get("use_market_context", False),
            recency_weight_halflife_days=payload.get("recency_weight_halflife_days"),
            recency_weight_min=payload.get("recency_weight_min", 0.05),
            model_by_symbol=payload["model_by_symbol"],
            threshold_by_symbol=payload["threshold_by_symbol"],
            model_pipelines=payload["model_pipelines"],
            market_context_frame=payload.get("market_context_frame"),
        )
        pipeline.metadata_ = payload["metadata"]
        pipeline.trained_ = True
        return pipeline
    if payload.get("pipeline_mode") == "per_symbol":
        pipeline = PerSymbolTrendPipeline(
            horizon=payload["horizon"],
            date_col=payload["date_col"],
            symbol_col=payload["symbol_col"],
            transaction_cost_bps=payload["transaction_cost_bps"],
            long_only=payload["long_only"],
            use_market_context=payload.get("use_market_context", False),
            recency_weight_halflife_days=payload.get("recency_weight_halflife_days"),
            recency_weight_min=payload.get("recency_weight_min", 0.05),
            model_by_symbol=payload["model_by_symbol"],
            threshold_by_symbol=payload["threshold_by_symbol"],
            pipelines=payload["pipelines"],
            market_context_frame=payload.get("market_context_frame"),
        )
        pipeline.metadata_ = payload["metadata"]
        pipeline.trained_ = True
        return pipeline
    pipeline = TrendPipeline(
        horizon=payload["horizon"],
        date_col=payload["date_col"],
        symbol_col=payload["symbol_col"],
        test_ratio=payload["test_ratio"],
        decision_threshold=payload["decision_threshold"],
        transaction_cost_bps=payload["transaction_cost_bps"],
        long_only=payload["long_only"],
        scaler=payload["scaler"],
        model=payload["model"],
        model_type=payload.get("model_type", "logistic"),
        use_market_context=payload.get("use_market_context", False),
        recency_weight_halflife_days=payload.get("recency_weight_halflife_days"),
        recency_weight_min=payload.get("recency_weight_min", 0.05),
        feature_names=payload["feature_names"],
        market_context_frame=payload.get("market_context_frame"),
    )
    pipeline.metadata_ = payload["metadata"]
    pipeline.trained_ = True
    return pipeline


def train_pipeline(
    frame: pd.DataFrame,
    *,
    horizon: int = 1,
    test_ratio: float = 0.2,
    decision_threshold: float = 0.5,
    transaction_cost_bps: float = 2.0,
    long_only: bool = True,
    model_type: str = "logistic",
    use_market_context: bool = False,
    market_context_frame: pd.DataFrame | None = None,
    recency_weight_halflife_days: float | None = None,
    recency_weight_min: float = 0.05,
) -> tuple[TrendPipeline, TrainingResult]:
    pipeline = TrendPipeline(
        horizon=horizon,
        test_ratio=test_ratio,
        decision_threshold=decision_threshold,
        transaction_cost_bps=transaction_cost_bps,
        long_only=long_only,
        model_type=model_type,
        use_market_context=use_market_context,
        market_context_frame=market_context_frame,
        recency_weight_halflife_days=recency_weight_halflife_days,
        recency_weight_min=recency_weight_min,
    )
    result = pipeline.fit(frame)
    return pipeline, result
