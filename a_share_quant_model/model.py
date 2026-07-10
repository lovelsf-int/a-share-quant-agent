from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .backtest import classification_metrics


MODEL_TYPES = (
    "logistic",
    "hist_gb",
    "hist_gb_compact",
    "grad_boost",
    "rf_balanced",
    "extra_trees",
    "blend",
)


def _balanced_sample_weight(y: np.ndarray) -> np.ndarray | None:
    y = np.asarray(y, dtype=int).reshape(-1)
    pos = float((y == 1).sum())
    neg = float((y == 0).sum())
    if pos <= 0.0 or neg <= 0.0:
        return None
    pos_w = len(y) / (2.0 * pos)
    neg_w = len(y) / (2.0 * neg)
    return np.where(y == 1, pos_w, neg_w).astype(float)


@dataclass
class Standardizer:
    """Simple z-score scaler."""

    mean_: np.ndarray | None = field(default=None, init=False, repr=False)
    scale_: np.ndarray | None = field(default=None, init=False, repr=False)

    def fit(self, X: np.ndarray) -> "Standardizer":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0, ddof=0)
        self.scale_ = np.where(self.scale_ == 0.0, 1.0, self.scale_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Standardizer is not fitted")
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


@dataclass
class BinaryLogisticRegression:
    """A small logistic regression implementation with L2 regularization."""

    learning_rate: float = 0.05
    n_iter: int = 2000
    l2: float = 0.01
    tolerance: float = 1e-7
    class_weight: str | None = "balanced"
    random_state: int = 42
    weights_: np.ndarray | None = field(default=None, init=False, repr=False)
    loss_history_: list[float] = field(default_factory=list, init=False, repr=False)

    def _class_weights(self, y: np.ndarray) -> np.ndarray:
        if self.class_weight is None:
            return np.ones_like(y, dtype=float)
        if self.class_weight != "balanced":
            raise ValueError("Only class_weight=None or 'balanced' are supported")
        pos = float((y == 1).sum())
        neg = float((y == 0).sum())
        if pos == 0.0 or neg == 0.0:
            raise ValueError("Both classes must be present in the training target")
        pos_w = len(y) / (2.0 * pos)
        neg_w = len(y) / (2.0 * neg)
        return np.where(y == 1, pos_w, neg_w).astype(float)

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "BinaryLogisticRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")
        if not np.isin(y, [0.0, 1.0]).all():
            raise ValueError("y must contain only 0/1 values")

        n_samples, n_features = X.shape
        Xb = np.c_[np.ones(n_samples), X]
        self.weights_ = np.zeros(n_features + 1, dtype=float)

        weights = self._class_weights(y)
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=float).reshape(-1)
            if len(sample_weight) != n_samples:
                raise ValueError("sample_weight must match the number of rows in X")
            weights = weights * sample_weight

        norm = float(weights.sum())
        prev_loss = np.inf

        for _ in range(self.n_iter):
            logits = np.clip(Xb @ self.weights_, -35.0, 35.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            error = probs - y
            grad = (Xb.T @ (weights * error)) / norm
            grad[1:] += self.l2 * self.weights_[1:]
            self.weights_ -= self.learning_rate * grad

            loss = self._loss(Xb, y, weights, norm)
            self.loss_history_.append(loss)
            if abs(prev_loss - loss) < self.tolerance:
                break
            prev_loss = loss

        return self

    def _loss(self, Xb: np.ndarray, y: np.ndarray, weights: np.ndarray, norm: float) -> float:
        logits = np.clip(Xb @ self.weights_, -35.0, 35.0)
        log_loss = np.logaddexp(0.0, logits) - y * logits
        reg = 0.5 * self.l2 * float(np.sum(self.weights_[1:] ** 2))
        return float((weights * log_loss).sum() / norm + reg)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights_ is None:
            raise ValueError("Model is not fitted")
        X = np.asarray(X, dtype=float)
        Xb = np.c_[np.ones(len(X)), X]
        logits = np.clip(Xb @ self.weights_, -35.0, 35.0)
        prob = 1.0 / (1.0 + np.exp(-logits))
        return np.column_stack([1.0 - prob, prob])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


@dataclass
class SklearnClassifierModel:
    """Thin wrapper around optional scikit-learn classifiers."""

    kind: str = "hist_gb"
    random_state: int = 42
    estimator_: Any | None = field(default=None, init=False, repr=False)

    def _build(self) -> Any:
        if self.kind not in {"hist_gb", "hist_gb_compact", "grad_boost", "rf_balanced", "extra_trees"}:
            raise ValueError(f"Unsupported sklearn model kind: {self.kind}")
        try:
            from sklearn.ensemble import (
                ExtraTreesClassifier,
                GradientBoostingClassifier,
                HistGradientBoostingClassifier,
                RandomForestClassifier,
            )
        except ImportError as exc:  # pragma: no cover - dependency path
            raise ImportError("scikit-learn is required for sklearn-based model types.") from exc
        if self.kind == "grad_boost":
            return GradientBoostingClassifier(
                n_estimators=180,
                learning_rate=0.04,
                max_depth=2,
                subsample=0.9,
                random_state=self.random_state,
            )
        if self.kind == "rf_balanced":
            return RandomForestClassifier(
                n_estimators=320,
                max_depth=6,
                min_samples_split=32,
                min_samples_leaf=14,
                max_features="sqrt",
                bootstrap=True,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=self.random_state,
            )
        if self.kind == "extra_trees":
            return ExtraTreesClassifier(
                n_estimators=420,
                max_depth=8,
                min_samples_split=28,
                min_samples_leaf=12,
                max_features="sqrt",
                bootstrap=False,
                class_weight="balanced",
                n_jobs=-1,
                random_state=self.random_state,
            )
        presets = {
            "hist_gb": {
                "max_iter": 240,
                "learning_rate": 0.045,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 35,
                "l2_regularization": 0.10,
            },
            "hist_gb_compact": {
                "max_iter": 220,
                "learning_rate": 0.05,
                "max_leaf_nodes": 11,
                "min_samples_leaf": 45,
                "l2_regularization": 0.15,
            },
        }
        return HistGradientBoostingClassifier(
            early_stopping=True,
            validation_fraction=0.12,
            random_state=self.random_state,
            **presets[self.kind],
        )

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "SklearnClassifierModel":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int).reshape(-1)
        self.estimator_ = self._build()
        if sample_weight is None:
            sample_weight = _balanced_sample_weight(y)
        self.estimator_.fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.estimator_ is None:
            raise ValueError("Model is not fitted")
        return self.estimator_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


@dataclass
class BlendProbabilityModel:
    """Blend logistic regression and HistGradientBoosting probabilities."""

    random_state: int = 42
    validation_ratio: float = 0.2
    min_validation_rows: int = 160
    candidate_weights: tuple[float, ...] = tuple(np.round(np.linspace(0.0, 1.0, 11), 2))
    logistic_: BinaryLogisticRegression | None = field(default=None, init=False, repr=False)
    hist_gb_: SklearnClassifierModel | None = field(default=None, init=False, repr=False)
    hist_gb_weight_: float = field(default=0.5, init=False)
    component_scores_: list[dict[str, float]] = field(default_factory=list, init=False, repr=False)

    def _new_logistic(self) -> BinaryLogisticRegression:
        return BinaryLogisticRegression(random_state=self.random_state)

    def _new_hist_gb(self) -> SklearnClassifierModel:
        return SklearnClassifierModel(kind="hist_gb", random_state=self.random_state)

    def _select_weight(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None,
    ) -> float:
        n_rows = len(y)
        if n_rows < self.min_validation_rows:
            return 0.5

        split = max(1, int(n_rows * (1.0 - self.validation_ratio)))
        if split >= n_rows - 1:
            return 0.5

        X_fit = X[:split]
        y_fit = y[:split]
        X_val = X[split:]
        y_val = y[split:]
        if len(np.unique(y_fit)) < 2 or len(np.unique(y_val)) < 2:
            return 0.5

        sw_fit = sample_weight[:split] if sample_weight is not None else None

        logistic = self._new_logistic().fit(X_fit, y_fit, sample_weight=sw_fit)
        hist_gb = self._new_hist_gb().fit(X_fit, y_fit, sample_weight=sw_fit)
        logistic_prob = logistic.predict_proba(X_val)[:, 1]
        hist_gb_prob = hist_gb.predict_proba(X_val)[:, 1]

        best_weight = 0.5
        best_score = (-1.0, -np.inf, -1.0, -1.0)
        self.component_scores_ = []

        for weight in self.candidate_weights:
            prob = (1.0 - float(weight)) * logistic_prob + float(weight) * hist_gb_prob
            cls = classification_metrics(y_val, prob, threshold=0.5)
            score = (
                cls.auc if cls.auc is not None else -1.0,
                -cls.brier_score,
                cls.balanced_accuracy,
                cls.accuracy,
            )
            self.component_scores_.append(
                {
                    "hist_gb_weight": float(weight),
                    "auc": float(cls.auc) if cls.auc is not None else float("nan"),
                    "brier_score": float(cls.brier_score),
                    "balanced_accuracy": float(cls.balanced_accuracy),
                    "accuracy": float(cls.accuracy),
                }
            )
            if score > best_score:
                best_score = score
                best_weight = float(weight)

        return best_weight

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "BlendProbabilityModel":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array")
        if len(X) != len(y):
            raise ValueError("X and y must have the same length")

        if sample_weight is None:
            sample_weight = _balanced_sample_weight(y)
        elif sample_weight is not None:
            sample_weight = np.asarray(sample_weight, dtype=float).reshape(-1)
            if len(sample_weight) != len(y):
                raise ValueError("sample_weight must match the number of rows in X")

        self.hist_gb_weight_ = self._select_weight(X, y, sample_weight)
        self.logistic_ = self._new_logistic().fit(X, y, sample_weight=sample_weight)
        self.hist_gb_ = self._new_hist_gb().fit(X, y, sample_weight=sample_weight)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.logistic_ is None or self.hist_gb_ is None:
            raise ValueError("Model is not fitted")
        X = np.asarray(X, dtype=float)
        logistic_prob = self.logistic_.predict_proba(X)[:, 1]
        hist_gb_prob = self.hist_gb_.predict_proba(X)[:, 1]
        weight = float(self.hist_gb_weight_)
        prob = (1.0 - weight) * logistic_prob + weight * hist_gb_prob
        return np.column_stack([1.0 - prob, prob])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


def create_probability_model(model_type: str) -> Any:
    if model_type == "logistic":
        return BinaryLogisticRegression()
    if model_type == "hist_gb":
        return SklearnClassifierModel(kind="hist_gb")
    if model_type == "hist_gb_compact":
        return SklearnClassifierModel(kind="hist_gb_compact")
    if model_type == "grad_boost":
        return SklearnClassifierModel(kind="grad_boost")
    if model_type == "rf_balanced":
        return SklearnClassifierModel(kind="rf_balanced")
    if model_type == "extra_trees":
        return SklearnClassifierModel(kind="extra_trees")
    if model_type == "blend":
        return BlendProbabilityModel()
    raise ValueError("model_type must be one of: " + ", ".join(MODEL_TYPES))
