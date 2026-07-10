from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from .model_calibration import _calibration_level


METHOD_RAW = "raw_identity"
METHOD_ISOTONIC = "isotonic_blend_oos_capped"
METHOD_PLATT = "platt_logistic"
METHOD_TEMPERATURE = "temperature_scaling"
METHODS = (METHOD_RAW, METHOD_ISOTONIC, METHOD_PLATT, METHOD_TEMPERATURE)


@dataclass(frozen=True)
class ProbabilityCalibrationMethodComparisonArtifacts:
    path: Path
    frame: pd.DataFrame


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -30.0, 30.0)))


def _logit(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), 0.001, 0.999)
    return np.log(clipped / (1.0 - clipped))


def _log_loss(target: np.ndarray, prob: np.ndarray) -> float:
    clipped = np.clip(np.asarray(prob, dtype=float), 0.001, 0.999)
    y = np.asarray(target, dtype=float)
    return float(-(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)).mean())


def _auc(target: np.ndarray, prob: np.ndarray) -> float:
    y = np.asarray(target, dtype=int)
    if len(np.unique(y)) < 2:
        return float("nan")
    ranks = pd.Series(prob).rank(method="average").to_numpy(dtype=float)
    positives = y == 1
    pos = int(positives.sum())
    neg = int((~positives).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    return float((ranks[positives].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def _balanced_accuracy(target: np.ndarray, prob: np.ndarray) -> float:
    y = np.asarray(target, dtype=int)
    pred = (np.asarray(prob, dtype=float) >= 0.5).astype(int)
    positives = y == 1
    negatives = ~positives
    tp = int(((pred == 1) & positives).sum())
    tn = int(((pred == 0) & negatives).sum())
    fp = int(((pred == 1) & negatives).sum())
    fn = int(((pred == 0) & positives).sum())
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    if pd.notna(recall) and pd.notna(specificity):
        return float(0.5 * (recall + specificity))
    return float("nan")


def _ece_mce(prob: np.ndarray, target: np.ndarray, *, n_bins: int) -> tuple[float, float]:
    data = pd.DataFrame({"prob": prob, "target": target})
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    data["prob_bin"] = pd.cut(data["prob"], bins=bins, include_lowest=True, right=True)
    grouped = data.groupby("prob_bin", observed=False)
    weighted_gap = 0.0
    max_gap = 0.0
    total = float(len(data))
    for _, group in grouped:
        if group.empty:
            continue
        gap = abs(float(group["target"].mean()) - float(group["prob"].mean()))
        weighted_gap += gap * (len(group) / total)
        max_gap = max(max_gap, gap)
    return float(weighted_gap), float(max_gap)


def _clean_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    data = pd.read_csv(path, encoding="utf-8-sig")
    if "prob_up" not in data.columns or "target" not in data.columns:
        return pd.DataFrame()
    out = data.copy()
    out["prob_raw"] = pd.to_numeric(out["prob_up"], errors="coerce")
    out["target"] = pd.to_numeric(out["target"], errors="coerce")
    out = out.dropna(subset=["prob_raw", "target"])
    out = out.loc[(out["prob_raw"] >= 0.0) & (out["prob_raw"] <= 1.0)].copy()
    out["target"] = out["target"].astype(int)
    if "date" in out.columns:
        out["_date"] = pd.to_datetime(out["date"], errors="coerce")
    else:
        out["_date"] = pd.NaT
    out["_row_order"] = np.arange(len(out))
    sort_cols = ["_row_order"]
    if out["_date"].notna().any():
        sort_cols = ["_date", "_row_order"]
    return out.sort_values(sort_cols).reset_index(drop=True)


def _meta_folds(data: pd.DataFrame, *, n_splits: int, min_train_rows: int) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    if data.empty:
        return []
    if data["_date"].notna().any():
        dated = data.dropna(subset=["_date"]).copy()
        units = pd.Series(dated["_date"].drop_duplicates().sort_values().to_numpy())
        if len(units) >= 10:
            min_train_units = max(5, int(len(units) * 0.5))
            eval_units = units.iloc[min_train_units:].to_numpy()
            if len(eval_units) == 0:
                return []
            chunks = np.array_split(eval_units, min(n_splits, len(eval_units)))
            folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
            for chunk in chunks:
                if len(chunk) == 0:
                    continue
                start = pd.Timestamp(chunk[0])
                end = pd.Timestamp(chunk[-1])
                train = dated.loc[dated["_date"] < start].copy()
                test = dated.loc[(dated["_date"] >= start) & (dated["_date"] <= end)].copy()
                if not test.empty and len(train) >= max(20, min_train_rows // 5):
                    folds.append((train, test))
            if folds:
                return folds

    ordered = data.sort_values("_row_order").reset_index(drop=True)
    min_train = max(20, min(min_train_rows, int(len(ordered) * 0.6)))
    remaining = len(ordered) - min_train
    if remaining <= 0:
        return []
    test_indices = np.array_split(np.arange(min_train, len(ordered)), min(n_splits, remaining))
    folds = []
    for indices in test_indices:
        if len(indices) == 0:
            continue
        train = ordered.iloc[: int(indices[0])].copy()
        test = ordered.iloc[indices].copy()
        if not train.empty and not test.empty:
            folds.append((train, test))
    return folds


def _fit_predict(method: str, train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, str, str]:
    raw_test = test["prob_raw"].to_numpy(dtype=float)
    if method == METHOD_RAW:
        return raw_test, "applied", "raw out-of-sample probabilities used as the reference"

    train_prob = train["prob_raw"].to_numpy(dtype=float)
    train_target = train["target"].to_numpy(dtype=int)
    if len(train) < 50 or len(np.unique(train_target)) < 2 or len(np.unique(train_prob)) < 2:
        return raw_test, "fallback_raw", "insufficient calibration training diversity; raw probabilities retained"

    try:
        if method == METHOD_ISOTONIC:
            calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
            calibrator.fit(train_prob, train_target)
            mapped = np.asarray(calibrator.predict(raw_test), dtype=float)
            blended = 0.70 * mapped + 0.30 * raw_test
            delta = np.clip(blended - raw_test, -0.10, 0.10)
            return np.clip(raw_test + delta, 0.001, 0.999), "applied", "cross-fitted isotonic blend with 10pp local delta cap"

        if method == METHOD_PLATT:
            model = LogisticRegression(solver="lbfgs", max_iter=1000)
            model.fit(_logit(train_prob).reshape(-1, 1), train_target)
            pred = model.predict_proba(_logit(raw_test).reshape(-1, 1))[:, 1]
            return np.clip(pred, 0.001, 0.999), "applied", "cross-fitted Platt logistic calibration on probability logits"

        if method == METHOD_TEMPERATURE:
            logits = _logit(train_prob)
            grid = np.linspace(0.5, 3.0, 51)
            losses = [_log_loss(train_target, _sigmoid(logits / temp)) for temp in grid]
            temp = float(grid[int(np.argmin(losses))])
            pred = _sigmoid(_logit(raw_test) / temp)
            return np.clip(pred, 0.001, 0.999), "applied", f"cross-fitted temperature scaling, T={temp:.2f}"
    except Exception as exc:  # pragma: no cover - defensive runtime fallback
        return raw_test, "fallback_raw", f"calibrator failed: {type(exc).__name__}: {exc}; raw probabilities retained"

    return raw_test, "unknown_method", "method is not implemented; raw probabilities retained"


def _crossfit_predictions(data: pd.DataFrame, method: str, *, n_splits: int, min_train_rows: int) -> tuple[pd.DataFrame, str, str, int]:
    folds = _meta_folds(data, n_splits=n_splits, min_train_rows=min_train_rows)
    frames: list[pd.DataFrame] = []
    statuses: list[str] = []
    notes: list[str] = []
    for fold_number, (train, test) in enumerate(folds, start=1):
        pred, status, note = _fit_predict(method, train, test)
        part = test[["target", "prob_raw", "_date"]].copy()
        part["prob_calibrated"] = pred
        part["meta_fold"] = fold_number
        part["train_rows"] = int(len(train))
        frames.append(part)
        statuses.append(status)
        notes.append(note)
    if not frames:
        return pd.DataFrame(), "no_eval_folds", "not enough ordered rows to build meta-calibration folds", 0
    status = "applied" if all(item == "applied" for item in statuses) else ";".join(sorted(set(statuses)))
    note = "; ".join(dict.fromkeys(notes))
    return pd.concat(frames, ignore_index=True), status, note, len(folds)


def _method_summary(
    predictions: pd.DataFrame,
    *,
    module_key: str,
    module_name: str,
    model_type: str,
    method: str,
    method_status: str,
    method_note: str,
    folds: int,
    n_bins: int,
) -> dict[str, object]:
    if predictions.empty:
        return {
            "module_key": module_key,
            "module_name": module_name,
            "model_type": model_type,
            "method": method,
            "method_status": method_status,
            "method_note": method_note,
            "meta_folds": folds,
            "evaluation_samples": 0,
            "train_samples_median": float("nan"),
            "ece": float("nan"),
            "mce": float("nan"),
            "brier_score": float("nan"),
            "log_loss": float("nan"),
            "auc": float("nan"),
            "accuracy": float("nan"),
            "balanced_accuracy": float("nan"),
            "prob_mean": float("nan"),
            "prob_std": float("nan"),
            "realized_up_rate": float("nan"),
            "confidence_coverage": float("nan"),
            "avg_abs_delta_from_raw": float("nan"),
            "max_abs_delta_from_raw": float("nan"),
            "evaluation_start": "",
            "evaluation_end": "",
            "calibration_level": "insufficient",
            "calibration_note": method_note,
        }
    prob = predictions["prob_calibrated"].to_numpy(dtype=float)
    raw = predictions["prob_raw"].to_numpy(dtype=float)
    target = predictions["target"].to_numpy(dtype=int)
    ece, mce = _ece_mce(prob, target, n_bins=n_bins)
    prob_std = float(np.std(prob, ddof=0))
    coverage = float((np.abs(prob - 0.5) >= 0.05).mean())
    level, note = _calibration_level(ece, int(len(predictions)), prob_std, coverage)
    pred_label = (prob >= 0.5).astype(int)
    dates = predictions["_date"].dropna()
    return {
        "module_key": module_key,
        "module_name": module_name,
        "model_type": model_type,
        "method": method,
        "method_status": method_status,
        "method_note": method_note,
        "meta_folds": folds,
        "evaluation_samples": int(len(predictions)),
        "train_samples_median": float(pd.to_numeric(predictions["train_rows"], errors="coerce").median()) if "train_rows" in predictions.columns else float("nan"),
        "ece": ece,
        "mce": mce,
        "brier_score": float(((prob - target) ** 2).mean()),
        "log_loss": _log_loss(target, prob),
        "auc": _auc(target, prob),
        "accuracy": float((pred_label == target).mean()),
        "balanced_accuracy": _balanced_accuracy(target, prob),
        "prob_mean": float(np.mean(prob)),
        "prob_std": prob_std,
        "realized_up_rate": float(np.mean(target)),
        "confidence_coverage": coverage,
        "avg_abs_delta_from_raw": float(np.mean(np.abs(prob - raw))),
        "max_abs_delta_from_raw": float(np.max(np.abs(prob - raw))),
        "evaluation_start": dates.min().date().isoformat() if not dates.empty else "",
        "evaluation_end": dates.max().date().isoformat() if not dates.empty else "",
        "calibration_level": level,
        "calibration_note": note,
    }


def _rank_module_methods(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame
    rows = []
    for module_key, group in frame.groupby("module_key", dropna=False):
        data = group.copy()
        data["_ece"] = pd.to_numeric(data["ece"], errors="coerce").fillna(float("inf"))
        data["_brier"] = pd.to_numeric(data["brier_score"], errors="coerce").fillna(float("inf"))
        data["_log_loss"] = pd.to_numeric(data["log_loss"], errors="coerce").fillna(float("inf"))
        data["_auc"] = pd.to_numeric(data["auc"], errors="coerce").fillna(-float("inf"))
        data = data.sort_values(["_ece", "_brier", "_log_loss", "_auc"], ascending=[True, True, True, False]).reset_index(drop=True)
        data["method_rank"] = np.arange(1, len(data) + 1)
        data["is_best_method"] = data["method_rank"].eq(1)
        data["is_current_method"] = data["method"].eq(METHOD_ISOTONIC)
        raw = data.loc[data["method"].eq(METHOD_RAW)].head(1)
        raw_ece = float(raw.iloc[0]["ece"]) if not raw.empty and pd.notna(raw.iloc[0]["ece"]) else float("nan")
        raw_brier = float(raw.iloc[0]["brier_score"]) if not raw.empty and pd.notna(raw.iloc[0]["brier_score"]) else float("nan")
        if pd.notna(raw_ece):
            data["ece_lift_vs_raw"] = raw_ece - pd.to_numeric(data["ece"], errors="coerce")
        else:
            data["ece_lift_vs_raw"] = float("nan")
        if pd.notna(raw_brier):
            data["brier_lift_vs_raw"] = raw_brier - pd.to_numeric(data["brier_score"], errors="coerce")
        else:
            data["brier_lift_vs_raw"] = float("nan")
        if pd.notna(raw_ece) and pd.notna(raw_brier):
            data["beats_raw"] = pd.to_numeric(data["ece"], errors="coerce").le(raw_ece) & pd.to_numeric(data["brier_score"], errors="coerce").le(raw_brier)
        else:
            data["beats_raw"] = False
        data["passes_promotion_guard"] = (
            data["is_best_method"]
            & pd.to_numeric(data["ece"], errors="coerce").le(0.06)
            & data["beats_raw"].astype(bool)
        )
        data["recommended_action"] = np.where(
            data["passes_promotion_guard"],
            "eligible_for_guarded_promotion",
            np.where(data["is_best_method"], "keep_watch_calibration_guard", "comparison_only"),
        )
        best = data.head(1)
        if not best.empty and str(module_key) == "industry":
            status = "industry_calibration_can_promote" if bool(best.iloc[0]["passes_promotion_guard"]) else "industry_stays_watch"
        else:
            status = ""
        data["module_promotion_status"] = status
        rows.append(data.drop(columns=["_ece", "_brier", "_log_loss", "_auc"]))
    return pd.concat(rows, ignore_index=True)


def build_probability_calibration_method_comparison(
    *,
    output_path: str | Path,
    prediction_sources: Mapping[str, Mapping[str, object]],
    n_bins: int = 10,
    n_splits: int = 5,
    min_train_rows: int = 200,
) -> ProbabilityCalibrationMethodComparisonArtifacts:
    rows: list[dict[str, object]] = []
    for module_key, source in prediction_sources.items():
        path = Path(str(source.get("predictions_path", "")))
        module_name = str(source.get("module_name", module_key))
        model_type = str(source.get("model_type", ""))
        data = _clean_predictions(path)
        for method in METHODS:
            predictions, status, note, folds = _crossfit_predictions(
                data,
                method,
                n_splits=n_splits,
                min_train_rows=min_train_rows,
            )
            rows.append(
                _method_summary(
                    predictions,
                    module_key=str(module_key),
                    module_name=module_name,
                    model_type=model_type,
                    method=method,
                    method_status=status,
                    method_note=note,
                    folds=folds,
                    n_bins=n_bins,
                )
            )

    frame = pd.DataFrame(rows)
    frame = _rank_module_methods(frame)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    return ProbabilityCalibrationMethodComparisonArtifacts(path=output, frame=frame)
