from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


CAL_LEVEL_INSUFFICIENT = "\u6837\u672c\u4e0d\u8db3"
CAL_LEVEL_GOOD = "\u826f\u597d"
CAL_LEVEL_USABLE = "\u53ef\u7528"
CAL_LEVEL_WEAK = "\u504f\u5f31"
CAL_LEVEL_FAILED = "\u5931\u51c6"


@dataclass
class ProbabilityCalibrationArtifacts:
    summary_path: Path
    bins_path: Path
    summary: pd.DataFrame
    bins: pd.DataFrame


@dataclass
class ProbabilityCalibrationApplicationArtifacts:
    summary_path: Path
    summary: pd.DataFrame


def _calibration_level(ece: float, samples: int, prob_std: float, confidence_coverage: float) -> tuple[str, str]:
    reasons: list[str] = []
    if samples < 50:
        return CAL_LEVEL_INSUFFICIENT, "\u6821\u51c6\u6837\u672c\u504f\u5c11\uff0c\u4ec5\u4f5c\u89c2\u5bdf"

    if ece <= 0.03:
        level = CAL_LEVEL_GOOD
    elif ece <= 0.06:
        level = CAL_LEVEL_USABLE
    elif ece <= 0.10:
        level = CAL_LEVEL_WEAK
    else:
        level = CAL_LEVEL_FAILED

    if prob_std < 0.025:
        reasons.append("\u6982\u7387\u5206\u5e03\u8fc7\u7a84\uff0c\u533a\u5206\u5ea6\u504f\u4f4e")
    if confidence_coverage < 0.08:
        reasons.append("\u9ad8\u7f6e\u4fe1\u4fe1\u53f7\u8986\u76d6\u7387\u504f\u4f4e")
    if ece > 0.06:
        reasons.append("\u9884\u6d4b\u6982\u7387\u4e0e\u771f\u5b9e\u9891\u7387\u504f\u5dee\u8f83\u5927")
    if not reasons:
        reasons.append("\u6982\u7387\u6821\u51c6\u672a\u89c1\u660e\u663e\u5f02\u5e38")
    return level, "\uff1b".join(reasons)


def _build_bins(
    frame: pd.DataFrame,
    *,
    module_key: str,
    module_name: str,
    model_type: str,
    n_bins: int,
) -> pd.DataFrame:
    data = frame[["prob_up", "target"]].copy()
    data["prob_up"] = pd.to_numeric(data["prob_up"], errors="coerce")
    data["target"] = pd.to_numeric(data["target"], errors="coerce")
    data = data.dropna(subset=["prob_up", "target"])
    if data.empty:
        return pd.DataFrame()

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    data["prob_bin"] = pd.cut(data["prob_up"], bins=bins, include_lowest=True, right=True)
    grouped = data.groupby("prob_bin", observed=False)
    rows: list[dict[str, object]] = []
    for interval, group in grouped:
        if group.empty:
            continue
        avg_prob = float(group["prob_up"].mean())
        realized_rate = float(group["target"].mean())
        rows.append(
            {
                "module_key": module_key,
                "module_name": module_name,
                "model_type": model_type,
                "prob_bin": str(interval),
                "bin_left": float(interval.left),
                "bin_right": float(interval.right),
                "samples": int(len(group)),
                "avg_prob_up": avg_prob,
                "realized_up_rate": realized_rate,
                "calibration_gap": realized_rate - avg_prob,
                "abs_calibration_gap": abs(realized_rate - avg_prob),
            }
        )
    return pd.DataFrame(rows)


def _clean_probability_training(frame: pd.DataFrame) -> pd.DataFrame:
    if "prob_up" not in frame.columns or "target" not in frame.columns:
        return pd.DataFrame()
    data = frame[["prob_up", "target"]].copy()
    data["prob_up"] = pd.to_numeric(data["prob_up"], errors="coerce")
    data["target"] = pd.to_numeric(data["target"], errors="coerce")
    data = data.dropna(subset=["prob_up", "target"])
    data = data[(data["prob_up"] >= 0.0) & (data["prob_up"] <= 1.0)]
    return data


def _calibrate_probability_values(
    values: pd.Series | np.ndarray,
    *,
    calibrator: IsotonicRegression | None,
    strength: float,
    max_abs_delta: float | None = 0.10,
) -> np.ndarray:
    raw = np.asarray(values, dtype=float)
    raw = np.clip(raw, 0.0, 1.0)
    if calibrator is None:
        return raw
    mapped = np.asarray(calibrator.predict(raw), dtype=float)
    calibrated = strength * mapped + (1.0 - strength) * raw
    if max_abs_delta is not None and max_abs_delta > 0:
        delta = np.clip(calibrated - raw, -float(max_abs_delta), float(max_abs_delta))
        calibrated = raw + delta
    return np.clip(calibrated, 0.001, 0.999)


def apply_probability_calibration_to_frame(
    frame: pd.DataFrame,
    *,
    validation_predictions: pd.DataFrame,
    module_key: str,
    module_name: str,
    model_type: str,
    strength: float = 0.70,
    min_samples: int = 200,
    max_abs_delta: float | None = 0.10,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Apply an out-of-sample isotonic calibration map to a prediction frame."""

    out = frame.copy()
    if out.empty or "prob_up" not in out.columns:
        return out, {
            "module_key": module_key,
            "module_name": module_name,
            "model_type": model_type,
            "method": "not_applied",
            "reason": "prediction frame is empty or lacks prob_up",
            "validation_samples": 0,
            "prediction_rows": int(len(out)),
        }

    training = _clean_probability_training(validation_predictions)
    raw_prob = pd.to_numeric(out["raw_prob_up"] if "raw_prob_up" in out.columns else out["prob_up"], errors="coerce")
    raw_prob = raw_prob.fillna(pd.to_numeric(out["prob_up"], errors="coerce")).clip(0.0, 1.0)
    out["raw_prob_up"] = raw_prob

    if "threshold" in out.columns:
        raw_threshold = pd.to_numeric(
            out["raw_threshold"] if "raw_threshold" in out.columns else out["threshold"],
            errors="coerce",
        ).fillna(0.5)
    else:
        raw_threshold = pd.Series(0.5, index=out.index)
    raw_threshold = raw_threshold.clip(0.0, 1.0)
    out["raw_threshold"] = raw_threshold

    method = "identity"
    reason = "sample size or labels are insufficient; raw probability was kept"
    calibrator: IsotonicRegression | None = None
    if (
        len(training) >= min_samples
        and training["target"].nunique(dropna=True) >= 2
        and training["prob_up"].nunique(dropna=True) >= 2
    ):
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
        calibrator.fit(training["prob_up"].to_numpy(dtype=float), training["target"].to_numpy(dtype=float))
        method = "isotonic_blend_oos_capped" if max_abs_delta is not None else "isotonic_blend_oos"
        reason = "out-of-sample isotonic calibration map applied with a local delta guard"

    calibrated_prob = _calibrate_probability_values(
        raw_prob.to_numpy(dtype=float),
        calibrator=calibrator,
        strength=strength,
        max_abs_delta=max_abs_delta,
    )
    calibrated_threshold = _calibrate_probability_values(
        raw_threshold.to_numpy(dtype=float),
        calibrator=calibrator,
        strength=strength,
        max_abs_delta=max_abs_delta,
    )

    old_signal = out["signal"].copy() if "signal" in out.columns else None
    out["prob_up"] = calibrated_prob
    out["calibrated_prob_up"] = calibrated_prob
    out["calibration_delta"] = out["prob_up"] - out["raw_prob_up"]
    out["threshold"] = calibrated_threshold
    out["calibrated_threshold"] = calibrated_threshold
    out["calibration_method"] = method
    out["calibration_strength"] = float(strength if calibrator is not None else 0.0)
    out["calibration_max_abs_delta_cap"] = float(max_abs_delta) if max_abs_delta is not None else np.nan
    out["calibration_samples"] = int(len(training))
    out["signal"] = (out["prob_up"] >= out["threshold"]).astype(int)
    if "signal_text" in out.columns:
        out["signal_text"] = out["signal"].map({1: "\u504f\u591a", 0: "\u8c28\u614e"}).fillna("\u4e2d\u6027")

    signal_changes = 0
    if old_signal is not None:
        signal_changes = int((pd.to_numeric(old_signal, errors="coerce").fillna(-1).astype(int) != out["signal"]).sum())

    return out, {
        "module_key": module_key,
        "module_name": module_name,
        "model_type": model_type,
        "method": method,
        "reason": reason,
        "strength": float(strength if calibrator is not None else 0.0),
        "max_abs_delta_cap": float(max_abs_delta) if max_abs_delta is not None else None,
        "validation_samples": int(len(training)),
        "prediction_rows": int(len(out)),
        "raw_prob_mean": float(out["raw_prob_up"].mean()),
        "calibrated_prob_mean": float(out["prob_up"].mean()),
        "mean_abs_delta": float(out["calibration_delta"].abs().mean()),
        "max_abs_delta": float(out["calibration_delta"].abs().max()),
        "raw_threshold_mean": float(out["raw_threshold"].mean()),
        "calibrated_threshold_mean": float(out["threshold"].mean()),
        "signal_changes": signal_changes,
    }


def save_probability_calibration_application_summary(
    rows: list[dict[str, object]],
    output_path: str | Path,
) -> ProbabilityCalibrationApplicationArtifacts:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary = summary.sort_values(["module_key", "model_type"]).reset_index(drop=True)
    summary.to_csv(output, index=False, encoding="utf-8-sig")
    return ProbabilityCalibrationApplicationArtifacts(summary_path=output, summary=summary)


def _summary_from_bins(
    bins: pd.DataFrame,
    *,
    predictions: pd.DataFrame,
    module_key: str,
    module_name: str,
    model_type: str,
) -> dict[str, object]:
    samples = int(len(predictions))
    if bins.empty or samples == 0:
        return {
            "module_key": module_key,
            "module_name": module_name,
            "model_type": model_type,
            "samples": samples,
            "ece": float("nan"),
            "mce": float("nan"),
            "brier_score": float("nan"),
            "prob_mean": float("nan"),
            "prob_std": float("nan"),
            "realized_up_rate": float("nan"),
            "confidence_coverage": float("nan"),
            "calibration_level": CAL_LEVEL_INSUFFICIENT,
            "calibration_note": "\u7f3a\u5c11\u53ef\u7528\u6982\u7387\u9884\u6d4b",
        }

    prob = predictions["prob_up"].to_numpy(dtype=float)
    target = predictions["target"].to_numpy(dtype=float)
    weight = bins["samples"].to_numpy(dtype=float) / float(samples)
    ece = float((bins["abs_calibration_gap"].to_numpy(dtype=float) * weight).sum())
    mce = float(bins["abs_calibration_gap"].max())
    brier = float(((prob - target) ** 2).mean())
    prob_std = float(np.std(prob, ddof=0))
    confidence_coverage = float((np.abs(prob - 0.5) >= 0.05).mean())
    level, note = _calibration_level(ece, samples, prob_std, confidence_coverage)
    return {
        "module_key": module_key,
        "module_name": module_name,
        "model_type": model_type,
        "samples": samples,
        "ece": ece,
        "mce": mce,
        "brier_score": brier,
        "prob_mean": float(np.mean(prob)),
        "prob_std": prob_std,
        "realized_up_rate": float(np.mean(target)),
        "confidence_coverage": confidence_coverage,
        "calibration_level": level,
        "calibration_note": note,
    }


def build_probability_calibration_outputs(
    *,
    output_dir: str | Path,
    prediction_sources: dict[str, dict[str, object]],
    n_bins: int = 10,
) -> ProbabilityCalibrationArtifacts:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    bin_frames: list[pd.DataFrame] = []

    for module_key, source in prediction_sources.items():
        path = Path(str(source["predictions_path"]))
        module_name = str(source.get("module_name", module_key))
        model_type = str(source.get("model_type", ""))
        if not path.exists():
            continue

        predictions = pd.read_csv(path)
        if "prob_up" not in predictions.columns or "target" not in predictions.columns:
            continue
        data = predictions.copy()
        data["prob_up"] = pd.to_numeric(data["prob_up"], errors="coerce")
        data["target"] = pd.to_numeric(data["target"], errors="coerce")
        data = data.dropna(subset=["prob_up", "target"])
        if data.empty:
            continue

        bins = _build_bins(
            data,
            module_key=module_key,
            module_name=module_name,
            model_type=model_type,
            n_bins=n_bins,
        )
        if not bins.empty:
            bin_frames.append(bins)
        summary_rows.append(
            _summary_from_bins(
                bins,
                predictions=data,
                module_key=module_key,
                module_name=module_name,
                model_type=model_type,
            )
        )

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        level_order = {
            CAL_LEVEL_GOOD: 0,
            CAL_LEVEL_USABLE: 1,
            CAL_LEVEL_WEAK: 2,
            CAL_LEVEL_FAILED: 3,
            CAL_LEVEL_INSUFFICIENT: 4,
        }
        summary["_level_order"] = summary["calibration_level"].map(level_order).fillna(9)
        summary = summary.sort_values(["_level_order", "ece", "module_key"], ascending=[True, True, True]).drop(columns=["_level_order"]).reset_index(drop=True)
    bins = pd.concat(bin_frames, ignore_index=True) if bin_frames else pd.DataFrame()

    summary_path = output / "probability_calibration_summary.csv"
    bins_path = output / "probability_calibration_bins.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    bins.to_csv(bins_path, index=False, encoding="utf-8-sig")
    return ProbabilityCalibrationArtifacts(
        summary_path=summary_path,
        bins_path=bins_path,
        summary=summary,
        bins=bins,
    )