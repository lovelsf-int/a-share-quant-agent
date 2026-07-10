from __future__ import annotations

import importlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd


REQUIRED_RUNTIME_PACKAGES = (
    ("pandas", "dataframe IO and artifact generation"),
    ("numpy", "feature arrays and model math"),
    ("akshare", "A-share data refresh"),
    ("sklearn", "model training, validation, and probability calibration"),
)


@dataclass(frozen=True)
class RuntimeDependencyArtifacts:
    summary: pd.DataFrame
    json_path: Path
    csv_path: Path
    state: dict[str, Any]


def _now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _package_version(package: str) -> str:
    lookup_names = [package]
    if package == "sklearn":
        lookup_names.append("scikit-learn")
    for name in lookup_names:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return ""


def _check_package(package: str, purpose: str) -> dict[str, object]:
    try:
        importlib.import_module(package)
        available = True
        error = ""
    except Exception as exc:
        available = False
        error = f"{type(exc).__name__}: {exc}"
    return {
        "package": package,
        "purpose": purpose,
        "available": available,
        "version": _package_version(package) if available else "",
        "error": error,
    }


def build_runtime_dependency_health(
    *,
    output_dir: str | Path,
    generated_at: str | None = None,
) -> RuntimeDependencyArtifacts:
    generated = generated_at or _now_text()
    output = Path(output_dir)
    rows = [_check_package(package, purpose) for package, purpose in REQUIRED_RUNTIME_PACKAGES]
    summary = pd.DataFrame(rows)
    missing = summary.loc[~summary["available"].astype(bool), "package"].astype(str).tolist()
    can_refresh = len(missing) == 0
    state = {
        "generated_at": generated,
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "status": "ready" if can_refresh else "blocked",
        "can_refresh": can_refresh,
        "missing_packages": missing,
        "packages": summary.to_dict(orient="records"),
        "recommended_action": "runtime ready for full refresh"
        if can_refresh
        else "install or select a Python environment with the missing training/data packages before full refresh",
    }
    json_path = output / "runtime_dependency_health.json"
    csv_path = output / "runtime_dependency_health.csv"
    json_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    summary.to_csv(csv_path, index=False, encoding="utf-8-sig")
    return RuntimeDependencyArtifacts(summary=summary, json_path=json_path, csv_path=csv_path, state=state)
