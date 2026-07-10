from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable
from urllib.request import urlopen

import pandas as pd


REQUIRED_ARTIFACTS = (
    "dashboard.html",
    "a_share_trend_report.txt",
    "a_share_prediction_package.zip",
    "a_share_email_summary.md",
    "a_share_email_subject.txt",
    "a_share_email_attachments.zip",
    "daily_decision_snapshot.csv",
    "agent_daily_self_review.csv",
    "session_signal_gate.csv",
    "watchlist_opening_execution.csv",
    "watchlist_position_sizing.csv",
    "watchlist_live_confirmation_gate.csv",
    "watchlist_live_gate_ledger.csv",
    "watchlist_live_gate_scorecard.csv",
    "watchlist_execution_intraday_review.csv",
    "watchlist_execution_ledger.csv",
    "watchlist_execution_scorecard.csv",
    "data_health.csv",
    "quant_agent_state.json",
    "quant_agent_state.csv",
    "industry_model_diagnostics.json",
    "industry_model_diagnostics.csv",
    "market_volume_signal.json",
    "market_volume_signal.csv",
    "runtime_dependency_health.json",
    "runtime_dependency_health.csv",
    "market_regime_validation.csv",
    "market_regime_daily.csv",
    "market_regime_trade_gate.csv",
    "market_regime_threshold_delta_lookup.csv",
    "market_regime_threshold_stability.csv",
    "probability_calibration_method_comparison.csv",
    "final_signal_decisions.csv",
    "prediction_confidence_intervals.csv",
    "model_feature_importance.csv",
    "latest_signal_explanations.csv",
    "watchlist_stock_focus.csv",
    "policy_international_matrix.csv",
    "overnight_us_market_signal.csv",
    "overnight_us_signal_ledger.csv",
    "overnight_us_signal_scorecard.csv",
    "focus_stock_playbook.csv",
    "watchlist_profit_rank.csv",
    "watchlist_sector_confirmation.csv",
    "watchlist_reversal_setup.csv",
    "watchlist_morning_plan.csv",
    "watchlist_tomorrow_feedback_gate.csv",
    "watchlist_composite_confirmation_gate.csv",
    "watchlist_move_attribution.csv",
    "watchlist_event_evidence.csv",
    "watchlist_event_impact.csv",
    "system_manifest.json",
    "PROJECT_GUIDE.md",
    "SYSTEM_DOCUMENTATION.md",
    "QUANT_AGENT_OPTIMIZATION_PLAN.md",
    "check_a_share_system.ps1",
)
REQUIRED_WATCHLIST_SYMBOLS = ("002415", "000988", "300604", "300223")
PROJECT_DOC_NAME = "项目说明文档.md"


@dataclass(frozen=True)
class HealthCheck:
    name: str
    status: str
    detail: str
    critical: bool = True

    def to_record(self) -> dict[str, object]:
        return {
            "name": self.name,
            "status": self.status,
            "critical": self.critical,
            "detail": self.detail,
        }


def _now_text() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _artifact_info(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "size": int(path.stat().st_size) if path.exists() else 0,
        "modified_at": datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S") if path.exists() else "",
    }


def _pass(name: str, detail: str, *, critical: bool = True) -> HealthCheck:
    return HealthCheck(name=name, status="PASS", detail=detail, critical=critical)


def _fail(name: str, detail: str, *, critical: bool = True) -> HealthCheck:
    return HealthCheck(name=name, status="FAIL", detail=detail, critical=critical)


def _resolve_manifest_path(value: object, *, project_root: Path) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    return project_root / path


def _read_manifest(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _bool_series(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y"})


def _zip_check(zip_path: Path, *, required_names: Iterable[str]) -> tuple[HealthCheck, dict[str, object]]:
    required = tuple(required_names)
    if not zip_path.exists():
        return _fail(f"zip integrity: {zip_path.name}", "file missing"), {
            "path": str(zip_path),
            "exists": False,
            "entry_count": 0,
            "duplicate_count": 0,
            "missing_required": list(required),
        }

    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            name_set = set(names)
            duplicate_count = len(names) - len(name_set)
            missing = [name for name in required if name not in name_set]
        detail = f"{len(names)} entries, {duplicate_count} duplicates"
        if missing:
            detail += f", missing {', '.join(missing)}"
            check = _fail(f"zip integrity: {zip_path.name}", detail)
        elif duplicate_count:
            check = _fail(f"zip integrity: {zip_path.name}", detail)
        else:
            check = _pass(f"zip integrity: {zip_path.name}", detail)
        return check, {
            "path": str(zip_path),
            "exists": True,
            "entry_count": len(names),
            "duplicate_count": duplicate_count,
            "missing_required": missing,
        }
    except Exception as exc:
        return _fail(f"zip integrity: {zip_path.name}", f"{type(exc).__name__}: {exc}"), {
            "path": str(zip_path),
            "exists": True,
            "entry_count": 0,
            "duplicate_count": 0,
            "missing_required": list(required),
        }


def build_system_health(
    *,
    output_dir: str | Path = Path("artifacts"),
    project_root: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8787,
    check_api: bool = True,
    timeout_seconds: float = 8.0,
    required_watchlist_symbols: Iterable[str] = REQUIRED_WATCHLIST_SYMBOLS,
) -> dict[str, object]:
    root = Path(project_root) if project_root is not None else Path.cwd()
    output = Path(output_dir)
    if not output.is_absolute():
        output = root / output

    dashboard_url = f"http://{host}:{port}/"
    api_url = f"http://{host}:{port}/api/status"
    checks: list[HealthCheck] = []
    artifacts: dict[str, dict[str, object]] = {}

    if check_api:
        try:
            raw = urlopen(api_url, timeout=timeout_seconds).read().decode("utf-8")
            status = json.loads(raw)
            if "daily_decision_snapshot" in status and "health_check_script" in status.get("outputs", {}):
                checks.append(_pass("local API", api_url))
            else:
                checks.append(_fail("local API", "API reachable but missing latest health fields"))
        except Exception as exc:
            checks.append(_fail("local API", f"{type(exc).__name__}: {exc}"))

    for name in REQUIRED_ARTIFACTS:
        path = output / name
        artifacts[name] = _artifact_info(path)
        if path.exists():
            checks.append(_pass(f"artifact: {name}", f"{path.stat().st_size} bytes"))
        else:
            checks.append(_fail(f"artifact: {name}", str(path)))

    manifest_path = output / "system_manifest.json"
    manifest = _read_manifest(manifest_path)
    project_documents = manifest.get("project_documents", {})
    project_doc_path = None
    if isinstance(project_documents, dict):
        project_doc_path = _resolve_manifest_path(project_documents.get("project_specification"), project_root=root)
    if project_doc_path and project_doc_path.exists():
        checks.append(_pass("project specification document", str(project_doc_path)))
    else:
        checks.append(_fail("project specification document", str(project_doc_path or PROJECT_DOC_NAME)))

    data_health_path = output / "data_health.csv"
    if data_health_path.exists():
        try:
            health = pd.read_csv(data_health_path)
            blocker_count = int(_bool_series(health.get("blocks_prediction", pd.Series(dtype=str))).sum())
            if blocker_count:
                checks.append(_fail("data health gate", f"{blocker_count} blockers"))
            else:
                checks.append(_pass("data health gate", f"{len(health)} rows, 0 blockers"))
        except Exception as exc:
            checks.append(_fail("data health gate", f"{type(exc).__name__}: {exc}"))
    runtime_health_path = output / "runtime_dependency_health.csv"
    if runtime_health_path.exists():
        try:
            runtime_health = pd.read_csv(runtime_health_path)
            missing = runtime_health.loc[~_bool_series(runtime_health.get("available", pd.Series(dtype=str))), "package"].astype(str).tolist()
            if missing:
                checks.append(_fail("runtime full-refresh dependencies", f"missing: {', '.join(missing)}"))
            else:
                checks.append(_pass("runtime full-refresh dependencies", "all required packages importable"))
        except Exception as exc:
            checks.append(_fail("runtime full-refresh dependencies", f"{type(exc).__name__}: {exc}"))

    snapshot_path = output / "daily_decision_snapshot.csv"
    if snapshot_path.exists():
        try:
            snapshot = pd.read_csv(snapshot_path)
            if snapshot.empty:
                checks.append(_fail("daily decision snapshot", "daily_decision_snapshot.csv is empty"))
            else:
                checks.append(_pass("daily decision snapshot", f"{len(snapshot)} rows"))
        except Exception as exc:
            checks.append(_fail("daily decision snapshot", f"{type(exc).__name__}: {exc}"))

    watchlist_path = output / "watchlist_stock_focus.csv"
    if watchlist_path.exists():
        try:
            watchlist = pd.read_csv(watchlist_path, dtype={"symbol": str})
            symbols = set(watchlist["symbol"].astype(str).str.zfill(6)) if "symbol" in watchlist.columns else set()
            missing = [symbol for symbol in required_watchlist_symbols if symbol not in symbols]
            if missing:
                checks.append(_fail("watchlist coverage", f"missing: {', '.join(missing)}"))
            else:
                checks.append(_pass("watchlist coverage", ", ".join(required_watchlist_symbols)))
        except Exception as exc:
            checks.append(_fail("watchlist coverage", f"{type(exc).__name__}: {exc}"))

    package_check, package_info = _zip_check(
        output / "a_share_prediction_package.zip",
        required_names=("check_a_share_system.ps1", PROJECT_DOC_NAME, "PROJECT_GUIDE.md", "system_manifest.json", "focus_stock_playbook.csv", "watchlist_profit_rank.csv", "watchlist_sector_confirmation.csv", "watchlist_reversal_setup.csv", "watchlist_morning_plan.csv", "watchlist_tomorrow_feedback_gate.csv", "watchlist_composite_confirmation_gate.csv", "watchlist_opening_execution.csv", "watchlist_position_sizing.csv", "watchlist_live_confirmation_gate.csv", "watchlist_live_gate_ledger.csv", "watchlist_live_gate_scorecard.csv", "watchlist_execution_intraday_review.csv", "watchlist_execution_ledger.csv", "watchlist_execution_scorecard.csv", "watchlist_move_attribution.csv", "watchlist_event_evidence.csv", "watchlist_event_impact.csv", "agent_daily_self_review.csv", "session_signal_gate.csv", "quant_agent_state.json", "industry_model_diagnostics.json", "industry_model_diagnostics.csv", "market_volume_signal.json", "market_volume_signal.csv", "runtime_dependency_health.json", "runtime_dependency_health.csv", "market_regime_validation.csv", "market_regime_daily.csv", "market_regime_trade_gate.csv", "market_regime_threshold_delta_lookup.csv", "market_regime_threshold_stability.csv", "probability_calibration_method_comparison.csv", "overnight_us_market_signal.csv", "overnight_us_signal_ledger.csv", "overnight_us_signal_scorecard.csv", "QUANT_AGENT_OPTIMIZATION_PLAN.md"),
    )
    email_check, email_info = _zip_check(
        output / "a_share_email_attachments.zip",
        required_names=("check_a_share_system.ps1", PROJECT_DOC_NAME, "PROJECT_GUIDE.md", "a_share_email_summary.md", "focus_stock_playbook.csv"),
    )
    checks.extend([package_check, email_check])

    failed = [check for check in checks if check.critical and check.status != "PASS"]
    return {
        "status": "PASS" if not failed else "FAIL",
        "checked_at": _now_text(),
        "dashboard_url": dashboard_url,
        "api_url": api_url,
        "static_dashboard": str(output / "dashboard.html"),
        "output_dir": str(output),
        "api_checked": check_api,
        "checks": [check.to_record() for check in checks],
        "artifacts": artifacts,
        "zip_packages": {
            "a_share_prediction_package.zip": package_info,
            "a_share_email_attachments.zip": email_info,
        },
    }


def format_health_text(payload: dict[str, object]) -> str:
    lines = [
        f"A-share quant system health check: {payload.get('status', 'UNKNOWN')}",
        f"Local control room: {payload.get('dashboard_url', '')}",
        f"Status API: {payload.get('api_url', '')}",
        f"Static dashboard: {payload.get('static_dashboard', '')}",
        "",
    ]
    for check in payload.get("checks", []):
        if not isinstance(check, dict):
            continue
        status = check.get("status", "UNKNOWN")
        name = check.get("name", "")
        detail = check.get("detail", "")
        lines.append(f"[{status}] {name} - {detail}")
    return "\n".join(lines)
