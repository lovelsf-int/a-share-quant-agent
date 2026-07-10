from __future__ import annotations

import argparse
import json
from pathlib import Path
from textwrap import indent

import pandas as pd

from .system_health import build_system_health, format_health_text

_RUNTIME_IMPORT_ERROR: ModuleNotFoundError | None = None

try:
    from .akshare_data import (
        DEFAULT_INDEX_SYMBOLS,
        DEFAULT_WATCHLIST_STOCKS,
        save_index_panel_csv,
        save_stock_panel_csv,
        save_ths_industry_panel_csv,
    )
    from .data import load_ohlcv_csv
    from .dashboard import build_dashboard
    from .model import MODEL_TYPES
    from .pipeline import load_pipeline, train_pipeline
    from .reporting import build_text_report
    from .sector_analysis import save_sector_snapshot
    from .system_server import serve_system
    from .synthetic import generate_synthetic_ohlcv
    from .validation import save_walk_forward_outputs, walk_forward_validate
    from .watchlist import build_watchlist_focus
    from .workflow import run_full_refresh
except ModuleNotFoundError as exc:
    _RUNTIME_IMPORT_ERROR = exc
    DEFAULT_INDEX_SYMBOLS = ("sh000001", "sh000300", "sz399001", "sz399006")
    DEFAULT_WATCHLIST_STOCKS = {"002415": "海康威视", "000988": "华工科技", "300604": "长川科技", "300223": "北京君正"}
    MODEL_TYPES = ("logistic", "hist_gb", "hist_gb_compact", "grad_boost", "rf_balanced", "extra_trees", "blend")


def _require_runtime_dependencies() -> None:
    if _RUNTIME_IMPORT_ERROR is not None:
        raise SystemExit(
            "当前 Python 环境缺少训练/刷新依赖，无法执行该命令；"
            f"原始错误：{type(_RUNTIME_IMPORT_ERROR).__name__}: {_RUNTIME_IMPORT_ERROR}"
        )


def _format_metrics(prefix: str, metrics) -> str:
    items = []
    for key, value in vars(metrics).items():
        if value is None:
            items.append(f"{key}: n/a")
        elif isinstance(value, float):
            items.append(f"{key}: {value:.4f}")
        else:
            items.append(f"{key}: {value}")
    return f"{prefix}\n" + indent("\n".join(items), "  ")


def cmd_demo(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    frame = generate_synthetic_ohlcv(
        n_symbols=args.symbols,
        n_days=args.days,
        seed=args.seed,
        start_date=args.start_date,
    )
    pipeline, result = train_pipeline(
        frame,
        horizon=args.horizon,
        test_ratio=args.test_ratio,
        decision_threshold=args.threshold,
        transaction_cost_bps=args.cost_bps,
        long_only=not args.allow_short,
        model_type=args.model_type,
        recency_weight_halflife_days=args.recency_halflife_days,
        recency_weight_min=args.recency_min_weight,
    )

    print("Synthetic demo completed.")
    print(f"Rows: {len(frame)}")
    print(f"Date range: {result.date_range[0].date()} -> {result.date_range[1].date()}")
    print()
    print(_format_metrics("Train classification", result.train_metrics))
    print()
    print(_format_metrics("Test classification", result.test_metrics))
    print()
    print(_format_metrics("Train strategy", result.train_strategy))
    print()
    print(_format_metrics("Test strategy", result.test_strategy))
    print()
    print("Top positive coefficients:")
    for name, coef in result.top_positive_features:
        print(f"  {name}: {coef:.6f}")
    print()
    print("Top negative coefficients:")
    for name, coef in result.top_negative_features:
        print(f"  {name}: {coef:.6f}")

    if args.save_model:
        pipeline.save(args.save_model)
        print()
        print(f"Saved model to {args.save_model}")

    return 0


def cmd_train(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    frame = load_ohlcv_csv(args.input, symbol_col=args.symbol_col)
    pipeline, result = train_pipeline(
        frame,
        horizon=args.horizon,
        test_ratio=args.test_ratio,
        decision_threshold=args.threshold,
        transaction_cost_bps=args.cost_bps,
        long_only=not args.allow_short,
        model_type=args.model_type,
        recency_weight_halflife_days=args.recency_halflife_days,
        recency_weight_min=args.recency_min_weight,
    )

    print(f"Loaded {len(frame)} rows from {args.input}")
    print(_format_metrics("Test classification", result.test_metrics))
    print()
    print(_format_metrics("Test strategy", result.test_strategy))

    if args.save_model:
        pipeline.fit_final(frame)
        pipeline.save(args.save_model)
        print()
        print(f"Saved final model trained on all labeled rows to {args.save_model}")

    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    pipeline = load_pipeline(args.model)
    frame = load_ohlcv_csv(args.input, symbol_col=args.symbol_col)
    predictions = pipeline.predict_frame(frame, threshold=args.threshold)
    if args.output:
        predictions.to_csv(args.output, index=False)
        print(f"Saved predictions to {args.output}")
    else:
        print(predictions.tail(args.rows).to_string(index=False))
    return 0


def cmd_fetch_index(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    symbols = args.symbols if args.symbols else list(DEFAULT_INDEX_SYMBOLS)
    frame = save_index_panel_csv(
        args.output,
        symbols=symbols,
        start_date=args.start_date,
        end_date=args.end_date,
    )
    print(f"Saved {len(frame)} rows to {args.output}")
    print(frame.groupby("symbol").size().to_string())
    return 0


def cmd_fetch_industry_index(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    frame = save_ths_industry_panel_csv(
        args.output,
        start_date=args.start_date,
        end_date=args.end_date,
        limit=args.limit,
    )
    print(f"Saved {len(frame)} rows to {args.output}")
    print(f"Industries: {frame['symbol'].nunique()}")
    failures = frame.attrs.get("failures", [])
    if failures:
        print("Failures:")
        for item in failures:
            print(f"  {item}")
    return 0


def _parse_stock_specs(items: list[str]) -> dict[str, str]:
    if not items:
        return dict(DEFAULT_WATCHLIST_STOCKS)

    parsed: dict[str, str] = {}
    for item in items:
        if ":" in item:
            symbol, name = item.split(":", 1)
        elif "=" in item:
            symbol, name = item.split("=", 1)
        else:
            symbol, name = item, item
        parsed[symbol.strip()] = name.strip()
    return parsed


def cmd_fetch_stock(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    symbols = _parse_stock_specs(args.symbols)
    frame = save_stock_panel_csv(
        args.output,
        symbols=symbols,
        start_date=args.start_date,
        end_date=args.end_date,
        adjust=args.adjust,
    )
    print(f"Saved {len(frame)} rows to {args.output}")
    print(frame.groupby(["symbol", "stock_name"]).size().to_string())
    return 0


def cmd_fetch_sector(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    snapshot = save_sector_snapshot(args.output_dir)
    print(f"Saved sector snapshot to {args.output_dir}")
    print(f"Industries: {len(snapshot.industries)}")
    print(f"Concepts: {len(snapshot.concepts)}")
    return 0


def cmd_watchlist(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    stock_panel = pd.read_csv(args.stock_panel)
    predictions = pd.read_csv(args.predictions) if args.predictions else None
    focus = build_watchlist_focus(stock_panel, predictions, output_path=args.output)
    print(f"Saved watchlist focus table to {args.output}")
    print(focus.to_string(index=False))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    frame = load_ohlcv_csv(args.input, symbol_col=args.symbol_col)
    outputs = walk_forward_validate(
        frame,
        horizon=args.horizon,
        symbol_col=args.symbol_col,
        min_train_size=args.min_train_size,
        test_size=args.test_size,
        step_size=args.step_size,
        transaction_cost_bps=args.cost_bps,
        long_only=not args.allow_short,
        model_type=args.model_type,
        recency_weight_halflife_days=args.recency_halflife_days,
        recency_weight_min=args.recency_min_weight,
    )
    save_walk_forward_outputs(outputs, args.output_dir)
    print(f"Saved walk-forward validation to {args.output_dir}")
    print(f"Folds: {len(outputs.folds)}")
    print(f"Median selected threshold: {outputs.best_threshold:.2f}")
    if not outputs.summary.empty:
        print(outputs.summary.to_string(index=False))
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    output = build_dashboard(
        output_path=args.output,
        latest_predictions_path=args.latest_predictions,
        industry_candidates_path=args.industry_candidates,
        concept_candidates_path=args.concept_candidates,
        high_risk_industries_path=args.high_risk_industries,
        high_risk_concepts_path=args.high_risk_concepts,
        report_path=args.report,
        validation_summary_path=args.validation_summary,
        watchlist_path=args.watchlist,
        industry_model_path=args.industry_model,
        market_context_path=args.market_context,
        monitor_summary_path=args.monitor_summary,
        model_health_path=args.model_health,
        reliability_alerts_path=args.reliability_alerts,
        final_decisions_path=args.final_decisions,
        prediction_confidence_path=args.prediction_confidence,
        feature_importance_path=args.feature_importance,
        signal_explanations_path=args.signal_explanations,
        decision_snapshot_path=args.decision_snapshot,
        policy_matrix_path=args.policy_matrix,
        focus_playbook_path=args.focus_playbook,
        data_health_path=args.data_health,
        calibration_summary_path=args.calibration_summary,
        calibration_application_path=args.calibration_application,
        monitor_daily_path=args.monitor_daily,
        live_scorecard_path=args.live_scorecard,
        live_pending_path=args.live_pending,
    )
    print(f"Saved dashboard to {output}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    output = build_text_report(
        output_path=args.output,
        latest_predictions_path=args.latest_predictions,
        industry_candidates_path=args.industry_candidates,
        concept_candidates_path=args.concept_candidates,
        high_risk_industries_path=args.high_risk_industries,
        high_risk_concepts_path=args.high_risk_concepts,
        validation_summary_path=args.validation_summary,
        watchlist_path=args.watchlist,
        industry_model_path=args.industry_model,
        market_context_path=args.market_context,
        monitor_summary_path=args.monitor_summary,
        model_health_path=args.model_health,
        reliability_alerts_path=args.reliability_alerts,
        final_decisions_path=args.final_decisions,
        prediction_confidence_path=args.prediction_confidence,
        feature_importance_path=args.feature_importance,
        signal_explanations_path=args.signal_explanations,
        decision_snapshot_path=args.decision_snapshot,
        policy_matrix_path=args.policy_matrix,
        focus_playbook_path=args.focus_playbook,
        data_health_path=args.data_health,
        calibration_summary_path=args.calibration_summary,
        calibration_application_path=args.calibration_application,
        live_scorecard_path=args.live_scorecard,
        live_pending_path=args.live_pending,
    )
    print(f"Saved report to {output}")
    return 0


def cmd_refresh_system(args: argparse.Namespace) -> int:
    _require_runtime_dependencies()
    result = run_full_refresh(
        output_dir=args.output_dir,
        index_symbols=args.index_symbols,
        stock_symbols=args.stock_symbols,
        index_start_date=args.index_start_date,
        stock_start_date=args.stock_start_date,
        end_date=args.end_date,
        model_type=args.model_type,
        run_validation=not args.skip_validation,
        recency_weight_halflife_days=args.recency_halflife_days,
        recency_weight_min=args.recency_min_weight,
    )
    print("Full A-share system refresh completed.")
    print(f"Dashboard: {result.dashboard_path}")
    print(f"Report: {result.report_path}")
    print(f"Package: {result.package_path}")
    print(f"Manifest: {result.manifest_path}")
    print()
    print("Watchlist focus:")
    print(result.watchlist_focus.to_string(index=False))
    return 0


def cmd_serve_system(args: argparse.Namespace) -> int:
    if _RUNTIME_IMPORT_ERROR is not None:
        from .system_server import serve_system as runtime_serve_system
    else:
        runtime_serve_system = serve_system
    runtime_serve_system(
        host=args.host,
        port=args.port,
        output_dir=args.output_dir,
        index_symbols=args.index_symbols,
        stock_symbols=args.stock_symbols,
        index_start_date=args.index_start_date,
        stock_start_date=args.stock_start_date,
        end_date=args.end_date,
        model_type=args.model_type,
        recency_weight_halflife_days=args.recency_halflife_days,
        recency_weight_min=args.recency_min_weight,
        refresh_on_start=args.refresh_on_start,
        run_validation_on_start=args.run_validation_on_start,
        open_browser=args.open_browser,
    )
    return 0


def cmd_health_check(args: argparse.Namespace) -> int:
    payload = build_system_health(
        output_dir=args.output_dir,
        host=args.host,
        port=args.port,
        check_api=not args.skip_api,
        timeout_seconds=args.timeout,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(format_health_text(payload))
    return 0 if payload.get("status") == "PASS" else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A-share trend prediction baseline")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="Run a synthetic end-to-end smoke test")
    demo.add_argument("--symbols", type=int, default=4)
    demo.add_argument("--days", type=int, default=900)
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--start-date", default="2018-01-02")
    demo.add_argument("--horizon", type=int, default=1)
    demo.add_argument("--test-ratio", type=float, default=0.2)
    demo.add_argument("--threshold", type=float, default=0.5)
    demo.add_argument("--cost-bps", type=float, default=2.0)
    demo.add_argument("--allow-short", action="store_true")
    demo.add_argument("--model-type", choices=list(MODEL_TYPES), default="logistic")
    demo.add_argument("--recency-halflife-days", type=float, default=None)
    demo.add_argument("--recency-min-weight", type=float, default=0.05)
    demo.add_argument("--save-model", type=Path, default=None)
    demo.set_defaults(func=cmd_demo)

    train = sub.add_parser("train", help="Train on a CSV of OHLCV data")
    train.add_argument("--input", required=True, type=Path)
    train.add_argument("--save-model", type=Path, default=None)
    train.add_argument("--symbol-col", default="symbol")
    train.add_argument("--horizon", type=int, default=1)
    train.add_argument("--test-ratio", type=float, default=0.2)
    train.add_argument("--threshold", type=float, default=0.5)
    train.add_argument("--cost-bps", type=float, default=2.0)
    train.add_argument("--allow-short", action="store_true")
    train.add_argument("--model-type", choices=list(MODEL_TYPES), default="logistic")
    train.add_argument("--recency-halflife-days", type=float, default=None)
    train.add_argument("--recency-min-weight", type=float, default=0.05)
    train.set_defaults(func=cmd_train)

    predict = sub.add_parser("predict", help="Predict probabilities for new data")
    predict.add_argument("--model", required=True, type=Path)
    predict.add_argument("--input", required=True, type=Path)
    predict.add_argument("--output", type=Path, default=None)
    predict.add_argument("--symbol-col", default="symbol")
    predict.add_argument("--threshold", type=float, default=None)
    predict.add_argument("--rows", type=int, default=12)
    predict.set_defaults(func=cmd_predict)

    fetch_index = sub.add_parser("fetch-index-data", help="Download a panel of major A-share indices")
    fetch_index.add_argument("--output", required=True, type=Path)
    fetch_index.add_argument("--symbols", nargs="*", default=list(DEFAULT_INDEX_SYMBOLS))
    fetch_index.add_argument("--start-date", default=None)
    fetch_index.add_argument("--end-date", default=None)
    fetch_index.set_defaults(func=cmd_fetch_index)

    fetch_industry_index = sub.add_parser("fetch-industry-index-data", help="Download 同花顺 industry index history")
    fetch_industry_index.add_argument("--output", required=True, type=Path)
    fetch_industry_index.add_argument("--start-date", default="20200101")
    fetch_industry_index.add_argument("--end-date", default="20500101")
    fetch_industry_index.add_argument("--limit", type=int, default=None)
    fetch_industry_index.set_defaults(func=cmd_fetch_industry_index)

    fetch_stock = sub.add_parser("fetch-stock-data", help="Download a watchlist stock history panel")
    fetch_stock.add_argument("--output", required=True, type=Path)
    fetch_stock.add_argument("--symbols", nargs="*", default=list(f"{k}:{v}" for k, v in DEFAULT_WATCHLIST_STOCKS.items()))
    fetch_stock.add_argument("--start-date", default="20150101")
    fetch_stock.add_argument("--end-date", default="20500101")
    fetch_stock.add_argument("--adjust", choices=["", "qfq", "hfq"], default="qfq")
    fetch_stock.set_defaults(func=cmd_fetch_stock)

    fetch_sector = sub.add_parser("fetch-sector-data", help="Download industry and concept fund-flow snapshots")
    fetch_sector.add_argument("--output-dir", required=True, type=Path)
    fetch_sector.set_defaults(func=cmd_fetch_sector)

    validate = sub.add_parser("validate", help="Run expanding-window walk-forward validation")
    validate.add_argument("--input", required=True, type=Path)
    validate.add_argument("--output-dir", required=True, type=Path)
    validate.add_argument("--symbol-col", default="symbol")
    validate.add_argument("--horizon", type=int, default=1)
    validate.add_argument("--min-train-size", type=float, default=0.45)
    validate.add_argument("--test-size", type=float, default=0.1)
    validate.add_argument("--step-size", type=float, default=0.1)
    validate.add_argument("--cost-bps", type=float, default=2.0)
    validate.add_argument("--allow-short", action="store_true")
    validate.add_argument("--model-type", choices=list(MODEL_TYPES), default="logistic")
    validate.add_argument("--recency-halflife-days", type=float, default=None)
    validate.add_argument("--recency-min-weight", type=float, default=0.05)
    validate.set_defaults(func=cmd_validate)

    watchlist = sub.add_parser("watchlist", help="Build a latest focus table for configured stocks")
    watchlist.add_argument("--stock-panel", required=True, type=Path)
    watchlist.add_argument("--predictions", type=Path, default=None)
    watchlist.add_argument("--output", required=True, type=Path)
    watchlist.set_defaults(func=cmd_watchlist)

    dashboard = sub.add_parser("dashboard", help="Generate a local HTML dashboard")
    dashboard.add_argument("--output", required=True, type=Path)
    dashboard.add_argument("--latest-predictions", required=True, type=Path)
    dashboard.add_argument("--industry-candidates", required=True, type=Path)
    dashboard.add_argument("--concept-candidates", required=True, type=Path)
    dashboard.add_argument("--high-risk-industries", required=True, type=Path)
    dashboard.add_argument("--high-risk-concepts", required=True, type=Path)
    dashboard.add_argument("--report", type=Path, default=None)
    dashboard.add_argument("--validation-summary", type=Path, default=None)
    dashboard.add_argument("--watchlist", type=Path, default=None)
    dashboard.add_argument("--industry-model", type=Path, default=None)
    dashboard.add_argument("--market-context", type=Path, default=None)
    dashboard.add_argument("--monitor-summary", type=Path, default=None)
    dashboard.add_argument("--model-health", type=Path, default=None)
    dashboard.add_argument("--reliability-alerts", type=Path, default=None)
    dashboard.add_argument("--final-decisions", type=Path, default=None)
    dashboard.add_argument("--prediction-confidence", type=Path, default=None)
    dashboard.add_argument("--feature-importance", type=Path, default=None)
    dashboard.add_argument("--signal-explanations", type=Path, default=None)
    dashboard.add_argument("--decision-snapshot", type=Path, default=None)
    dashboard.add_argument("--policy-matrix", type=Path, default=None)
    dashboard.add_argument("--focus-playbook", type=Path, default=None)
    dashboard.add_argument("--data-health", type=Path, default=None)
    dashboard.add_argument("--calibration-summary", type=Path, default=None)
    dashboard.add_argument("--calibration-application", type=Path, default=None)
    dashboard.add_argument("--monitor-daily", type=Path, default=None)
    dashboard.add_argument("--live-scorecard", type=Path, default=None)
    dashboard.add_argument("--live-pending", type=Path, default=None)
    dashboard.set_defaults(func=cmd_dashboard)

    report = sub.add_parser("report", help="Generate a text report for email or dashboard embedding")
    report.add_argument("--output", required=True, type=Path)
    report.add_argument("--latest-predictions", required=True, type=Path)
    report.add_argument("--industry-candidates", required=True, type=Path)
    report.add_argument("--concept-candidates", required=True, type=Path)
    report.add_argument("--high-risk-industries", required=True, type=Path)
    report.add_argument("--high-risk-concepts", required=True, type=Path)
    report.add_argument("--validation-summary", type=Path, default=None)
    report.add_argument("--watchlist", type=Path, default=None)
    report.add_argument("--industry-model", type=Path, default=None)
    report.add_argument("--market-context", type=Path, default=None)
    report.add_argument("--monitor-summary", type=Path, default=None)
    report.add_argument("--model-health", type=Path, default=None)
    report.add_argument("--reliability-alerts", type=Path, default=None)
    report.add_argument("--final-decisions", type=Path, default=None)
    report.add_argument("--prediction-confidence", type=Path, default=None)
    report.add_argument("--feature-importance", type=Path, default=None)
    report.add_argument("--signal-explanations", type=Path, default=None)
    report.add_argument("--decision-snapshot", type=Path, default=None)
    report.add_argument("--policy-matrix", type=Path, default=None)
    report.add_argument("--focus-playbook", type=Path, default=None)
    report.add_argument("--data-health", type=Path, default=None)
    report.add_argument("--calibration-summary", type=Path, default=None)
    report.add_argument("--calibration-application", type=Path, default=None)
    report.add_argument("--live-scorecard", type=Path, default=None)
    report.add_argument("--live-pending", type=Path, default=None)
    report.set_defaults(func=cmd_report)

    refresh = sub.add_parser("refresh-system", help="Run the complete local A-share prediction system")
    refresh.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    refresh.add_argument("--index-symbols", nargs="*", default=list(DEFAULT_INDEX_SYMBOLS))
    refresh.add_argument("--stock-symbols", nargs="*", default=list(f"{k}:{v}" for k, v in DEFAULT_WATCHLIST_STOCKS.items()))
    refresh.add_argument("--index-start-date", default=None)
    refresh.add_argument("--stock-start-date", default="20150101")
    refresh.add_argument("--end-date", default=None)
    refresh.add_argument("--model-type", choices=list(MODEL_TYPES), default="logistic")
    refresh.add_argument("--recency-halflife-days", type=float, default=None)
    refresh.add_argument("--recency-min-weight", type=float, default=0.05)
    refresh.add_argument("--skip-validation", action="store_true")
    refresh.set_defaults(func=cmd_refresh_system)

    serve = sub.add_parser("serve-system", help="Run the local A-share system control room")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8787)
    serve.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    serve.add_argument("--index-symbols", nargs="*", default=list(DEFAULT_INDEX_SYMBOLS))
    serve.add_argument("--stock-symbols", nargs="*", default=list(f"{k}:{v}" for k, v in DEFAULT_WATCHLIST_STOCKS.items()))
    serve.add_argument("--index-start-date", default=None)
    serve.add_argument("--stock-start-date", default="20150101")
    serve.add_argument("--end-date", default=None)
    serve.add_argument("--model-type", choices=list(MODEL_TYPES), default="logistic")
    serve.add_argument("--recency-halflife-days", type=float, default=None)
    serve.add_argument("--recency-min-weight", type=float, default=0.05)
    serve.add_argument("--refresh-on-start", action="store_true")
    serve.add_argument("--run-validation-on-start", action="store_true")
    serve.add_argument("--open-browser", action="store_true")
    serve.set_defaults(func=cmd_serve_system)

    health = sub.add_parser("health-check", help="Check local system deployment, artifacts, and data gates")
    health.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    health.add_argument("--host", default="127.0.0.1")
    health.add_argument("--port", type=int, default=8787)
    health.add_argument("--timeout", type=float, default=8.0)
    health.add_argument("--skip-api", action="store_true")
    health.add_argument("--json", action="store_true")
    health.set_defaults(func=cmd_health_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
