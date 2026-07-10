# A Share Quant Agent Optimization Plan

## Objective

Build the current A-share prediction workflow into a self-auditing quant agent system. The agent should not only emit directional probabilities, but also decide whether each signal is usable based on data freshness, model health, live performance, probability calibration, explainability, and risk gates.

The target is not guaranteed prediction accuracy. The target is a measurable and continuously improving probability edge with explicit downside controls.

## Agent Loop

1. Refresh market, sector, stock, fund-flow, policy-theme, and international context data.
2. Validate data freshness, row counts, missingness, and stale artifacts.
3. Generate features for broad indices, industries, concepts, and watchlist stocks.
4. Train or load model families and choose models by walk-forward evidence.
5. Calibrate probabilities and thresholds.
6. Generate predictions, confidence bands, and signal explanations.
7. Apply reliability alerts, model health gates, and trade gates.
8. Write live prediction ledger entries.
9. Backfill settled outcomes when later market data arrives.
10. Produce dashboard, report, package, and `quant_agent_state` artifacts.

## Core Artifacts

- `quant_agent_state.json`: machine-readable agent state for orchestration and monitoring.
- `quant_agent_state.csv`: compact metric table for quick inspection.
- `system_manifest.json`: full run manifest with start time, finish time, duration, models, thresholds, and artifact paths.
- `data_health.csv`: data freshness and blocker gate.
- `model_health.csv`: model permission and health score by module.
- `market_regime_validation.csv`: segmented walk-forward signal behavior by market trend, volatility, liquidity, and combined regimes.
- `market_regime_daily.csv`: daily benchmark regime labels used for segmented validation and future regime-aware gating.
- `market_regime_trade_gate.csv`: current regime multiplier applied to final signal position caps.
- `prediction_reliability_alerts.csv`: reliability warnings from validation and live performance.
- `prediction_trade_gate.csv`: final module-level trade gate.
- `final_signal_decisions.csv`: final per-symbol or per-module decision.
- `live_prediction_ledger.csv`: immutable live prediction ledger.
- `live_prediction_scorecard.csv`: settled prediction performance.
- `watchlist_profit_rank.csv`: ranked watchlist comparison using model edge, validation evidence, confidence, live score, sector confirmation, and crowding penalties.
- `watchlist_sector_confirmation.csv`: watchlist cross-check against current industry/concept fund-flow support and divergence.
- `watchlist_reversal_setup.csv`: historical-analog next-day rebound/continuation odds after large watchlist moves.
- `watchlist_morning_plan.csv`: scenario-based next-session open plan with defense, reclaim, and pressure levels.
- `watchlist_opening_execution.csv`: opening/gap execution check that combines live open price, defense/reclaim/pressure levels, session signal gate, and position permission.
- `watchlist_position_sizing.csv`: risk-budget sizing overlay that converts stop distance and model position caps into percent-of-account suggested new exposure.
- `watchlist_execution_ledger.csv`: live execution-advice ledger that records each watchlist opening action, sizing permission, and later 1/3/5-day outcome.
- `watchlist_execution_scorecard.csv`: execution-advice scorecard that separates avoided-loss outcomes from missed-rebound outcomes by action type.
- `session_signal_gate.csv`: session-aware signal gate that separates previous-close daily models, current-day live overlays, and current-close daily models.
- `watchlist_move_attribution.csv`: daily move attribution for watchlist names using price change, volume anomaly, crowding, model explanation, sector context, and market volume.
- `watchlist_event_evidence.csv`: recent watchlist announcements/news evidence with source, title, tags, sentiment, materiality, and relevance score.
- `watchlist_event_impact.csv`: post-event 1/3/5-trading-day return backfill and impact score for watchlist announcements/news.

## Phase 1: Reliability Foundation

- Make run metadata precise: `started_at`, `finished_at`, `duration_seconds`, and final `generated_at`.
- Add `quant_agent_state` to the workflow, manifest, package, and local control room.
- Keep stale-data behavior explicit, especially before the new trading day data exists.
- Add hard blockers only for missing or stale critical inputs; otherwise degrade the signal instead of failing silently.

Acceptance:
- `health-check` passes.
- `quant_agent_state.json` and `quant_agent_state.csv` are generated.
- Control room exposes agent state and artifact links.
- No critical artifact is missing from the package.

## Phase 2: Data Expansion

- Add breadth data: advancing/declining counts, limit-up/limit-down counts, market turnover, and index component breadth where available.
- Add richer fund-flow features: persistence, divergence, and volume-price confirmation.
- Add industry rotation features: relative strength rank, rank delta, and crowding.
- Add announcement and earnings event hooks where data quality is acceptable.

Acceptance:
- New features have freshness checks.
- Features appear in model explainability outputs.
- Walk-forward validation compares old and new feature sets.

## Phase 3: Model Pool and Selection

- Keep current models: logistic, HistGradientBoosting, GradientBoosting, RandomForest, ExtraTrees, blend, and per-symbol auto.
- Add optional LightGBM/XGBoost/CatBoost only after dependency and runtime checks.
- Build regime-aware model selection for trend, range, and high-volatility markets.
- Add a meta-model that weights module signals by live health, calibration, and market regime.

Acceptance:
- Model selection scorecard includes all candidates.
- Selected model must beat baseline on recent walk-forward evidence or be gated down.
- Model changes are recorded in manifest and dashboard.

## Phase 4: Validation and Calibration

- Keep expanding-window walk-forward validation as the main evidence source.
- Add market-regime segmented validation.
- Track AUC, balanced accuracy, Brier score, ECE, signal hit rate, signal return, Sharpe, drawdown, and coverage.
- Add probability-bin confidence summaries to every final decision.

Acceptance:
- Every tradable signal has a calibrated probability, threshold, confidence grade, and explanation.
- A module with poor recent live performance is automatically lowered or paused.

## Phase 5: Risk and Execution Gates

Trade gate states:

- `tradable`
- `small-position watch`
- `observe only`
- `pause new long exposure`
- `strong risk-control mode`

Gate inputs:

- Data health blockers.
- Model health score.
- Recent walk-forward degradation.
- Live prediction scorecard.
- Probability calibration drift.
- Individual-stock crowding risk.
- Industry heat and fund-flow divergence.
- Market-regime validation multiplier from current trend, volatility, and liquidity conditions.

Acceptance:
- Final decisions never bypass gates.
- Position caps are explicit.
- High-crowding signals are reduced even when raw probability is high.

## Phase 6: Live Learning Loop

- Write every prediction into the ledger before outcome is known.
- Backfill realized direction and realized return after new data arrives.
- Maintain recent 20-day and 60-day live scorecards.
- Automatically generate degradation alerts and improvement candidates.

Acceptance:
- Live records are never overwritten without trace.
- Pending and settled predictions are separated.
- Agent state summarizes live performance and gating results.

## Phase 7: Reporting and Control Room

- Add an agent-state panel to the local control room.
- Keep dashboard focused on actionable tables, not marketing-style summaries.
- Include current data date, model permission, blocked modules, actionable count, and risk notes.
- Make email summary pull from final decisions and agent state.

Acceptance:
- A user can decide whether the system is usable today from the first control-room screen.
- All report claims can be traced to CSV/JSON artifacts.

## Progress Log

2026-06-24:
- Phase 1 acceptance is now implemented and verified: `health-check` passes, `quant_agent_state` is in the workflow/API/package, and ZIP integrity remains clean.
- Added `industry_model_diagnostics.json` and `industry_model_diagnostics.csv` to expose why the industry module is paused.
- Expanded the configured industry candidate pool to logistic, HistGradientBoosting, blend, GradientBoosting, balanced RandomForest, and ExtraTrees for the next full validation run.

2026-06-25:
- Restored a project-local `.venv` with `akshare`, `scikit-learn`, `numpy`, and `pandas`; runtime dependency health is now `ready` for full refreshes.
- Completed a full validation refresh with 6 industry candidates. The scorecard now includes logistic, `hist_gb`, blend, `grad_boost`, `rf_balanced`, and `extra_trees`.
- Added `scheduled_refresh_status.json` version 2 with `state`, `last_event_at`, process id, Python path, arguments, and previous-success metadata; the control room now shows running/success/failed scheduled-refresh state.
- Changed model selection to prefer candidates that clear the recent 20-day random baseline before optimizing 60-day stability. A quick refresh selected industry `hist_gb` at threshold 0.60 with recent 20-day balanced accuracy 0.5179.
- The industry `recent_20d_under_random` critical issue is cleared, but the industry module remains paused because trade gate, calibration, and model-health warnings are still active.
- Verification: `health-check` passes, package ZIP has 140 entries and 0 duplicates, `scheduled_refresh_status.json` wrote `state=success` for the latest quick refresh.

2026-06-26:
- Added an audited high-confidence operating-threshold policy for the industry module. The selected `hist_gb` threshold moved from 0.60 to 0.77 based on recent 20/60-day positive signal return, hit rate, and coverage guards.
- Added `industry_threshold_policy_audit.csv` and wired it into `system_manifest.json` and `a_share_prediction_package.zip` so the operating threshold can be audited.
- Capped local isotonic calibration deltas with `max_abs_delta_cap=0.10` and exposed the cap in `probability_calibration_application.csv`.
- The industry module improved from `paused` to `watch`: critical diagnostics are now clear, health score is 65, and reliability alert score fell from 100/pause to 68/warning.
- Verification: `health-check` passes, API reports industry `current_status=watch`, and the delivery ZIP has 141 entries with 0 duplicates.

2026-06-27:
- Added market-regime segmented validation to the refresh workflow through `market_regime_validation.py`; it labels benchmark conditions by trend, volatility, liquidity, and combined regimes.
- Wired `market_regime_validation.csv` and `market_regime_daily.csv` into `system_manifest.json`, the local control room API, dashboard document cards, health checks, and `a_share_prediction_package.zip`.
- Repaired the local runtime after `pandas 3.0.3` import stalls by pinning the workflow back to stable `pandas 2.2.3` with required timezone dependencies and changed `requirements.txt` to `pandas>=2.2,<3.0`.
- Added `market_regime_trade_gate.csv` and applied its `position_multiplier` inside `final_signal_decisions.csv`, so regime evidence now changes final position caps instead of staying as a passive report.
- Upgraded regime gating from fixed multipliers to adaptive guards using regime sample count, distinct regime dates, `model_health.csv`, and `live_prediction_scorecard.csv`.
- Added regime-conditioned threshold adjustment: `market_regime_trade_gate.csv` now emits `threshold_delta` and `threshold_action`, and `final_signal_decisions.csv` applies them while retaining `raw_threshold_before_regime` and `raw_model_signal` for audit.
- The 2026-06-27 12:52 refresh generated adaptive threshold gates for index, industry, and watchlist. Current regime is `downtrend|high_volatility`: index tightens threshold by +0.060, industry tightens threshold by +0.060, and watchlist is allowed only a tiny relaxation of -0.005 because calibration, health, live score, and supportive regime guards pass.
- Added `market_regime_threshold_delta_lookup.csv`, generated from walk-forward predictions joined to daily regime labels. The latest full refresh produced 594 threshold-delta candidate rows.
- The learned lookup is now consumed by `market_regime_trade_gate.csv`. In the current `downtrend|high_volatility` regime, index learned +0.040 but heuristic risk guard keeps +0.060; industry learned 0.000 but guard keeps +0.060; watchlist learned +0.010 and overrides the previous tiny relaxation.
- Final decisions now expose `threshold_delta_source`, learned threshold evidence through the regime gate, and adjusted thresholds. The 2026-06-27 full refresh changed 华工科技 from tiny-relaxation watch to `谨慎` with 0 position cap because the learned watchlist delta tightened the threshold by +0.010.
- Expanded the default watchlist from two stocks to four: 海康威视 `002415`, 华工科技 `000988`, 长川科技 `300604`, and 北京君正 `300223`. The added names now have stock metadata, model selection rows, watchlist focus rows, final decisions, confidence intervals, operation playbooks, dashboard/report coverage, and health-check coverage.
- Added incremental watchlist per-symbol validation recovery for skip-validation refreshes. When new symbols lack selected models, the workflow now fills missing selections and merges them with existing per-symbol validation predictions instead of failing at model training.
- Added mixed-date parsing and date normalization for merged per-symbol validation outputs, so old date-only rows and new datetime rows no longer break monitoring.
- Verification: `health-check` passes, watchlist coverage requires all four symbols, API/artifacts expose four watchlist decisions, dashboard links include `market_regime_threshold_delta_lookup.csv`, and the delivery ZIP has 145 entries with 0 duplicates.

2026-06-30:
- Added `watchlist_profit_rank.csv` to convert watchlist holding comparisons into a governed artifact instead of an ad hoc judgement.
- The ranker combines final decision gates, calibrated model edge, per-symbol validation scores, confidence intervals, live scorecard evidence, technical state, and high-crowding penalties.
- Wired the ranking artifact into the refresh workflow, system manifest highlights, delivery package list, static dashboard, local control-room API, data-health checks, system-health checks, and `check_a_share_system.ps1`.
- Verified compilation for the changed modules and generated a current ranking from existing artifacts: the four-stock table is produced with all required rows.

2026-07-01:
- Added `watchlist_move_attribution.csv` so large watchlist moves can be explained by price/volume behavior, 20-day volume anomaly, turnover, high-crowding risk, model edge, top signal factors, sector context, and market volume.
- Wired the attribution artifact into the refresh workflow, static dashboard, local control-room API, data-health checks, system-health checks, and package validation.
- The attribution layer explicitly marks announcement/news coverage as not yet connected, so current explanations stay auditable and do not overclaim a single external catalyst.

2026-07-01 event-evidence upgrade:
- Added `watchlist_event_evidence.csv`, using AkShare/Eastmoney individual notices and stock news to collect recent event evidence for each watchlist name.
- Event evidence now feeds `watchlist_move_attribution.csv`, so attribution summaries can cite recent announcements/news instead of relying only on price-volume structure.
- Wired the evidence artifact into the refresh workflow, manifest, dashboard, local control-room API, data-health checks, system-health checks, and ZIP integrity requirements.

2026-07-01 event-impact upgrade:
- Added `watchlist_event_impact.csv` to align each recent watchlist announcement/news item with the next tradable date and realized 1/3/5-trading-day returns when available.
- Pending events are explicitly marked until enough later trading days exist, turning the event layer into a live learning loop instead of a static headline feed.
- Wired the impact artifact into the refresh workflow, manifest, dashboard, local control-room API, data-health checks, system-health checks, and ZIP integrity requirements.


### 2026-07-02 Calibration Method Comparison Upgrade

- Added `probability_calibration_method_comparison.csv` to compare raw probabilities, capped isotonic, Platt logistic, and temperature scaling on cross-fitted validation windows.
- The current industry module best method is `temperature_scaling`, but its ECE is about 0.0665, above the <= 0.06 promotion guard, so the industry module stays in watch instead of being promoted.
- Wired the comparison artifact into the refresh workflow, manifest highlights, local control-room API, static dashboard, data-health checks, system-health checks, quant agent state, and delivery ZIP.

## Near-Term Backlog

1. Add rolling stability monitoring for selected regime threshold deltas: require repeated out-of-sample persistence before promoting a learned delta from guard-assisted to primary.
2. Add rolling symbol-level comparison views for the expanded watchlist, so 长川科技、北京君正、华工科技 and 海康威视 can be ranked by model edge, risk gate, valuation/crowding context, and live score.
3. Continue tightening industry calibration: compare capped isotonic against Platt/temperature scaling and require ECE <= 0.06 before promoting the industry module beyond watch.
4. Add stage-level workflow progress callbacks so long no-output validation phases still update the refresh heartbeat.
5. Expand breadth, rotation, fund-flow, and cross-module confirmation features for industry and semiconductor/watchlist signals.
6. Add agent-level daily self-review: what worked, what failed, what is downweighted tomorrow.
7. Add optional model-family plugin checks for LightGBM/XGBoost/CatBoost.
8. Add broker-grade execution notes for partial fills, account-equity-to-share conversion, and opening-auction evidence capture.

## Current Priority

The immediate priority is now signal-date clarity and session-aware execution discipline. Daily close-based model output, intraday live quote overlays, and after-close current-day models must stay visibly separated in the control room so stale-looking dates are explained instead of silently reused.

### 2026-07-01 Sector Confirmation Upgrade

- Added `watchlist_sector_confirmation.csv` to compare each watchlist signal with matched industry/concept fund-flow evidence.
- Integrated sector confirmation into `watchlist_profit_rank.csv` as a small risk-adjusted scoring component, so model-long names with weak theme funding are penalized instead of ranked only by price momentum.


### 2026-07-02 Reversal Setup Upgrade

- Added `watchlist_reversal_setup.csv` to estimate next-day rebound/continuation odds from same-symbol and peer historical analogs.
- The artifact blends historical analog odds with current model probability and sector confirmation, making large-drop questions auditable instead of ad hoc.


### 2026-07-02 Morning Plan Upgrade

- Added `watchlist_morning_plan.csv` so large-move decisions are converted into gap-up, flat-open, and gap-down playbooks before the next session.
- The plan combines reversal analogs, model probability, sector confirmation, risk-adjusted rank, and recent price levels.

### 2026-07-07 Agent Daily Self-Review Upgrade

- Added `agent_daily_self_review.csv` to summarize daily agent usability, data freshness, market volume confirmation, reliability failures, live watchlist actions, tomorrow downweight items, live-learning evidence, and calibration promotion status.
- Wired the self-review into the refresh workflow, manifest, delivery package, `quant_agent_state`, local control room API, static dashboard, data health gate, and system health check.
- The current self-review status is `restricted_observe`: no data blockers, no freshness blockers, but zero actionable signals, strong volume contraction, and elevated reliability alerts require reduced exposure.

### 2026-07-07 Session Signal Gate Upgrade

- Added `session_signal_gate.csv` to distinguish previous-close daily model signals from current-day live overlays and after-close current-day daily models.
- Wired the session gate into the refresh workflow, manifest, delivery package, `quant_agent_state`, local control room API, static dashboard, data health gate, system health check, and live watchlist refresh path.
- The current expected state after a 2026-07-07 live refresh is `previous_close_model` plus `live_overlay_required`: daily model date remains 2026-07-06 while live volume/watchlist references are 2026-07-07, so the UI must not present the old daily model as a fresh close-based signal.

### 2026-07-07 Opening Execution Upgrade

- Added `watchlist_opening_execution.csv` to translate gap-up, flat-open, and gap-down scenarios into risk-first, do-not-chase, zero-cap observe, or confirmed small-position-watch actions.
- The opening execution check combines live open/current price, previous close, morning defense/reclaim/pressure levels, sector confirmation, position cap, and `session_signal_gate.csv`.
- Wired the artifact into the refresh workflow, local control room API/live refresh path, static dashboard, data health, data freshness audit, system health check, delivery package, and Agent daily self-review.

### 2026-07-07 Execution Learning Upgrade

- Added `watchlist_execution_ledger.csv` to record the actual execution advice emitted for each watchlist name, including reference price, defense level, allow-new-position flag, suggested new exposure, and later 1/3/5-day return backfill.
- Added `watchlist_execution_scorecard.csv` to score whether risk-first / no-new-position guidance avoided later drawdown or missed a strong rebound.
- This closes the loop for user-facing early-session questions such as whether to sell, avoid chasing, or keep watching after a large move.

### 2026-07-07 Risk Budget Position Sizing Upgrade

- Added `watchlist_position_sizing.csv` to convert opening execution permission, current price, defense level, stop distance, model position cap, and a default 0.50% per-trade account-risk budget into suggested new exposure as percent of account equity.
- The sizing layer gives 0% when opening execution disallows new exposure, when the stop level is invalid, or when model/guard position cap is zero; otherwise it takes the smaller of risk-budget cap and model position cap.
- Wired the artifact into the refresh workflow, local control room API/live refresh path, static dashboard, data health, data freshness audit, system health check, and delivery package.

### 2026-07-10 Overnight US Signal Learning Upgrade

- Added `overnight_us_signal_ledger.csv` to backfill each overnight US risk reference against the next 1/3/5 trading-day watchlist returns.
- Added `overnight_us_signal_scorecard.csv` to distinguish validated external-risk warnings, over-tightened risk warnings, validated supportive signals, and failed supportive signals.
- Wired the scorecard into `watchlist_composite_confirmation_gate.csv` as a reliability weight, so weak external evidence is downweighted instead of acting as an unquestioned hard blocker.
- Exposed the learning layer through the workflow manifest, local control room API, static dashboard, data health, freshness audit, system health checks, and delivery package.

### 2026-07-10 Execution Learning Backfill Fix

- Fixed `watchlist_execution_ledger.csv` so existing `pending` rows are re-evaluated when later watchlist stock prices become available.
- The execution scorecard now separates settled and pending feedback instead of leaving older rows permanently pending.
- Refreshed the local state so `quant_agent_state` reports settled execution-learning evidence and the tomorrow feedback gate can cite `risk_control_helpful` instead of only `pending_learning`.
