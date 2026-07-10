# Overnight US Signal Learning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a ledger and scorecard that measure whether overnight US market signals improve A-share watchlist decisions, then feed that evidence back into the composite confirmation gate.

**Architecture:** A new focused module `a_share_quant_model/overnight_signal_learning.py` builds the ledger and scorecard from `overnight_us_market_signal.csv`, `watchlist_composite_confirmation_gate.csv`, and `watchlist_stock_panel.csv`. `watchlist_composite_confirmation_gate.py` consumes the scorecard as an optional reliability overlay while preserving current behavior when evidence is absent.

**Tech Stack:** Python 3, pandas, unittest, existing CSV artifact workflow.

## Global Constraints

- No direct buy/sell recommendations.
- Preserve current behavior when scorecard evidence is missing or thin.
- Use TDD: write failing tests before production code.
- Keep generated heavy artifacts out of Git.

---

### Task 1: Overnight Signal Ledger And Scorecard

**Files:**
- Create: `a_share_quant_model/overnight_signal_learning.py`
- Create: `tests/test_overnight_signal_learning.py`

**Interfaces:**
- Consumes: `build_overnight_signal_learning(output_path, scorecard_output_path, overnight_signal, composite_confirmation_gate, stock_panel, existing_ledger=None, generated_at=None)`
- Produces: `OvernightSignalLearningArtifacts(ledger_path, scorecard_path, ledger, scorecard)`

- [ ] Write a failing test that elevated external risk followed by a negative 1-day or 3-day watchlist return creates `risk_warning_validated`.
- [ ] Run `.\.venv\Scripts\python.exe -m unittest tests.test_overnight_signal_learning` and verify it fails because `a_share_quant_model.overnight_signal_learning` is missing.
- [ ] Implement the module with ledger columns, future return backfill, outcome labels, merge-by-date/symbol/action behavior, and scorecard aggregation.
- [ ] Run the focused test and verify it passes.

### Task 2: Composite Gate Reliability Overlay

**Files:**
- Modify: `a_share_quant_model/watchlist_composite_confirmation_gate.py`
- Modify: `tests/test_watchlist_composite_confirmation_gate.py`

**Interfaces:**
- Consumes optional `overnight_signal_scorecard` in `build_watchlist_composite_confirmation_gate(...)`.
- Produces added columns `external_reliability_weight`, `external_reliability_label`, `external_reliability_reason`.

- [ ] Write a failing test where high external risk with weak scorecard evidence does not block a conditional gate by itself when volume is confirmed.
- [ ] Run `.\.venv\Scripts\python.exe -m unittest tests.test_watchlist_composite_confirmation_gate` and verify the new test fails.
- [ ] Implement scorecard reading and reliability weighting.
- [ ] Run the focused test and verify it passes.

### Task 3: Workflow And Visibility Wiring

**Files:**
- Modify: `a_share_quant_model/workflow.py`
- Modify: `a_share_quant_model/system_server.py`
- Modify: `a_share_quant_model/dashboard.py`
- Modify: `a_share_quant_model/data_health.py`
- Modify: `a_share_quant_model/data_freshness_audit.py`
- Modify: `a_share_quant_model/system_health.py`
- Modify: `tests/test_system_server_status_payload.py`

**Interfaces:**
- Consumes: `overnight_us_signal_ledger.csv`, `overnight_us_signal_scorecard.csv`
- Produces: manifest entries, API payload rows, dashboard table, freshness rows, health-check required artifact coverage.

- [ ] Write a failing payload test proving the API exposes `overnight_us_signal_scorecard`.
- [ ] Wire the new artifacts into workflow generation after composite confirmation gate creation.
- [ ] Add dashboard/API/health visibility following existing watchlist gate patterns.
- [ ] Run focused payload tests and then the full unittest suite.

### Task 4: Verification And Delivery

**Files:**
- Modify: `QUANT_AGENT_OPTIMIZATION_PLAN.md`

- [ ] Refresh the new artifacts from existing local data.
- [ ] Run `.\.venv\Scripts\python.exe -m unittest discover tests`.
- [ ] Run `.\check_a_share_system.ps1 -OutputDir artifacts -Json`.
- [ ] Commit and push the implementation.

