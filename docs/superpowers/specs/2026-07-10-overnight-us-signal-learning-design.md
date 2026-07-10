# Overnight US Signal Learning Design

## Goal

Turn the overnight US market signal from a one-day reference gate into a measurable learning loop. The agent should remember when external-risk warnings helped, when they were too cautious, and when supportive overseas moves failed to translate into A-share watchlist strength.

## Scope

- Add `overnight_us_signal_ledger.csv` with one row per watchlist symbol and signal date.
- Add `overnight_us_signal_scorecard.csv` grouped by external risk level and gate action.
- Let `watchlist_composite_confirmation_gate.csv` read the scorecard and reduce the external signal's influence when recent settled evidence is weak.
- Keep the existing default behavior when there is no scorecard or not enough settled evidence.

## Non-Goals

- Do not add a new model family.
- Do not make direct buy/sell advice.
- Do not let US-market data override local A-share volume, tomorrow feedback, or live confirmation gates.

## Outcome Labels

- `risk_warning_validated`: elevated/high external risk was followed by adverse A-share watchlist returns.
- `risk_warning_overcautious`: elevated/high external risk was followed by a strong rebound.
- `supportive_validated`: supportive external risk was followed by positive watchlist returns.
- `supportive_failed`: supportive external risk was followed by adverse returns.
- `neutral`: settled outcome does not strongly validate or contradict the signal.
- `pending`: not enough future A-share data exists yet.

## Reliability Policy

The composite gate receives an `external_reliability_weight`.

- `1.0`: default when learning evidence is missing or too thin.
- `0.5`: downweight when settled evidence contradicts the external signal more often than it validates it.
- `1.1`: slightly promote when settled evidence is strong and enough samples exist.

Downweighting should reduce confidence contribution and prevent external risk alone from blocking an upgrade. Local volume contraction or tomorrow feedback can still block.

