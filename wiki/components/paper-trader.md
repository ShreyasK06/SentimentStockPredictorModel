# Paper trader (`paper-trader/`)

## What it does
A daily pipeline against Alpaca's **paper** API (no real money). It logs a prediction for every universe ticker, places paper trades only when gated, resolves outcomes after each horizon, and writes an honest evaluation report. Its own README says the model has never shown an edge over the always-up baseline; the point is forward-test infrastructure.

## Key files
| File | Role |
|---|---|
| `paper_trader/pipeline.py` | Entry point (`python -m paper_trader.pipeline [--dry-run] [--date YYYY-MM-DD]`): trading-day check, gap detection, per-strategy run (exits first, then entries), outcomes, report. |
| `config.yaml` | All thresholds, strategies, sizing, horizons, paths. |
| `paper_trader/config.py` | Loads config, log paths per strategy, universe from `src/data/tickers.py`. |
| `paper_trader/data/` | `price_fetcher.py`, `news_fetcher.py` (backoff), `degradation.py` (coverage policy), `run_log.py`. |
| `paper_trader/models/feature_store.py` | Frozen research matrix + live-appended days; `_label_safe_cutoff` embargo. |
| `paper_trader/models/predictor.py`, `sentiment_model.py` | Retrains the direction model each run; sentiment signal from rolling FinBERT score (`sentiment_roll3`). |
| `paper_trader/models/leakage_guard.py` | `assert_no_leakage`, data-window hash. |
| `paper_trader/strategy/decision.py` | `should_trade`, position sizing, `select_new_positions`, `compute_exit_date`. |
| `paper_trader/execution/alpaca_client.py`, `ledger.py` | Market orders + fill polling, reconciliation; JSONL trade ledger and virtual equity. |
| `paper_trader/evaluation/` | `outcomes.py`, `metrics.py` (hit rate vs coin-flip and always-up, binomial p-values, Sharpe, calibration, drift alert), `report.py` (writes `reports/latest.md` + PNGs). |

## Decision rule (from `config.yaml` and README)
Trade only for `mode: trade` strategies when `confidence >= 0.6` **and** the sentiment signal agrees. Shorts are off (`execution.allow_short: false`). `max_positions: 5`, `position_size_fraction: 0.10`, LightGBM, 10-day horizon, +/-2% label.

## Strategies (`config.yaml`)
`direction-daily` (trade), `volatility` and `post-event` (log_only placeholders reusing the direction model at 5d / 3d), `weekly` (log_only, `label_7d`), `twenty-day` (log_only, `label_20d_4pct`).

## Inputs and outputs
- In: `../src` package, `data/processed/feature_matrix_extended.parquet` from the research repo, live prices/news, env vars `ALPACA_KEY_ID`, `ALPACA_SECRET_KEY`, `FINNHUB_API_KEY` (and `ALPACA_PAPER_BASE_URL` in `.env.example`).
- Out (committed by CI): `logs/predictions|trades|outcomes|runs/`, `reports/latest.md` and PNG charts, `data/live_prices|live_sentiment/*.parquet`.

## Gotchas
- The package is `paper_trader`, not `src`, to avoid clashing with the research `src` package it imports (README).
- Without Alpaca keys it falls back to virtual ledgers instead of crashing (README).
- `daily.yml` pushes commits to `main` on every trading day; pull before pushing.
- First live run gets neutral sentiment for any gap older than the 14-day news lookback (README limitation 1).
- Tests: `paper-trader/tests/` (decision, Alpaca mock, degradation, leakage guard, outcomes, metrics, idempotency, dry run). Run from `paper-trader/`.
