# Data and features (`src/data/`, `src/features/`)

## What it does
Fetches prices and news for the 28-ticker universe, aligns news to trading days without look-ahead, and builds the feature matrices and labels every model phase uses.

## Key files
| File | Role |
|---|---|
| `src/config.py` | Paths (`data/raw/...`, `data/processed/`), `START_DATE = "2019-01-01"`, `END_DATE = "2025-12-31"`, loads `FINNHUB_API_KEY` from `.env`. |
| `src/data/tickers.py` | `UNIVERSE` (28 tickers) and `SECTOR_MAP` (6 sectors). Note `src/models/tft.py` describes "8 sectors present in the panel" for its subset rule, so the TFT panel uses a finer sector split than `SECTOR_MAP`. |
| `src/data/prices.py` | `fetch_ohlcv`: yfinance, `auto_adjust=True`, adds a day so `end` is inclusive. |
| `src/data/news.py` | Original Finnhub fetch, one calendar-year chunk per call (root cause of the thin news coverage, per README). |
| `src/data/finnhub_chunked.py` | Fix: 7-day windows, re-split to single days when a window hits the ~250 cap, cached per window, key never logged. |
| `src/data/fnspid.py` | Streams the 5.7 GB FNSPID `All_external.csv` from Hugging Face, filters to S&P 500, dedupes, builds labels (Phase 8). |
| `src/data/calendar.py` | `get_nyse_trading_days` via pandas_market_calendars. |
| `src/data/storage.py` | Parquet save/load, missing/misaligned trading-day checks. |
| `src/data/build_dataset.py` | `build_price_panel`, `validate_price_panel`, `build_news_archive` (Phase 1). |
| `src/data/tft_dataset.py` | Phase 7 per-ticker panel: known calendar covariates, observed price/technical/sentiment features, forward targets; `assert_no_target_leakage`. |
| `src/features/trading_day.py` | `assign_effective_trading_day`, `MARKET_CLOSE_ET` (16:00 ET cutoff). |
| `src/features/technical.py` | Returns, RSI, MACD, volatility, volume ratio, MA distance, Bollinger, ATR. |
| `src/features/sentiment.py` | FinBERT pipeline (`ProsusAI/finbert`), daily aggregation, rolling 3/7-day sentiment. |
| `src/features/finbert_scoring.py` | Batched, resumable FinBERT scores + 768-d [CLS] embeddings, sharded cache keyed by sha1 of the headline. |
| `src/features/news_daily.py` | Phase 8 daily news features: rolling windows (3, 5, 10, 20), decay half-life 3. |
| `src/features/market_controls.py` | Causal SPY/beta/technical controls (needs SPY in the price frame). |
| `src/features/cross_sectional.py` | Universe and sector rank / z-score features (Phase 5). |
| `src/features/labels.py` | `generate_labels`: first touch of +2% / -2% within 10 days; rows hitting neither are dropped. |
| `src/features/build_features.py` | Joins technical + sentiment + labels per ticker into the feature matrix. |

## Inputs and outputs
- In: yfinance, Finnhub (`FINNHUB_API_KEY`), FNSPID on Hugging Face.
- Out: parquet under `data/raw/` and `data/processed/` (gitignored), e.g. `data/processed/tft_panel.parquet`, `data/processed/feature_matrix_extended.parquet`.

## Gotchas
- Archived Finnhub news covers only late 2025 for most tickers because of year-sized chunks in `src/data/news.py` (README). Use `finnhub_chunked.py` for new fetches.
- Survivorship bias: the universe is today's large caps, chosen by hand (README).
- Tests: `tests/data/`, `tests/features/`.
