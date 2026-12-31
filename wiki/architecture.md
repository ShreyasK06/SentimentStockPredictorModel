# Architecture

Three layers share one repo: the Python research pipeline (`src/`, `scripts/`), two front ends (`site/`, `dashboard/`), and the paper trader (`paper-trader/`), which imports the research `src` package.

```mermaid
flowchart LR
    YF[yfinance OHLCV<br/>src/data/prices.py] --> FEAT
    FH[Finnhub company-news<br/>src/data/news.py, finnhub_chunked.py] --> FB
    FN[FNSPID headlines HF<br/>src/data/fnspid.py] --> FB
    FB[FinBERT scoring<br/>src/features/sentiment.py, finbert_scoring.py] --> ALIGN
    ALIGN[Effective trading day<br/>16:00 ET cutoff<br/>src/features/trading_day.py] --> FEAT
    FEAT[Feature matrix / TFT panel<br/>src/features/*, src/data/tft_dataset.py] --> MODELS
    MODELS[Phase 3-8 models<br/>src/models/*] --> DOCS[docs/phase*_results.md<br/>reports/phase*/]
    MODELS --> P8[models/phase8/final_models.joblib<br/>gitignored]
    P8 --> EXP[scripts/export_dashboard_data.py]
    FT[Phase 9 DistilBERT<br/>src/models/sentiment_ft.py] --> EXP
    FT --> ONNX[scripts/export_site_model.py<br/>site/public/model/]
    EXP --> JSON[site/public/data/dashboard.json]
    JSON --> SITE[site/ GitHub Pages]
    ONNX --> SITE
    FEAT --> PT[paper-trader/ daily pipeline]
    PT --> LOGS[paper-trader/logs, reports]
    LOGS --> DASH[dashboard/ Next.js]
```

## Data flow, in words
1. **Ingest.** Prices from yfinance (auto-adjusted, inclusive end date) and news from Finnhub, or FNSPID for Phase 8 history. Raw data lands in `data/raw/` (gitignored, paths in `src/config.py`).
2. **Align.** Every article is mapped to the first NYSE session whose close it can affect: before 16:00 ET on a trading day means same day, otherwise next day (`src/features/trading_day.py`). FNSPID has date-only stamps, so it uses a conservative next-session rule (`src/data/fnspid.py`, `conservative_effective_day`).
3. **Features.** Technical indicators (`src/features/technical.py`), daily and rolling FinBERT sentiment (`src/features/sentiment.py`, `news_daily.py`), market controls (`market_controls.py`), cross-sectional ranks (`cross_sectional.py`), labels (`labels.py`).
4. **Model and evaluate.** Chronological splits (`src/models/splits.py`), walk-forward folds for Phase 7/8, confidence-threshold sweeps and local-majority baselines (`src/models/evaluate.py`, `selective.py`). Results go to `docs/` and `reports/`.
5. **Serve.**
   - `scripts/export_dashboard_data.py` reuses `scripts/predict_news_direction.py` to write `site/public/data/dashboard.json`; pushing `site/**` redeploys Pages.
   - The paper trader retrains a direction model each run on the frozen research matrix plus live days, logs predictions for every ticker, trades through Alpaca paper only when gated, and writes `paper-trader/reports/latest.md`.
   - The Next.js dashboard reads the paper trader's files directly from `../paper-trader` (`dashboard/lib/data/paths.ts`).

Note (per README): feeding TFT output into the dashboard and paper trader is the intended direction, not what is deployed. The paper trader wraps the Phase 3 style direction model.

Details: [components/data-and-features.md](components/data-and-features.md), [components/models.md](components/models.md), [components/paper-trader.md](components/paper-trader.md), [components/site.md](components/site.md), [components/dashboard.md](components/dashboard.md).
