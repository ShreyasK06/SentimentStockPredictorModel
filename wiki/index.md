# Wiki index: SentimentStockPredictorModel

**What this project is.** A research repo that asks whether financial news sentiment helps predict large-cap US stock direction. Headlines are scored with FinBERT (and later a fine-tuned DistilBERT), joined with technical and calendar features, and fed to a series of models (LR, RF, LightGBM, XGBoost, LSTM, cross-sectional LightGBM, a Temporal Fusion Transformer, a news-only classifier). Around the research sit a static GitHub Pages site, a Next.js dashboard and an Alpaca paper-trading pipeline. The honest headline result: no direction model beat its majority-class baseline on held-out data (per README and `docs/phase*_results.md`).

Read this page first, then only the pages you need.

## Start here
- [overview.md](overview.md): purpose, stack, live site, current status.
- [architecture.md](architecture.md): how data flows from yfinance/Finnhub/FNSPID to models, site, dashboard and paper trader.
- [how-to-run.md](how-to-run.md): setup, per-phase commands, tests, site/dashboard/paper-trader commands, env var names.

## Components
- [components/data-and-features.md](components/data-and-features.md): `src/data/` and `src/features/`: prices, news, FNSPID, trading-day alignment, technical and sentiment features, labels.
- [components/models.md](components/models.md): `src/models/` and the `scripts/run_phase*.py` entry points, phase by phase (3 to 9).
- [components/paper-trader.md](components/paper-trader.md): `paper-trader/` daily Alpaca paper-trading pipeline and its evaluation harness.
- [components/site.md](components/site.md): `site/` static Vite + React dashboard on GitHub Pages, with in-browser ONNX sentiment model.
- [components/dashboard.md](components/dashboard.md): `dashboard/` Next.js 15 app with Supabase auth and an LLM chat assistant.

## Reference
- [decisions.md](decisions.md): design choices and why (leakage controls, run-once test, package naming, chunked Finnhub fetch).
- [glossary.md](glossary.md): project terms (effective trading day, local majority baseline, ABSTAIN, log_only, ...).
- [log.md](log.md): append-only history of wiki operations.
