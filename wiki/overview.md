# Overview

## Purpose
Research project testing whether news headline sentiment plus technical features can predict next-day to multi-week direction for a hand-picked 28-ticker large-cap US universe (`src/data/tickers.py`). It is explicitly "a research project, not a trading system" (README). Nothing here is financial advice.

## Stack
- **Python research pipeline**: pandas, numpy, yfinance, pandas_market_calendars, transformers (FinBERT `ProsusAI/finbert`, DistilBERT fine-tune), torch, scikit-learn, LightGBM, XGBoost, pytorch-forecasting 1.7.0 + lightning 2.6.5 (TFT), datasets / huggingface-hub (FNSPID), alpaca-py (`requirements.txt`).
- **Static site** (`site/`): Vite 5 + React 18 + TypeScript, onnxruntime-web for in-browser sentiment scoring (`site/package.json`).
- **Dashboard** (`dashboard/`): Next.js 15, React 19, Supabase (`@supabase/ssr`), `openai` SDK pointed at NVIDIA's OpenAI-compatible endpoint, Tailwind 4 (`dashboard/package.json`, `dashboard/app/api/chat/route.ts`).
- **CI/CD**: GitHub Actions (`.github/workflows/`).

## What's live
- Static dashboard at https://shreyask06.github.io/SentimentStockPredictorModel/ (per README), built from `site/` by `.github/workflows/pages.yml`.
- Daily paper-trading run via `.github/workflows/daily.yml` (cron `30 14 * * 1-5`), which commits logs/reports back to `main` as `paper-trading-bot` (latest commit seen: "chore: paper trading run 2026-12-25").

## Current status (per README and docs)
- Phases 1 to 9 done. Phase 9 fine-tuned `distilbert-base-uncased` on Financial PhraseBank: 82.5% held-out test accuracy (per README; `docs/phase9_finetune_results.md`, `reports/phase9/`).
- No stock-direction model in Phases 3 to 8 showed an edge over its matched majority baseline on held-out data (`docs/phase7_tft_results.md`, `docs/phase8_results.md`).
- Phase 7 sentiment ablation is inconclusive by construction because archived Finnhub news only covers late 2025 (README, Known limitations).
- A Reddit sentiment experiment is "in progress and not part of any reported result" (README); no code for it was found in this checkout.

See [architecture.md](architecture.md) for how the pieces connect.
