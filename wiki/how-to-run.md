# How to run

Commands exactly as the repo documents them (README, `site/README.md`, `paper-trader/README.md`, workflows). Developed on Windows (README); CI uses Python 3.11 on Ubuntu (`.github/workflows/daily.yml`).

## Setup
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Copy `.env.example` to `.env` at the repo root.

## Env vars (names only)
| Variable | Used by |
|---|---|
| `FINNHUB_API_KEY` | News fetch, live inference, paper trader, dashboard (`src/config.py`, `dashboard/lib/finnhub.ts`) |
| `ALPACA_KEY_ID`, `ALPACA_SECRET_KEY`, `ALPACA_PAPER_BASE_URL` | Paper trader (`.env.example`); first two are GitHub secrets in `daily.yml` |
| `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`, `NVIDIA_API_KEY` | Dashboard, in `dashboard/.env.local` |
| `SITE_BASE` | Optional Vite base path override for `site/` |

## Research pipeline
```powershell
python scripts/run_phase1_pipeline.py
python scripts/run_phase2_pipeline.py
python scripts/run_phase3_baselines.py
python scripts/run_phase3_recent_window_baseline.py
python scripts/run_phase4_lstm.py
python scripts/run_phase5_cross_sectional_baselines.py
python scripts/build_tft_panel.py
python scripts/run_phase7_tft.py         # CPU, long-running
python scripts/predict_latest.py
python scripts/phase8_build_fnspid_dataset.py
python scripts/phase8_build_features.py score --source fnspid
python scripts/phase8_build_features.py build --source fnspid
python scripts/run_phase8_models.py cv
python scripts/run_phase8_models.py final
python scripts/predict_news_direction.py   # --tickers AAPL,JPM --news-days 20 | --offline
python scripts/run_phase9_finetune.py      # --stage <name> for one stage
```

## Tests
```powershell
python -m pytest tests -q
cd paper-trader; python -m pytest -q    # paper-trader tests run separately
```

## Site
```bash
cd site && npm install && npm run dev     # http://localhost:5173/SentimentStockPredictorModel/
npm run build                             # tsc --noEmit, then vite build into site/dist
npm run preview
python scripts/export_dashboard_data.py   # refresh dashboard.json (--offline, --tickers, --news-days)
python scripts/export_site_model.py       # rebuild site/public/model/ (needs onnx, onnxscript, onnxruntime)
```

## Dashboard
```powershell
cd dashboard; npm install; npm run dev
```

## Paper trader
```bash
cd paper-trader
python -m paper_trader.pipeline --dry-run
python -m paper_trader.pipeline --dry-run --date 2025-12-15
python -m paper_trader.pipeline            # live paper run
```

## CI / deploy (`.github/workflows/`)
- `pages.yml`: push to `main` touching `site/**` or itself builds `site/` (Node 22, `npm ci`, `npm run build`) and deploys to GitHub Pages. Changes to `wiki/` do not trigger it.
- `daily.yml`: cron `30 14 * * 1-5` plus manual dispatch; runs the paper trader and commits `paper-trader/logs`, `reports`, `data` back to the branch.
- `pr-checks.yml`: on PRs touching `paper-trader/**`, `src/**`, `requirements.txt` or the two workflows; runs paper-trader tests and a dry run.
