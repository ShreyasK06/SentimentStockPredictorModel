# Static site (`site/`)

## What it does
"Market Outlook": a static Vite + React + TypeScript dashboard on GitHub Pages. Pick stocks; each card shows 7-day headline tone scored by the fine-tuned sentiment model and a 90-close price line. A table view repeats the numbers. An optional HeadlineLab box scores any typed headline in the browser with an ONNX model (about 67 MB, downloaded only on request). No backend (`site/README.md`).

## Key files
| File | Role |
|---|---|
| `site/public/data/dashboard.json` | The only data file the page reads. Written by `scripts/export_dashboard_data.py`. |
| `site/public/model/` | `model.onnx`, `vocab.txt`, `labels.json`, written by `scripts/export_site_model.py`. |
| `site/src/lib/dashboard.ts` | Data types, formatting, sorting. |
| `site/src/lib/model.ts`, `tokenizer.ts` | Lazy in-browser model and a WordPiece tokenizer matching Hugging Face's. |
| `site/src/components/` | `StockCard`, `charts`, `StockPicker`, `StockTable`, `HeadlineLab`, `CountUp`. |
| `site/vite.config.ts` | `base` is `/SentimentStockPredictorModel/`; override with `SITE_BASE`. |
| `.github/workflows/pages.yml` | Builds and deploys on pushes to `main` touching `site/**` or the workflow file. |

## Gotchas
- Tone = mean of (positive - negative); above +0.10 Bullish, below -0.10 Bearish (`site/README.md`).
- The page does not show the next-session model call even though `dashboard.json` carries `tickers[].outlook` (`site/README.md`).
- Refreshing data needs gitignored `models/phase8/final_models.joblib` and `models/sentiment_ft/`, and takes about 15 to 25 minutes on CPU (per `site/README.md`).
- Do not run `npm run build` while dev/preview serves the folder. Asset URLs must go through `import.meta.env.BASE_URL`.
- `site/.gitattributes` stops git rewriting model file line endings.
