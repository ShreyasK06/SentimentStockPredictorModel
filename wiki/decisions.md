# Decisions

| Decision | Why | Source |
|---|---|---|
| Chronological splits, test scored once | Avoid look-ahead and test peeking; thresholds picked on validation only | README "Methodology"; `src/models/splits.py`; `TestOnceLock` in `src/models/selective.py` |
| Compare confident-subset accuracy with the majority rate of that same subset | An earlier Phase 3 "win" was an artifact of comparing to the full-set rate | README "Results"; `src/models/evaluate.py` |
| News after 16:00 ET goes to the next session | Features at day t may only use what was known by the close of t | `src/features/trading_day.py` |
| FNSPID date-only stamps use the next session after D | Conservative, since 99.8% of FNSPID rows have no time | `docs/phase8_results.md`; `src/data/fnspid.py` |
| Fetch Finnhub in 7-day windows, re-split full windows to days | Year chunks capped at ~250 articles, which starved training windows of sentiment | README limitations; `src/data/finnhub_chunked.py` |
| Prices `auto_adjust=True`, inclusive end date | Standard for return-based ML; yfinance `end` is exclusive | `src/data/prices.py` comments |
| TFT on a fixed 16-ticker subset, CPU, single seed | CPU feasibility; subset rule fixed before any result | `docs/phase7_tft_results.md`; `TICKER_SUBSET_RULE` in `src/models/tft.py` |
| Phase 8 abstains unless confident | The target was framed as accuracy on confident calls only | `docs/phase8_results.md`; `decide` in `src/models/news_direction.py` |
| Paper-trader package named `paper_trader` | Two top-level `src` packages cannot coexist; it imports the research `src` | `paper-trader/README.md` |
| Paper trading only, longs only, confidence + sentiment agreement gate | Forward-test infrastructure, not a claim of edge; most days no trade by design | `paper-trader/README.md`; `paper-trader/config.yaml` |
| Log every prediction, including non-trades | Non-trades are evaluation data too | `paper-trader/README.md` |
| Static site with no backend, int8 ONNX in browser | Free GitHub Pages hosting; model runs client-side only on request (inferred for hosting reason) | `site/README.md` |
| Dashboard reads paper-trader files from disk | One source of truth for logs (inferred) | `dashboard/lib/data/paths.ts` |
| Supabase migrations applied by hand | Agent had only the anon key, not admin credentials | `dashboard/supabase/migrations/0001_watchlist.sql` |
