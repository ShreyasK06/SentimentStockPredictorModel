# Glossary

- **Universe**: the 28 hand-picked large-cap tickers in `src/data/tickers.py`.
- **Effective trading day**: the first NYSE session whose close a news item can affect (16:00 ET cutoff), `src/features/trading_day.py`.
- **Label (Phases 3 to 5)**: whether price first moves +2% or -2% within 10 trading days; rows hitting neither are dropped (`src/features/labels.py`).
- **Local majority baseline**: majority-class rate inside the subset of rows a model chose to predict on.
- **Coverage**: share of rows where the model makes a confident call instead of abstaining.
- **ABSTAIN**: Phase 8 output when calibrated confidence is below the validation-chosen threshold.
- **Stage a-e**: Phase 7 TFT experiment stages (`docs/phase7_tft_results.md`).
- **F1 / F2 / F3**: Phase 7 walk-forward folds validating on 2021 / 2022 / 2023.
- **FNSPID**: a Hugging Face financial news dataset used for Phase 8 history (`src/data/fnspid.py`).
- **trade vs log_only**: paper-trader strategy modes; only `trade` places paper orders (`paper-trader/config.yaml`).
- **Always-up baseline**: realised share of up days over the same range, the honest bar for the paper trader (`paper-trader/README.md`).
- **Tone**: site metric, mean of (positive - negative) over recent headlines (`site/README.md`).
