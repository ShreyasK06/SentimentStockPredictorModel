# Models (`src/models/`, `scripts/run_phase*.py`)

## Phases
| Phase | Model | Code | Entry script | Results |
|---|---|---|---|---|
| 3 / 3b | LR, RF, LightGBM, XGBoost; threshold sweep; technical vs sentiment ablation | `train.py`, `evaluate.py`, `ablation.py`, `regimes.py`, `splits.py` | `run_phase3_baselines.py`, `run_phase3_recent_window_baseline.py` | `docs/phase3_results.md`, `docs/phase3_recent_window_results.md` |
| 4 | Small LSTM (10-day lookback, hidden 16) | `sequences.py`, `train_lstm.py` | `run_phase4_lstm.py` | `docs/phase4_lstm_results.md` |
| 5 | Cross-sectional LightGBM, 20d/4% label | `src/features/cross_sectional.py` | `run_phase5_cross_sectional_baselines.py` | `docs/phase5_cross_sectional_results.md` |
| 7 | Temporal Fusion Transformer, quantile loss, horizons 1/3/5/7 | `tft.py`, `src/data/tft_dataset.py` | `build_tft_panel.py`, `run_phase7_tft.py`, `predict_latest.py`, `phase7_bootstrap_ci.py` | `docs/phase7_tft_results.md`, `reports/phase7/*.json` |
| 8 | News-only next-day classifier with abstention (`TabModel`, `EmbModel`, `decide`) | `news_direction.py`, `selective.py` | `phase8_build_fnspid_dataset.py`, `phase8_build_features.py score|build --source fnspid|finnhub`, `run_phase8_models.py cv|final`, `predict_news_direction.py` | `docs/phase8_results.md`, `reports/phase8/` |
| 9 | Fine-tuned `distilbert-base-uncased`, 3-class sentiment on Financial PhraseBank | `sentiment_ft.py` | `run_phase9_finetune.py` (resumable stages) | `docs/phase9_finetune_results.md`, `reports/phase9/` |

(Phase 6 is the paper trader's multi-strategy work; see [paper-trader.md](paper-trader.md).)

## Key mechanics
- `splits.time_split`: one chronological train / validation / test split for Phases 3 to 5 (train through 2022-12-31, validate 2023, test 2024-2025, per README).
- `evaluate.accuracy_at_threshold` returns a `local_majority_baseline` alongside accuracy (used by `sweep_confidence_threshold`): confident-subset accuracy is compared to the majority rate inside that same subset. `selective.selective_report` does the same for Phase 8 (`local_majority_calls`).
- `selective.py`: calibration, validation-only threshold choice, moving-block bootstrap CIs, accuracy-coverage curves, and `TestOnceLock` (the run-once guard; Phase 8 lock file `reports/phase8/TEST_LOCK.json` per `docs/phase8_results.md`).
- `tft.py`: TFT predicts daily log return for t+1..t+7, per-ticker `GroupNormalizer`, 16-ticker CPU subset fixed by `TICKER_SUBSET_RULE`.
- `news_direction.decide`: UP / DOWN when `max(p, 1-p) >= threshold`, else ABSTAIN.

## Outcomes (per docs, not re-run)
- Phase 7: no stage beat the majority baseline on 2024-2025 held-out test (`docs/phase7_tft_results.md`).
- Phase 8: held-out test accuracy 0.517-0.520 vs 0.520 majority; no edge (`docs/phase8_results.md`).
- Phase 9: 82.5% held-out test, 85.4% +/- 0.8% 5-fold CV (per README).

## Gotchas
- Trained models live in `models/` (gitignored), e.g. `models/phase8/final_models.joblib`, `models/sentiment_ft/`. A fresh clone cannot run live inference until these are rebuilt.
- Phase 8 classes must stay in `src/models/news_direction.py` so the pickled joblib can be unpickled.
- TFT training is CPU-only and long-running (README).
- Tests: `tests/models/`.
