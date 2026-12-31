# Next.js dashboard (`dashboard/`)

## What it does
A Next.js 15 / React 19 app with Supabase auth. It presents paper-trader output and market data; it does not train models (README). Pages under `dashboard/app/(dashboard)/`: `stocks` (search, per-ticker detail with DCF / reverse DCF / sum-of-parts calculators and peer comps), `predictions`, `weekly`, `twenty-day`, `volatility`, `paper-trading`, `about`. Plus `login/` and `auth/confirm/`.

## Key files
| File | Role |
|---|---|
| `dashboard/lib/data/paths.ts` | `PAPER_TRADER_ROOT = ../paper-trader`; every data file is read from there. |
| `dashboard/lib/data/*.ts` | Readers for predictions, outcomes, trades, runs, prices (parquet via `hyparquet`), config (`js-yaml`), watchlist, chat sessions. |
| `dashboard/lib/supabase/` | Browser/server/middleware Supabase clients; `dashboard/middleware.ts` refreshes sessions. |
| `dashboard/supabase/migrations/` | `0001_watchlist.sql`, `0002_watchlist_targets.sql`, `0003_chat_sessions.sql`, with row level security. Applied manually in the Supabase SQL editor (comment in `0001`). |
| `dashboard/app/api/chat/route.ts` | Chat assistant: `openai` SDK against NVIDIA's OpenAI-compatible endpoint, model `nvidia/nemotron-3-ultra-550b-a55b`, streams tokens, Node runtime. Gets per-page context from `lib/chat/ChatContext.tsx`. |
| `dashboard/app/api/stocks/` | Stock search and history routes (Finnhub via `lib/finnhub.ts`). |
| `dashboard/lib/reverseDcf.ts` | Reverse DCF math. |

## Env vars (names read in code)
`NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`, `FINNHUB_API_KEY`, `NVIDIA_API_KEY`. Put them in `dashboard/.env.local`.

## Gotchas
- README's dashboard env list names `HF_TOKEN` but not `NVIDIA_API_KEY`; the code reads `NVIDIA_API_KEY` and no `HF_TOKEN` read was found under `dashboard/`.
- `dashboard/README.md` is the untouched create-next-app template.
- It needs the sibling `paper-trader/` directory on disk, so it is not a standalone deploy (inferred from `paths.ts`).
- Until the watchlist migration is run, the Stocks page shows a notice instead of crashing (`0001_watchlist.sql` comment).
