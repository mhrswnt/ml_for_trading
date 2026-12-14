# Stat-arb rotation system on NSE

A first end-to-end quantitative strategy, written for the Indian cash market:
**28 of the most liquid NSE stocks** (picked by rule from 2015 liquidity, no hindsight),
ranked daily by their 10-day return, long-only in the top 20%, with real costs
(STT, stamp duty, exchange charge, SEBI fee, GST, brokerage, DP charge, slippage),
T+1 settlement, per-position and portfolio-level stops.

This is the **baseline framework** — data pipeline, cost model, execution engine and
reporting. ML-based signal strategies will be built on top of it next.

**Start here: `stat_arb_system.ipynb`** — the full study, executed end to end. Run it in
the `my-quant-stack` conda environment (`/opt/miniconda3/envs/my-quant-stack`).

## Files

| file | role |
|---|---|
| `stat_arb_system.ipynb` | the study — universe, data, costs, engine, comparison matrix, charts |
| `backtest.py` | the engine as a CLI: `python backtest.py --no-stop --rebalance 21 ...` |
| `build_prices.py` | bhavcopy zips / Angel One candles → `data/prices.parquet` (raw + adjusted OHLC, action factors) |
| `pick_universe.py` | 2015-liquidity top-28 list → `data/universe.csv` |
| `download_prices.py` | bulk Angel One SmartAPI downloader (TOTP login, resume-safe) |
| `make_notebook.py` | regenerates the notebook from the module code so the two never drift |
| `data/` | universe, price panel, corporate-action log, per-config results |

## Data layout

- `data/universe.csv` — rank, symbol, 2015 median daily traded value
- `data/raw_panel_bhav.parquet` — cached raw read of all bhavcopy zips
- `data/prices.parquet` — date, symbol, raw OHLC, adjusted OHLC (`adj_*`), volume, traded value, `factor` (the day's detected split/bonus factor, 1.0 otherwise)
- `data/adjust_log.csv` — every detected corporate action (all 18 verified as real events)
- `data/results/` — `daily_*.csv`, `trades_*.csv`, `stats_*.json`, `benchmark_*.csv` per config, plus the four charts

## Rebuilding the data

```bash
/opt/miniconda3/envs/my-quant-stack/bin/python pick_universe.py --top 28 --start 2016-01-01
/opt/miniconda3/envs/my-quant-stack/bin/python build_prices.py --source bhav   # from ../data/raw zips
# optionally refresh to today with the broker API (asks for a TOTP code):
/opt/miniconda3/envs/my-quant-stack/bin/python download_prices.py
/opt/miniconda3/envs/my-quant-stack/bin/python build_prices.py --source angel
```

`download_prices.py` reads `../.env` (Angel One keys) and skips stocks already saved;
`--refresh` re-downloads. Credentials never appear in the notebook.

## Cost model (cash delivery)

STT 0.1% both sides · stamp 0.015% buy · exchange ~0.003%/side (₹307/cr) ·
SEBI ₹10/cr · GST 18% on brokerage+exchange+SEBI · brokerage lower of ₹20 or 0.1%
(min ₹5, Angel One — verify against a contract note) · DP ₹15.93 per scrip on sells ·
slippage 3 bps base, tiered by order size vs the stock's 20-day median traded value.
≈ **0.22% per round trip before brokerage and slippage**.

All rates are one parameter block in `backtest.Config` — change them there, not in loops.

## Headline result (2016-01-01 → 2026-11-20, ₹10,00,000)

- Baseline as configured (daily re-rank, −2% stops, all costs): **₹10,00,000 → ₹12,661 (−98.8%)**;
  costs took ₹6,23,809, the −2% stop realised 1,511 ordinary dips.
- Gross of costs the daily signal is slightly negative (−0.5%/yr); the reversal sign has a
  real gross edge (+5.25%/yr weekly-rebalanced, 56% win rate) that costs destroy at its turnover.
- Best net variant tested: monthly re-ranked momentum, no stops → +₹3.7L (+3.2%/yr),
  still below buy-and-hold of the same 28 names (+6.0%/yr).

## Known limitations

Fixed 2015 stock list (survivorship bias) · close-of-day execution ·
no dividends (price returns) · 2026 STT/exchange rates applied across the whole test ·
detected split factors are estimates · HDFC's 2023 merger treated as an exit at the
last traded price · broker fee schedule to be re-verified.
