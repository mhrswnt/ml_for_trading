"""Build stat_arb_system.ipynb from the tested modules (backtest.py, build_prices.py,
pick_universe.py) so the notebook and the CLI can never drift apart, plus handwritten
markdown, run-matrix and plot cells.

    /opt/miniconda3/envs/my-quant-stack/bin/python make_notebook.py
"""
import re
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(src, comment_head=None):
    if comment_head:
        src = f"# {comment_head}\n" + src
    cells.append(nbf.v4.new_code_cell(src.strip("\n") + "\n"))


def section(py_file, start_banner, end_banner=None):
    """Slice a module between two '# ----' banner comments, dropping any __main__ tail."""
    text = (HERE / py_file).read_text()
    i = text.index(start_banner)
    j = text.index(end_banner) if end_banner else len(text)
    part = text[i:j]
    part = re.sub(r'if __name__ == "__main__":\n(\s+.*\n)+', "", part)
    # notebooks have no __file__: pin the project directory instead
    part = part.replace('HERE = Path(__file__).resolve().parent',
                        'HERE = Path("/Users/mihir/EPAT/final-project/ml_trading")')
    # the notebook must not read argv (Jupyter passes its own): fix argparse calls
    return part.replace("a = ap.parse_args()", "a = ap.parse_args([])")


md("""# Stat-arb rotation system on NSE

A first end-to-end quantitative strategy: a **long-only relative-strength rotation** on
**28 of the most liquid NSE stocks**. Each day the stocks are ranked by their 10-day return
and the top 20% are held; a stock is dropped when it falls out of the ranked group. The
whole pipeline — data, costs, execution rules, risk limits — is written for the Indian cash
market, and every friction is modelled separately so results can be trusted.

This is the **baseline**: simple, fully traceable logic. ML-based signal models will be
layered on top of the same data, cost and execution framework later.

**The pipeline**
1. **Universe** — the 28 most-traded NSE stocks of 2015, chosen by rule from NSE bhavcopy data (no hindsight).
2. **Prices** — raw + corporate-action-adjusted OHLC, built from bhavcopy zips (or Angel One candles).
3. **Signal & engine** — the daily re-ranked portfolio, long-only in cash, with
   T+1 settlement, per-position and portfolio-level stops.
4. **Costs** — STT, stamp duty, exchange charge, SEBI fee, GST, brokerage, DP charge and
   size-tiered slippage, each tracked separately.
5. **Results** — headline numbers, a comparison matrix, and four charts.

**Honest approximations (read before trusting any number)**
* Signals use day *t*'s closes and orders execute at day *t*'s close.
* Dividends are not in the data: results are price returns, understated by ~1–2%/yr for these names.
* The stock list is fixed from 2015, so a survivorship-flavoured bias remains.
* The broker fee schedule must be re-checked against a real contract note.
* Detected split/bonus factors are estimates from the price data (~1–2% error possible once per action).""")

md("""## 0 · Setup

Paths, libraries and one config object that every run reads from. Everything the strategy
does is controlled here: lookback, holding count, stop rules, costs, settlement, rebalance
frequency, and whether we hold winners (momentum) or losers (reversal).""")

code("""from pathlib import Path
import json, math
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtf

HERE = Path.cwd()
DATA = HERE / "data"
RESULTS = DATA / "results"
RESULTS.mkdir(exist_ok=True)

plt.rcParams["figure.figsize"] = (12.5, 5.2)
plt.rcParams["axes.grid"] = True
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False""")

code('''from matplotlib.ticker import FuncFormatter

def lakh(x, _):
    """Format the y axis in rupee lakh."""
    return f"{x/1e5:,.0f}L"

def crore(x, _):
    return f"{x/1e7:,.1f}Cr"''', "axis formatting helpers")

md("""## 1 · The universe — 28 stocks, chosen without hindsight

Hand-picking today's favourites would smuggle hindsight into the test, so the list is
chosen **by rule**: the 28 stocks with the highest median daily traded value over the
12 months **before** the backtest starts (2015). Traded value = price × quantity, so
splits and bonuses do not distort the ranking.

The data behind this comes from the NSE bhavcopy archive already on disk (`../data/panel.pkl`,
built by `../build_universe.py`), which covers every NSE stock from 2005 — including delisted ones.""")

code(section("pick_universe.py", '"""Pick', None), "universe selection (from pick_universe.py)")

code('''# rebuild the list only if it does not exist yet
if not (DATA / "universe.csv").exists():
    main()
uni = pd.read_csv(DATA / "universe.csv")
print(uni.to_string(index=False))''', "run the picker (cached) and show the 28 names")

md("""## 2 · Prices — raw and adjusted, from NSE bhavcopy

Two things make Indian daily prices tricky:

* **Corporate actions.** A 1:1 bonus halves the quoted price overnight. On raw prices that
  looks like a −50% day and would wreck a 10-day return ranking. We back-adjust: when all
  four of open/high/low/close move by the same ratio vs the previous close (a genuine crash
  does not), the day is an ex-date and every earlier bar is scaled by that factor.
* **Two price series, two jobs.** The **adjusted** series is what the *signal* reads; the
  **raw** series is what orders actually fill at, and any position held through an ex-date
  gets its share count and stop level rescaled on that day. Simulating trades on adjusted
  prices alone books a phantom −50% on every bonus held overnight — the single biggest
  backtest bug we hit while building this.

Known data quirks handled below: the bhavcopy archive is missing ~Jun 2016 – Feb 2017 (so
lookback windows spanning that gap produce no signal), and a handful of corrupted daily bars
are flagged and skipped. Dividends are *not* adjusted — reported returns are price returns.""")

code(section("build_prices.py", '"""Build', None), "price pipeline (from build_prices.py)")

code('''# build the panel (the bhavcopy scan takes ~10 min the first time, then it is cached)
if (DATA / "prices.parquet").exists():
    prices = pl.read_parquet(DATA / "prices.parquet")
else:
    main()
    prices = pl.read_parquet(DATA / "prices.parquet")
print(f"{prices.height:,} rows · {prices['symbol'].n_unique()} symbols · "
      f"{prices['date'].min()} → {prices['date'].max()}")''', "build or load the price panel")

code('''# QA 1: every corporate action the detector caught — these are all real events
actions = pd.read_csv(DATA / "adjust_log.csv")
print(actions.to_string(index=False))''', "corporate actions the detector found")

code('''# QA 2: one action end to end — M&M did a 1:2 sub-division + 1:1 bonus in Dec 2017.
# raw price halves (what you would actually trade at), adjusted price is continuous
# (what the signal reads). A position held through 21 Dec gets 2x shares at half price.
mm = prices.filter((pl.col("symbol") == "M&M")
                   & pl.col("date").is_between(pl.date(2017, 12, 15), pl.date(2017, 12, 26)))
print(mm.select("date", "open", "close", "adj_open", "adj_close", "factor"))''', "the M&M split+bonus, raw vs adjusted")

md("""## 3 · Cost model — cash-market charges, line by line

Cash-market (delivery) charges, as fractions of trade value unless the unit is rupees:

| charge | rate | side |
|---|---|---|
| STT | 0.1% | buy and sell |
| stamp duty | 0.015% | buy only |
| exchange transaction charge | ~0.003% (₹307/crore) | each side |
| SEBI turnover fee | ₹10/crore | each side |
| GST | 18% on brokerage + exchange + SEBI | — |
| brokerage | lower of ₹20 or 0.1%, min ₹5 (Angel One) | per order |
| DP charge | ₹15.93 per scrip | delivery sell |
| slippage | 3 bps base, rising with order size vs traded value | each side |

That is ≈ **0.22% per round trip before brokerage and slippage**. Slippage is tiered
because a flat 5 bps says nothing about order size: the model scales it by order size ÷
the stock's 20-day median traded value.""")

code("from dataclasses import dataclass, field\n\n"
     + section("backtest.py", "# ----------------------------------------------------------------------------- config",
               "# ----------------------------------------------------------------------------- data"),
     "config + slippage tiers + statutory charges (from backtest.py)")

md("""## 4 · Signal and backtest engine

**Signal.** Each day, rank all 28 stocks by their 10-day return; the top 20% (5 stocks) are
the target portfolio. A holding is sold when it drops out of the list. `reversed=True`
flips it to buy the *worst* performers — short-term reversal is well documented in India,
so both signs get tested. `rebalance_every = N` re-ranks only every Nth day, so the same
signal can be run at daily / weekly / monthly trading frequency.

**Execution rules**
* **T+1 settlement:** sale proceeds are credited on the next *trading* day. A buy settling
  T+1 may be funded by a sale settling T+1 (exchange netting), so entries can use unsettled
  proceeds — but never money that arrives later.
* **Slot budgeting:** the day's funds are spread over the slots still empty; each slot
  targets `equity / 5` so weights stay equal. A slot that would get under 15% of target waits
  instead of buying a token lot.
* **Corporate actions on held positions:** on an ex-date, shares multiply by 1/factor and the
  entry price / stop divide by it.
* **Stops:** the per-position stop sits −2% below entry. `stop_mode='realistic'` fills at the
  open when the stock gaps through the stop (what really happens); `'ideal'` always fills at
  the stop level (optimistic). An optional portfolio stop flattens everything at the next
  open after a −2% day.
* **Data hygiene:** corrupted bars and gaps produce no signal and no trades; a stock silent
  for a week (e.g. HDFC after the 2023 merger) is exited at its last good price.""")

code(section("backtest.py", "# ----------------------------------------------------------------------------- data",
             "# ----------------------------------------------------------------------------- engine"),
     "signal construction (from backtest.py)")

code(section("backtest.py", "# ----------------------------------------------------------------------------- engine",
             "# --------------------------------------------------------------------------- benchmark"),
     "the day-by-day portfolio engine (from backtest.py)")

code(section("backtest.py", "# --------------------------------------------------------------------------- benchmark",
             "def main():"),
     "benchmark, statistics, and the run() wrapper (from backtest.py)")

md("""## 5 · Baseline run

Capital ₹10,00,000, 10-day relative-strength signal, top 5 of 28, daily re-ranking,
−2% per-position stop with realistic gap fills, −2% portfolio stop, all costs on.
The headline numbers — average return in %, total P/L, and average P/L per trade —
are printed below.""")

code('''sim_base, bench_base, s_base = run(Config(out_name="base"))''', "baseline config")

code('''tr = pl.DataFrame(sim_base.trades)
summary = {
    "avg return in pct": round(tr["ret_pct"].mean(), 2),
    "Total Profit/Loss": round(tr["net_pnl"].sum(), 2),
    "Average Return per Trade": round(tr["net_pnl"].mean(), 2),
    "final equity": round(sim_base.daily[-1]["equity"], 2),
    "trades": tr.height,
}
print(json.dumps(summary, indent=2))
print("\\nsanity: capital + net P/L =", f"{1_000_000 + tr['net_pnl'].sum():,.0f}",
      "vs final equity", f"{sim_base.daily[-1]['equity']:,.0f}")''', "headline summary numbers")

md("""## 6 · Cost and stop-loss impact

Every variant below is the same engine with one lever moved:

* **stop mode** — `ideal` (the stop always fills at its level) vs `realistic` (gap-downs fill at the open);
* **no stops** — the per-position and portfolio stops switched off;
* **rebalance frequency** — daily vs every 5 and 21 trading days, which cuts turnover sharply;
* **momentum vs reversal** — buy the winners or the worst performers;
* **costs off** — to separate the signal's edge from the frictions;
* **₹20,00,000** — the capital sensitivity.

Rows are sorted best to worst. `CAGR%` is net of everything unless the name says `nocosts`.""")

code('''RUNS = [
    # (Config kwargs, note)
    (dict(out_name="base"),                                "baseline: daily, 2% stops, all costs"),
    (dict(out_name="ideal", stop_mode="ideal"),            "stop always fills at its level"),
    (dict(out_name="base_21d", rebalance_every=21),        "baseline re-ranked monthly"),
    (dict(out_name="nostop", stop_pct=None, portfolio_stop=None),   "daily, no stops"),
    (dict(out_name="mom_5d",  stop_pct=None, portfolio_stop=None, rebalance_every=5),  "momentum, weekly"),
    (dict(out_name="mom_21d", stop_pct=None, portfolio_stop=None, rebalance_every=21), "momentum, monthly"),
    (dict(out_name="rev_base", reversed=True),             "reversal, otherwise baseline"),
    (dict(out_name="rev_nostop", reversed=True, stop_pct=None, portfolio_stop=None), "reversal, daily, no stops"),
    (dict(out_name="rev_5d",  stop_pct=None, portfolio_stop=None, rebalance_every=5, reversed=True),  "reversal, weekly"),
    (dict(out_name="rev_21d", stop_pct=None, portfolio_stop=None, rebalance_every=21, reversed=True),"reversal, monthly"),
    (dict(out_name="nostop_nocosts", stop_pct=None, portfolio_stop=None, use_costs=False),   "daily momentum, gross"),
    (dict(out_name="mom_21d_nocosts", stop_pct=None, portfolio_stop=None, rebalance_every=21, use_costs=False), "monthly momentum, gross"),
    (dict(out_name="rev_5d_nocosts", stop_pct=None, portfolio_stop=None, rebalance_every=5, reversed=True, use_costs=False), "weekly reversal, gross"),
    (dict(out_name="rev_21d_nocosts", stop_pct=None, portfolio_stop=None, rebalance_every=21, reversed=True, use_costs=False), "monthly reversal, gross"),
    (dict(out_name="base_20l", capital=2_000_000),         "baseline, ₹20L"),
]

rows = []
for kw, note in RUNS:
    _, _, s = run(Config(**kw))
    rows.append({**s, "note": note})
cmp_df = pd.DataFrame(rows).sort_values("final_equity", ascending=False)
cols = ["config", "note", "final_equity", "total_pnl_net", "total_costs", "n_trades",
        "win_rate_pct", "avg_hold_days", "cagr_pct", "sharpe", "max_drawdown_pct",
        "avg_exposure_pct", "turnover_per_year", "benchmark_cagr_pct"]
cmp_df[cols].reset_index(drop=True)''', "the comparison matrix — one lever at a time")

md("""## 7 · Plots

**Reading the equity curve:** every rupee number is net of all costs except the `nocosts`
rows. The benchmark is buy-and-hold of the same 28 stocks — the fair opponent for a
long-only rotation, since it has the same survivorship and dividend treatment.""")

code('''PLOT_CONFIGS = ["base", "mom_21d", "rev_5d", "nostop"]   # edit freely

fig, ax = plt.subplots()
for name in PLOT_CONFIGS:
    d = pl.read_csv(RESULTS / f"daily_{name}.csv", try_parse_dates=True)
    ax.plot(d["date"], d["equity"], lw=1.2, label=name)
b = pl.read_csv(RESULTS / f"benchmark_base.csv", try_parse_dates=True)
ax.plot(b["date"], b["equity"], lw=1.6, color="black", label="buy & hold (28 stocks)")
ax.yaxis.set_major_formatter(FuncFormatter(lakh))
ax.set_title(f"Growth of ₹10,00,000 · {b['date'][0]:%b %Y} → {b['date'][-1]:%b %Y} · net of all costs")
ax.set_ylabel("portfolio value (₹ lakh)")
ax.legend(loc="upper left")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(RESULTS / "equity_curves.png", dpi=130)
plt.show()''', "fig 1 — equity curves")

code('''fig, (a1, a2) = plt.subplots(2, 1, figsize=(12.5, 7), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
for name in PLOT_CONFIGS + ["benchmark"]:
    path = RESULTS / f"daily_{name}.csv" if name != "benchmark" else RESULTS / "benchmark_base.csv"
    d = pl.read_csv(path, try_parse_dates=True)
    eq = d["equity"]
    a1.plot(d["date"], 100 * (eq / eq.cum_max() - 1), lw=1.1, label=name)
    if name != "benchmark":
        a2.plot(d["date"], d["n_pos"], lw=0.9)
a1.set_title("Drawdown from peak (%) and number of positions held")
a1.set_ylabel("drawdown %")
a1.legend(loc="lower left", ncol=2, fontsize=8)
a2.set_ylabel("positions")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(RESULTS / "drawdowns.png", dpi=130)
plt.show()''', "fig 2 — drawdowns and position count")

code('''fig, ax = plt.subplots()
for name, color in [("base", "tab:red"), ("rev_5d", "tab:blue"), ("mom_21d", "tab:green")]:
    t = pl.read_csv(RESULTS / f"trades_{name}.csv")
    ax.hist(t["ret_pct"], bins=80, range=(-15, 15), alpha=0.45, label=f"{name} ({t.height} trades)", color=color)
ax.axvline(0, color="black", lw=1)
ax.set_title("Per-trade net return (%) — stop-exits cluster at −2%")
ax.set_xlabel("net return per trade (%)"); ax.set_ylabel("trades")
ax.legend()
fig.tight_layout(); fig.savefig(RESULTS / "trade_histogram.png", dpi=130)
plt.show()''', "fig 3 — per-trade return distribution")

code('''# where the money went: each friction, summed over every trade of a config
def cost_breakdown(name):
    t = pl.read_csv(RESULTS / f"trades_{name}.csv")
    return {"STT": t["c_stt"].sum() + t["b_stt"].sum(),
            "stamp duty": t["b_stamp"].sum(),
            "exchange+SEBI": t["c_exch_sebi"].sum() + t["b_exch_sebi"].sum(),
            "GST": t["c_gst"].sum() + t["b_gst"].sum(),
            "brokerage": t["c_brokerage"].sum() + t["b_brokerage"].sum(),
            "DP charges": t["c_dp"].sum(),
            "slippage": t["c_slip"].sum() + t["b_slip"].sum()}

names = [n for n in ("base", "rev_5d", "mom_21d") if (RESULTS / f"trades_{n}.csv").exists()]
parts = [cost_breakdown(n) for n in names]
fig, ax = plt.subplots(figsize=(10.5, 4.5))
bottom = [0.0] * len(names)
for k in ("STT", "stamp duty", "exchange+SEBI", "GST", "brokerage", "DP charges", "slippage"):
    vals = [p[k] for p in parts]
    ax.barh(names, vals, left=bottom, label=k)
    bottom = [b + v for b, v in zip(bottom, vals)]
ax.xaxis.set_major_formatter(FuncFormatter(lakh))
ax.set_title("What each friction took out over the test (₹)")
ax.set_xlabel("₹ paid"); ax.legend(ncol=4, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(RESULTS / "cost_breakdown.png", dpi=130)
plt.show()
print({n: round(sum(p.values()), 0) for n, p in zip(names, parts)})''', "fig 4 — cost breakdown by friction")

md("""## 8 · Results and next steps

The matrix and the charts say the same thing:

1. **The baseline is not tradeable as configured.** Daily re-ranking plus a −2% stop turned
   ₹10,00,000 into ₹12,661 (−98.8%) over ten years. Costs alone took ₹6,23,809 (≈28 round
   trips a year × ≈0.25% a trip), and the stop converted every ordinary dip into a realised
   loss: 1,511 stop-outs (plus 171 gap-down fills) averaging ≈−2.4% each.
2. **The signal itself has almost no edge at this horizon.** Gross of all costs, daily
   10-day momentum ends slightly *below* the starting capital (−₹49,470, −0.5%/yr). At this
   frequency, costs and stop assumptions decide the outcome more than the signal does.
3. **Reversal is the better sign here** (consistent with Indian short-term reversal
   research): weekly-rebalanced reversal made ₹6,69,874 gross with a 56.3% win rate — but
   still loses everything once the same costs are applied at its turnover.
4. **Slowing down is the only lever that works.** Monthly re-ranked momentum with no stop
   made ₹3,68,117 net (≈+3.2%/yr) and still *lost to simply holding the same 28 stocks*
   (+6.0%/yr). No variant tested beats the buy-and-hold benchmark after costs.
5. **Capital barely matters at these sizes.** ₹20L vs ₹10L: the baseline still loses
   everything (−25.7%/yr vs −35.3%/yr) — the flat ₹20 brokerage is simply a smaller share of
   bigger orders. The problem is structural, not financial.

**Next steps** — all testable with the same engine: trade the reversal with monthly
re-ranking and a wider or absent stop; use cheaper execution (limit orders at the close
auction instead of paying 3 bps); and replace the static ranking signal with ML-based
models on the same data, cost and execution framework.

**Known limitations:** fixed 2015 stock list (survivorship bias); close-of-day execution;
no dividends; broker fee schedule to be verified against a real contract note; detected
split/bonus factors are estimates; HDFC's 2023 merger is treated as an exit at the last
traded price; the 2026 STT/exchange-charge rates are applied across the whole test
(historical rates differed slightly).""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11.15"},
}
out = HERE / "stat_arb_system.ipynb"
nbf.write(nb, str(out))
print(f"wrote {out} with {len(cells)} cells")
