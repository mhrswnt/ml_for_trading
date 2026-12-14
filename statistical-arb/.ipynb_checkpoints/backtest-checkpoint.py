"""Backtest engine: long-only top-quintile momentum, daily re-ranked, with Indian cash-market costs.

Strategy (from the book, adapted for India):
  * universe = fixed list of stocks (data/universe.csv) with a full price panel
  * signal   = 10-day return of the adjusted close, ranked across the universe each day
  * hold     = the top 20% of ranks (5 of 28 stocks), each slot = capital / n_slots
  * exit     = stock drops out of the top ranks at close, or hits its stop, or stops trading
  * stops    = -stop_pct per position; 'realistic' fills: a gap-down open fills at the open,
               otherwise the stop level; 'ideal' always fills exactly at the level (the book's
               assumption). An optional portfolio-level daily loss cap flattens at the next open.
  * costs    = STT + stamp duty + exchange + SEBI + GST + brokerage + DP charge + slippage,
    each tracked separately (see the cost-breakdown chart in the notebook)

Execution model and honest approximations:
  * signals use day t's closes, orders execute at day t's close, as in the book
  * sale proceeds become usable only the next day (India T+1 settlement)
  * buys cross the spread by +slippage bps, sells by -slippage bps, tiered by order size
    vs the stock's 20-day median traded value; a stop's gap loss is a fill, not slippage
  * dividends are not in the data: results are price returns, understated by the yield

    python backtest.py                              # base: 10L, realistic stops, all costs
    python backtest.py --stop-mode ideal            # the book's stop assumption
    python backtest.py --no-costs                   # gross of every friction
    python backtest.py --capital 2000000            # the 20L sensitivity run
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = DATA / "results"


# ----------------------------------------------------------------------------- config
@dataclass
class Config:
    start: str = "2016-01-01"
    capital: float = 1_000_000.0
    lookback: int = 10            # days of return for the ranking signal
    top_frac: float = 0.20        # buy the top 20% of ranks, as in the book
    n_slots: int | None = None    # default: floor(n_universe * top_frac)

    stop_pct: float = 0.02        # per-position stop, -2% from entry
    stop_mode: str = "realistic"  # 'realistic' = gap-down fills at the open, 'ideal' = always at the level
    portfolio_stop: float | None = 0.02   # daily portfolio loss that flattens everything next open

    use_costs: bool = True
    t_plus_1: bool = True         # sale proceeds usable the next day
    adv_window: int = 20

    # cash-market charges as fractions of trade value, except flat rupee amounts
    stt: float = 0.001            # 0.1% on buy and sell (delivery)
    stamp_buy: float = 0.00015    # 0.015% on buy only
    exch: float = 0.0000307       # ~Rs 307 per crore, each side
    sebi: float = 0.000001        # Rs 10 per crore, each side
    gst: float = 0.18             # 18% on brokerage + exchange + SEBI
    brokerage_cap: float = 20.0   # Angel One: lower of Rs 20 or 0.1%, min Rs 5 (verify vs contract note)
    brokerage_pct: float = 0.001
    brokerage_min: float = 5.0
    dp_sell: float = 15.93        # depository charge per scrip on a delivery sell (verify)
    slippage_bps: float = 3.0     # base slippage for top-100 names (mentor: 2-5 bps)

    out_name: str = "base"


def slip_bps(order_value: float, adv_value: float) -> float:
    """Slippage bps by how big the order is relative to the stock's typical traded value."""
    if not order_value or adv_value <= 0:
        return 20.0
    r = order_value / adv_value
    for lim, bps in ((0.0025, 3.0), (0.005, 5.0), (0.01, 8.0), (0.025, 12.0)):
        if r <= lim:
            return bps
    return 20.0


def _statutory(value: float, cfg: Config, buy: bool) -> dict:
    """STT + stamp + exchange + SEBI + GST + brokerage (+ DP on sells), as a component dict."""
    if not cfg.use_costs or value <= 0:
        return dict(total=0.0, stt=0.0, stamp=0.0, exch_sebi=0.0, gst=0.0, brokerage=0.0, dp=0.0)
    brk = min(cfg.brokerage_cap, max(cfg.brokerage_min, cfg.brokerage_pct * value))
    exch_sebi = (cfg.exch + cfg.sebi) * value
    gst = cfg.gst * (brk + exch_sebi)
    stt = cfg.stt * value
    stamp = cfg.stamp_buy * value if buy else 0.0
    dp = cfg.dp_sell if not buy else 0.0
    return dict(total=stt + stamp + exch_sebi + gst + brk + dp, stt=stt, stamp=stamp,
                exch_sebi=exch_sebi, gst=gst, brokerage=brk, dp=dp)


# ----------------------------------------------------------------------------- data
def load_panel(path: Path | None = None) -> pl.DataFrame:
    return pl.read_parquet(path or (DATA / "prices.parquet")).sort("date", "symbol")


def add_signals(df: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    cfg.n_slots = cfg.n_slots or math.floor(df["symbol"].n_unique() * cfg.top_frac)
    df = df.with_columns(pl.col("value").rolling_median(cfg.adv_window).over("symbol").alias("adv"))
    df = df.with_columns((pl.col("close") / pl.col("close").shift(cfg.lookback).over("symbol") - 1).alias("ret"))
    df = df.with_columns(pl.col("ret").rank(method="ordinal", descending=True).over("date").alias("rank"))
    return df.with_columns((pl.col("rank") <= cfg.n_slots).alias("target"))


# ----------------------------------------------------------------------------- engine
@dataclass
class Position:
    symbol: str
    qty: int
    entry_px: float        # executed price, slippage included
    fill_entry: float      # unslipped price actually transacted at (the close)
    entry_date: object
    stop_px: float
    buy_cost: dict


@dataclass
class Sim:
    cfg: Config
    dates: list = field(default_factory=list)
    daily: list = field(default_factory=list)
    trades: list = field(default_factory=list)


def simulate(df: pl.DataFrame, cfg: Config) -> Sim:
    sim = Sim(cfg)
    dates = df["date"].unique().sort().to_list()
    bars, target, rank = {}, {}, {}
    for (d,), g in df.group_by("date", maintain_order=True):
        bars[d] = {r["symbol"]: r for r in g.iter_rows(named=True)}
        target[d] = set(g.filter("target")["symbol"].to_list())
        rank[d] = dict(zip(g["symbol"].to_list(), g["rank"].to_list()))

    cash = cfg.capital              # settled cash usable today
    pending: dict = {}              # exit_date+1 -> proceeds credited that day (T+1)
    pos: dict[str, Position] = {}
    flatten_next = False
    last_px: dict[str, float] = {}
    missing: dict[str, int] = {}

    def slip_rupees(qty: int, fill: float, bps: float) -> float:
        return qty * fill * bps / 1e4 if cfg.use_costs else 0.0

    def close_trade(p: Position, fill: float, bps: float, reason: str, d) -> None:
        px = fill * (1 - bps / 1e4) if cfg.use_costs else fill   # sell slippage on the fill price
        v = p.qty * px
        c = _statutory(v, cfg, buy=False)
        slip = slip_rupees(p.qty, fill, bps)
        cash_local = v - c["total"]                              # costs now, proceeds T+1
        due = d + 1 if cfg.t_plus_1 else d
        pending[due] = pending.get(due, 0.0) + v
        entry_outlay = p.qty * p.entry_px + p.buy_cost["total"] + p.buy_cost.get("slip", 0.0)
        net = p.qty * (fill - p.fill_entry) - c["total"] - slip - p.buy_cost["total"] - p.buy_cost.get("slip", 0.0)
        sim.trades.append(dict(
            symbol=p.symbol, entry_date=p.entry_date, exit_date=d, qty=p.qty,
            entry_px=p.entry_px, exit_px=px, hold_days=(d - p.entry_date).days,
            gross_pnl=p.qty * (fill - p.fill_entry), costs=c["total"] + slip + p.buy_cost["total"] + p.buy_cost.get("slip", 0.0),
            net_pnl=net, ret_pct=100 * net / entry_outlay - 100, reason=reason,
            c_stt=c["stt"], c_stamp=c["stamp"], c_exch_sebi=c["exch_sebi"], c_gst=c["gst"],
            c_brokerage=c["brokerage"], c_dp=c["dp"], c_slip=slip,
            **{f"b_{k}": p.buy_cost.get(k, 0.0) for k in ("stt", "stamp", "exch_sebi", "gst", "brokerage", "dp", "slip")},
        ))
        return cash_local

    for d in dates:
        day_cost = day_slip = sell_val = buy_val = 0.0

        # ---- 1. exits: stops first, then rank, then data gaps -------------------
        for s, p in list(pos.items()):
            b = bars.get(d, {}).get(s)
            if b is None:
                missing[s] = missing.get(s, 0) + 1
                if missing[s] >= 5:
                    fill = last_px.get(s, p.entry_px)
                    close_trade(p, fill, 0.0, "no_data", d)
                    pos.pop(s)
                continue
            missing[s] = 0
            last_px[s] = b["close"]
            if b["open"] <= p.stop_px:                      # gapped through the stop overnight
                fill = b["open"] if cfg.stop_mode == "realistic" else p.stop_px
            elif b["low"] <= p.stop_px:
                fill = p.stop_px
            elif s not in target[d]:
                fill = b["close"]
            else:
                continue
            bps = slip_bps(p.qty * fill, b.get("adv") or 0.0)
            c = _statutory(p.qty * fill, cfg, buy=False)     # statutory on the unslipped value
            slip = slip_rupees(p.qty, fill, bps)
            close_trade(p, fill, bps, "stop_gap" if b["open"] <= p.stop_px else
                        ("stop" if b["low"] <= p.stop_px else "rank_out"), d)
            pos.pop(s)
            day_cost += c["total"]
            day_slip += slip
            sell_val += p.qty * fill

        if flatten_next:
            for s, p in list(pos.items()):
                b = bars.get(d, {}).get(s)
                if b is None:
                    continue
                bps = slip_bps(p.qty * b["open"], b.get("adv") or 0.0)
                c = _statutory(p.qty * b["open"], cfg, buy=False)
                slip = slip_rupees(p.qty, b["open"], bps)
                close_trade(p, b["open"], bps, "portfolio_stop", d)
                pos.pop(s)
                day_cost += c["total"]
                day_slip += slip
                sell_val += p.qty * b["open"]
            flatten_next = False

        cash += pending.pop(d, 0.0)

        # ---- 2. entries at close, best rank first -------------------------------
        if not flatten_next:
            alloc = cfg.capital / cfg.n_slots
            for s in sorted(target[d], key=lambda x: rank[d][x]):
                if len(pos) >= cfg.n_slots or s in pos:
                    continue
                b = bars[d][s]
                bps = slip_bps(alloc, b.get("adv") or 0.0)
                est = 0.0015 if cfg.use_costs else 0.0
                qty = int(alloc / (b["close"] * (1 + bps / 1e4) * (1 + est)))
                for _ in range(60):
                    if qty <= 0:
                        break
                    v = qty * b["close"] * (1 + bps / 1e4)
                    c = _statutory(qty * b["close"], cfg, buy=True)
                    if v + c["total"] <= min(alloc, cash):
                        break
                    qty -= 1
                if qty <= 0 or v + c["total"] > cash:
                    continue
                px = v / qty
                slip = slip_rupees(qty, b["close"], bps)
                cash -= v + c["total"]
                buy_val += v
                day_cost += c["total"]
                day_slip += slip
                pos[s] = Position(s, qty, px, b["close"], d, px * (1 - cfg.stop_pct),
                                  {**c, "slip": slip})

        # ---- 3. mark to market, portfolio-level stop ----------------------------
        invested = sum(p.qty * last_px.get(s, p.entry_px) for s, p in pos.items())
        equity = cash + invested
        prev = sim.daily[-1]["equity"] if sim.daily else cfg.capital
        if cfg.portfolio_stop and prev and pos and equity / prev - 1 <= -cfg.portfolio_stop:
            flatten_next = True

        sim.dates.append(d)
        sim.daily.append(dict(date=d, equity=equity, cash=cash, invested=invested,
                              n_pos=len(pos), day_cost=day_cost, day_slip=day_slip,
                              buy_val=buy_val, sell_val=sell_val))

    # mark still-open positions to the last close (no sale: no exit costs)
    if sim.daily:
        last_d = dates[-1]
        for s, p in pos.items():
            fill = last_px.get(s, p.entry_px)
            net = p.qty * (fill - p.fill_entry) - p.buy_cost["total"] - p.buy_cost.get("slip", 0.0)
            sim.trades.append(dict(
                symbol=p.symbol, entry_date=p.entry_date, exit_date=last_d, qty=p.qty,
                entry_px=p.entry_px, exit_px=fill, hold_days=(last_d - p.entry_date).days,
                gross_pnl=p.qty * (fill - p.fill_entry), costs=p.buy_cost["total"] + p.buy_cost.get("slip", 0.0),
                net_pnl=net, ret_pct=100 * net / (p.qty * p.fill_entry + p.buy_cost["total"]) - 100,
                reason="end_of_test", c_stt=0.0, c_stamp=0.0, c_exch_sebi=0.0, c_gst=0.0,
                c_brokerage=0.0, c_dp=0.0, c_slip=0.0,
                **{f"b_{k}": p.buy_cost.get(k, 0.0) for k in ("stt", "stamp", "exch_sebi", "gst", "brokerage", "dp", "slip")},
            ))
    return sim


# --------------------------------------------------------------------------- benchmark
def benchmark_buy_hold(df: pl.DataFrame, cfg: Config) -> pl.DataFrame:
    """Equal-weight buy & hold of the whole universe, same start, same capital."""
    uni = df["symbol"].unique().sort().to_list()
    d0 = min(df["date"].unique().to_list())
    alloc = cfg.capital / len(uni)
    qty, cash = {}, cfg.capital
    for r in df.filter(pl.col("date") == d0).iter_rows(named=True):
        bps = slip_bps(alloc, r.get("adv") or 0.0) if cfg.use_costs else 0.0
        fill = r["close"]
        px = fill * (1 + bps / 1e4)
        q = int(alloc / px)
        c = _statutory(q * fill, cfg, buy=True)
        if q > 0 and q * px + c["total"] <= alloc:
            qty[r["symbol"]] = q
            cash -= q * px + c["total"]
    rows, last = [], {}
    for (dd,), g in df.group_by("date", maintain_order=True):
        px = dict(zip(g["symbol"].to_list(), g["close"].to_list()))
        last.update(px)
        rows.append(dict(date=dd, equity=cash + sum(q * last.get(s, 0.0) for s, q in qty.items())))
    return pl.DataFrame(rows)


# ----------------------------------------------------------------------------- stats
def stats(sim: Sim, bench: pl.DataFrame) -> dict:
    cfg = sim.cfg
    daily = pl.DataFrame(sim.daily)
    tr = pl.DataFrame(sim.trades)
    eq = daily["equity"]
    rets = (eq / eq.shift(1) - 1).drop_nulls()
    years = daily.height / 252
    dd = 100 * (eq / eq.cum_max() - 1).min()
    gross = tr["gross_pnl"].sum() if tr.height else 0.0
    net = tr["net_pnl"].sum() if tr.height else 0.0
    total_cost = tr["costs"].sum() if tr.height else 0.0
    turnover = (daily["buy_val"].sum() + daily["sell_val"].sum()) / cfg.capital / years
    beq = bench["equity"]
    brets = (beq / beq.shift(1) - 1).drop_nulls()
    reasons = tr.group_by("reason").len().sort("len", descending=True) if tr.height else pl.DataFrame()
    return {
        "config": cfg.out_name,
        "period": f"{daily['date'].min()} .. {daily['date'].max()}",
        "years": round(years, 2),
        "start_capital": cfg.capital,
        "final_equity": eq[-1],
        "total_pnl_net": net,
        "total_pnl_gross": gross,
        "total_costs": total_cost,
        "costs_pct_of_gross": 100 * total_cost / gross if gross else 0.0,
        "avg_pnl_per_trade": net / tr.height if tr.height else 0.0,
        "avg_ret_pct_per_trade": tr["ret_pct"].mean() if tr.height else 0.0,
        "n_trades": tr.height,
        "win_rate_pct": 100 * (tr["net_pnl"] > 0).sum() / tr.height if tr.height else 0.0,
        "avg_hold_days": tr["hold_days"].mean() if tr.height else 0.0,
        "cagr_pct": 100 * ((eq[-1] / cfg.capital) ** (1 / years) - 1),
        "sharpe": math.sqrt(252) * rets.mean() / rets.std(),
        "max_drawdown_pct": dd,
        "avg_exposure_pct": 100 * (daily["invested"] / daily["equity"]).mean(),
        "turnover_per_year": turnover,
        "benchmark_final": beq[-1],
        "benchmark_cagr_pct": 100 * ((beq[-1] / cfg.capital) ** (1 / years) - 1),
        "benchmark_maxdd_pct": 100 * (beq / beq.cum_max() - 1).min(),
        "exits_by_reason": {r["reason"]: r["len"] for r in reasons.iter_rows(named=True)},
    }


def print_stats(s: dict) -> None:
    keys = ["final_equity", "total_pnl_net", "total_pnl_gross", "total_costs", "costs_pct_of_gross",
            "avg_pnl_per_trade", "avg_ret_pct_per_trade", "n_trades", "win_rate_pct", "avg_hold_days",
            "cagr_pct", "sharpe", "max_drawdown_pct", "avg_exposure_pct", "turnover_per_year",
            "benchmark_final", "benchmark_cagr_pct", "benchmark_maxdd_pct"]
    print(f"\n=== {s['config']}  {s['period']}  ({s['years']} yrs) ===")
    for k in keys:
        v = s[k]
        print(f"{k:26s} {v:,.2f}" if isinstance(v, (int, float)) else f"{k:26s} {v}")
    print(f"{'exits_by_reason':26s} {s['exits_by_reason']}")


def save(sim: Sim, s: dict, bench: pl.DataFrame) -> None:
    RESULTS.mkdir(exist_ok=True)
    n = sim.cfg.out_name
    pl.DataFrame(sim.daily).write_csv(RESULTS / f"daily_{n}.csv")
    pl.DataFrame(sim.trades).write_csv(RESULTS / f"trades_{n}.csv")
    bench.write_csv(RESULTS / f"benchmark_{n}.csv")
    (RESULTS / f"stats_{n}.json").write_text(json.dumps(s, indent=2, default=str))


def run(cfg: Config, panel: pl.DataFrame | None = None, quiet: bool = False):
    panel = panel if panel is not None else load_panel()
    df = panel.filter(pl.col("date") >= pl.lit(cfg.start).str.to_date())
    df = add_signals(df, cfg)
    sim = simulate(df, cfg)
    bench = benchmark_buy_hold(df, cfg)
    s = stats(sim, bench)
    if not quiet:
        print_stats(s)
    save(sim, s, bench)
    return sim, bench, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2016-01-01")
    ap.add_argument("--capital", type=float, default=1_000_000)
    ap.add_argument("--stop-mode", choices=("realistic", "ideal"), default="realistic")
    ap.add_argument("--portfolio-stop", type=float, default=0.02, help="0 disables the portfolio-level stop")
    ap.add_argument("--no-costs", action="store_true")
    ap.add_argument("--lookback", type=int, default=10)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    cfg = Config(start=a.start, capital=a.capital, stop_mode=a.stop_mode,
                 portfolio_stop=a.portfolio_stop or None, use_costs=not a.no_costs,
                 lookback=a.lookback,
                 out_name=a.name or f"{a.stop_mode}{'_nocosts' if a.no_costs else ''}")
    run(cfg)


if __name__ == "__main__":
    main()
