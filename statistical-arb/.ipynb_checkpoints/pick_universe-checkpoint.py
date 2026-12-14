"""Pick the fixed stock list for the backtest from the NSE bhavcopy panel.

Rule : the N most liquid NSE stocks measured over the 12 months
BEFORE the backtest starts, chosen without hindsight. Liquidity = median daily traded
value (price x qty, split-proof) in the selection window.

    python pick_universe.py                    # top 28, window = year before --start
    python pick_universe.py --top 28 --start 2016-01-01

Reads  ../data/panel.pkl   (written by ../build_universe.py)
Writes data/universe.csv   columns: rank, symbol, median_daily_value_cr, days_traded
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent / "data" / "panel.pkl"
OUT = HERE / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=28)
    ap.add_argument("--start", default="2016-01-01", help="backtest start; window is the year before this")
    ap.add_argument("--panel", default=str(PANEL))
    a = ap.parse_args()

    start = pd.Timestamp(a.start)
    win_start, win_end = start - pd.DateOffset(years=1), start - pd.Timedelta(days=1)

    df = pd.read_pickle(a.panel)
    w = df[(df["date"] >= win_start) & (df["date"] <= win_end) & (df["series"].isin(["EQ", "BE"]))]
    g = w.groupby("symbol").agg(median_daily_value_cr=("value", "median"), days_traded=("date", "nunique"))
    g["median_daily_value_cr"] = (g["median_daily_value_cr"] / 1e7).round(2)
    g = g[g["days_traded"] >= 100].sort_values("median_daily_value_cr", ascending=False).head(a.top)
    g.insert(0, "rank", range(1, len(g) + 1))

    OUT.mkdir(exist_ok=True)
    g.reset_index().to_csv(OUT / "universe.csv", index=False)
    print(f"window {win_start.date()} .. {win_end.date()}  ->  {len(g)} stocks -> {OUT / 'universe.csv'}")
    print(", ".join(g.index))


if __name__ == "__main__":
    main()
