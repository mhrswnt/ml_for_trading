"""Build the combined price panel for the fixed universe from two possible sources.

  --source bhav   read NSE bhavcopy zips (../data/raw/YYYY/*.zip), full history 2005..now
  --source angel  read data/raw/{SYMBOL}.csv.gz files written by download_prices.py

Both sources store RAW exchange prices, unadjusted for splits/bonuses. A 1:1 bonus would
otherwise look like a -50% day and corrupt a 10-day return ranking, so we back-adjust:

  * flag a day when the overnight open-vs-previous-close move is large (|log| > 0.35)
    AND open/high/low/close all moved by the same ratio (a corporate action scales all
    four by the factor; a genuine crash does not),
  * factor = geometric mean of the four overnight ratios,
  * every bar BEFORE the ex-date is divided by the cumulative product of later factors.

Dividends are NOT adjusted (broker/bhavcopy data has no record of them): reported returns
are price returns, understating true total return by roughly the ~1-2%/yr dividend yield
of these large caps. Flagged days are written to data/adjust_log.csv for manual checking.

    python build_prices.py --source bhav
    python build_prices.py --source angel --start 2016-01-01

Writes data/prices.parquet  (date, symbol, open, high, low, close, volume, value)
"""
import argparse
import io
import zipfile
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BHAV = HERE.parent / "data" / "raw"

BHAV_COLS = {
    "legacy": {"SYMBOL": "symbol", "SERIES": "series", "OPEN": "open", "HIGH": "high",
               "LOW": "low", "CLOSE": "close", "TOTTRDQTY": "volume", "TOTTRDVAL": "value"},
    "udiff": {"TckrSymb": "symbol", "SctySrs": "series", "OpnPric": "open", "HghPric": "high",
              "LwPric": "low", "ClsPric": "close", "TtlTradgVol": "volume", "TtlTrfVal": "value"},
}
KEEP_SERIES = {"EQ", "BE"}
MIN_LOG_JUMP = 0.35   # |log(open/prev_close)| above this is a candidate action day
CONSIST_TOL = 0.08    # the 4 overnight logs must agree within this to call it an action


def load_bhav(symbols: set[str]) -> pl.DataFrame:
    files = sorted(BHAV.glob("*/*.zip"))
    if not files:
        raise SystemExit(f"No bhavcopy zips under {BHAV}")
    parts, bad = [], []
    for i, p in enumerate(files, 1):
        try:
            with zipfile.ZipFile(p) as z:
                name = z.namelist()[0]
                df = pl.read_csv(io.BytesIO(z.read(name)), infer_schema_length=0)
            kind = "legacy" if "SYMBOL" in df.columns else "udiff"
            df = df.rename({k: v for k, v in BHAV_COLS[kind].items() if k in df.columns})
            cols = [c for c in ("symbol", "series", "open", "high", "low", "close", "volume", "value") if c in df.columns]
            df = (df.select(cols)
                    .filter((pl.col("series").is_in(sorted(KEEP_SERIES))) & (pl.col("symbol").is_in(sorted(symbols)))))
            if df.height:
                df = df.with_columns(pl.lit(f"{p.name[:4]}-{p.name[4:6]}-{p.name[6:8]}").str.to_date().alias("date"))
                parts.append(df)
        except Exception as e:  # keep going, report at the end
            bad.append((p.name, repr(e)))
        if i % 500 == 0:
            print(f"  {i}/{len(files)} zips")
    if bad:
        print(f"{len(bad)} unreadable files, first few:", bad[:5])
    return pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()


def load_angel(symbols: set[str]) -> pl.DataFrame:
    parts = []
    for p in sorted((DATA / "raw").glob("*.csv.gz")):
        sym = p.name.removesuffix(".csv.gz")
        if sym not in symbols:
            continue
        df = pl.read_csv(p)
        df = df.with_columns(pl.lit(sym).alias("symbol"))
        if "value" not in df.columns:
            df = df.with_columns((pl.col("close") * pl.col("volume")).alias("value"))
        parts.append(df.select("date", "symbol", "open", "high", "low", "close", "volume", "value"))
    return pl.concat(parts, how="vertical_relaxed") if parts else pl.DataFrame()


def numeric(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        *(pl.col(c).cast(pl.String).str.replace_all(",", "").cast(pl.Float64) for c in ("open", "high", "low", "close", "volume", "value"))
    ).filter(
        pl.col("close").is_not_null() & (pl.col("close") > 0) & (pl.col("open") > 0)
        & (pl.col("high") >= pl.col("low")) & (pl.col("high") >= pl.col("close")) & (pl.col("low") <= pl.col("close"))
    )


def adjust_corporate_actions(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Back-adjust raw OHLC for splits/bonuses. Returns (adjusted, action_log)."""
    out = df.sort("date", "symbol")
    chunks, flag_rows = [], []

    for (sym,), g in out.group_by("symbol", maintain_order=True):
        g = g.sort("date").with_columns(pl.col("close").shift(1).alias("pc"),
                                        pl.col("date").shift(1).alias("pc_date"))
        r_open = (g["open"] / g["pc"]).log()
        r_high = (g["high"] / g["pc"]).log()
        r_low = (g["low"] / g["pc"]).log()
        r_close = (g["close"] / g["pc"]).log()
        stacked = pl.DataFrame({"o": r_open, "h": r_high, "l": r_low, "c": r_close})
        spread = stacked.select((pl.max_horizontal(pl.all()) - pl.min_horizontal(pl.all())).alias("s")).to_series()
        # a data gap (suspension, missing files) makes the first day back look like a split:
        # only call it an action when the previous bar is recent
        gap_ok = ((g["date"] - g["pc_date"]).dt.total_days() <= 14).fill_null(False)
        suspect = ((r_open.abs() > MIN_LOG_JUMP) & (spread <= CONSIST_TOL) & gap_ok).fill_null(False)
        factor = pl.when(suspect).then((r_open + r_high + r_low + r_close) / 4.0).otherwise(0.0).exp().clip(0.05, 20.0).fill_null(1.0)
        g = g.with_columns(suspect.alias("action"), factor.alias("factor"))

        f = g["factor"].to_list()
        cum, run = [], 1.0
        for x in reversed(f):  # back-adjust: bars before an ex-date are scaled by later factors
            cum.insert(0, run)
            run *= x
        g = g.with_columns(pl.Series("cum_adj", cum))
        # keep BOTH series: adjusted OHLC for signals/benchmark, raw OHLC for trading fills
        for c in ("open", "high", "low", "close"):
            g = (g.with_columns((pl.col(c) / pl.col("cum_adj")).round(2).alias(f"adj_{c}")))
        g = g.with_columns(pl.col("cum_adj").round(6).alias("cum_adj")).drop("cum_adj")
        chunks.append(g)

        for r in g.filter("action").iter_rows(named=True):
            flag_rows.append(dict(symbol=sym, date=r["date"], factor=round(r["factor"], 4),
                                  open_over_prev=round(r["open"] / r["pc"], 4),
                                  close_over_prev=round(r["close"] / r["pc"], 4)))

    adj = pl.concat(chunks, how="vertical")
    log = pl.DataFrame(flag_rows)
    if log.height:
        (DATA / "adjust_log.csv").write_text(log.write_csv())
    return adj, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("bhav", "angel"), default="bhav")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--reload", action="store_true", help="re-read the raw source instead of the cache")
    a = ap.parse_args()

    uni = pl.read_csv(DATA / "universe.csv")["symbol"].to_list()
    print(f"universe: {len(uni)} stocks")
    cache = DATA / f"raw_panel_{a.source}.parquet"
    if cache.exists() and not a.reload:
        print(f"reading cached raw panel {cache} (--reload to re-read the source)")
        df = pl.read_parquet(cache)
    else:
        df = load_bhav(set(uni)) if a.source == "bhav" else load_angel(set(uni))
        if df.is_empty():
            raise SystemExit("no rows read")
        df = numeric(df)
        df = df.sort("value").group_by("date", "symbol", maintain_order=True).last()  # EQ/BE duplicate on one day
        df = df.sort("date", "symbol")
        df.write_parquet(cache)
        print(f"cached raw panel -> {cache}")
    if a.start:
        df = df.filter(pl.col("date") >= pl.lit(a.start).str.to_date())
    if a.end:
        df = df.filter(pl.col("date") <= pl.lit(a.end).str.to_date())

    df, log = adjust_corporate_actions(df)
    df = df.drop("series", "action", strict=False)   # keep `factor`: the sim needs it to adjust positions

    DATA.mkdir(exist_ok=True)
    df.write_parquet(DATA / "prices.parquet")
    print(f"wrote {DATA / 'prices.parquet'}: {df.height:,} rows, {df['symbol'].n_unique()} symbols, "
          f"{df['date'].min()} .. {df['date'].max()}")
    per = (df.group_by("symbol").agg(first=pl.col("date").min(), last=pl.col("date").max(), n=pl.len())
             .sort("symbol"))
    print(per)
    if log.height:
        print(f"\ncorporate-action days flagged: {log.height} (see data/adjust_log.csv)")
        print(log.sort("symbol", "date"))


if __name__ == "__main__":
    main()
