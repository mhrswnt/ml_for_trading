"""Bulk-download daily candles for the universe from the Angel One SmartAPI.

Logs in with the keys in .env and a TOTP prompt, then loops over every stock in
data/universe.csv, one 365-day chunk at a time, resume-safe (skips stocks already saved).

    python download_prices.py                 # download all, asked for a TOTP code once
    python download_prices.py --start 2015-01-01 --refresh

Writes data/raw/{SYMBOL}.csv.gz  (date, open, high, low, close, volume)
Then:  python build_prices.py --source angel
"""
import argparse
import os
import socket
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BASE_URL = "https://apiconnect.angelone.in"
CANDLES_URL = f"{BASE_URL}/rest/secure/angelbroking/historical/v1/getCandleData"
MASTER_URL = "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"

load_dotenv()

# symbols renamed since 2015: old NSE symbol -> the symbol the broker knows today
RENAMES = {"APSEZ": "ADANIPORTS", "CAIRN": None, "HDFC": None}  # None = gone from the exchange


def local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def mac():
    n = uuid.getnode()
    return ":".join(f"{(n >> i) & 0xff:02x}" for i in range(40, -1, -8))


def login() -> dict:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-UserType": "USER",
        "X-SourceID": "WEB",
        "X-ClientLocalIP": local_ip(),
        "X-ClientPublicIP": requests.get("https://api.ipify.org", timeout=5).text.strip(),
        "X-MACAddress": mac(),
        "X-PrivateKey": os.getenv("ANGEL_API_KEY"),
    }
    totp = os.getenv("ANGEL_TOTP") or input("Current TOTP code: ").strip()
    r = requests.post(
        f"{BASE_URL}/rest/auth/angelbroking/user/v1/loginByPassword",
        json={"clientcode": os.getenv("ANGEL_CLIENT_ID"), "password": os.getenv("ANGEL_PIN"), "totp": totp},
        headers=headers, timeout=10,
    )
    body = r.json()
    if not body.get("status"):
        raise SystemExit(f"Login failed: {body.get('message')} ({body.get('errorcode')})")
    headers["Authorization"] = f"Bearer {body['data']['jwtToken']}"
    return headers


def token_map(headers: dict) -> dict:
    """NSE cash-market symbol -> instrument token, from the public scrip master."""
    p = DATA / "angel_master.json"
    if not p.exists():
        p.write_bytes(requests.get(MASTER_URL, timeout=30).content)
    master = pd.read_json(p, convert_dates=False)
    m = master[(master["exch_seg"] == "NSE") & (master["instrumenttype"].eq("") if "instrumenttype" in master else True)]
    m = m[m["symbol"].str.contains("-EQ$", na=False) | m["name"].notna()]
    m["base"] = m["symbol"].str.replace("-EQ$", "", regex=True)
    return dict(zip(m["base"], m["token"]))


def fetch_daily(headers, token, symbol, start, end, chunk_days=365, max_retries=5):
    rows, cur = [], start
    while cur <= end:
        chunk_end = min(cur + timedelta(days=chunk_days - 1), end)
        payload = {"exchange": "NSE", "symboltoken": str(token), "interval": "ONE_DAY",
                   "fromdate": cur.strftime("%Y-%m-%d") + " 09:00",
                   "todate": chunk_end.strftime("%Y-%m-%d") + " 15:30"}
        for attempt in range(1, max_retries + 1):
            try:
                r = requests.post(CANDLES_URL, json=payload, headers=headers, timeout=20)
                body = r.json()
            except ValueError:  # non-JSON body, e.g. a plain-text rate-limit message
                body = None
            if body and body.get("status"):
                rows.extend(body["data"])
                print(f"  {symbol} {cur.date()} -> {chunk_end.date()}: {len(body['data'])} candles")
                break
            print(f"  {symbol} attempt {attempt} failed for {cur.date()}: "
                  f"{getattr(r, 'status_code', '?')} {str(getattr(r, 'text', ''))[:120]}")
            time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"giving up on {symbol} from {cur.date()}")
        cur = chunk_end + timedelta(days=1)
        time.sleep(0.45)  # stay under the API rate limit
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    return df.drop_duplicates("date").sort_values("date").reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--refresh", action="store_true", help="re-download even if the file exists")
    a = ap.parse_args()

    uni = pd.read_csv(DATA / "universe.csv")["symbol"].tolist()
    (DATA / "raw").mkdir(exist_ok=True)
    # renames map to today's symbol; symbols mapped to None have left the exchange
    todo, skipped = [], []
    for s in uni:
        s2 = RENAMES.get(s, s)
        (skipped if s2 is None else todo).append(s2 if s2 else s)
    todo = list(dict.fromkeys(todo))
    if skipped:
        print("not on the exchange any more, skipped (bhavcopy still covers them):", skipped)

    headers = login()
    tmap = token_map(headers)
    start, end = datetime.fromisoformat(a.start), datetime.now()

    done = fail = 0
    for sym in todo:
        out = DATA / "raw" / f"{sym}.csv.gz"
        if out.exists() and not a.refresh:
            done += 1
            continue
        token = tmap.get(sym)
        if token is None:
            print(f"{sym}: no NSE token in the scrip master, skipped")
            fail += 1
            continue
        try:
            df = fetch_daily(headers, token, sym, start, end)
            if len(df):
                df.to_csv(out, index=False, compression="gzip")
                done += 1
            else:
                print(f"{sym}: no candles returned")
                fail += 1
        except Exception as e:
            print(f"{sym}: FAILED {e!r}")
            fail += 1
    print(f"\ndone: {done} ok (skipped existing: {done and not a.refresh}), {fail} failed")
    print("next: python build_prices.py --source angel --start 2015-01-01")


if __name__ == "__main__":
    main()
