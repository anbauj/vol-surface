"""Download raw option data and store it as dated snapshots.

SPX   : live bid/ask chain from Yahoo Finance (current chain only, no history).
NIFTY : NSE end-of-day F&O archive ("bhavcopy"), available for past dates.
"""
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
NSE_URL = ("https://nsearchives.nseindia.com/content/fo/"
           "BhavCopy_NSE_FO_0_0_0_{:%Y%m%d}_F_0000.csv.zip")


def _retry(fn, tries=4):
    for i in range(tries):
        try:
            return fn()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def expiry_time(root, expiry):
    """SPX monthlies settle at the open, SPXW at the close, NIFTY at 15:30 IST."""
    if root == "NIFTY":
        return pd.Timestamp(f"{expiry} 15:30", tz="Asia/Kolkata").tz_convert("UTC")
    clock = "09:30" if root == "SPX" else "16:00"
    return pd.Timestamp(f"{expiry} {clock}", tz="America/New_York").tz_convert("UTC")


def fetch_spx(workers=4):
    import yfinance as yf

    expiries = _retry(lambda: yf.Ticker("^SPX").options)
    if not expiries:
        raise RuntimeError("Yahoo returned no SPX expiries")

    def one(e):
        ch = _retry(lambda: yf.Ticker("^SPX").option_chain(e))
        now = pd.Timestamp.now(tz="UTC")
        df = pd.concat([ch.calls.assign(is_call=True), ch.puts.assign(is_call=False)])
        df["expiry"], df["quote_time"] = e, now
        df["spot"] = ch.underlying.get("regularMarketPrice")
        df["market_state"] = ch.underlying.get("marketState")
        return df

    with ThreadPoolExecutor(workers) as ex:
        df = pd.concat(ex.map(one, expiries), ignore_index=True)
    df["root"] = df.contractSymbol.str.extract(r"^([A-Z]+)", expand=False)
    irx = _retry(lambda: yf.Ticker("^IRX").history(period="10d").Close.dropna())
    df["rate"] = float(irx.iloc[-1]) / 100
    vix = _retry(lambda: yf.Ticker("^VIX").history(period="1d", interval="1m").Close.dropna())
    df["vix"], df["vix_time"] = float(vix.iloc[-1]), vix.index[-1].tz_convert("UTC")
    return df.rename(columns={"openInterest": "open_interest", "lastPrice": "last"})[
        ["root", "expiry", "strike", "is_call", "bid", "ask", "last", "volume",
         "open_interest", "spot", "rate", "vix", "vix_time", "market_state", "quote_time"]]


def fetch_nifty(date, rate=0.055):
    """One day of NIFTY index options. `rate` is only a fallback discount rate."""
    import requests

    r = _retry(lambda: requests.get(NSE_URL.format(date), timeout=30,
                                    headers={"User-Agent": "Mozilla/5.0"}))
    if r.status_code == 404:
        return None  # holiday or not published yet
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        raw = pd.read_csv(z.open(z.namelist()[0]))
    d = raw[(raw.TckrSymb == "NIFTY") & (raw.FinInstrmTp == "IDO")]
    return pd.DataFrame({
        "root": "NIFTY", "expiry": d.XpryDt, "strike": d.StrkPric,
        "is_call": d.OptnTp == "CE", "last": d.ClsPric, "volume": d.TtlTradgVol,
        "open_interest": d.OpnIntrst, "spot": d.UndrlygPric, "rate": rate,
        "quote_time": pd.Timestamp(f"{date:%Y-%m-%d} 15:30", tz="Asia/Kolkata").tz_convert("UTC"),
    }).reset_index(drop=True)


def save(df, market):
    day = df.quote_time.min().strftime("%Y-%m-%d")
    path = DATA / market / f"{day}.csv.gz"
    if path.exists():  # published numbers depend on saved days, so never replace one
        raise FileExistsError(f"{path} is already saved")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load(market, day=None):
    files = sorted((DATA / market).glob("*.csv.gz"))
    path = DATA / market / f"{day}.csv.gz" if day else files[-1]
    df = pd.read_csv(path)
    df["quote_time"] = pd.to_datetime(df.quote_time, utc=True, format="ISO8601")
    return df
