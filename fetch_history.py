"""Download the long price histories used by Stage 4 into data/history (not committed).

    python fetch_history.py --end 2026-12-24

index_<end>.csv     daily closes: S&P 500, its total-return index, VIX, 13-week T-bill, NIFTY, India VIX, PutWrite (Yahoo Finance)
cboe_<name>_<end>.csv   Cboe's PutWrite and BuyWrite indices, which sell real monthly at-the-money S&P 500 options
nifty_rolls/        NSE closing prices of NIFTY options and futures on each monthly expiry day since 2008,
                    for the contract that expires a month later, plus the settlement price of the expiring future
"""
import argparse
import io
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).parent / "src"))
from volsurf import data

OUT = data.DATA / "history"
OLD = "https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{:%Y}/{}/fo{}bhav.csv.zip"
CBOE = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
UA = {"User-Agent": "Mozilla/5.0"}
INDEX = {"^GSPC": "spx", "^SP500TR": "spx_tr", "^VIX": "vix", "^IRX": "tbill", "^NSEI": "nifty", "^INDIAVIX": "india_vix", "^PUT": "put_index"}


def write_new(df, path, **kw):
    if path.exists():  # results depend on these files, so never replace one
        return print("already saved:", path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, **kw)
    print("saved", path.name, len(df), "rows")


def nse_day(day):
    """NIFTY futures and options of one day in one layout, or None on a holiday."""
    new = day >= pd.Timestamp("2024-07-08")  # NSE changed its file format
    tag = f"{day:%d%b%Y}".upper()
    url = data.NSE_URL.format(day) if new else OLD.format(day, tag[2:5], tag)
    r = data._retry(lambda: requests.get(url, timeout=30, headers=UA))
    if r.status_code == 404:
        return None
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        raw = pd.read_csv(z.open(z.namelist()[0]))
    if new:
        d = raw[raw.TckrSymb == "NIFTY"]
        cols = dict(kind=d.FinInstrmTp.map({"IDF": "F", "IDO": "O"}), expiry=pd.to_datetime(d.XpryDt), strike=d.StrkPric,
                    type=d.OptnTp, close=d.ClsPric, settle=d.SttlmPric, volume=d.TtlTradgVol, open_interest=d.OpnIntrst)
    else:
        d = raw[raw.SYMBOL == "NIFTY"]
        cols = dict(kind=d.INSTRUMENT.map({"FUTIDX": "F", "OPTIDX": "O"}), expiry=pd.to_datetime(d.EXPIRY_DT, format="%d-%b-%Y"),
                    strike=d.STRIKE_PR, type=d.OPTION_TYP, close=d.CLOSE, settle=d.SETTLE_PR, volume=d.CONTRACTS, open_interest=d.OPEN_INT)
    return pd.DataFrame(cols).dropna(subset=["kind"])


def nifty_rolls(end):
    """Walk from expiry to expiry: each day's futures list says when the next monthly contract ends."""
    folder, day = OUT / "nifty_rolls", pd.Timestamp("2008-03-27")
    folder.mkdir(parents=True, exist_ok=True)
    while day <= end:
        path = next((p for p in (folder / f"{day - pd.Timedelta(days=b):%Y-%m-%d}.csv.gz" for b in range(5)) if p.exists()), None)
        if path is None:
            for back in range(5):  # an expiry that turned out to be a holiday moves to the day before
                actual = day - pd.Timedelta(days=back)
                d = nse_day(actual)
                time.sleep(0.4)  # be gentle with the archive
                if d is not None:
                    break
            nxt = min(e for e in d[d.kind == "F"].expiry if e > day)
            path = folder / f"{actual:%Y-%m-%d}.csv.gz"
            d[(d.expiry == nxt) | ((d.kind == "F") & (d.expiry < nxt))].to_csv(path, index=False)
        day = pd.to_datetime(pd.read_csv(path, usecols=["expiry"]).expiry).max()
    print("NIFTY roll days saved:", len(list(folder.glob("*.csv.gz"))))


if __name__ == "__main__":
    import yfinance as yf

    ap = argparse.ArgumentParser()
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    end = pd.Timestamp(a.end)
    idx = data._retry(lambda: yf.download(list(INDEX), start="1989-12-01", end=end + pd.Timedelta(days=1), progress=False, auto_adjust=False)["Close"])
    write_new(idx.rename(columns=INDEX)[list(INDEX.values())], OUT / f"index_{a.end}.csv")
    for name in ("PUT", "BXM"):
        r = data._retry(lambda: requests.get(CBOE.format(name), timeout=30, headers=UA))
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        write_new(d.set_index(d.columns[0]), OUT / f"cboe_{name}_{a.end}.csv")
    nifty_rolls(end)
