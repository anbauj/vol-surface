"""Save today's SPX chain and any missing recent NIFTY days."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from volsurf import data

ap = argparse.ArgumentParser()
ap.add_argument("--nifty-days", type=int, default=5, help="weekdays to look back (0 = skip NIFTY)")
ap.add_argument("--open-only", action="store_true",
                help="save SPX only while the US market is open, so holidays do not store old quotes as new")
a = ap.parse_args()
failed = []
try:
    if (data.DATA / "spx" / f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d}.csv.gz").exists():
        print("SPX already saved today; delete the file to download again")
    else:
        spx = data.fetch_spx()
        state = spx.market_state.iloc[0]
        if a.open_only and state != "REGULAR":
            print("SPX not saved: market state is", state)
        else:
            print("SPX", len(spx), "rows ->", data.save(spx, "spx").name, state)
except Exception as e:
    failed.append(f"SPX: {e!r}")
for d in pd.bdate_range(end=pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize(), periods=a.nifty_days):
    if (data.DATA / "nifty" / f"{d:%Y-%m-%d}.csv.gz").exists():
        continue
    try:
        n = data.fetch_nifty(d)
        print("NIFTY", f"{d:%Y-%m-%d}", "not published" if n is None else f"{len(n)} rows")
        if n is not None and len(n):
            data.save(n, "nifty")
    except Exception as e:
        failed.append(f"NIFTY {d:%Y-%m-%d}: {e!r}")
if failed:
    sys.exit("FAILED: " + "; ".join(failed))
