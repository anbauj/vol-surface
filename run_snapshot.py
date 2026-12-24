"""Save today's SPX chain and any missing recent NIFTY days."""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from volsurf import data

ap = argparse.ArgumentParser()
ap.add_argument("--nifty-days", type=int, default=5, help="weekdays to look back")
a = ap.parse_args()
failed = []
try:
    spx = data.fetch_spx()
    print("SPX", len(spx), "rows ->", data.save(spx, "spx").name, spx.market_state.iloc[0])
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
