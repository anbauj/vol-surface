"""Download past NIFTY option days from the NSE archive into data/nifty_history (not committed).

    python fetch_nifty_history.py --end 2026-12-23 --days 45
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from volsurf import data

ap = argparse.ArgumentParser()
ap.add_argument("--end", required=True, help="last day, YYYY-MM-DD")
ap.add_argument("--days", type=int, default=45, help="trading days wanted")
a = ap.parse_args()
have, day = 0, pd.Timestamp(a.end)
while have < a.days and day > pd.Timestamp(a.end) - pd.Timedelta(days=2 * a.days + 10):
    if day.weekday() < 5:
        if (data.DATA / "nifty_history" / f"{day:%Y-%m-%d}.csv.gz").exists():
            have += 1
        else:
            d = data.fetch_nifty(day)
            if d is not None and len(d):  # None: market holiday
                data.save(d, "nifty_history")
                have += 1
            time.sleep(0.5)  # be gentle with the archive
    day -= pd.Timedelta(days=1)
print(have, "days saved, back to", f"{day + pd.Timedelta(days=1):%Y-%m-%d}")
