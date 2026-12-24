"""Write docs/data.js, the data behind the interactive page, from the results of Stages 2 to 4.

    python export_site.py --spx-day 2026-12-24 --nifty-day 2026-12-23 --end 2026-12-24

It is a script and not a JSON file so that docs/index.html also works when opened straight from disk.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_stage4 as R
from volsurf import data
from volsurf import hedging as hg
from volsurf.clean import build_smiles
from volsurf.heston import NAMES, usable
from volsurf.screen import screen
from volsurf.svi import PARAMS

ROOT = Path(__file__).parent
HESTON_DAYS = (7, 30, 90, 180, 365, 730)
r4 = lambda x: [round(float(v), 4) for v in x]
r6 = lambda x: [float(f"{v:.6g}") for v in x]


def surface(market, day, min_price):
    fits = pd.read_csv(ROOT / f"results/stage2_{market}_fits.csv").query("model == 'arbitrage_free_svi'")
    v, _ = screen(build_smiles(data.load(market, day))[0], min_price)
    out = []
    for f in fits.sort_values("T").itertuples():
        q = v[(v.root == f.root) & (v.expiry == f.expiry)].sort_values("k")
        assert len(q) == f.n
        out.append(dict(root=f.root, expiry=f.expiry, T=float(f"{f.T:.8g}"), days=round(f.days, 2), F=round(f.F, 2), svi=r6(getattr(f, p) for p in PARAMS),
                        k=r4(q.k), iv=r4(100 * q.iv)))
    return out, v


def heston(v, slices):
    """The six smiles the page fits, limited to quotes with at least 1% delta as in Stage 3."""
    fits = json.loads((ROOT / "results/stage3_summary.json").read_text())["spx_fits"]
    pick = []
    for d in HESTON_DAYS:
        s = min(slices, key=lambda s: abs(s["days"] - d))
        q = usable(v[(v.root == s["root"]) & (v.expiry == s["expiry"])].sort_values("k"))
        pick.append(dict(expiry=s["expiry"], T=s["T"], days=s["days"], k=r4(q.k), iv=r4(100 * q.iv)))
    return dict(smiles=pick, presets={name: r6(f[n] for n in NAMES) for name, f in fits.items()})


def book(t, lags):
    """Monthly averages of everything the page needs to rebuild the profit at any cost level."""
    h = hg.hedge(t)
    gross = hg.pnl(t, h)
    d = pd.DataFrame(dict(unhedged=hg.pnl(t, 0 * h), hedged=gross, turnover=gross - hg.pnl(t, h, 1.0), premium=t.premium / t.F[:, 0]), t.entry)
    g = d.groupby(t.entry.to_period("M"))
    m = g.mean()
    return dict(month=[str(i) for i in m.index], n=[int(x) for x in g.size()], lags=lags, **{c: r6(100 * m[c]) for c in m})


def hedging(end):
    out, _, raw = R.compute(end)
    t, tn, s, nr = (raw[k] for k in ("t", "tn", "s", "nr"))
    vix = nr.india_vix.to_numpy()
    at_vix = tn._replace(iv=vix, vol=tn.vol * (vix / tn.iv)[:, None], premium=hg.straddle(tn.F[:, 0], tn.K, tn.tau[:, 0], vix))
    return dict(costs={k: dict(futures_bp=1e4 * f, option_pct=100 * o) for k, (f, o) in R.COST.items()},
                SPX=dict(real=book(t, 2), index=book(R.ladder(s, s.vol, t.entry[0]), 2)), NIFTY=dict(real=book(tn, 1), index=book(at_vix, 1)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--spx-day", required=True)
    ap.add_argument("--nifty-day", required=True)
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    spx, v = surface("spx", a.spx_day, 0.25)
    nifty, _ = surface("nifty", a.nifty_day, 1.0)
    site = dict(spx_day=a.spx_day, nifty_day=a.nifty_day, surfaces=dict(SPX=spx, NIFTY=nifty), heston=heston(v, spx), hedging=hedging(a.end))
    path = ROOT / "docs/data.js"
    path.write_text("const DATA = " + json.dumps(site, separators=(",", ":")) + ";\nif (typeof module !== 'undefined') module.exports = DATA;\n", encoding="utf-8")
    print("wrote", path.name, round(path.stat().st_size / 1024), "KB |", len(spx), "SPX and", len(nifty), "NIFTY expiries")
