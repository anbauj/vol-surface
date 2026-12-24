"""Stage 1: clean saved SPX and NIFTY chains (latest by default), compute implied vols, draw charts."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from volsurf import data
from volsurf.clean import build_smiles, vix_style

sys.stdout.reconfigure(encoding="utf-8")
FIG, OUT = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": .25, "font.size": 10, "savefig.dpi": 150, "savefig.bbox": "tight"})
BLUE, ORANGE = "#2563eb", "#ea580c"


def nearest(s, days):
    return s.iloc[(s.days - days).abs().argmin()]


def pick(v, row):
    return v[(v.root == row.root) & (v.expiry == row.expiry)]


ap = argparse.ArgumentParser()
ap.add_argument("--spx-day", help="saved day to use, YYYY-MM-DD (default: latest)")
ap.add_argument("--nifty-day", help="saved day to use, YYYY-MM-DD (default: latest)")
args = ap.parse_args()

res, summary = {}, {}
for m in ("spx", "nifty"):
    raw = data.load(m, getattr(args, f"{m}_day"))
    v, s, log = build_smiles(raw)
    assert len(v) + sum(log.values()) == len(raw), "rows unaccounted for"
    v.to_csv(OUT / f"{m}_implied_vols.csv", index=False)
    s.to_csv(OUT / f"{m}_slices.csv", index=False)
    res[m] = v, s
    summary[m] = {"quote_time": str(raw.quote_time.min()), "raw_rows": len(raw), "clean_vols": len(v),
                  "slices": len(s), "removed": log}
    if m == "spx":
        summary[m]["vix_rebuilt"], summary[m]["vix_published"] = vix_style(raw, s), float(raw.vix.iloc[0])
        print("VIX rebuilt %.2f, published %.2f at %s" % (vix_style(raw, s), raw.vix.iloc[0], raw.vix_time.iloc[0]))
    print(f"\n=== {m.upper()} {summary[m]['quote_time']}: {len(raw)} rows -> {len(v)} vols, {len(s)} slices")
    print(json.dumps(log, indent=1))
    print(s[["root", "expiry", "days", "F", "rate", "rate_source", "F_spread_bp", "n", "atm", "rr25"]].round(4).to_string())
(OUT / "stage1_summary.json").write_text(json.dumps(summary, indent=2))

# 1. SPX smiles, with the bid-ask range in vol
v, s = res["spx"]
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, d in zip(axes.flat, (7, 30, 90, 180, 365, 730)):
    row = nearest(s, d)
    q = pick(v, row)
    w = 4 * row.atm * np.sqrt(row["T"])
    q = q[q.k.between(-1.5 * w, w)]
    ax.fill_between(q.k, 100 * q.iv_bid, 100 * q.iv_ask, color=BLUE, alpha=.25, lw=0, label="bid–ask range")
    ax.plot(q.k, 100 * q.iv, ".", ms=3, color=BLUE, label="mid")
    ax.axvline(0, color="grey", lw=.8, ls="--")
    ax.set_title(f"{row.expiry} ({row.days:.0f} days)")
for ax in axes[1]:
    ax.set_xlabel("log-moneyness ln(K/F)")
for ax in axes[:, 0]:
    ax.set_ylabel("implied vol (%)")
axes[0, 0].legend(frameon=False)
fig.suptitle("SPX implied-vol smiles")
fig.tight_layout()
fig.savefig(FIG / "spx_smiles.png")

# 2. Term structure and skew, both markets
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for m, c in (("spx", BLUE), ("nifty", ORANGE)):
    t = res[m][1]
    axes[0].plot(t.days, 100 * t.atm, "o-", ms=3, color=c, label=m.upper())
    axes[1].plot(t.days, 100 * t.rr25, "o-", ms=3, color=c, label=m.upper())
for ax, t in zip(axes, ("At-the-money implied vol (%)", "Skew: 25Δ put vol − 25Δ call vol (points)")):
    ax.set(xscale="log", title=t, xlabel="days to expiry (log scale)")
    ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "term_structure_and_skew.png")

# 3. SPX vs NIFTY smile near 30 days, in standard deviations
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for m, c in (("spx", BLUE), ("nifty", ORANGE)):
    row = nearest(res[m][1], 30)
    q = pick(res[m][0], row)
    z = q.k / (row.atm * np.sqrt(row["T"]))
    i = z.between(-4, 3)
    ax.plot(z[i], q.iv[i] / row.atm, ".-", ms=4, lw=.8, color=c, label=f"{m.upper()} {row.expiry} (ATM {100*row.atm:.1f}%)")
ax.set(xlabel="strike distance from forward (ATM standard deviations)", ylabel="implied vol ÷ ATM vol",
       title="Smile shape, about 30 days to expiry")
ax.legend(frameon=False)
fig.savefig(FIG / "spx_vs_nifty.png")

# 4. SPX surface (raw interpolation; the arbitrage-free fit is Stage 2)
grid = np.linspace(-.3, .12, 60)
rows = []
for _, r in s[s.days.between(14, 760)].iterrows():
    q = pick(v, r)
    y = np.interp(grid, q.k, q.iv)
    y[(grid < q.k.min()) | (grid > q.k.max())] = np.nan
    rows.append((r.days, 100 * y))
fig = plt.figure(figsize=(9, 6.5))
ax = fig.add_subplot(projection="3d")
X, Y = np.meshgrid(grid, [np.log10(r[0]) for r in rows])
Z = np.array([r[1] for r in rows])
ax.plot_surface(X, Y, Z, cmap="viridis", lw=0, vmin=np.nanmin(Z), vmax=np.nanmax(Z))
ax.set_yticks(np.log10([14, 30, 90, 180, 365, 730]), ["14d", "30d", "90d", "180d", "1y", "2y"])
ax.set(xlabel="ln(K/F)", zlabel="implied vol (%)", title="SPX implied-vol surface (market quotes, unsmoothed)")
ax.view_init(24, -55)
fig.savefig(FIG / "spx_surface.png")
