"""Stage 2: arbitrage-free SVI and SSVI surfaces, and the risk-neutral density.

    python run_stage2.py --spx-day 2026-12-24 --nifty-day 2026-12-23
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from volsurf import data
from volsurf.arbitrage import prob_below, quote_butterflies, risk_neutral, surface_report
from volsurf.clean import build_smiles
from volsurf.screen import screen
from volsurf.svi import PARAMS, fit_free, fit_ssvi, fit_surface, svi_w

FIG, OUT = ROOT / "figures", ROOT / "results"
# floor: smallest pricing error we treat as real, in vol. NIFTY has no bid-ask, so it is wider.
MARKETS = {"spx": dict(floor=0.0005, min_price=0.25), "nifty": dict(floor=0.003, min_price=1.0)}


def params(f):
    return [f[c] for c in PARAMS]


def slice_of(v, f):
    return v[(v.root == f["root"]) & (v.expiry == f["expiry"])].sort_values("k")


def errors(v, fits):
    """Vol-point error of every quote, and its distance from the forward in ATM sd."""
    out = []
    for f in fits:
        q = slice_of(v, f)
        model = np.sqrt(np.maximum(svi_w(params(f), q.k.to_numpy()), 0) / f["T"])
        d = pd.DataFrame({"root": f["root"], "expiry": f["expiry"], "err": 100 * (model - q.iv.to_numpy()),
                          "z": q.k.to_numpy() / np.sqrt(svi_w(params(f), 0.0))})
        if "iv_ask" in q:
            d["half_spread"] = 50 * (q.iv_ask - q.iv_bid).to_numpy()
        out.append(d)
    return pd.concat(out, ignore_index=True)


def summarise(v, fits):
    rep, e = pd.DataFrame(surface_report(fits)), errors(v, fits)
    near = e.z.abs() <= 2
    return {"median_error": e.err.abs().median(), "p95_error": e.err.abs().quantile(.95),
            "median_error_within_2sd": e.err[near].abs().median(), "p95_error_within_2sd": e.err[near].abs().quantile(.95),
            "expiries": len(fits), "butterfly_fail_quoted": int((rep.min_g_quoted < 0).sum()),
            "butterfly_fail_anywhere": int((rep.min_g < 0).sum()),
            "calendar_fail_quoted": int((rep.calendar_gap_quoted > 0).sum()),
            "calendar_fail_anywhere": int((rep.calendar_gap > 0).sum()),
            "worst_calendar_gap_quoted": rep.calendar_gap_quoted.max()}


def nearest(fits, days, k_reach=None):
    ok = [f for f in fits if k_reach is None or f["k_min"] <= k_reach]
    return min(ok, key=lambda f: abs(f["days"] - days))


def fall_table(f):
    """Risk-neutral chance of a fall, against a lognormal with the same ATM vol."""
    p, atm = params(f), svi_w(params(f), 0.0)
    flat = [atm, 0.0, 0.0, 0.0, 1.0]
    return [{"fall_pct": d, "market": float(prob_below(p, np.log(1 - d / 100))),
             "lognormal": float(prob_below(flat, np.log(1 - d / 100))),
             "inside_quotes": bool(np.log(1 - d / 100) >= f["k_min"])} for d in (5, 10, 15, 20)]


def run(market, day, pool):
    cfg, raw = MARKETS[market], data.load(market, day)
    v0, s, _ = build_smiles(raw)
    v, screened = screen(v0, cfg["min_price"])
    s = s.merge(v[["root", "expiry"]].drop_duplicates())
    free = fit_free(v, s, cfg["floor"], pool)
    ssvi_job = pool.submit(fit_ssvi, v, s, cfg["floor"])
    svi = pool.submit(fit_surface, v, free, cfg["floor"]).result()
    ssvi_par, ssvi = ssvi_job.result()
    d30 = nearest(svi, 30, np.log(.82))
    n, mid, traded = quote_butterflies(v)
    e = errors(v, svi)
    summary = {
        "quote_time": str(raw.quote_time.min()), "vols_from_stage1": len(v0), "screened_out": screened, "vols_fitted": len(v),
        "quote_butterflies": {"checked": n, "violated_at_mid": mid, "violated_after_spread": traded if "ask" in v else None},
        "median_half_spread": e.half_spread.median() if "half_spread" in e else None,
        "free_svi": summarise(v, free), "arbitrage_free_svi": summarise(v, svi), "ssvi": summarise(v, ssvi),
        "ssvi_params": ssvi_par, "density_expiry": d30["expiry"], "density_days": d30["days"],
        "atm_vol": float(np.sqrt(svi_w(params(d30), 0.0) / d30["T"])), "falls": fall_table(d30)}
    rows = []
    for name, fits in (("free_svi", free), ("arbitrage_free_svi", svi), ("ssvi", ssvi)):
        med = errors(v, fits).assign(a=lambda x: x.err.abs()).groupby(["root", "expiry"]).a.median()
        for f, r in zip(fits, surface_report(fits)):
            rows.append({"model": name, **f, "median_error": med[(f["root"], f["expiry"])], **r})
    pd.DataFrame(rows).to_csv(OUT / f"stage2_{market}_fits.csv", index=False)
    return dict(v=v, free=free, svi=svi, ssvi=ssvi, d30=d30, summary=summary)


def charts(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#8a8a8a"
    ramp = LinearSegmentedColormap.from_list("blue", ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                         "font.size": 10, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 11,
                         "axes.edgecolor": MUTED, "lines.linewidth": 2})
    spx = res["spx"]

    # 1. Fits against quotes
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, d in zip(axes.flat, (7, 30, 90, 180, 365, 730)):
        f = nearest(spx["svi"], d)
        g = next(x for x in spx["ssvi"] if (x["root"], x["expiry"]) == (f["root"], f["expiry"]))
        q, sd = slice_of(spx["v"], f), np.sqrt(svi_w(params(f), 0.0))
        q = q[q.k.between(-7 * sd, 4 * sd)]
        k = np.linspace(q.k.min(), q.k.max(), 400)
        ax.plot(q.k, 100 * q.iv, "o", ms=3, color=MUTED, alpha=.6, mew=0, label="market quote")
        ax.plot(k, 100 * np.sqrt(svi_w(params(g), k) / f["T"]), color=ORANGE, ls="--", lw=1.6, label="SSVI (3 parameters, all expiries)")
        ax.plot(k, 100 * np.sqrt(svi_w(params(f), k) / f["T"]), color=BLUE, lw=1.8, label="arbitrage-free SVI (5 per expiry)")
        ax.set_title(f"{f['expiry']} ({f['days']:.0f} days)")
    for ax in axes[1]:
        ax.set_xlabel("log-moneyness ln(K/F)")
    for ax in axes[:, 0]:
        ax.set_ylabel("implied vol (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, .955))
    fig.suptitle("SPX: SVI follows each smile closely; SSVI is too stiff in the far wings", y=.995)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(FIG / "stage2_svi_fits.png")
    plt.close(fig)

    # 2. Calendar arbitrage: total-variance curves must not cross
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    pick = [i for i, f in enumerate(spx["svi"]) if 60 <= f["days"] <= 215]
    k = np.linspace(-1.2, .5, 500)
    for ax, key, title in zip(axes, ("free", "svi"), ("Unconstrained SVI: curves cross", "Arbitrage-free SVI: no crossings")):
        for j, i in enumerate(pick):
            f = spx[key][i]
            w, inside = svi_w(params(f), k), (k >= f["k_min"]) & (k <= f["k_max"])
            c = ramp(j / (len(pick) - 1))
            ax.plot(k, w, color=c, lw=.9, ls=":")
            ax.plot(np.where(inside, k, np.nan), w, color=c, lw=1.6)
        ax.set(title=title, xlabel="log-moneyness ln(K/F)", ylim=(0, .3))
    axes[0].set_ylabel("total variance (implied vol² × years)")
    sm = plt.cm.ScalarMappable(cmap=ramp, norm=plt.Normalize(spx["svi"][pick[0]]["days"], spx["svi"][pick[-1]]["days"]))
    fig.colorbar(sm, ax=axes, label="days to expiry", pad=.015)
    axes[1].plot([], [], color=INK, lw=1.6, label="strikes with quotes")
    axes[1].plot([], [], color=INK, lw=.9, ls=":", label="extrapolated")
    axes[1].legend(frameon=False, loc="upper right")
    fig.savefig(FIG / "stage2_calendar.png")
    plt.close(fig)

    # 3. Butterfly condition
    fig, ax = plt.subplots(figsize=(8, 4.4))
    from volsurf.svi import density_g, svi_derivs
    i = min(range(len(spx["free"])), key=lambda i: abs(spx["free"][i]["days"] - 36))
    k = np.linspace(-1.5, .9, 1200)
    for key, c, name in (("free", ORANGE, "unconstrained SVI"), ("svi", BLUE, "arbitrage-free SVI")):
        with np.errstate(all="ignore"):
            ax.plot(k, density_g(k, *svi_derivs(params(spx[key][i]), k)), color=c, label=name)
    f = spx["free"][i]
    ax.axhline(0, color=INK, lw=1)
    ax.axvspan(f["k_min"], f["k_max"], color=MUTED, alpha=.12, lw=0)
    ax.text(f["k_min"] + .02, .97, "strikes with quotes", color="#666666", va="top", transform=ax.get_xaxis_transform())
    ax.set(title=f"Butterfly check, SPX {f['expiry']}: below zero means a negative probability", xlabel="log-moneyness ln(K/F)", ylabel="g(k)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(.02, .9))
    fig.savefig(FIG / "stage2_butterfly.png")
    plt.close(fig)

    # 4. Surface
    fits = [f for f in spx["svi"] if 14 <= f["days"] <= 760]
    k = np.linspace(-.3, .12, 80)
    Z = np.array([100 * np.sqrt(svi_w(params(f), k) / f["T"]) for f in fits])
    X, Y = np.meshgrid(k, [np.log10(f["days"]) for f in fits])
    fig = plt.figure(figsize=(9, 6.5))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, Z, cmap=ramp, lw=0, rcount=60, ccount=80)
    ax.set_yticks(np.log10([14, 30, 90, 180, 365, 730]), ["14d", "30d", "90d", "180d", "1y", "2y"])
    ax.set(xlabel="ln(K/F)", zlabel="implied vol (%)")
    ax.set_title("SPX implied-vol surface, arbitrage-free SVI", y=.98)
    ax.view_init(24, -55)
    fig.savefig(FIG / "stage2_surface.png")
    plt.close(fig)

    # 5. Risk-neutral density against a lognormal with the same ATM vol
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, m in zip(axes, ("spx", "nifty")):
        f = res[m]["d30"]
        p = params(f)
        for par, c, ls, name in ((p, BLUE, "-", "implied by option prices"),
                                 ([svi_w(p, 0.0), 0, 0, 0, 1], ORANGE, "--", "lognormal, same ATM vol")):
            x, dens = risk_neutral(par)
            ret = 100 * (np.exp(x) - 1)
            ax.plot(ret, dens / np.exp(x) / 100, color=c, ls=ls, label=name)
        lo = 100 * (np.exp(f["k_min"]) - 1)
        ax.axvspan(-40, max(lo, -40), color=MUTED, alpha=.12, lw=0)
        if lo > -38:
            ax.text(-39.5, 1.4, "no quotes:\nextrapolated", color="#666666", va="top")
        ax.set(yscale="log", ylim=(1e-5, 2), xlim=(-40, 20), xlabel="move from the forward by expiry (%)",
               title=f"{m.upper()} {f['expiry']} ({f['days']:.0f} days)")
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("probability per 1% move (log scale)")
    fig.suptitle("Option prices put far more weight on a crash than a lognormal does")
    fig.tight_layout()
    fig.savefig(FIG / "stage2_density.png")
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--spx-day", help="snapshot date, default latest")
    ap.add_argument("--nifty-day", help="snapshot date, default latest")
    a = ap.parse_args()
    FIG.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool, ThreadPoolExecutor(2) as ex:
        jobs = {m: ex.submit(run, m, d, pool) for m, d in (("spx", a.spx_day), ("nifty", a.nifty_day))}
        res = {m: j.result() for m, j in jobs.items()}
    summary = {m: r["summary"] for m, r in res.items()}
    text = json.dumps(summary, indent=2, default=float)
    (OUT / "stage2_summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    charts(res)


if __name__ == "__main__":
    main()
