"""Stage 3: Heston calibration to SPX, where it fails, and parameter stability on NIFTY history.

    python run_stage2.py --spx-day 2026-12-24 --nifty-day 2026-12-23   (needed first: SVI fits)
    python fetch_nifty_history.py --end 2026-12-23 --days 45
    python run_stage3.py --spx-day 2026-12-24
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from volsurf import data
from volsurf.black import implied_vol
from volsurf.clean import build_smiles
from volsurf.heston import HI, LO, NAMES, Calibration, Pricer, atm_skew, feller, simulate, usable
from volsurf.screen import screen
from volsurf.svi import PARAMS, svi_derivs, svi_w

FIG, OUT = ROOT / "figures", ROOT / "results"
YEAR = 365.25


def slices(market, day, min_price, min_delta=0.01, min_n=8):
    v, s, _ = build_smiles(data.load(market, day))
    v, _ = screen(v, min_price)
    out = []
    for r in s.itertuples():
        q = usable(v[(v.root == r.root) & (v.expiry == r.expiry)].sort_values("k"), min_delta)
        if len(q) >= min_n and q.k.min() < 0 < q.k.max():
            out.append(dict(root=r.root, expiry=r.expiry, T=r.T, k=q.k.to_numpy(), iv=q.iv.to_numpy()))
    return out


def tup(s):
    return s["T"], s["k"], s["iv"]


def model_vol(p, s, k=None):
    k = s["k"] if k is None else k
    return Pricer(k, s["T"], float(np.interp(0, s["k"], s["iv"])) ** 2 * s["T"]).vol(p)


def fit_job(a):
    sl, starts, fixed = a
    c = Calibration([tup(s) for s in sl])
    p, e = c.fit(starts, fixed)
    return dict(p=p, rmse=float(e), runs=[(q.tolist(), float(x)) for q, x in c.runs], quotes=sum(len(s["k"]) for s in sl),
                expiries=len(sl), at_limit=[n for n, x, lo, hi in zip(NAMES, p, LO, HI) if x < lo * 1.01 or x > hi * .99])


def mc_job(a):
    """Simulated against formula, as implied vol, with the simulation's standard error."""
    p, T, paths, seed = a
    F = simulate(T, p, paths, steps=max(100, int(400 * T)), seed=seed)
    var = (p[2] + (p[0] - p[2]) * (1 - np.exp(-p[1] * T)) / (p[1] * T)) * T
    k = np.array([-2., -1., 0., 1.]) * np.sqrt(var)
    pay = np.where(k[:, None] < 0, np.maximum(np.exp(k)[:, None] - F, 0), np.maximum(F - np.exp(k)[:, None], 0))
    pair = (pay[:, :paths // 2] + pay[:, paths // 2:]) / 2  # antithetic pairs are the independent draws
    price, se = pair.mean(1), pair.std(1) / np.sqrt(paths // 2)
    pr = Pricer(k, T, var)
    exact = pr.otm(p)
    return [dict(days=T * YEAR, k=float(x), formula_vol=float(100 * f), sim_vol=float(100 * m), std_errors=float((a - b) / c))
            for x, f, m, a, b, c in zip(k, pr.vol(p), implied_vol(price, 1., np.exp(k), T, k >= 0), price, exact, se)]


def nifty_day(day):
    """All parameters refitted from scratch each day."""
    sl = [s for s in slices("nifty_history", day, 1.0) if s["T"] * YEAR >= 4]
    if len(sl) < 4:
        return None
    r = fit_job((sl, [(.015, 3., .025, .6, -.4), (.01, 10., .02, 1.5, -.3)], None))
    return dict(day=day, sl=sl, atm30=float(np.interp(30, [s["T"] * YEAR for s in sl], [np.interp(0, s["k"], s["iv"]) for s in sl])), **r)


def v0_job(a):
    """Only today's variance is refitted; the four 'constant' parameters come from another day."""
    sl, p = a
    return fit_job((sl, [p], {i: p[i] for i in range(1, 5)}))["rmse"]


def run(spx_day, pool):
    spx = slices("spx", spx_day, 0.25)
    days = np.array([s["T"] * YEAR for s in spx])
    groups = {"all expiries": days > 0, "up to 30 days": days <= 30, "30 to 180 days": (days > 30) & (days <= 180), "over 180 days": days > 180}
    jobs = {g: pool.submit(fit_job, ([s for s, m in zip(spx, mask) if m], None, None)) for g, mask in groups.items()}
    hist = sorted(p.name.split(".")[0] for p in (data.DATA / "nifty_history").glob("*.csv.gz"))
    nif = [pool.submit(nifty_day, d) for d in hist]
    fits = {g: j.result() for g, j in jobs.items()}
    p = fits["all expiries"]["p"]
    grid = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 25]
    valley = [pool.submit(fit_job, (spx, [p], {1: float(x)})) for x in grid]
    mc = [pool.submit(mc_job, (tuple(p), d / YEAR, 200_000, i)) for i, d in enumerate((30, 180, 365))]
    cuts = {d: slices("spx", spx_day, 0.25, d) for d in (.05, .10, .25)}
    cut_fits = {d: pool.submit(fit_job, (sl, [p, (.01, 3., .04, 1., -.7)], None)) for d, sl in cuts.items()}
    nif = [r for r in (j.result() for j in nif) if r]
    # Out of sample: carry the four constants from yesterday, and from the first day.
    prev = [pool.submit(v0_job, (b["sl"], a["p"])) for a, b in zip(nif, nif[1:])]
    first = [pool.submit(v0_job, (b["sl"], nif[0]["p"])) for b in nif[1:]]
    prev, first = [np.nan] + [j.result() for j in prev], [np.nan] + [j.result() for j in first]
    nt = pd.DataFrame([dict(day=r["day"], **dict(zip(NAMES, r["p"])), feller=feller(r["p"]), rmse=r["rmse"], rmse_prev_day_constants=a,
                            rmse_first_day_constants=b, atm30=r["atm30"], expiries=r["expiries"], quotes=r["quotes"],
                            at_limit=" ".join(r["at_limit"])) for r, a, b in zip(nif, prev, first)])
    valley = pd.DataFrame([dict(zip(NAMES, j.result()["p"]), rmse=j.result()["rmse"]) for j in valley])
    strikes = [dict(min_delta=.01, **shape(p, spx), rmse=fits["all expiries"]["rmse"])]
    strikes += [dict(min_delta=d, **shape(j.result()["p"], cuts[d]), rmse=j.result()["rmse"]) for d, j in cut_fits.items()]
    return spx, days, fits, valley, sum((j.result() for j in mc), []), nt, strikes


def shape(p, sl):
    """Heston's at-the-money skew, and its mean at-the-money error up to 30 days."""
    err = []
    for s in sl:
        if s["T"] * YEAR <= 30:
            i = np.abs(s["k"]).argmin()
            err.append(100 * (model_vol(p, s)[i] - s["iv"][i]))
    return dict(skew_7d=atm_skew(p, 7 / YEAR), skew_30d=atm_skew(p, 30 / YEAR), skew_365d=atm_skew(p, 365 / YEAR), atm_error_up_to_30d=np.mean(err))


def expiry_table(spx, fits, svi):
    rows = []
    for s in spx:
        f = svi.loc[(s["root"], s["expiry"])]
        w, w1, _ = svi_derivs([f[c] for c in PARAMS], 0.0)
        i = np.abs(s["k"]).argmin()
        p = fits["all expiries"]["p"]
        eh = 100 * (model_vol(p, s) - s["iv"])
        es = 100 * (np.sqrt(svi_w([f[c] for c in PARAMS], s["k"]) / s["T"]) - s["iv"])
        rows.append(dict(root=s["root"], expiry=s["expiry"], days=s["T"] * YEAR, quotes=len(s["k"]),
                         rmse_heston=np.sqrt((eh**2).mean()), rmse_svi=np.sqrt((es**2).mean()), atm_error_heston=eh[i],
                         atm_vol=100 * s["iv"][i], skew_market=w1 / (2 * np.sqrt(w * s["T"])), skew_heston=atm_skew(p, s["T"])))
    return pd.DataFrame(rows)


def charts(spx, fits, valley, nt, tab, svi, power):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#8a8a8a"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                         "font.size": 10, "savefig.dpi": 150, "savefig.bbox": "tight", "axes.titlesize": 11,
                         "axes.edgecolor": MUTED, "lines.linewidth": 2})
    p = fits["all expiries"]["p"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.2))
    for ax, d in zip(axes.flat, (7, 30, 90, 180, 365, 730)):
        s = min(spx, key=lambda s: abs(s["T"] * YEAR - d))
        k = np.linspace(s["k"][0], s["k"][-1], 200)
        f = svi.loc[(s["root"], s["expiry"])]
        ax.plot(s["k"], 100 * s["iv"], "o", ms=3.5, color=MUTED, alpha=.6, mew=0, label="market quote")
        ax.plot(k, 100 * np.sqrt(svi_w([f[c] for c in PARAMS], k) / s["T"]), color=ORANGE, ls="--", lw=1.6, label="arbitrage-free SVI (Stage 2)")
        ax.plot(k, 100 * model_vol(p, s, k), color=BLUE, label="Heston, one parameter set for all expiries")
        ax.set_title(f"{s['expiry']} ({s['T'] * YEAR:.0f} days)")
    for ax in axes[1]:
        ax.set_xlabel("log-moneyness ln(K/F)")
    for ax in axes[:, 0]:
        ax.set_ylabel("implied vol (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, .955))
    fig.suptitle("SPX: one Heston parameter set misses short expiries at the money and long ones in the wings", y=.995)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(FIG / "stage3_heston_smiles.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.plot(tab.days, tab.rmse_heston, "o-", ms=4, lw=1.4, color=BLUE, label="Heston")
    ax.plot(tab.days, tab.rmse_svi, "o-", ms=4, lw=1.4, color=ORANGE, label="arbitrage-free SVI")
    ax.set(xscale="log", ylim=(0, None), title="Fit error by expiry", xlabel="days to expiry (log scale)", ylabel="root-mean-square error (vol points)")
    ax.legend(frameon=False)
    ax = axes[1]
    ax.plot(tab.days, -tab.skew_market, "o", ms=5, color=MUTED, label="market (from SVI fits)")
    x = np.geomspace(tab.days.min(), tab.days.max(), 60)
    ax.plot(x, np.exp(power[1]) * (x / YEAR) ** power[0], color=ORANGE, ls="--", label=f"power law, days$^{{{power[0]:.2f}}}$")
    ax.plot(x, [-atm_skew(p, d / YEAR) for d in x], color=BLUE, label="Heston")
    ax.set(xscale="log", yscale="log", title="Steepness of the smile at the money", xlabel="days to expiry (log scale)", ylabel="−d(implied vol)/d ln(K), log scale")
    ax.legend(frameon=False)
    for ax in axes:
        ax.set_xticks([5, 10, 30, 90, 180, 365, 730], ["5", "10", "30", "90", "180", "365", "730"])
        ax.minorticks_off()
    axes[1].set_yticks([.25, .5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
    fig.tight_layout()
    fig.savefig(FIG / "stage3_where_heston_fails.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, c, t in zip(axes, ("rmse", "sigma", "theta"), ("Fit error (vol points)", "Best vol-of-vol σ", "Best long-run vol √θ (%)")):
        y = 100 * np.sqrt(valley[c]) if c == "theta" else valley[c]
        ax.plot(valley.kappa, y, "o-", ms=5, color=BLUE)
        ax.axvline(p[1], color=MUTED, lw=1, ls="--")
        ax.set(title=t, xlabel="mean-reversion speed κ, held fixed", ylim=(0, None))
    fig.suptitle("Trading one parameter for another: refitting the rest at each fixed κ (dashed line: best fit)")
    fig.tight_layout()
    fig.savefig(FIG / "stage3_kappa_valley.png")
    plt.close(fig)

    d = pd.to_datetime(nt.day)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharex=True)
    show = [("today's vol √v₀ (%)", 100 * np.sqrt(nt.v0)), ("long-run vol √θ (%)", 100 * np.sqrt(nt.theta)), ("mean-reversion speed κ", nt.kappa),
            ("vol-of-vol σ", nt.sigma), ("correlation ρ", nt.rho)]
    for ax, (t, y) in zip(axes.flat, show):
        ax.plot(d, y, "o-", ms=3.5, lw=1.4, color=BLUE)
        ax.set_title(t)
        ax.set_ylim(*((-1, 0) if t.startswith("corr") else (0, None)))
    ax = axes[1, 2]
    ax.plot(d, nt.rmse, color=BLUE, lw=1.6, label="all five refitted")
    ax.plot(d, nt.rmse_prev_day_constants, color=ORANGE, lw=1.6, ls="--", label="constants from the day before")
    ax.plot(d, nt.rmse_first_day_constants, color=INK, lw=1.3, ls=":", label="constants from the first day")
    ax.set(title="fit error (vol points)", ylim=(0, 1.45 * np.nanmax(nt[["rmse", "rmse_prev_day_constants", "rmse_first_day_constants"]].to_numpy())))
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.autofmt_xdate()
    fig.suptitle("NIFTY: Heston refitted every day")
    fig.tight_layout()
    fig.savefig(FIG / "stage3_nifty_stability.png")
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--spx-day", help="snapshot date, default latest")
    a = ap.parse_args()
    svi = pd.read_csv(OUT / "stage2_spx_fits.csv")
    svi = svi[svi.model == "arbitrage_free_svi"].set_index(["root", "expiry"])
    with ProcessPoolExecutor(4) as pool:
        spx, days, fits, valley, mc, nt, strikes = run(a.spx_day, pool)
    tab = expiry_table(spx, fits, svi)
    power = np.polyfit(np.log(tab.days / YEAR), np.log(-tab.skew_market), 1)
    num = nt[list(NAMES)]
    short = tab.days <= 30
    summary = {
        "spx_quote_day": a.spx_day,
        "spx_fits": {g: dict(zip(NAMES, f["p"].tolist()), rmse=f["rmse"], feller=feller(f["p"]), expiries=f["expiries"], quotes=f["quotes"],
                             at_limit=f["at_limit"], spread_between_starts=max(x for _, x in f["runs"]) - f["rmse"]) for g, f in fits.items()},
        "rmse_heston_up_to_30d": float(np.sqrt((tab.rmse_heston[short] ** 2).mean())), "rmse_svi_up_to_30d": float(np.sqrt((tab.rmse_svi[short] ** 2).mean())),
        "rmse_heston_over_30d": float(np.sqrt((tab.rmse_heston[~short] ** 2).mean())), "rmse_svi_over_30d": float(np.sqrt((tab.rmse_svi[~short] ** 2).mean())),
        "rmse_svi_all": float(np.sqrt((tab.rmse_svi ** 2).mean())),
        "mean_atm_error_up_to_30d": float(tab.atm_error_heston[short].mean()), "skew_power_law_exponent": float(power[0]),
        "market_skew": {d: float(np.interp(np.log(d), np.log(tab.days), tab.skew_market)) for d in (7, 30, 365)},
        "strike_range_check": strikes, "monte_carlo": mc,
        "nifty": {"first_day": nt.day.iloc[0], "last_day": nt.day.iloc[-1], "days": len(nt), "median": num.median().to_dict(),
                  "p10": num.quantile(.1).to_dict(), "p90": num.quantile(.9).to_dict(), "days_at_a_limit": int((nt.at_limit != "").sum()),
                  "median_abs_daily_change_pct": (100 * num.diff().abs() / num.abs().shift()).median().to_dict(),
                  "median_rmse": nt.rmse.median(), "median_rmse_prev_day_constants": nt.rmse_prev_day_constants.median(),
                  "median_rmse_first_day_constants": nt.rmse_first_day_constants.median(),
                  "corr_sqrt_v0_with_atm30": float(np.corrcoef(np.sqrt(nt.v0), nt.atm30)[0, 1])}}
    text = json.dumps(summary, indent=2, default=float)
    (OUT / "stage3_summary.json").write_text(text + "\n", encoding="utf-8")
    tab.to_csv(OUT / "stage3_spx_by_expiry.csv", index=False)
    valley.to_csv(OUT / "stage3_kappa_valley.csv", index=False)
    nt.to_csv(OUT / "stage3_nifty_daily.csv", index=False)
    print(text)
    charts(spx, fits, valley, nt, tab, svi, power)


if __name__ == "__main__":
    main()
