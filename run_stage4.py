"""Stage 4: sell at-the-money straddles month after month, delta-hedge them, and see what is left after costs.

    python fetch_history.py --end 2026-12-24
    python run_stage4.py --end 2026-12-24
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from volsurf import data
from volsurf import hedging as hg
from volsurf.black import implied_vol
from volsurf.putwrite import atm_ratio, hedged_putwrite, putwrite

FIG, OUT, HIST = ROOT / "figures", ROOT / "results", data.DATA / "history"
BLOCKS = [(1996, 2000), (2001, 2005), (2006, 2010), (2011, 2015), (2016, 2020), (2021, 2026)]
COST = {"SPX": (1e-4, 0.005), "NIFTY": (3e-4, 0.01)}  # assumed: futures (of value traded), option (of premium)
RULES = {"No hedge": None, "Every 5th day": dict(every=5), "Daily": dict(), "Daily, vol fixed at entry": dict(vol="entry"),
         "Only when off by 0.10": dict(band=0.1), "Daily, one day late": dict(lag=1)}


# ---------------------------------------------------------------- data
def load(end):
    h = pd.read_csv(HIST / f"index_{end}.csv", index_col=0, parse_dates=True)
    cboe = pd.read_csv(HIST / f"cboe_PUT_{end}.csv", index_col=0).PUT
    cboe.index = pd.to_datetime(cboe.index)
    s = h.loc[h.spx.notna() & (h.index >= "1990-01-02")].copy()
    s["put_index"] = pd.concat([h.put_index[:"2006-12-31"], cboe["2007":]])  # Cboe's own file is complete only from 2007
    s["r"] = s.tbill.ffill() / 100
    s["q"] = np.log(s.spx_tr / s.spx).diff().rolling(252, min_periods=20).sum().bfill()  # dividend yield, last year
    s["vol"] = s.vix.ffill() / 100
    n = h.loc[h.nifty.notna(), ["nifty", "india_vix"]].copy()
    return s, n


def nifty_trades(n):
    """One straddle per monthly expiry, at NSE closing prices: strike nearest the futures price with real volume."""
    rows = []
    for f in sorted((HIST / "nifty_rolls").glob("*.csv.gz")):
        d = pd.read_csv(f, parse_dates=["expiry"])
        day, e = pd.Timestamp(f.name[:10]), d.expiry.max()
        old = d[(d.kind == "F") & (d.expiry < e)]
        F = float(d.close[(d.kind == "F") & (d.expiry == e)].iloc[0])
        o = d[(d.kind == "O") & (d.volume >= 100)].pivot_table(index="strike", columns="type", values="close").dropna()
        K = float(o.index[np.abs(o.index - F).argmin()])
        rows.append(dict(entry=day, contract=e, F=F, strike=K, premium=float(o.loc[K].sum()), settle=float(old.settle.iloc[0])))
    r = pd.DataFrame(rows)
    # Final settlement prices are the index's official closes: they fill a missing day and fix the payoffs.
    close = n.nifty.copy()
    for x in r.itertuples():
        close.loc[x.entry] = x.settle
    close, vix = close.sort_index(), n.india_vix
    vix = vix.reindex(close.index).ffill() / 100
    r["expiry"] = r.entry.shift(-1)  # each trade ends where the next begins, on the real expiry day
    r = r.dropna(subset=["expiry"]).reset_index(drop=True)
    T = (r.expiry - r.entry).dt.days / hg.YEAR
    r["iv"] = implied_vol((r.premium + r.F - r.strike) / 2, r.F, r.strike, T, True)
    r["india_vix"] = vix[r.entry].to_numpy()
    spot = close[r.entry].to_numpy()
    t = hg.build(close, np.log(r.F / spot) / T, vix, r.entry, r.expiry, r.premium, r.strike, r.iv)
    return t._replace(vol=t.vol * (r.iv / r.india_vix).to_numpy()[:, None]), r, close, vix


# ---------------------------------------------------------------- statistics
def ratio_table(x, draws=300):
    rng, rows = np.random.default_rng(0), []
    for name, z in [("all", x)] + [(f"{a}-{b}", x[(x.index.year >= a) & (x.index.year <= b)]) for a, b in BLOCKS]:
        boot = [atm_ratio(z.iloc[rng.integers(0, len(z), len(z))]) for _ in range(draws)]
        rows.append(dict(period=name, months=len(z), ratio=atm_ratio(z), lo=np.percentile(boot, 5), hi=np.percentile(boot, 95)))
    return pd.DataFrame(rows)


def monthly(x, entry):
    return pd.Series(np.asarray(x), entry).groupby(pd.DatetimeIndex(entry).to_period("M")).mean()


def stats(x, entry, lags):
    """Per-trade figures in % of the index. The t-statistic uses monthly averages because daily trades overlap."""
    m = monthly(x, entry)
    t = hg.newey_west_t(m, lags)
    return dict(trades=len(x), mean=100 * x.mean(), sd=100 * x.std(ddof=1), t=t, sharpe=t / np.sqrt(len(m) / 12), win=100 * np.mean(x > 0),
                skew=float(pd.Series(x).skew()), worst=100 * x.min(), worst_entry=f"{entry[np.argmin(x)]:%Y-%m-%d}")


def run_rules(name, t, lags, first_learned):
    fut, opt = COST[name]
    zero = np.zeros_like(t.F[:, 1:])
    held = {r: zero if kw is None else hg.hedge(t, **kw) for r, kw in RULES.items()}
    base, ex = hg.pnl(t, held["Daily"]), hg.smile_exposure(t)
    slope = hg.learned_slope(t, base, ex, first_learned)
    ok = np.isfinite(slope)
    held["Daily, smile-adjusted"] = hg.hedge(t, slope=np.where(ok, slope, 0))
    rows, gross = [], {}
    for r, h in held.items():
        gross[r] = hg.pnl(t, h)
        net = hg.pnl(t, h, fut, opt)
        rows.append(dict(market=name, rule=r, **stats(gross[r], t.entry, lags), net_mean=100 * net.mean(), net_t=hg.newey_west_t(monthly(net, t.entry), lags)))
    late = [dict(market=name, rule=r, **stats(gross[r][ok], t.entry[ok], lags)) for r in ("Daily", "Daily, smile-adjusted")]
    grid = [dict(market=name, rule=r, futures_cost_bp=bp, mean=100 * hg.pnl(t, held[r], bp / 1e4, opt).mean())
            for r in ("Every 5th day", "Daily", "Only when off by 0.10") for bp in (0, 1, 2, 3, 5, 7.5, 10)]
    b = np.arange(-2, 1.01, 0.1)
    sweep = [dict(market=name, slope=round(x, 2), sd=100 * (base + x * ex).std(ddof=1), mean=100 * (base + x * ex).mean()) for x in b]
    info = dict(same_dates=late, best_slope_full_sample=float(-np.cov(base, ex)[0, 1] / ex.var(ddof=1)),
                learned_slope=dict(first=float(slope[ok][0]), median=float(np.median(slope[ok])), last=float(slope[ok][-1]),
                                   start=f"{t.entry[ok][0]:%Y-%m-%d}"),
                every5_minus_daily=dict(mean=100 * (gross["Every 5th day"] - base).mean(),
                                        t=hg.newey_west_t(monthly(gross["Every 5th day"] - base, t.entry), lags)))
    return rows, grid, sweep, info, gross


def challenge(name, t, gross, lags, eras):
    """How much of the profit survives when the easy assumptions are removed?"""
    x, m = gross["Daily"], monthly(gross["Daily"], t.entry)
    rv = hg.realised_vol(t)
    worst = m.nsmallest(5)
    edge = lambda c: (hg.straddle(1, t.K / t.F[:, 0], t.tau[:, 0], c * t.iv) - t.premium / t.F[:, 0] + x).mean()
    slope, icpt = np.polyfit(t.iv - rv, x, 1)
    # Sized to collect the same premium each time, instead of the same index exposure
    per_premium = x / (t.premium / t.F[:, 0])
    gap5 = gross["Every 5th day"] - x
    return dict(
        every5_minus_daily_by_era={f"{a}-{b}": dict(mean=100 * d.mean(), t=hg.newey_west_t(d, lags))
                                   for a, b in eras for d in [monthly(gap5, t.entry)[str(a):str(b)]]},
        atm_gap=100 * (t.iv - rv).mean(), atm_share_higher=100 * np.mean(t.iv > rv),
        eras=[dict(market=name, period=f"{a}-{b}", atm_vol=100 * t.iv[k].mean(), realised_vol=100 * rv[k].mean(), **stats(x[k], t.entry[k], lags))
              for a, b in eras for k in [(t.entry.year >= a) & (t.entry.year <= b)]],
        worst_months={str(i): 100 * v for i, v in worst.items()}, months_of_average_profit_lost_in_worst=float(-worst.iloc[0] / m.mean()),
        mean_without_worst_5=100 * m.drop(worst.index).mean(), mean_without_best_5=100 * m.drop(m.nlargest(5).index).mean(),
        break_even_iv_multiple=brentq(edge, 0.5, 1.5), mean_per_vol_point=100 * float(np.mean(hg.vega(1, 1, t.tau[:, 0], t.iv))) / 100,
        profit_vs_vol_gap=dict(slope=slope, intercept=100 * icpt, r2=float(np.corrcoef(t.iv - rv, x)[0, 1] ** 2)),
        share_of_premium=dict(mean=100 * per_premium.mean(), t=hg.newey_west_t(monthly(per_premium, t.entry), lags)))


def premium_stats(vix, rv, entry, lags=2):
    gap = 100 * (vix - rv)
    return dict(days=len(vix), implied=100 * vix.mean(), realised=100 * rv.mean(), gap=gap.mean(), median_gap=float(np.median(gap)),
                share_implied_higher=100 * np.mean(gap > 0), t=hg.newey_west_t(monthly(gap, entry), lags))


def variance_ratio(close, days=5):
    """Variance of multi-day moves against what the daily moves imply: below 1 means that moves tend to reverse."""
    r = np.log(close).diff().dropna()
    return r.rolling(days).sum().var() / days / r.var()


def ladder(s, vol, start):
    """A 30-day straddle sold at every close, so no result hangs on the choice of roll day."""
    ok = s.vix.notna() & (s.index >= start) & (s.index <= s.index[-1] - pd.Timedelta(days=30))
    entry = s.index[ok]
    expiry = s.index[s.index.searchsorted(entry + pd.Timedelta(days=30), side="right") - 1]
    return hg.build(s.spx, (s.r - s.q)[entry].to_numpy(), vol, entry, expiry)


def series_stats(x):
    m = x.groupby(x.index.to_period("M")).sum()
    w = x.cumsum()
    return dict(mean_per_year=100 * m.mean() * 12, sd_per_year=100 * m.std() * np.sqrt(12), t=hg.newey_west_t(m, 1), sharpe=hg.newey_west_t(m, 1) / np.sqrt(len(m) / 12),
                worst_month=100 * m.min(), worst_month_when=str(m.idxmin()), max_drawdown=100 * (w - w.cummax()).min())


# ---------------------------------------------------------------- charts
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#8a8a8a"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "font.size": 10, "axes.edgecolor": MUTED,
                     "savefig.dpi": 160, "savefig.bbox": "tight", "axes.titlesize": 11, "lines.linewidth": 1.8, "axes.axisbelow": True})


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / f"stage4_{name}.png"); plt.close(fig)


def charts(out, tables, raw):
    t, tn, p1, p2 = (raw[k] for k in ("t", "tn", "p1", "p2"))
    both = [("S&P 500", "SPX", t, p1), ("NIFTY", "NIFTY", tn, p2)]
    when = lambda m: m.index.to_timestamp()

    fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    for a, name, key, tr, label in ((ax[0], "S&P 500", "SPX", raw["vrp_t"], "VIX"), (ax[1], "NIFTY", "NIFTY", raw["nl"], "India VIX")):
        for y, c, l in ((tr.iv, BLUE, label), (hg.realised_vol(tr), ORANGE, "volatility over the next 30 days")):
            m = 100 * monthly(y, tr.entry)
            a.plot(when(m), m, color=c, lw=1.2, label=l)
        a.set_title(f"{name}: {label} was higher on {out['implied_vs_realised'][key]['share_implied_higher']:.0f}% of days")
        a.legend(frameon=False); a.set_ylim(0)
    ax[0].set_ylabel("volatility, % a year (monthly average)")
    save(fig, "implied_vs_realised")

    r = raw["ratio"].iloc[1:]
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
    ax[0].errorbar(range(len(r)), r.ratio, [r.ratio - r.lo, r.hi - r.ratio], fmt="o", color=BLUE, ms=8, lw=2, capsize=0)
    for i, v in enumerate(r.ratio):
        ax[0].annotate(f"{v:.2f}", (i, v), xytext=(9, -3), textcoords="offset points")
    ax[0].axhline(1, color=MUTED, lw=1, ls="--"); ax[0].text(-.35, 1.004, "VIX itself", color="#666666")
    ax[0].set_xticks(range(len(r)), [p.replace("-", "–") for p in r.period]); ax[0].set_ylim(.74, 1.03); ax[0].set_xlim(-.4, len(r) - .4)
    ax[0].set(title="At-the-money vol as a share of the VIX, from real put prices\n(bars: 90% range)")
    names = ["Priced at the VIX", "Priced at 0.9 × VIX", "Priced from real puts"]
    v = [out["naive_vix"]["1 x VIX"]["mean"], out["naive_vix"]["0.9 x VIX"]["mean"], tables["rules"].query("market == 'SPX' and rule == 'Daily'")["mean"].iloc[0]]
    ax[1].barh(names[::-1], v[::-1], color=[BLUE, MUTED, MUTED], height=.55)
    for i, x in enumerate(v[::-1]):
        ax[1].text(x + .01, i, f"{x:.2f}%", va="center")
    ax[1].grid(axis="y", visible=False); ax[1].set(title="S&P 500: average profit of one hedged straddle\nunder three ways of pricing it", xlabel="% of the index, before costs"); ax[1].set_xlim(0, max(v) * 1.15)
    save(fig, "vix_is_not_atm")

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
    for a, (name, key, tr, p) in zip(ax, both):
        bins = np.arange(-12, 8.01, .5)
        for rule, c, l in (("No hedge", MUTED, "no hedge"), ("Daily", BLUE, "hedged daily")):
            x = np.clip(100 * p[rule], bins[0], bins[-1] - 1e-9)
            a.hist(x, bins, weights=np.full(len(x), 100 / len(x)), color=c, alpha=.45 if c == MUTED else 1, histtype="stepfilled" if c == MUTED else "step", lw=2, label=f"{l} (standard deviation {100 * p[rule].std(ddof=1):.1f}%)")
        a.axvline(0, color=INK, lw=.8); a.legend(frameon=False, loc="upper left"); a.set(title=f"{name}: hedging narrows the outcomes, but big losses remain", xlabel="profit per straddle, % of the index (ends collect anything beyond)")
    ax[0].set_ylabel("share of trades, %")
    save(fig, "hedged_vs_unhedged")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for a, (name, key, tr, p) in zip(ax, both):
        for rule, c in (("No hedge", MUTED), ("Daily", BLUE)):
            m = 100 * monthly(p[rule], tr.entry).cumsum()
            a.plot(when(m), m, color=c, label="no hedge" if rule == "No hedge" else "hedged daily")
        net = 100 * monthly(hg.pnl(tr, hg.hedge(tr), *COST[key]), tr.entry).cumsum()
        a.plot(when(net), net, color=ORANGE, ls="--", label="hedged daily, after assumed costs")
        a.axhline(0, color=INK, lw=.8); a.legend(frameon=False, loc="upper left"); a.set_title(f"{name}: running total of one straddle a month")
    ax[0].set_ylabel("sum of profits, % of the index")
    save(fig, "running_total")

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
    for a, (name, key, *_ ) in zip(ax, both):
        g = tables["costs"].query("market == @key").pivot(index="futures_cost_bp", columns="rule", values="mean")
        for rule, c in (("Every 5th day", ORANGE), ("Only when off by 0.10", MUTED), ("Daily", BLUE)):
            a.plot(g.index, g[rule], color=c, marker="o", ms=5, label=rule.lower())
        a.axhline(0, color=INK, lw=.8); a.legend(frameon=False); a.set(title=f"{name}: what trading costs leave", xlabel="cost of each futures trade, basis points")
    ax[0].set_ylabel("average profit, % of the index")
    save(fig, "costs")

    fig, ax = plt.subplots(1, 2, figsize=(13, 3.9))
    for a, (name, key, *_ ) in zip(ax, both):
        g = tables["slope_sweep"].query("market == @key")
        a.plot(g.slope, g.sd, color=BLUE)
        i, z = g.sd.idxmin(), g.slope.abs().idxmin()
        for j, l, dy in ((z, "ordinary delta", 16), (i, "lowest risk", -24)):
            a.plot(g.slope[j], g.sd[j], "o", ms=9, color=ORANGE if j == i else INK)
            a.annotate(f"{l}: {g.sd[j]:.2f}%", (g.slope[j], g.sd[j]), xytext=(-8 if j == z else 0, dy), textcoords="offset points", ha="right" if j == z else "center")
        a.set(title=f"{name}: the best smile adjustment cuts risk by {100 * (1 - g.sd[i] / g.sd[z]):.0f}%", xlabel="assumed change in vol per unit move of ln(index)"); a.set_ylim(0, g.sd.max() * 1.05)
    ax[0].set_ylabel("standard deviation of profit, %")
    save(fig, "smile_delta")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for a, (name, key, tr, p) in zip(ax, both):
        gap = 100 * (tr.iv - hg.realised_vol(tr))
        a.scatter(gap, 100 * p["Daily"], s=5 if key == "SPX" else 16, color=BLUE, alpha=.18 if key == "SPX" else .6, lw=0)
        z, k = np.array([gap.min(), gap.max()]), out["challenge"][key]["mean_per_vol_point"]
        a.plot(z, k * z, color=ORANGE, label=f"theory: {k:.2f}% per vol point")
        a.axhline(0, color=INK, lw=.8); a.axvline(0, color=INK, lw=.8); a.legend(frameon=False)
        a.set(title=f"{name}: profit follows implied minus realised vol", xlabel="implied vol sold minus vol that followed (points)")
    ax[0].set_ylabel("profit of the hedged straddle, %")
    save(fig, "profit_vs_gap")


# ---------------------------------------------------------------- main
def compute(end):
    s, n = load(end)
    x = putwrite(s)
    ratio = ratio_table(x)
    c = pd.Series(np.nan, s.index)
    for (a, b), v in zip(BLOCKS, ratio.ratio[1:]):
        c[(s.index.year >= a) & (s.index.year <= b)] = v
    s["atm"] = c.bfill() * s.vol
    start = x.index[0]
    pw = hedged_putwrite(s, x)
    vrp_t = ladder(s, s.vol, s.index[0])
    vix, rv = vrp_t.iv, hg.realised_vol(vrp_t)
    t = ladder(s, s.atm, start)
    tn, nr, nclose, nvix = nifty_trades(n)
    k = nvix.index[(nvix.index >= "2008-03-03") & (nvix.index <= nclose.index[-1] - pd.Timedelta(days=30))]
    ne = nclose.index[nclose.index.searchsorted(k + pd.Timedelta(days=30), side="right") - 1]
    nl = hg.build(nclose, np.zeros(len(k)), nvix, k, ne)
    r1, g1, w1, i1, p1 = run_rules("SPX", t, 2, 1250)
    r2, g2, w2, i2, p2 = run_rules("NIFTY", tn, 1, 60)
    naive = {f"{c_:g} x VIX": stats(hg.pnl(z, hg.hedge(z)), z.entry, 2) for c_ in (1.0, 0.9) for z in [ladder(s, c_ * s.vol, start)]}
    eras = [(1990, 1999), (2000, 2009), (2010, 2019), (2020, 2026)]
    out = dict(
        end=end, costs=COST, spx_first_trade=f"{t.entry[0]:%Y-%m-%d}", spx_last_trade=f"{t.entry[-1]:%Y-%m-%d}",
        nifty_first_trade=f"{tn.entry[0]:%Y-%m-%d}", nifty_last_trade=f"{tn.entry[-1]:%Y-%m-%d}",
        implied_vs_realised=dict(
            SPX=premium_stats(vix, rv, vrp_t.entry), NIFTY=premium_stats(nl.iv, hg.realised_vol(nl), nl.entry),
            SPX_by_era={f"{a}-{b}": premium_stats(vix[j], rv[j], vrp_t.entry[j]) for a, b in eras for j in [(vrp_t.entry.year >= a) & (vrp_t.entry.year <= b)]}),
        atm_over_vix=ratio.to_dict("records"), nifty_atm_over_india_vix=dict(median=float((nr.iv / nr.india_vix).median()), p10=float((nr.iv / nr.india_vix).quantile(.1)), p90=float((nr.iv / nr.india_vix).quantile(.9))),
        putwrite=dict(real={c_: series_stats(pw[c_]) for c_ in pw}, hedged_by_era={f"{a}-{b}": series_stats(pw.hedged[(pw.index.year >= a) & (pw.index.year <= b)]) for a, b in [(1996, 2009), (2010, 2019), (2020, 2026)]},
                      half_ladder_mean_per_year=6 * 100 * p1["Daily"].mean(),
                      half_ladder_on_roll_days={f"{a}-{b}": 6 * 100 * p1["Daily"][t.entry.isin(x.index) & (t.entry.year >= a) & (t.entry.year <= b)].mean() for a, b in [(1996, 2026), (1996, 2009), (2010, 2019), (2020, 2026)]}),
        variance_ratio_5d=dict(SPX=variance_ratio(s.spx[start:]), NIFTY=variance_ratio(nclose[tn.entry[0]:])),
        naive_vix=naive, smile={"SPX": i1, "NIFTY": i2},
        challenge={"SPX": challenge("SPX", t, p1, 2, [(1996, 2009), (2010, 2019), (2020, 2026)]), "NIFTY": challenge("NIFTY", tn, p2, 1, [(2008, 2013), (2014, 2019), (2020, 2026)])})
    a = ratio.iloc[0]  # how far the average profit moves if the whole price level is at the edge of its 90% range
    c1 = out["challenge"]["SPX"]
    c1["price_level_uncertainty"] = (a.hi - a.lo) / 2 / a.ratio * 100 * t.iv.mean() * c1["mean_per_vol_point"]
    j = vrp_t.entry >= t.entry[0]
    c1["vix_gap_same_dates"] = 100 * (vix[j] - rv[j]).mean()
    tables = dict(rules=pd.DataFrame(r1 + r2), costs=pd.DataFrame(g1 + g2), slope_sweep=pd.DataFrame(w1 + w2))
    nr = nr.assign(realised_vol=hg.realised_vol(tn), unhedged=p2["No hedge"], hedged=p2["Daily"], smile_adjusted=p2["Daily, smile-adjusted"])
    tables["nifty_trades"] = nr.drop(columns="contract")
    tables["spx_monthly"] = pd.DataFrame({c_: monthly(v, t.entry) for c_, v in dict(atm_vol=t.iv, realised_vol=hg.realised_vol(t), unhedged=p1["No hedge"], hedged=p1["Daily"], smile_adjusted=p1["Daily, smile-adjusted"]).items()}).rename_axis("month")
    return out, tables, dict(s=s, pw=pw, t=t, tn=tn, p1=p1, p2=p2, vix=vix, rv=rv, vrp_t=vrp_t, nl=nl, ratio=ratio, nr=nr)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", required=True)
    a = ap.parse_args()
    out, tables, raw = compute(a.end)
    (OUT / "stage4_summary.json").write_text(json.dumps(out, indent=1, default=float))
    for name, d in tables.items():
        d.to_csv(OUT / f"stage4_{name}.csv", index=name == "spx_monthly", float_format="%.6g")
    charts(out, tables, raw)
