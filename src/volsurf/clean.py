"""Turn a raw chain into clean out-of-the-money implied vols.

A "slice" is one (root, expiry): SPX (morning-settled) and SPXW (close-settled)
options on the same date are different contracts and never mixed.
"""
import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from .black import implied_vol
from .data import expiry_time

YEAR = 365.25 * 24 * 3600


def add_time_and_mid(df):
    df = df.copy()
    exp = {k: expiry_time(*k) for k in df[["root", "expiry"]].drop_duplicates().itertuples(index=False, name=None)}
    end = pd.to_datetime([exp[k] for k in zip(df.root, df.expiry)], utc=True)
    df["T"] = (end - pd.DatetimeIndex(df.quote_time)).total_seconds() / YEAR
    df["mid"] = (df.bid + df.ask) / 2 if "bid" in df else df["last"]
    return df


def filter_quotes(df, max_rel_spread=0.5, min_volume=10, min_days=2):
    """Return (kept rows, count removed at each step)."""
    steps = [("expires within %g days" % min_days, df["T"] * 365.25 >= min_days)]
    if "bid" in df:
        steps += [("zero or missing bid", df.bid > 0),
                  ("ask missing or not above bid", df.ask > df.bid),
                  ("spread over %d%% of mid" % (100 * max_rel_spread),
                   (df.ask - df.bid) <= max_rel_spread * df.mid)]
    else:
        steps += [("fewer than %d contracts traded" % min_volume, df.volume >= min_volume),
                  ("no closing price", df["last"] > 0)]
    keep, log = pd.Series(True, index=df.index), {}
    for name, ok in steps:
        log[name] = int((keep & ~ok).sum())
        keep &= ok
    return df[keep].copy(), log


def implied_forward(sl, rate, n=30, width=0.15, max_rate_err=0.0025):
    """Forward and discount factor from put-call parity: C - P = D (F - K).

    The slope over strikes within `width` of the money gives D. Its error is
    bounded with the bid-ask spread, not the fit residuals, because neighbouring
    quotes share the same error. If the implied rate could be off by more than
    `max_rate_err`, or the market only has trade prices, use `rate` instead.
    F is then the median over the `n` pairs nearest the money.
    """
    T = sl["T"].median()
    p = sl.pivot_table(index="strike", columns="is_call", values="mid")
    if True not in p or False not in p:
        return None
    p = p.dropna()
    if len(p) < 5:
        return None
    centre = (p[True] - p[False]).abs().idxmin()
    p = p[np.abs(p.index / centre - 1) <= width]
    if len(p) < 5:
        return None
    K, y = p.index.to_numpy(float), (p[True] - p[False]).to_numpy()
    keep = np.ones(len(K), bool)
    slope = theilslopes(y, K)[0]  # median slope: one bad quote cannot tilt it
    icpt = np.median(y - slope * K)
    for i in range(3):  # trim stale quotes that break parity, then refit
        if i:
            slope, icpt = np.polyfit(K[keep], y[keep], 1)
        res = y - (slope * K + icpt)
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) <= max(4 * mad, 1e-9 * K.mean())
        if keep.sum() < 5:
            return None
    K, y = K[keep], y[keep]
    D, source, err = -slope, "parity", np.inf
    if "bid" in sl:
        half = ((sl.ask - sl.bid) / 2).groupby(sl.strike).sum().reindex(K).median()
        err = half / (K.max() - K.min()) / T
    if not (0 < D < 1.05) or err > max_rate_err:
        D, source = np.exp(-rate * T), "fallback"
    near = np.argsort(np.abs(y))[:n]
    K, y = K[near], y[near]
    F_each = K + y / D
    return {"T": T, "F": float(np.median(F_each)), "D": float(D),
            "rate": float(-np.log(D) / T), "rate_source": source, "n_pairs": len(K),
            "F_spread_bp": float(1e4 * (np.quantile(F_each, .75) - np.quantile(F_each, .25)) / np.median(F_each))}


def build_smiles(raw, min_points=8, max_F_spread_bp=25, **kw):
    """Return (tidy OTM implied vols, per-slice table, filter log)."""
    known = raw.root.isin(["SPX", "SPXW", "NIFTY"])  # other roots: settlement time not verified
    df, log = filter_quotes(add_time_and_mid(raw[known]), **kw)
    log = {"other contract type": int((~known).sum()), **log}
    out, slices = [], []
    counts = {"in the money (OTM side used instead)": 0, "slice has no usable forward or too few points": 0,
              "forward too uncertain": 0, "price outside no-arbitrage bounds": 0}
    for (root, exp), sl in df.groupby(["root", "expiry"]):
        f = implied_forward(sl, sl.rate.iloc[0])
        otm = sl if f is None else sl[sl.is_call == (sl.strike >= f["F"])].copy()
        if f is not None and f["F_spread_bp"] > max_F_spread_bp:
            counts["forward too uncertain"] += len(sl)
            continue
        if f is None or len(otm) < min_points:
            counts["slice has no usable forward or too few points"] += len(sl)
            continue
        counts["in the money (OTM side used instead)"] += len(sl) - len(otm)
        F, D = f["F"], f["D"]
        for col, name in [("mid", "iv"), ("bid", "iv_bid"), ("ask", "iv_ask")]:
            if col in otm:
                otm[name] = implied_vol(otm[col] / D, F, otm.strike, f["T"], otm.is_call)
        bad = otm.iv.isna()
        counts["price outside no-arbitrage bounds"] += int(bad.sum())
        otm = otm[~bad].sort_values("strike")
        if len(otm) < min_points:
            counts["slice has no usable forward or too few points"] += len(otm)
            continue
        otm["T"], otm["F"], otm["D"] = f["T"], F, D
        otm["k"] = np.log(otm.strike / F)
        out.append(otm)
        slices.append({"root": root, "expiry": exp, "days": f["T"] * 365.25, **f,
                       "n": len(otm), "spot": sl.spot.iloc[0], **smile_stats(otm)})
    if not out:
        raise RuntimeError("no usable slices after cleaning")
    log = {**log, **counts}
    return pd.concat(out, ignore_index=True), pd.DataFrame(slices).sort_values("T").reset_index(drop=True), log


def smile_stats(otm):
    """ATM vol and 25-delta skew, interpolated linearly along the smile."""
    from scipy.special import ndtr

    k, iv, T = otm.k.to_numpy(), otm.iv.to_numpy(), otm["T"].iloc[0]
    delta = ndtr(-k / (iv * np.sqrt(T)) + 0.5 * iv * np.sqrt(T))  # forward call delta

    def at_delta(d, side):
        x, v = delta[side], iv[side]
        if len(x) < 2 or not x.min() <= d <= x.max():
            return np.nan
        o = np.argsort(x)
        return float(np.interp(d, x[o], v[o]))

    atm = float(np.interp(0, k, iv)) if k[0] < 0 < k[-1] else np.nan
    put25, call25 = at_delta(0.75, k < 0), at_delta(0.25, k > 0)
    return {"atm": atm, "put25": put25, "call25": call25, "rr25": put25 - call25}


def vix_style(raw, slices, days=30):
    """30-day model-free vol from SPXW quotes, following the Cboe VIX recipe.

    Uses its own wing rule (stop after two zero bids in a row), so it checks the
    forwards and quotes independently of the implied-vol solver and spread filter.
    """
    s = slices[(slices.root == "SPXW") & (slices.days > 7)]
    below, above = s[s.days <= days].iloc[-1], s[s.days > days].iloc[0]
    var = []
    for r in (below, above):
        q = raw[(raw.root == r.root) & (raw.expiry == r.expiry)].copy()
        q["mid"] = (q.bid + q.ask) / 2
        K0 = q.strike[q.strike <= r.F].max()
        legs = []
        for is_call in (False, True):
            side = q[(q.is_call == is_call) & ((q.strike > K0) if is_call else (q.strike < K0))]
            side = side.sort_values("strike", ascending=is_call)
            zero = ~(side.bid > 0)
            stop = (zero & zero.shift(fill_value=False)).cummax()
            legs.append(side[~stop & ~zero & (side.ask > side.bid)])
        at = q[q.strike == K0]
        Q = pd.concat([x.set_index("strike").mid for x in legs] + [pd.Series({K0: at.mid.mean()})]).sort_index()
        K = Q.index.to_numpy(float)
        var.append(2 / r["T"] * np.sum(np.gradient(K) / K**2 * Q.to_numpy()) / r.D - (r.F / K0 - 1)**2 / r["T"])
    t1, t2, t = below["T"], above["T"], days / 365.25
    w = (t2 - t) / (t2 - t1)
    return float(100 * np.sqrt((t1 * var[0] * w + t2 * var[1] * (1 - w)) / t))
