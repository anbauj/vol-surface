"""Static-arbitrage checks on fitted curves and on raw quotes, and the risk-neutral density."""
import numpy as np
from scipy.special import ndtr

from .svi import PARAMS, density_g, svi_derivs, svi_w


def surface_report(fits, slack=1e-9):
    """Butterfly and calendar checks for each fitted expiry, on a much denser grid than
    the fit used. Calendar gaps are in vol points against every shorter expiry, split into
    strikes quoted in both expiries and strikes where at least one curve is extrapolated."""
    P = [[f[x] for x in PARAMS] for f in fits]
    out = []
    for i, f in enumerate(fits):
        sd = np.sqrt(max(svi_w(P[i], 0.0), 1e-12))
        k = np.unique(np.r_[np.linspace(f["k_min"] - 3 * sd, f["k_max"] + 3 * sd, 2001), np.linspace(-2.5, 1.25, 1501)])
        w, w1, w2 = svi_derivs(P[i], k)
        with np.errstate(all="ignore"):
            g = np.where(w > 0, density_g(k, w, w1, w2), -np.inf)
        quoted = (k >= f["k_min"]) & (k <= f["k_max"])
        gap_in = gap_out = 0.0
        for e, pe in zip(fits[:i], P):
            lw = svi_w(pe, k)
            gap = np.where(lw > w * (1 + slack), np.sqrt(np.maximum(lw, 0) / f["T"]) - np.sqrt(np.maximum(w, 0) / f["T"]), 0)
            both = quoted & (k >= e["k_min"]) & (k <= e["k_max"])
            gap_in, gap_out = max(gap_in, gap[both].max(initial=0)), max(gap_out, gap[~both].max(initial=0))
        out.append({"min_g_quoted": float(g[quoted].min()), "min_g": float(g.min()),
                    "calendar_gap_quoted": 100 * float(gap_in), "calendar_gap": 100 * float(max(gap_in, gap_out))})
    return out


def quote_butterflies(v):
    """Convexity of raw option prices over neighbouring strikes (same type, same expiry).

    Returns (triples, violations at mid, violations still there after paying the spread).
    """
    total = mid = traded = 0
    for _, q in v.groupby(["root", "expiry", "is_call"]):
        q = q.sort_values("strike")
        K = q.strike.to_numpy(float)
        if len(K) < 3:
            continue
        lam = (K[2:] - K[1:-1]) / (K[2:] - K[:-2])
        cost = lambda wing, body: lam * wing[:-2] + (1 - lam) * wing[2:] - body[1:-1]
        total += len(lam)
        m = q.mid.to_numpy()
        mid += int((cost(m, m) < -1e-9).sum())
        if "ask" in q:
            traded += int((cost(q.ask.to_numpy(), q.bid.to_numpy()) < -1e-9).sum())
    return total, mid, traded


def risk_neutral(p, n=20001, width=12):
    """Density of x = ln(S_T/F) implied by an SVI slice (Breeden-Litzenberger)."""
    sd = np.sqrt(svi_w(p, 0.0))
    x = np.linspace(-width * sd * 2, width * sd, n)
    w, w1, w2 = svi_derivs(p, x)
    d2 = -x / np.sqrt(w) - np.sqrt(w) / 2
    return x, density_g(x, w, w1, w2) * np.exp(-d2**2 / 2) / np.sqrt(2 * np.pi * w)


def prob_below(p, x):
    """Risk-neutral P(ln(S_T/F) < x): the slope of the put price in strike."""
    w, w1, _ = svi_derivs(p, np.asarray(x, float))
    sw = np.sqrt(w)
    d2 = -x / sw - sw / 2
    return ndtr(-d2) + np.exp(-d2**2 / 2) / np.sqrt(2 * np.pi) * w1 / (2 * sw)
