"""SVI fits of the smile, in total variance w(k) = iv^2 * T with k = ln(K/F).

raw SVI (one expiry):  w = a + b (rho (k-m) + sqrt((k-m)^2 + s^2))
SSVI (whole surface):  w = th/2 (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2)),
                       phi(th) = eta / (th^gam (1+th)^(1-gam)),  th = ATM total variance
References: Gatheral & Jacquier (2014), "Arbitrage-free SVI volatility surfaces".
"""
import numpy as np
from scipy.optimize import least_squares


def svi_w(p, k):
    a, b, rho, m, s = p
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s**2))


def svi_derivs(p, k):
    """w, w', w''"""
    a, b, rho, m, s = p
    r = np.sqrt((k - m) ** 2 + s**2)
    return a + b * (rho * (k - m) + r), b * (rho + (k - m) / r), b * s**2 / r**3


def density_g(k, w, w1, w2):
    """Durrleman's function: g >= 0 everywhere means no butterfly arbitrage."""
    return (1 - k * w1 / (2 * w)) ** 2 - w1**2 / 4 * (1 / w + 0.25) + w2 / 2


def ssvi_phi(theta, eta, gam):
    return eta / (theta**gam * (1 + theta) ** (1 - gam))


def ssvi_w(k, theta, rho, eta, gam):
    x = ssvi_phi(theta, eta, gam) * k
    return theta / 2 * (1 + rho * x + np.sqrt((x + rho) ** 2 + 1 - rho**2))


def _robust(r):
    """Pseudo-Huber: squared loss for small errors, linear for outliers."""
    return np.sign(r) * np.sqrt(2 * (np.sqrt(1 + r**2) - 1))


def vol_error_scale(q, floor):
    """Half the bid-ask spread in vol, floored. Trade-only data uses the floor."""
    if "iv_bid" not in q:
        return np.full(len(q), floor)
    half = np.where(q.iv_bid.notna(), (q.iv_ask - q.iv_bid) / 2, q.iv_ask - q.iv)
    return np.maximum(np.nan_to_num(half, nan=0.05), floor)


GLOBAL_K = np.linspace(-2.5, 1.25, 151)  # strikes from 8% to 350% of the forward


def check_grid(k_min, k_max, sd, n=201):
    """Where arbitrage is ruled out: finely over the quotes and 3 ATM sd beyond them,
    coarsely from 8% to 350% of the forward."""
    return np.unique(np.r_[np.linspace(k_min - 3 * sd, k_max + 3 * sd, n), GLOBAL_K])


def fit_svi(k, iv, T, err, cap_w=None, floor_w=None, arb_free=True, start=None):
    """Fit one expiry.

    cap_w(k):   total variance of the later expiries. Hard limit: no calendar arbitrage.
    floor_w(k): total variance quoted by shorter expiries (NaN where none is quoted).
                Soft limit, so a curve is not extrapolated below what others show.
    """
    k, iv, err = (np.asarray(x, float) for x in (k, iv, err))
    atm = float(np.interp(0, k, iv**2 * T))
    sd, n = np.sqrt(atm), np.sqrt(len(k))
    grid = check_grid(k[0], k[-1], sd)
    cap = None if cap_w is None else cap_w(grid)
    if floor_w is not None:
        low_w = np.nan_to_num(floor_w(grid), nan=0.0)
        low_wt = 1 / np.sqrt(max(1, (low_w > 0).sum()))

    # Fit in units where k and w are of order one, so one set of bounds fits all maturities.
    def unpack(x):
        return np.array([x[0] * atm, x[1] * sd, x[2], x[3] * sd, x[4] * sd])

    def resid(x):  # x: (5, 1) or (5, m, 1) -> (m, residuals)
        p = unpack(x)
        model = np.sqrt(np.maximum(svi_w(p, k), 1e-12) / T)
        out = [_robust((model - iv) / err) / n]
        if arb_free:
            W, W1, W2 = svi_derivs(p, grid)
            W = np.maximum(W, 1e-9)
            low = x[0] + x[1] * x[4] * np.sqrt(1 - x[2] ** 2)  # minimum variance / atm
            out += [100 * np.maximum(0, 2e-3 - density_g(grid, W, W1, W2)),
                    100 * np.maximum(0, p[1] * (1 + np.abs(p[2])) - 1.99),  # Lee: wing slope < 2
                    100 * np.maximum(0, 1e-2 - low)]
            if cap is not None:
                out.append(1000 * np.maximum(0, W / cap - (1 - 1e-3)))
            if floor_w is not None:
                gap = (np.sqrt(low_w / T) - np.sqrt(W / T)) / np.median(err)
                out.append(_robust(np.maximum(0, gap)) * low_wt)
        return np.concatenate(out, axis=-1)

    lo = np.array([-20, 1e-4, -.999, -8, 1e-2])
    hi = np.array([5, 20, .999, 8, 20])

    def jac(x):  # forward differences, all five parameters in one vectorised call
        h = 1e-7 * np.maximum(1, np.abs(x))
        h = np.where(x + h > hi, -h, h)
        X = np.repeat(x[:, None], 6, axis=1)
        X[np.arange(5), np.arange(1, 6)] += h
        R = resid(X[..., None])
        return ((R[1:] - R[0]) / h[:, None]).T

    starts = [(.5, .5, -.5, .3, 1.), (.2, .8, -.3, .8, .7)]
    if start is not None:  # swap one generic start for a nearby known fit
        starts[1] = np.asarray(start) / [atm, sd, 1, sd, sd]
    best = min((least_squares(lambda x: resid(x[:, None]), np.clip(x0, lo + 1e-6, hi - 1e-6), jac=jac,
                              bounds=(lo, hi), x_scale="jac", max_nfev=300, ftol=1e-7, xtol=1e-7)
                for x0 in starts), key=lambda f: f.cost)
    return unpack(best.x)


PARAMS = ("a", "b", "rho", "m", "s")


def _free_job(a):
    return fit_svi(*a, arb_free=False)


def fit_free(v, slices, floor, pool=None):
    """Independent least-squares fit per expiry, with no arbitrage conditions."""
    rows, jobs = [], []
    for r in slices.sort_values("T").itertuples():
        q = v[(v.root == r.root) & (v.expiry == r.expiry)].sort_values("k")
        jobs.append((q.k.to_numpy(), q.iv.to_numpy(), r.T, vol_error_scale(q, floor)))
        rows.append(dict(root=r.root, expiry=r.expiry, T=r.T, days=r.days, F=r.F, n=len(q),
                         k_min=q.k.min(), k_max=q.k.max()))
    P = list((pool.map if pool else map)(_free_job, jobs))
    return [{**f, **dict(zip(PARAMS, p))} for f, p in zip(rows, P)]


def fit_surface(v, free, floor):
    """Arbitrage-free fit of every expiry, long to short, each kept below the later ones.

    Long expiries are quoted over a wide range of strikes, so they pin down their own
    wings. Going the other way would force the guessed wings of short expiries onto them.
    """
    out, done = [], []
    for i in range(len(free) - 1, -1, -1):
        f = free[i]
        q = v[(v.root == f["root"]) & (v.expiry == f["expiry"])].sort_values("k")

        def shorter(x, i=i):
            w = [np.where((x >= e["k_min"]) & (x <= e["k_max"]), svi_w([e[c] for c in PARAMS], x), 0) for e in free[:i]]
            return np.max(w, axis=0)

        p = fit_svi(q.k, q.iv, f["T"], vol_error_scale(q, floor),
                    cap_w=(lambda x: np.min([svi_w(p, x) for p in done], axis=0)) if done else None,
                    floor_w=shorter if i else None, start=done[-1] if done else None)
        done.append(p)
        out.append({**f, **dict(zip(PARAMS, p))})
    return out[::-1]


def ssvi_to_svi(theta, rho, eta, gam):
    """An SSVI slice is a raw SVI slice with these parameters."""
    phi, c = ssvi_phi(theta, eta, gam), np.sqrt(1 - rho**2)
    return np.array([theta / 2 * c**2, theta * phi / 2, rho, -rho / phi, c / phi])


def fit_ssvi(v, slices, floor):
    """Three shape parameters for the whole surface; ATM variances are read off the
    quotes and made non-decreasing.

    No static arbitrage if theta phi^2 (1+|rho|) <= 4, theta phi (1+|rho|) < 4 and
    d(theta phi)/dtheta >= 0. For this phi, 0 < gam <= 1/2 and eta^2 (1+|rho|) <= 4 suffice.
    """
    s = slices.sort_values("T")
    theta = np.maximum.accumulate((s.atm**2 * s["T"]).to_numpy())
    q = v.drop(columns="T").merge(s[["root", "expiry", "T"]].assign(theta=theta), on=["root", "expiry"])
    n = q.groupby(["root", "expiry"]).k.transform("size")
    err, wt = vol_error_scale(q, floor), 1 / np.sqrt(n * len(s))

    def resid(x):
        rho, eta, gam = x
        r = _robust((np.sqrt(ssvi_w(q.k, q.theta, rho, eta, gam) / q["T"]) - q.iv) / err) * wt
        return np.append(r, 1000 * max(0, eta**2 * (1 + abs(rho)) - 4 + 1e-5))

    f = min((least_squares(resid, x0, bounds=([-.999, 1e-3, 1e-3], [.999, 2, .5]))
             for x0 in ([-.7, 1., .4], [-.4, .5, .2])), key=lambda f: f.cost)
    par = dict(zip(("rho", "eta", "gam"), map(float, f.x)))
    span = v.groupby(["root", "expiry"]).k.agg(["min", "max", "size"])
    fits = [dict(root=r.root, expiry=r.expiry, T=r.T, days=r.days, F=r.F, n=int(span.loc[(r.root, r.expiry), "size"]),
                 k_min=span.loc[(r.root, r.expiry), "min"], k_max=span.loc[(r.root, r.expiry), "max"],
                 **dict(zip(PARAMS, ssvi_to_svi(th, **par)))) for r, th in zip(s.itertuples(), theta)]
    return par, fits
