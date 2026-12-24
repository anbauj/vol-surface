"""Heston (1993) model: pricing, simulation and calibration.

    dF = F sqrt(v) dW1,   dv = kappa (theta - v) dt + sigma sqrt(v) dW2,   corr(dW1, dW2) = rho

Parameters are always ordered (v0, kappa, theta, sigma, rho). Prices are undiscounted.
"""
import numpy as np
from scipy.optimize import least_squares

from .black import black_vega, implied_vol

NAMES = ("v0", "kappa", "theta", "sigma", "rho")
LO = np.array([1e-4, 0.01, 1e-4, 0.01, -0.999])
HI = np.array([1.0, 25.0, 1.0, 10.0, 0.999])


def char_fn(u, T, p):
    """E[exp(i u ln(F_T/F_0))], in the form that stays continuous at long maturities
    (Albrecher et al. 2007). Parameters may be arrays that broadcast against u."""
    v0, kappa, theta, sigma, rho = p
    iu, s2 = 1j * u, sigma**2
    b = kappa - rho * sigma * iu
    d = np.sqrt(b**2 + s2 * (iu + u**2))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = kappa * theta / s2 * ((b - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    return np.exp(C + v0 / s2 * (b - d) * (1 - e) / (1 - g * e))


class Pricer:
    """Lewis (2001) integral for one expiry and fixed strikes:

        C/F = 1 - exp(k/2)/pi * Int_0^inf Re[exp(-iuk) phi(u - i/2)] / (u^2 + 1/4) du

    The exp(-iuk) table does not depend on the parameters, so it is built once.
    `var` is a rough total variance that sets the integration range.
    """
    # Gauss-Legendre panels (upper end, nodes). The first two resolve 1/(u^2 + 1/4) near
    # zero; the rest are in units of 1/sqrt(var), where phi varies.
    NEAR = ((1, 16), (4, 16))
    PANELS = ((3, 48), (12, 96), (60, 160), (400, 160))

    def __init__(self, k, T, var):
        self.k, self.T = np.atleast_1d(np.asarray(k, float)), T
        u, w, a = [], [], 0.0
        s = np.sqrt(var)
        for b, n in self.NEAR + tuple((b / s, n) for b, n in self.PANELS):
            x, wx = np.polynomial.legendre.leggauss(n)
            u.append(a + (b - a) * (x + 1) / 2)
            w.append(wx * (b - a) / 2)
            a = b
        self.u, w = np.concatenate(u), np.concatenate(w)
        W = w / (self.u**2 + 0.25) / np.pi
        kk = self.k[:, None] * self.u
        damp = np.exp(self.k / 2)[:, None] * W
        self.cos, self.sin = (damp * np.cos(kk)).T, (damp * np.sin(kk)).T

    def call(self, p):
        """C/F for parameters p: shape (5,) -> (strikes,), or (5, m) -> (m, strikes)."""
        p = np.asarray(p, float)
        phi = char_fn(self.u - 0.5j, self.T, p[..., None] if p.ndim > 1 else p)
        return 1 - (phi.real @ self.cos + phi.imag @ self.sin)

    def otm(self, p):
        """Out-of-the-money option (put below the forward, call above) over F."""
        c = self.call(p)
        return np.where(self.k < 0, c - (1 - np.exp(self.k)), c)

    def vol(self, p):
        return implied_vol(np.maximum(self.otm(p), 0), 1.0, np.exp(self.k), self.T, self.k >= 0)


def fft_calls(T, p, alpha=1.5, N=2**15, du=0.05):
    """Carr-Madan (1999): C/F on a whole grid of log-strikes from one FFT."""
    u = np.arange(N) * du
    dk = 2 * np.pi / (N * du)
    k = -N * dk / 2 + dk * np.arange(N)
    psi = char_fn(u - (alpha + 1) * 1j, T, p) / (alpha**2 + alpha - u**2 + 1j * (2 * alpha + 1) * u)
    simpson = (3 + (-1.0) ** np.arange(1, N + 1)) / 3
    simpson[0] = 1 / 3
    x = np.exp(1j * u * N * dk / 2) * psi * du * simpson
    return k, np.exp(-alpha * k) / np.pi * np.fft.fft(x).real


def simulate(T, p, paths=100_000, steps=200, seed=0):
    """F_T/F_0 by Andersen's (2008) QE scheme with the martingale correction.

    QE keeps the variance non-negative even when 2 kappa theta < sigma^2 (Feller fails).
    """
    v0, kappa, theta, sigma, rho = p
    rng, dt = np.random.default_rng(seed), T / steps
    half = paths // 2
    x, v = np.zeros(2 * half), np.full(2 * half, float(v0))
    E = np.exp(-kappa * dt)
    k1 = 0.5 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    k2 = 0.5 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    k3 = k4 = 0.5 * dt * (1 - rho**2)
    A = k2 + 0.5 * k4
    from scipy.special import ndtr
    for _ in range(steps):
        z = rng.standard_normal(half)
        zv = np.concatenate([z, -z])  # antithetic
        z = rng.standard_normal(half)
        zx = np.concatenate([z, -z])
        m = theta + (v - theta) * E
        s2 = v * sigma**2 * E / kappa * (1 - E) + theta * sigma**2 / (2 * kappa) * (1 - E) ** 2
        psi = s2 / m**2
        quad = psi <= 1.5
        with np.errstate(all="ignore"):
            r = 2 / psi
            b2 = r - 1 + np.sqrt(r) * np.sqrt(np.maximum(r - 1, 0))
            a = m / (1 + b2)
            pr = (psi - 1) / (psi + 1)
            beta = (1 - pr) / m
            U = ndtr(zv)
            new = np.where(quad, a * (np.sqrt(b2) + zv) ** 2,
                           np.where(U <= pr, 0.0, np.log((1 - pr) / np.maximum(1 - U, 1e-300)) / beta))
            logM = np.where(quad, A * b2 * a / (1 - 2 * A * a) - 0.5 * np.log(1 - 2 * A * a),
                            np.log(pr + beta * (1 - pr) / (beta - A)))
        k0 = -logM - (k1 + 0.5 * k3) * v
        x += k0 + k1 * v + k2 * new + np.sqrt(k3 * v + k4 * new) * zx
        v = new
    return np.exp(x)


def usable(q, min_delta=0.01):
    """Quotes with at least 1% delta: beyond that vega is too small to calibrate on."""
    from scipy.special import ndtr
    s = q.iv * np.sqrt(q["T"])
    d1 = -q.k / s + s / 2
    delta = np.where(q.k < 0, ndtr(-d1), ndtr(d1))
    return q[delta >= min_delta]


class Calibration:
    """Least squares on (model price - market price) / vega, which is the vol error to
    first order. Every expiry has the same total weight, however many strikes it has."""

    def __init__(self, slices):
        """slices: list of (T, k, iv) arrays."""
        self.n, self.parts = len(slices), []
        for T, k, iv in slices:
            k, iv = np.asarray(k, float), np.asarray(iv, float)
            pr = Pricer(k, T, float(np.interp(0, k, iv)) ** 2 * T)
            from .black import black_price
            K = np.exp(k)
            target = black_price(1.0, K, T, iv, k >= 0)
            wt = 1 / np.maximum(black_vega(1.0, K, T, iv), 1e-12) / np.sqrt(len(k) * self.n)
            self.parts.append((pr, target, wt))

    def resid(self, p):
        """(5,) -> (n,) or (5, m) -> (m, n); units: vol points."""
        return 100 * np.concatenate([(pr.otm(p) - t) * w for pr, t, w in self.parts], axis=-1)

    def jac(self, p, free=slice(None)):
        p = np.asarray(p, float)
        h = 1e-6 * np.maximum(np.abs(p), 1e-2)
        h = np.where(p + h > HI, -h, h)
        P = np.repeat(p[:, None], 6, axis=1)
        P[np.arange(5), np.arange(1, 6)] += h
        R = self.resid(P)
        return ((R[1:] - R[0]) / h[:, None]).T[:, free]

    STARTS = ((.02, 2., .04, .8, -.7), (.01, 8., .03, 2., -.6), (.04, .5, .08, .4, -.8), (.015, 15., .03, 4., -.7))

    def fit(self, starts=None, fixed=None):
        """Best of several starts. `fixed`: {index: value} holds parameters constant."""
        fixed = fixed or {}
        free = [i for i in range(5) if i not in fixed]

        def full(x):
            p = np.empty(5)
            p[free] = x
            for i, val in fixed.items():
                p[i] = val
            return p

        runs = []
        for s in starts or self.STARTS:
            x0 = np.clip(np.asarray(s, float), LO * 1.01 + 1e-9, HI * .99)[free]
            runs.append(least_squares(lambda x: self.resid(full(x)), x0, jac=lambda x: self.jac(full(x), free),
                                      bounds=(LO[free], HI[free]), x_scale=np.maximum(np.abs(x0), 1e-2), max_nfev=200))
        runs.sort(key=lambda r: r.cost)
        self.runs = [(full(r.x), np.sqrt(2 * r.cost)) for r in runs]
        return self.runs[0]  # parameters, root-mean-square error in vol points


def feller(p):
    """2 kappa theta / sigma^2. Below 1, the model's variance can touch zero."""
    return 2 * p[1] * p[2] / p[3] ** 2


def atm_skew(p, T, h=1e-3):
    """Slope of implied vol in log-strike at the forward."""
    sd = np.sqrt((p[2] + (p[0] - p[2]) * (1 - np.exp(-p[1] * T)) / (p[1] * T)) * T)
    h = h * sd / 0.05
    v = Pricer([-h, h], T, sd**2).vol(p)
    return float((v[1] - v[0]) / (2 * h))
