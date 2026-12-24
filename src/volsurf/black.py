"""Black-76 pricing and implied vol, vectorised.

Prices are undiscounted (forward) prices: C = F N(d1) - K N(d2).
"""
import numpy as np
from scipy.special import ndtr

SQRT_2PI = np.sqrt(2 * np.pi)


def black_price(F, K, T, sigma, is_call):
    F, K, T, sigma, is_call = np.broadcast_arrays(F, K, T, sigma, is_call)
    s = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    return np.where(is_call, F * ndtr(d1) - K * ndtr(d2), K * ndtr(-d2) - F * ndtr(-d1))


def black_vega(F, K, T, sigma):
    s = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = np.log(F / K) / s + 0.5 * s
    return F * np.exp(-0.5 * d1**2) / SQRT_2PI * np.sqrt(T)


def implied_vol(price, F, K, T, is_call, lo=1e-4, hi=10.0, iters=100):
    """Newton steps kept inside a shrinking bracket, so it cannot diverge.

    Returns NaN where the price breaks the no-arbitrage bounds
    (at or below intrinsic value, or at or above the upper bound).
    """
    price, F, K, T, is_call = np.broadcast_arrays(
        *(np.asarray(x, float) for x in (price, F, K, T)), np.asarray(is_call, bool))
    # Work with the out-of-the-money option: parity removes intrinsic value.
    intrinsic = np.maximum(np.where(is_call, F - K, K - F), 0.0)
    otm = price - intrinsic
    otm_call = K >= F
    cap = np.minimum(F, K)
    ok = (T > 0) & (otm > 0) & (otm < cap) & np.isfinite(otm)
    a, b = np.full(F.shape, lo), np.full(F.shape, hi)
    # Start at the vol of maximum vega (inflection point): Newton is monotone from there.
    with np.errstate(all="ignore"):
        x = np.clip(np.sqrt(2 * np.abs(np.log(F / K)) / T), 0.05, 5.0)
        for _ in range(iters):
            diff = black_price(F, K, T, x, otm_call) - otm
            a, b = np.where(diff < 0, x, a), np.where(diff >= 0, x, b)
            step = x - diff / black_vega(F, K, T, x)
            new = np.where((step > a) & (step < b), step, 0.5 * (a + b))
            done = ~ok | (np.abs(new - x) < 1e-13)
            x = new
            if done.all():
                break
        # A price outside [lo, hi] vols has no root in the bracket.
        good = ok & (x > lo * 1.01) & (x < hi * 0.99)
    return np.where(good, x, np.nan)
