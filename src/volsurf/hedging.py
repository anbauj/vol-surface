"""Sell an at-the-money straddle, hedge it with futures, hold it to expiry.

Everything is in forward (expiry-date) money, per unit of the entry forward price, so 0.01 means 1% of the index level.
A trade is one row of a path matrix: column 0 is the entry, and columns after the expiry repeat the last value,
so they add nothing to the profit.
"""
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .black import SQRT_2PI, black_price

YEAR = 365.0


class Trades(NamedTuple):
    F: np.ndarray        # forward price, trades x days
    tau: np.ndarray      # years left, same shape
    vol: np.ndarray      # at-the-money implied vol seen each day, same shape
    K: np.ndarray        # strike per trade
    premium: np.ndarray  # call + put received, in forward money
    iv: np.ndarray       # implied vol of that premium
    entry: pd.DatetimeIndex
    expiry: pd.DatetimeIndex


def build(close, carry, vol, entry, expiry, premium=None, strike=None, iv=None):
    """Path matrices from daily series. `carry` is the forward's yearly drift over spot, fixed at entry."""
    dates = close.index
    i, j = dates.get_indexer(entry), dates.get_indexer(expiry)
    if (i < 0).any() or (j <= i).any():
        raise ValueError("entry and expiry must be dates in the price series, in order")
    col = np.minimum(i[:, None] + np.arange((j - i).max() + 1), j[:, None])
    days = np.asarray((dates - dates[0]).days, float)
    tau = (days[j][:, None] - days[col]) / YEAR
    F = close.to_numpy()[col] * np.exp(np.asarray(carry)[:, None] * tau)
    v = vol.to_numpy()[col]
    K = F[:, 0].copy() if strike is None else np.asarray(strike, float)
    iv = v[:, 0].copy() if iv is None else np.asarray(iv, float)
    if premium is None:
        premium = straddle(F[:, 0], K, tau[:, 0], iv)
    return Trades(F, tau, v, K, np.asarray(premium, float), iv, pd.DatetimeIndex(entry), pd.DatetimeIndex(expiry))


def straddle(F, K, T, sigma):
    return black_price(F, K, T, sigma, True) + black_price(F, K, T, sigma, False)


def _d1(F, K, tau, sigma):
    s = np.maximum(sigma * np.sqrt(tau), 1e-9)
    return np.log(F / K) / s + s / 2


def delta(F, K, tau, sigma):
    """Straddle delta: call N(d1) plus put N(d1) - 1."""
    return 2 * ndtr(_d1(F, K, tau, sigma)) - 1


def vega(F, K, tau, sigma):
    """Straddle vega per unit of vol, divided by F."""
    return 2 * np.exp(-0.5 * _d1(F, K, tau, sigma) ** 2) / SQRT_2PI * np.sqrt(tau)


def hedge(t, vol="current", every=1, band=0.0, slope=0.0, lag=0):
    """Futures held after each day's close (trades x days-1). Each value uses only prices up to that day.

    vol   : "entry" keeps the vol the option was sold at, "current" uses each day's vol
    every : rebalance every n-th day;  band: only when the hedge is off by more than this delta
    slope : smile adjustment, the assumed change in the option's vol per unit move of ln(F) (one number or one per trade)
    lag   : trade on the delta of this many days ago
    """
    sigma = np.broadcast_to(t.iv[:, None], t.F.shape) if vol == "entry" else t.vol
    K = t.K[:, None]
    target = delta(t.F, K, t.tau, sigma) + np.reshape(slope, (-1, 1)) * vega(t.F, K, t.tau, sigma)
    target = target[:, :-1]
    if lag:
        target = np.hstack([np.zeros((len(target), lag)), target[:, :-lag]])
    held = np.empty_like(target)
    now = np.zeros(len(target))
    for d in range(target.shape[1]):
        trade = (np.abs(target[:, d] - now) > band) & (d % every == 0)
        now = np.where(trade, target[:, d], now)
        held[:, d] = now
    return held


def pnl(t, h, futures_cost=0.0, option_cost=0.0):
    """Profit per trade as a fraction of the entry forward.

    futures_cost : fraction of the value traded;  option_cost : fraction of the premium lost when selling
    """
    F0 = t.F[:, 0]
    option = t.premium * (1 - option_cost) - np.abs(t.F[:, -1] - t.K)
    live = t.tau[:, :-1] > 0  # after expiry nothing is traded, and the futures expire with the option
    traded = np.abs(np.diff(h, axis=1, prepend=0)) * live
    return (option + (h * np.diff(t.F, axis=1)).sum(1) - futures_cost * (traded * t.F[:, :-1]).sum(1)) / F0


def smile_exposure(t, vol="current"):
    """Extra profit per unit of `slope`: the daily-hedged profit is exactly pnl(0) + slope * this."""
    sigma = np.broadcast_to(t.iv[:, None], t.F.shape) if vol == "entry" else t.vol
    v = vega(t.F, t.K[:, None], t.tau, sigma)[:, :-1]
    return (v * np.diff(t.F, axis=1)).sum(1) / t.F[:, 0]


def learned_slope(t, base, exposure, min_trades):
    """The slope that would have minimised the variance of all trades already expired at each entry date."""
    order = np.argsort(t.expiry.to_numpy(), kind="stable")
    x, y = exposure[order], base[order]
    n = np.arange(1, len(x) + 1)
    cov = np.cumsum(x * y) / n - np.cumsum(x) * np.cumsum(y) / n**2
    var = np.cumsum(x * x) / n - (np.cumsum(x) / n) ** 2
    done = np.searchsorted(t.expiry.to_numpy()[order], t.entry.to_numpy(), side="right")  # expired by the entry close
    out = np.full(len(x), np.nan)
    ok = done >= min_trades
    out[ok] = -cov[done[ok] - 1] / var[done[ok] - 1]
    return out


def realised_vol(t):
    """Annualised root of summed squared log moves (no mean removed), on the same calendar-day clock as the VIX."""
    return np.sqrt((np.diff(np.log(t.F), axis=1) ** 2).sum(1) / t.tau[:, 0])


def newey_west_t(x, lags):
    """t-statistic of a mean, allowing neighbouring values to be correlated."""
    x = np.asarray(x, float)
    n, e = len(x), x - x.mean()
    s = e @ e / n + 2 * sum((1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n for k in range(1, lags + 1))
    return x.mean() / np.sqrt(s / n)
