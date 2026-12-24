"""Read real option prices out of Cboe's PutWrite index (PUT), and hedge that index.

Every third Friday PUT sells one-month at-the-money S&P 500 puts at traded prices and keeps the cash in T-bills.
"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr

from .black import black_price
from .hedging import YEAR

AM = 0.27  # these options settle at the open: about 0.27 days before that day's close


def third_fridays(index, start="1996-08-01"):
    m = pd.date_range(start, index[-1], freq="MS")
    f = pd.DatetimeIndex([d + pd.Timedelta(days=14 + (4 - d.weekday()) % 7) for d in m])
    f = f[f <= index[-1]]
    return index[index.searchsorted(f, side="right") - 1]


def putwrite(s):
    """The index holds N puts and T-bills worth N times the discounted strike, so its value is N (D K - put).

    Its return from the roll day's close to the day before expiry therefore reveals the put price at the roll.
    """
    roll = third_fridays(s.index)
    a, b = roll[:-1], roll[1:]
    p = s.index[s.index.get_indexer(b) - 1]
    x = pd.DataFrame(dict(S0=s.spx[a].to_numpy(), S1=s.spx[p].to_numpy(), v0=s.vol[a].to_numpy(), v1=s.vol[p].to_numpy(),
                          r=s.r[a].to_numpy(), q=s.q[a].to_numpy(), R=s.put_index[p].to_numpy() / s.put_index[a].to_numpy()), index=a)
    x["t0"], x["t1"] = ((b - a).days - AM) / YEAR, ((b - p).days - AM) / YEAR
    x["K"] = np.floor(x.S0 / 5) * 5
    return x.dropna()


def put_prices(x, c):
    """(price the index implies, Black price at c times the VIX), both as a share of the spot."""
    D0, D1 = np.exp(-x.r * x.t0), np.exp(-x.r * x.t1)
    F0, F1 = x.S0 * np.exp((x.r - x.q) * x.t0), x.S1 * np.exp((x.r - x.q) * x.t1)
    last = D1 * black_price(F1, x.K, x.t1, c * x.v1, False)
    return (x.K * D0 - (x.K * D1 - last) / x.R) / x.S0, D0 * black_price(F0, x.K, x.t0, c * x.v0, False) / x.S0


def atm_ratio(x):
    """The multiple of the VIX at which Black prices match, on average, what the index collected for its puts."""
    z = SimpleNamespace(**{c: x[c].to_numpy() for c in x})

    def gap(c):
        a, m = put_prices(z, c)
        return (a - m).mean()
    return brentq(gap, 0.4, 1.6, xtol=1e-5)


def hedged_putwrite(s, x):
    """Daily excess return of the real index, with and without shorting its delta in the S&P 500 (total return).

    Hedged returns are set to zero on roll days: the old put settles at the open and the new one is sold around noon,
    so a hedge set the night before would sit against an index that holds no option for part of the day.
    """
    d = s.loc[x.index[0]:]
    k = np.searchsorted(x.index, d.index, side="right") - 1
    z = x.iloc[k].set_index(d.index)
    expiry = pd.DatetimeIndex(list(x.index[1:]) + [x.index[-1] + pd.Timedelta(days=28)])[k]
    tau = np.maximum((expiry - d.index).days - AM, 0.05) / YEAR
    F = d.spx * np.exp((z.r - z.q) * tau)
    vol = d.atm
    disc = np.exp(-z.r * tau)
    put = disc * black_price(F, z.K, tau, vol, False)
    sd = vol * np.sqrt(tau)
    weight = (ndtr(-np.log(F / z.K) / sd - sd / 2) * d.spx * np.exp(-z.q * tau) / (z.K * disc - put)).shift(1)
    days = d.index.to_series().diff().dt.days
    cash = d.r.shift(1) * days / YEAR
    index = d.put_index.pct_change() - cash
    hedged = (index - weight * (d.spx_tr.pct_change() - cash)).where(~d.index.isin(x.index), 0.0)
    return pd.DataFrame(dict(unhedged=index, hedged=hedged)).dropna()
