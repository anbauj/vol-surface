"""Stage 4: the hedging engine is checked in simulated markets, where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

from volsurf import hedging as hg
from volsurf import putwrite as pw
from volsurf.black import black_price

T, IV = 30 / 365, 0.20


def world(sigma_real, steps=21, n=60_000, seed=1, iv=IV, vol=None, F=None):
    if F is None:
        z = np.random.default_rng(seed).standard_normal((n, steps)) * np.sqrt(T / steps)
        F = np.exp(np.hstack([np.zeros((n, 1)), np.cumsum(sigma_real * z - sigma_real**2 * T / steps / 2, axis=1)]))
    n, m = len(F), F.shape[1]
    tau = np.broadcast_to(np.linspace(T, 0, m), F.shape)
    K = np.ones(n)
    day = pd.DatetimeIndex(["2020-01-01"] * n)
    return hg.Trades(F, tau, np.full(F.shape, iv) if vol is None else vol, K, hg.straddle(F[:, 0], K, T, iv), np.full(n, iv), day, day)


def test_fair_price_earns_nothing_and_error_matches_theory():
    """Derman-Kamal: hedging N times leaves a standard deviation of sqrt(pi/4) * vega * vol / sqrt(N)."""
    for steps in (21, 84):
        t = world(IV, steps)
        x = hg.pnl(t, hg.hedge(t))
        assert abs(x.mean()) < 4 * x.std() / np.sqrt(len(x))
        theory = np.sqrt(np.pi / 4) * hg.vega(1, 1, T, IV) * IV / np.sqrt(steps)
        assert x.std() == pytest.approx(theory, rel=0.06)


@pytest.mark.parametrize("rule", [dict(), dict(vol="entry"), dict(every=5), dict(band=0.1), dict(slope=-0.5), dict(lag=1)])
def test_selling_too_expensive_earns_the_price_difference_whatever_the_hedge(rule):
    t = world(0.16)
    x = hg.pnl(t, hg.hedge(t, **rule))
    edge = hg.straddle(1, 1, T, IV) - hg.straddle(1, 1, T, 0.16)
    assert x.mean() == pytest.approx(edge, abs=4 * x.std() / np.sqrt(len(x)))


def test_hedging_removes_most_of_the_risk():
    t = world(IV)
    assert hg.pnl(t, hg.hedge(t)).std() < 0.3 * hg.pnl(t, np.zeros((len(t.F), 21))).std()


def test_small_trade_by_hand():
    F = np.array([[100.0, 102.0, 101.0]])
    t = hg.Trades(F, np.array([[2, 1, 0]]) / 365, np.full((1, 3), IV), np.array([100.0]), np.array([1.5]), np.array([IV]), None, None)
    h = np.array([[0.1, 0.6]])
    # premium 1.5*0.98 - payoff 1 + 0.1*(+2) + 0.6*(-1) - 1% * (0.1*100 + 0.5*102)
    assert hg.pnl(t, h, 0.01, 0.02)[0] == pytest.approx((1.47 - 1 + 0.2 - 0.6 - 0.61) / 100)


def test_no_look_ahead():
    t = world(IV, n=500)
    G = t.F.copy()
    G[:, 11:] *= 1.3
    for rule in (dict(), dict(band=0.1), dict(every=5), dict(slope=-0.4), dict(lag=1)):
        a, b = hg.hedge(t, **rule), hg.hedge(t._replace(F=G), **rule)
        assert np.array_equal(a[:, :11], b[:, :11]) and not np.array_equal(a, b)


def test_profit_is_linear_in_the_smile_slope():
    t = world(0.18, n=1000)
    got = hg.pnl(t, hg.hedge(t, slope=-0.7))
    assert got == pytest.approx(hg.pnl(t, hg.hedge(t)) - 0.7 * hg.smile_exposure(t))


def test_smile_adjustment_helps_when_vol_rises_as_prices_fall():
    """Heston-type world: the best slope is negative there, and close to zero if the two are unrelated."""
    rng, n, m, sub = np.random.default_rng(3), 20_000, 21, 8
    dt, best = T / m / sub, {}
    for rho in (-0.8, 0.0):
        x, v = np.zeros(n), np.full(n, 0.04)
        X, V = [x], [v]
        for _ in range(m):
            for _ in range(sub):
                z = rng.standard_normal((2, n))
                s = np.sqrt(v * dt)
                x = x + s * z[0] - v * dt / 2
                v = np.maximum(v + 4 * (0.04 - v) * dt + 0.8 * s * (rho * z[0] + np.sqrt(1 - rho**2) * z[1]), 1e-6)
            X, V = X + [x], V + [v]
        t = world(None, F=np.exp(np.array(X).T), vol=np.sqrt(np.array(V).T))
        a, b = hg.pnl(t, hg.hedge(t)), hg.smile_exposure(t)
        best[rho] = -np.cov(a, b)[0, 1] / b.var(ddof=1)
        if rho:
            assert (a + best[rho] * b).std() < 0.9 * a.std()
    assert best[-0.8] < -0.4 and abs(best[0.0]) < 0.15


def test_learned_slope_uses_only_finished_trades():
    days = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(0)
    x, y = rng.standard_normal((2, 370))
    t = hg.Trades(*[None] * 6, entry=days[:370], expiry=days[21:391])
    s = hg.learned_slope(t, y, x, 50)
    assert np.isnan(s[:70]).all() and np.isfinite(s[70:]).all()  # trade 70 is entered as the 50th trade expires
    done = t.expiry <= t.entry[200]
    assert s[200] == pytest.approx(-np.cov(x[done], y[done])[0, 1] / x[done].var(ddof=1))


def test_build_from_daily_prices():
    days = pd.bdate_range("2021-03-01", periods=30)
    close = pd.Series(np.linspace(100, 129, 30), days)
    t = hg.build(close, [0.0, 0.05], pd.Series(0.2, days), days[[0, 3]], days[[10, 8]])
    assert t.F.shape == (2, 11) and t.F[0, -1] == close.iloc[10] and (t.F[1, 5:] == close.iloc[8]).all()
    assert t.tau[0, 0] == pytest.approx(14 / 365) and t.tau[1, -1] == 0
    assert t.K[1] == pytest.approx(close.iloc[3] * np.exp(0.05 * t.tau[1, 0]))
    moves = np.diff(np.log(close.iloc[:11]))
    assert hg.realised_vol(t)[0] == pytest.approx(np.sqrt((moves**2).sum() * 365 / 14))


def test_newey_west():
    x = np.random.default_rng(5).standard_normal(4000) + 0.05
    assert hg.newey_west_t(x, 0) == pytest.approx(x.mean() / x.std() * np.sqrt(len(x)))
    y = np.convolve(x, np.ones(20) / 20, "valid")  # overlapping averages carry less information than they seem to
    assert hg.newey_west_t(y, 30) < 0.35 * hg.newey_west_t(y, 0)


@pytest.fixture(scope="module")
def fake_putwrite():
    """Fifteen years of a made-up index that sells puts at exactly 0.85 times its VIX, in a market with lower real vol."""
    days = pd.bdate_range("2000-01-03", "2014-12-31")
    rng = np.random.default_rng(7)
    vix = 0.20 * np.exp(0.3 * np.sin(np.arange(len(days)) / 300))
    spx = pd.Series(1000 * np.exp(np.cumsum(0.13 * rng.standard_normal(len(days)) / np.sqrt(252))), days).round(2)
    s = pd.DataFrame(dict(spx=spx, spx_tr=spx, vol=vix, atm=0.85 * vix, r=0.0, q=0.0))
    roll, V, level = pw.third_fridays(days, "2000-01-01"), 100.0, {}
    for a, b in zip(roll[:-1], roll[1:]):
        K = np.floor(spx[a] / 5) * 5
        life = days[(days >= a) & (days < b)]
        put = black_price(spx[life], K, ((b - life).days - pw.AM) / 365, s.atm[life], False)
        units = V / (K - put[0])
        level.update(zip(life, units * (K - put)))
        V = units * (K - max(K - spx[b], 0))
    level[roll[-1]] = V
    return s.assign(put_index=pd.Series(level))


def test_option_prices_are_recovered_from_the_putwrite_index(fake_putwrite):
    x = pw.putwrite(fake_putwrite)
    assert len(x) > 170 and pw.atm_ratio(x) == pytest.approx(0.85, abs=1e-3)


def test_hedged_putwrite_keeps_the_edge_and_loses_the_market_risk(fake_putwrite):
    out = pw.hedged_putwrite(fake_putwrite, pw.putwrite(fake_putwrite))
    market = fake_putwrite.spx.pct_change().reindex(out.index)
    assert out.hedged.mean() > 0  # sold at about 17% vol, realised 13%
    assert out.unhedged.corr(market) > 0.7 and abs(out.hedged.corr(market)) < 0.1
