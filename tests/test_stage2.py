import numpy as np
import pandas as pd
import pytest

from volsurf.arbitrage import prob_below, quote_butterflies, risk_neutral, surface_report
from volsurf.black import black_price
from volsurf.screen import screen, stale_quotes
from volsurf.svi import (PARAMS, density_g, fit_free, fit_ssvi, fit_surface, fit_svi, ssvi_to_svi, ssvi_w, svi_derivs, svi_w)

GOOD = [0.004, 0.06, -0.6, 0.02, 0.12]
# Gatheral & Jacquier (2014), section 5.1: a smile (from A. Vogt) with butterfly arbitrage
VOGT = [-0.0410, 0.1331, 0.3060, 0.3586, 0.4153]


def as_fit(p, k, T=1.0, expiry="2027-01-15"):
    return dict(root="SPXW", expiry=expiry, T=T, days=T * 365.25, F=100.0, n=len(k), k_min=k[0], k_max=k[-1], **dict(zip(PARAMS, p)))


def market(slices, k=np.linspace(-.4, .25, 40)):
    """(quotes, slice table) for {expiry: (T, svi parameters)}"""
    v, s = [], []
    for e, (T, p) in slices.items():
        iv = np.sqrt(svi_w(p, k) / T)
        v.append(pd.DataFrame(dict(root="SPXW", expiry=e, k=k, iv=iv, iv_bid=iv - .001, iv_ask=iv + .001, T=T)))
        s.append(dict(root="SPXW", expiry=e, T=T, days=T * 365.25, F=100.0, atm=float(np.sqrt(svi_w(p, 0.0) / T)), n=len(k)))
    return pd.concat(v, ignore_index=True), pd.DataFrame(s)


def test_derivatives_match_finite_differences():
    k, h = np.linspace(-1, .5, 31), 1e-4
    w, w1, w2 = svi_derivs(GOOD, k)
    np.testing.assert_allclose(w1, (svi_w(GOOD, k + h) - svi_w(GOOD, k - h)) / (2 * h), atol=1e-7)
    np.testing.assert_allclose(w2, (svi_w(GOOD, k + h) - 2 * w + svi_w(GOOD, k - h)) / h**2, atol=1e-5)


def test_fit_recovers_smile_and_ignores_an_outlier():
    k = np.linspace(-.5, .3, 60)
    iv = np.sqrt(svi_w(GOOD, k) / .5)
    bad = iv.copy()
    bad[10] += .15
    for quotes, tol in ((iv, 2e-5), (bad, 5e-4)):
        p = fit_svi(k, quotes, .5, np.full(60, .001))
        np.testing.assert_allclose(np.sqrt(svi_w(p, k) / .5), iv, atol=tol)


def test_known_butterfly_arbitrage_is_found_and_removed():
    k = np.linspace(-1.2, 1.2, 80)
    assert surface_report([as_fit(VOGT, k)])[0]["min_g"] < 0
    p = fit_svi(k, np.sqrt(svi_w(VOGT, k)), 1.0, np.full(80, .001))
    assert surface_report([as_fit(p, k)])[0]["min_g"] >= 0


def test_calendar_arbitrage_is_found_and_removed():
    # Second expiry's put wing dips under the first one's
    v, s = market({"2027-01-15": (.25, [.002, .08, -.7, 0, .1]), "2027-04-16": (.5, [.008, .04, -.2, 0, .1])})
    free = fit_free(v, s, .001)
    assert surface_report(free)[1]["calendar_gap_quoted"] > .5
    rep = surface_report(fit_surface(v, free, .001))
    assert all(r["calendar_gap"] == 0 and r["min_g"] >= 0 for r in rep)


def test_clean_surface_is_left_alone():
    v, s = market({"2027-01-15": (.25, GOOD), "2027-07-16": (.75, [.01, .1, -.6, .03, .2])})
    fits = fit_surface(v, fit_free(v, s, .001), .001)
    for f in fits:
        q = v[v.expiry == f["expiry"]]
        np.testing.assert_allclose(np.sqrt(svi_w([f[c] for c in PARAMS], q.k) / f["T"]), q.iv, atol=5e-4)


def test_ssvi_equals_its_svi_form_and_is_recovered():
    par, k = dict(rho=-.6, eta=1.1, gam=.4), np.linspace(-.4, .25, 40)
    th = {"2027-01-15": (.1, .002), "2027-04-16": (.35, .01), "2027-12-17": (1.0, .035)}
    v, s = market({e: (T, ssvi_to_svi(t, **par)) for e, (T, t) in th.items()})
    np.testing.assert_allclose(svi_w(ssvi_to_svi(.01, **par), k), ssvi_w(k, .01, **par), rtol=1e-12)
    got, fits = fit_ssvi(v, s, .001)
    assert got == pytest.approx(par, abs=.02)
    assert all(r["calendar_gap"] == 0 and r["min_g"] >= 0 for r in surface_report(fits))


def test_density_is_a_probability_and_reprices_options():
    x, p = risk_neutral(GOOD)
    dx = x[1] - x[0]
    assert (p >= 0).all()
    assert p.sum() * dx == pytest.approx(1, abs=1e-6)
    assert (p * np.exp(x)).sum() * dx == pytest.approx(1, abs=1e-6)  # forward is a fair price
    for k in (-.2, 0., .1):
        put = (p * np.maximum(np.exp(k) - np.exp(x), 0)).sum() * dx
        assert put == pytest.approx(float(black_price(1, np.exp(k), 1, np.sqrt(svi_w(GOOD, k)), False)), abs=1e-6)
        assert float(prob_below(GOOD, k)) == pytest.approx(p[x < k].sum() * dx, abs=1e-3)


def test_flat_smile_gives_lognormal():
    k = np.linspace(-1, 1, 21)
    np.testing.assert_allclose(density_g(k, *svi_derivs([.04, 0, 0, 0, 1], k)), 1)


def test_stale_quote_is_the_only_one_dropped():
    K = np.arange(80., 101, 2)
    mid = black_price(100, K, .25, .2, False)
    bid, ask = mid - .02, mid + .02
    bid[3], ask[3] = bid[3] + 3, ask[3] + 3
    assert np.flatnonzero(stale_quotes(bid, ask, K, False)).tolist() == [3]
    C = black_price(100, K + 20, .25, .2, True)
    assert not stale_quotes(C - .02, C + .02, K + 20, True).any()


def test_screen_counts_every_row():
    v = pd.DataFrame(dict(root="NIFTY", expiry="2026-12-29", is_call=False, strike=np.arange(12.), k=0., mid=[.5, .5, *range(2, 12)]))
    kept, log = screen(v, min_price=1)
    assert len(kept) == 10 and len(kept) + sum(log.values()) == len(v)


def test_quote_butterflies_separates_mid_from_tradeable():
    K = np.array([90., 95, 100])
    q = pd.DataFrame(dict(root="SPXW", expiry="e", is_call=False, strike=K, mid=[1., 2.6, 4.]))  # 2.6 > (1+4)/2
    assert quote_butterflies(q.assign(bid=q.mid - .2, ask=q.mid + .2)) == (1, 1, 0)
    assert quote_butterflies(q.assign(bid=q.mid - .01, ask=q.mid + .01)) == (1, 1, 1)
