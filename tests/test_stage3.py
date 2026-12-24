import numpy as np
import pytest

from volsurf.black import black_price
from volsurf.heston import Calibration, Pricer, atm_skew, char_fn, feller, fft_calls, simulate

FO = (0.0175, 1.5768, 0.0398, 0.5751, -0.5711)  # Fang & Oosterlee (2008) test case; Feller fails


@pytest.mark.parametrize("T, ref", [(1, 5.785155450), (10, 22.318945791)])
def test_published_reference_prices(T, ref):
    assert 100 * Pricer([0.0], T, 0.03 * T).call(FO)[0] == pytest.approx(ref, abs=1e-6)


def test_characteristic_function_is_a_martingale():
    for T in (.02, 1, 10):
        assert char_fn(0.0, T, FO) == pytest.approx(1)
        assert char_fn(-1j, T, FO) == pytest.approx(1)


def test_no_vol_of_vol_is_black_scholes():
    k = np.linspace(-.5, .4, 19)
    np.testing.assert_allclose(Pricer(k, .5, .02).call((.04, 1., .04, 1e-4, 0.)), black_price(1, np.exp(k), .5, .2, True), atol=1e-8)


def test_fft_agrees_with_direct_integral():
    k = np.linspace(-.6, .4, 21)
    for T in (.1, 1, 3):
        kg, c = fft_calls(T, FO)
        i = np.searchsorted(kg, k)
        np.testing.assert_allclose(c[i], Pricer(kg[i], T, .03 * T).call(FO), atol=1e-7)


def test_monte_carlo_agrees_with_formula():
    F = simulate(1.0, FO, paths=60_000, steps=100, seed=1)
    assert F.mean() == pytest.approx(1, abs=4 * F.std() / np.sqrt(60_000))
    for k in (-.2, 0., .1):
        pay = np.maximum(np.exp(k) - F, 0)
        put = Pricer([k], 1.0, .03).call(FO)[0] - 1 + np.exp(k)
        assert pay.mean() == pytest.approx(put, abs=4 * pay.std() / np.sqrt(60_000))


def test_short_expiry_integral_has_converged():
    p, k = (.008, 8., .03, 3., -.7), np.linspace(-.1, .04, 15)
    coarse = Pricer(k, 5 / 365, .008 * 5 / 365)

    class Fine(Pricer):
        PANELS = tuple((b, 200) for b in (*np.arange(1, 60, 2), *np.arange(60, 400, 10), 1000, 4000))
    np.testing.assert_allclose(coarse.vol(p), Fine(k, 5 / 365, .008 * 5 / 365).vol(p), atol=2e-5)


def test_calibration_recovers_known_parameters():
    p = np.array([.015, 3., .04, .9, -.7])
    k = np.linspace(-.25, .12, 20)
    sl = [(T, k * np.sqrt(T / .5), Pricer(k * np.sqrt(T / .5), T, .03 * T).vol(p)) for T in (.05, .25, 1., 2.)]
    got, rmse = Calibration(sl).fit(starts=[(.03, 1., .06, .5, -.4)])
    np.testing.assert_allclose(got, p, rtol=1e-3)
    assert rmse < 1e-4


def test_skew_sign_and_feller():
    assert atm_skew(FO, .5) < 0 < atm_skew((*FO[:4], .5), .5)
    assert feller(FO) == pytest.approx(2 * 1.5768 * .0398 / .5751**2)
