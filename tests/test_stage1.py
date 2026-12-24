import numpy as np
import pandas as pd
import pytest

from volsurf.black import black_price, black_vega, implied_vol
from volsurf.clean import add_time_and_mid, build_smiles, filter_quotes, vix_style
from volsurf import data
from volsurf.data import expiry_time

NOW = pd.Timestamp("2026-01-05 18:00", tz="UTC")


def true_vol(k):
    return 0.18 - 0.25 * k + 0.6 * k**2


def fake_chain(expiry="2026-07-17", root="SPXW", F=5000.0, r=0.04, half=0.05):
    T = (expiry_time(root, expiry) - NOW).total_seconds() / (365.25 * 86400)
    rows = []
    for K in np.arange(3500, 6501, 25.0):
        for c in (True, False):
            p = np.exp(-r * T) * float(black_price(F, K, T, true_vol(np.log(K / F)), c))
            rows.append(dict(root=root, expiry=expiry, strike=K, is_call=c, bid=p - half, ask=p + half,
                             last=p, volume=100, open_interest=1, spot=4950.0, rate=0.01, quote_time=NOW))
    return pd.DataFrame(rows)


def test_put_call_parity():
    K = np.linspace(50, 200, 40)
    np.testing.assert_allclose(black_price(100, K, 1, .3, True) - black_price(100, K, 1, .3, False), 100 - K, atol=1e-10)


def test_known_value():
    # Hull: S=42 K=40 r=10% sigma=20% T=0.5 -> call 4.76, put 0.81
    F, D = 42 * np.exp(.05), np.exp(-.05)
    assert D * black_price(F, 40, .5, .2, True) == pytest.approx(4.76, abs=.005)
    assert D * black_price(F, 40, .5, .2, False) == pytest.approx(0.81, abs=.005)


def test_vega_matches_finite_difference():
    fd = (black_price(100, 110, .5, .2001, True) - black_price(100, 110, .5, .1999, True)) / 2e-4
    assert black_vega(100, 110, .5, .2) == pytest.approx(float(fd), rel=1e-6)


def test_iv_round_trip():
    k, T, s = np.meshgrid(np.linspace(-1, .6, 33), [.01, .1, 1, 5], [.05, .2, .6, 2])
    K = 100 * np.exp(k)
    for c in (True, False):
        p = black_price(100, K, T, s, c)
        otm = (K >= 100) == c
        use = otm & (p > 1e-10)
        np.testing.assert_allclose(implied_vol(p, 100, K, T, c)[use], s[use], rtol=1e-7)


def test_iv_matches_lets_be_rational():
    j = pytest.importorskip("py_lets_be_rational")
    for K in (60, 85, 100, 120, 160):
        for T in (.02, .5, 3):
            p = float(black_price(100, K, T, .27, K >= 100))
            if p > 1e-10:
                ref = j.implied_volatility_from_a_transformed_rational_guess(p, 100., float(K), T, 1. if K >= 100 else -1.)
                assert float(implied_vol(p, 100, K, T, K >= 100)) == pytest.approx(ref, rel=1e-8)


def test_iv_rejects_arbitrage_prices():
    assert np.isnan(implied_vol([19.9, 0, 101, np.nan], 100, [80, 120, 120, 100], 1, True)).all()


def test_recovers_forward_rate_and_smile():
    v, s, _ = build_smiles(fake_chain())
    assert s.F[0] == pytest.approx(5000, rel=1e-6)
    assert s.rate_source[0] == "parity" and s.rate[0] == pytest.approx(.04, abs=1e-5)
    np.testing.assert_allclose(v.iv, true_vol(v.k), atol=1e-5)
    assert ((v.iv_bid.fillna(0) < v.iv) & (v.iv < v.iv_ask)).all()
    assert s.atm[0] == pytest.approx(.18, abs=1e-3) and s.rr25[0] > 0


def test_stale_quote_does_not_move_forward():
    c = fake_chain()
    bad = (c.strike == 5000) & c.is_call
    c.loc[bad, ["bid", "ask"]] += 40
    assert build_smiles(c)[1].F[0] == pytest.approx(5000, rel=1e-5)


def test_filters_and_accounting():
    c = fake_chain()
    c.loc[0, "bid"] = 0
    c.loc[1, "ask"] = c.loc[1, "bid"] - 1
    kept, log = filter_quotes(add_time_and_mid(c))
    assert log["zero or missing bid"] >= 1 and log["ask missing or not above bid"] >= 1
    v, _, full = build_smiles(c)
    assert len(v) + sum(full.values()) == len(c)


def test_am_and_pm_settlement_kept_apart():
    assert (expiry_time("SPXW", "2026-01-16") - expiry_time("SPX", "2026-01-16")).total_seconds() == 6.5 * 3600
    _, s, _ = build_smiles(pd.concat([fake_chain(root="SPX"), fake_chain(root="SPXW")]))
    assert sorted(s.root) == ["SPX", "SPXW"]


def test_trade_price_market_without_quotes():
    v, s, _ = build_smiles(fake_chain(root="NIFTY").drop(columns=["bid", "ask"]))
    # Trade prices are not simultaneous, so the discount rate is never inferred from them.
    assert s.rate_source[0] == "fallback"
    assert s.F[0] == pytest.approx(5000, rel=1e-3) and "iv_bid" not in v


def test_wide_spreads_fall_back_to_tbill_rate():
    assert build_smiles(fake_chain(half=8))[1].rate_source[0] == "fallback"


def test_unknown_contract_type_is_excluded_and_counted():
    odd = fake_chain().assign(root="SPXO")
    _, s, log = build_smiles(pd.concat([fake_chain(), odd]))
    assert list(s.root) == ["SPXW"] and log["other contract type"] == len(odd)


def test_vix_style_recovers_flat_vol(monkeypatch):
    monkeypatch.setattr("test_stage1.true_vol", lambda k: 0.2 + 0 * k)
    c = pd.concat([fake_chain(e, half=1e-4) for e in ("2026-01-30", "2026-02-13")])
    assert vix_style(c, build_smiles(c)[1]) == pytest.approx(20, abs=.1)


def test_saved_day_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    path = data.save(fake_chain(), "spx")
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        data.save(fake_chain(F=5100.0), "spx")
    assert path.read_bytes() == before and len(list(path.parent.iterdir())) == 1


def test_load_picks_requested_day_or_latest(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    for i in range(2):
        data.save(fake_chain().assign(quote_time=NOW + pd.Timedelta(days=i)), "spx")
    assert data.load("spx", "2026-01-05").quote_time.iloc[0] == NOW
    assert data.load("spx").quote_time.iloc[0] == NOW + pd.Timedelta(days=1)
