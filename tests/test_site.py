"""The page's JavaScript must give the same numbers as the Python code, and its data the published results."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from volsurf.arbitrage import prob_below
from volsurf.heston import Calibration, Pricer
from volsurf.svi import svi_w

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def node(body):
    """Run `body` with M (model.js) and D (data.js) loaded; it must return something JSON can hold."""
    code = f"const M=require('./docs/model.js'),D=require('./docs/data.js');console.log(JSON.stringify((()=>{{{body}}})()))"
    out = subprocess.run(["node", "-e", code], cwd=ROOT, capture_output=True, text=True, timeout=100)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def data():
    return node("return D")


PARAMS = [[.00352634, 10.3689, .0513658, 2.86632, -.701789], [.04, 1.5, .05, .4, -.6], [1e-4, 25, .0396605, 3.4228, -.565241],
          [.09, .1, .2, 6, .4], [.02, 5, .04, .1, -.99]]


@pytest.mark.parametrize("p", PARAMS)
def test_heston_vols_match_python(data, p):
    js = node(f"return D.heston.smiles.map(s=>new M.Pricer(s.k,s.T,.03*s.T).prices({p}))")
    for s, got in zip(data["heston"]["smiles"], js):
        want = Pricer(s["k"], s["T"], .03 * s["T"]).otm(p)
        assert np.abs(np.array(got) - want).max() < 1e-12


def test_implied_vol_round_trip():
    js = node("return [-1,-.3,-.05,0,.05,.3].flatMap(k=>[.05,.2,.8].map(v=>[v*100, M.impliedVol(M.otm(k,v*Math.sqrt(.5)),k,.5), M.otm(k,v*Math.sqrt(.5))]))")
    a = np.array([[x if x is not None else np.nan for x in r] for r in js])
    ok = a[:, 2] > 1e-10
    assert ok.sum() >= 14 and np.abs(a[ok, 0] - a[ok, 1]).max() < 1e-4


def test_svi_and_probabilities_match_python(data):
    js = node("return Object.values(D.surfaces).flat().map(s=>[M.sviVol(s.svi,s.T,-.1),M.probBelow(s.svi,Math.log(.9))])")
    slices = [s for m in data["surfaces"].values() for s in m]
    want = [[100 * np.sqrt(svi_w(s["svi"], -.1) / s["T"]), prob_below(s["svi"], np.log(.9))] for s in slices]
    assert np.abs(np.array(js) - want).max() < 1e-9


def test_browser_fit_finds_the_same_minimum(data):
    js = node("return new M.Calibration(D.heston.smiles).fit()")
    c = Calibration([(s["T"], s["k"], np.array(s["iv"]) / 100) for s in data["heston"]["smiles"]])
    p, err = c.fit()
    assert js["error"] == pytest.approx(err, abs=1e-4)
    assert np.allclose(js["p"], p, rtol=.01)


def test_presets_are_the_published_fits(data):
    fits = json.loads((ROOT / "results/stage3_summary.json").read_text())["spx_fits"]
    for name, p in data["heston"]["presets"].items():
        assert np.allclose(p, [fits[name][x] for x in ("v0", "kappa", "theta", "sigma", "rho")], rtol=1e-5)


def test_surfaces_are_the_published_fits(data):
    for market in ("spx", "nifty"):
        f = pd.read_csv(ROOT / f"results/stage2_{market}_fits.csv").query("model == 'arbitrage_free_svi'")
        s = data["surfaces"][market.upper()]
        assert [len(x["k"]) for x in s] == f.sort_values("T").n.tolist()
        assert all(np.diff([x["T"] for x in s]) > 0)


@pytest.mark.parametrize("market", ["SPX", "NIFTY"])
def test_hedging_results_match_stage_4(market):
    from volsurf.hedging import newey_west_t
    js = node(f"const c=D.hedging.costs.{market},b=D.hedging.{market}.real;return [M.hedging(b,0,0),M.hedging(b,c.futures_bp,c.option_pct)]")
    if market == "SPX":
        m = pd.read_csv(ROOT / "results/stage4_spx_monthly.csv")
        assert np.allclose(js[0]["hedged"], 100 * m.hedged, atol=1e-4)
        assert js[0]["t"] == pytest.approx(newey_west_t(m.hedged, 2), abs=1e-3)
        assert (round(js[0]["avgHedged"], 2), round(js[1]["avgHedged"], 2)) == (.28, .23)
    else:
        m = pd.read_csv(ROOT / "results/stage4_nifty_trades.csv")
        assert np.allclose(js[0]["hedged"], 100 * m.hedged, atol=1e-4)
        assert js[0]["t"] == pytest.approx(newey_west_t(m.hedged, 1), abs=1e-3)
        assert (round(js[0]["avgHedged"], 2), round(js[1]["avgHedged"], 2)) == (.44, .32)
