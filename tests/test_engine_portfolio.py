"""The engine reads every file into one Portfolio: ADB through qjlb, the five countries and the
group family; small ones are solved exactly, the group family keeps overlap.family's numbers."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from analysis import engine
from analysis.model import limits, model_a, overlap

HARNESS = Path(os.environ.get("ADB_HARNESS", Path(__file__).parents[2] / "adb-challenge-quantum-joint-loss-scenario-public-main"))
DATA, FILES = HARNESS / "data", Path(engine.__file__).parent / "portfolios"
pytestmark = pytest.mark.skipif(not (DATA / "seismic.npz").exists(), reason="harness data not found (set ADB_HARNESS)")


@pytest.mark.parametrize("scenario", ["adb-base", "adb-common-shock", "adb-rain-stress"])
def test_adb_matches_qjlb_exact(scenario):
    bond = pytest.importorskip("qjlb.bond")
    path = HARNESS / "scenarios" / f"{scenario}.json"
    ref = bond.BOND_METHODS["exact"](bond.BondModel.load(path))["estimates"]
    got = engine.solve(path, DATA, 0.01, 60.0, 0)["estimates"]
    assert list(got) == list(ref)
    for k, v in ref.items():
        assert got[k]["estimate"] == pytest.approx(v["estimate"], rel=1e-10)
        assert got[k]["ci95_low"] == got[k]["ci95_high"] == got[k]["estimate"]


def test_central_asia_is_model_a_with_rain():
    got = engine.solve(FILES / "central_asia.json", DATA, 0.01, 60.0, 0)
    assert got["resources"]["methods"] == dict.fromkeys(got["estimates"], "exact")
    _, m, q, _ = model_a.pair_sources(DATA)
    pf = model_a.build_portfolio(DATA)
    stream = np.column_stack([np.zeros(pf.n), pf.quake_sources()[3]])
    ref = model_a.exact(m, q, stream, model_a.TERM_YEARS, rain=model_a.rain_of(pf))[0]
    est = [v["estimate"] for v in got["estimates"].values()]
    np.testing.assert_allclose(est, ref[[0, 1, 5, 8, 2]], rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("freq", [1.0, 2.0])
def test_group_portfolio_is_the_family(freq):
    terms = json.loads((DATA / "adb_terms.json").read_text())
    cfg = json.loads((FILES / "portfolio40.json").read_text())
    _, pf, opts = engine.load(FILES / "portfolio40.json", DATA)
    assert (opts["joint_payment"], opts["joint_exhaustion"]) == (20, 10)
    pf = limits.group_portfolio(terms, 40, 5, 0.5, freq, seed=cfg["seed"], t_fraction=cfg["threshold_fraction"])
    A, mu, q, own, G = overlap.as_family(pf)
    r = model_a.contract_rates(terms, ["average"])[0] * freq
    _, mu2, q2, own2, G2 = overlap.family(40, 5, 0.5, r, model_a.TERM_YEARS)
    assert (A == limits.groups("mixed", 40, 5, cfg["seed"])).all()
    assert mu == pytest.approx(mu2, rel=1e-12)
    np.testing.assert_allclose(G, G2, atol=1e-15)
    np.testing.assert_allclose(own, own2, atol=1e-15)
    np.testing.assert_allclose(q, q2, atol=1e-15)


def test_as_family_refuses_mixed_countries():
    pf = model_a.build_portfolio(DATA)  # five different countries, three pair sources
    with pytest.raises(ValueError):
        overlap.as_family(pf)


def test_rb_iqae_run_lands_near_the_truth():
    """run_quantum with proven ranges (RB+IQAE): a few-shock case known, two inside their
    ranges; the simulated estimate is close to the truth and spends the budget."""
    ref = [dict(weight=0.5, mean=[0.01], listed=True), dict(weight=0.3, mean=[0.2], listed=False),
           dict(weight=0.2, mean=[0.6], listed=False)]
    lo, hi = np.array([0.0, 0.1, 0.4]), np.array([0.05, 0.3, 0.9])
    truth = 0.5 * 0.01 + 0.3 * 0.2 + 0.2 * 0.6
    est, used = engine.run_quantum(ref, ("pay", 1, 1.0), 0, 2000, np.random.default_rng(0), (lo, hi))
    assert abs(est / truth - 1) < 0.05 and used >= 2000
