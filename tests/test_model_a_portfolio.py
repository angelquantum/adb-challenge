"""The five-country Model A as a Portfolio: with rain off it must equal Model A's own exact solver."""

import os
from pathlib import Path

import numpy as np
import pytest

from analysis.model import model_a as ma
from quantum.portfolio import exact_targets, shock_model

DATA = Path(os.environ.get("ADB_HARNESS", Path(__file__).parents[2] / "adb-challenge-quantum-joint-loss-scenario-public-main")) / "data"
pytestmark = pytest.mark.skipif(not (DATA / "seismic.npz").exists(), reason="harness data not found (set ADB_HARNESS)")


def test_quakes_match_model_a_exact():
    pf = ma.build_portfolio(DATA, rain=False)
    countries, m, q, _ = ma.pair_sources(DATA)
    own = pf.quake_sources()[3]  # contract rates minus the shared sources
    stream = np.column_stack([np.zeros(len(own)), own])
    ref = dict(zip(ma.target_names(), ma.exact(m, q, stream, ma.TERM_YEARS)[0], strict=True))

    ours = exact_targets(pf)
    pz, cond = shock_model(pf)
    quake_full = pz @ np.prod(cond[:, :, 8:].sum(axis=2), axis=0)  # every country at 4 quarters
    np.testing.assert_allclose(
        [ours["expected_loss"], ours["all_pay"], ours["exceedance"], ours["stop_loss"], quake_full],
        [ref["expected_loss_usd"], ref["all_attached"], ref["exceed_50%"], ref["stop_loss_usd_50%"], ref["all_exhausted"]],
        rtol=1e-9, atol=1e-15)


def test_rain_adds_loss_and_keeps_quake_marginals():
    dry, wet = ma.build_portfolio(DATA, rain=False), ma.build_portfolio(DATA, rain=True)
    assert exact_targets(wet)["expected_loss"] > exact_targets(dry)["expected_loss"]
    quake = lambda pf: np.einsum("z,izx->ix", *shock_model(pf)).reshape(len(pf.countries), 5, 2).sum(axis=2)
    np.testing.assert_allclose(quake(wet), quake(dry), atol=1e-14)
