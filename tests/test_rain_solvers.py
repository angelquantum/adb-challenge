"""Earthquake solvers + rain added at the end must equal the Portfolio, which carries rain in its
shock states. Covers Model A's exact solver, the ring family, story merging and plain MC."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from analysis.model import limits, model_a, overlap
from quantum.portfolio import exact_targets, rain_of

DATA = Path(os.environ.get("ADB_HARNESS", Path(__file__).parents[2] / "adb-challenge-quantum-joint-loss-scenario-public-main")) / "data"
pytestmark = pytest.mark.skipif(not (DATA / "seismic.npz").exists(), reason="harness data not found (set ADB_HARNESS)")
NAMES = model_a.target_names()


def compare(ours: np.ndarray, pf, dropped: float = 0.0) -> None:
    """Our target vector against Portfolio.exact_targets (threshold = 50% of quake sub-limits).
    dropped = probability the solver may neglect: then probabilities may be up to `dropped`
    low and USD targets up to `dropped` x the largest loss."""
    ref = exact_targets(pf)
    got = dict(zip(NAMES, ours, strict=True))
    top = pf.total_principal
    for ours_k, ref_k, scale in (("expected_loss_usd", "expected_loss", top), ("all_attached", "all_pay", 1.0),
                                 ("exceed_50%", "exceedance", 1.0), ("stop_loss_usd_50%", "stop_loss", top),
                                 ("all_exhausted", "all_exhausted", 1.0)):
        assert got[ours_k] == pytest.approx(ref[ref_k], rel=1e-9, abs=dropped * scale + 1e-15), ours_k


def ring_portfolio(terms: dict, A: np.ndarray, mu: float):
    """The overlap/limits family as a grouped Portfolio: one source per row of A."""
    rate = mu / model_a.TERM_YEARS
    pf = model_a.average_portfolio(terms, A.shape[1])
    return replace(pf, groups=tuple((tuple(np.flatnonzero(a)), rate) for a in A))


@pytest.fixture(scope="module")
def terms():
    return json.loads((DATA / "adb_terms.json").read_text())


def test_model_a_exact_with_rain():
    pf = model_a.build_portfolio(DATA, rain=True)
    _, m, q, _ = model_a.pair_sources(DATA)
    own = pf.quake_sources()[3]
    stream = np.column_stack([np.zeros(len(own)), own])
    ours = model_a.exact(m, q, stream, model_a.TERM_YEARS, rain=rain_of(pf))[0]
    compare(ours, pf)


def test_ring_exact_with_rain(terms):
    r = model_a.contract_rates(terms, ["average"])[0]
    A, mu, _, _, G = overlap.family(5, 2, 0.5, r, model_a.TERM_YEARS)
    pf = ring_portfolio(terms, A, mu)
    ours = overlap.exact(A, mu, G, rain_of(pf))[0]
    compare(ours, pf, dropped=overlap.DELTA)


def test_story_merging_with_rain(terms):
    r = model_a.contract_rates(terms, ["average"])[0]
    _, mu, _, _, G = overlap.family(6, 2, 0.5, r, model_a.TERM_YEARS)
    A = limits.groups("mixed", 6, 2, seed=3)
    pf = ring_portfolio(terms, A, mu)
    dist, _ = limits.merged_exact(A, mu, G, budget=30.0)
    got = dict(zip(["expected_loss_usd", "exceed_30%", "exceed_50%", "exceed_80%", "stop_30%", "stop_loss_usd_50%", "stop_80%"],
                   limits.loss_targets(dist, 6, rain_of(pf)), strict=True))
    ref, d, top = exact_targets(pf), limits.DELTA, pf.total_principal
    assert got["expected_loss_usd"] == pytest.approx(ref["expected_loss"], abs=d * top)
    assert got["exceed_50%"] == pytest.approx(ref["exceedance"], abs=d)
    assert got["exceed_50%"] <= ref["exceedance"] + 1e-15  # dropping cases can only lower it
    assert got["stop_loss_usd_50%"] == pytest.approx(ref["stop_loss"], abs=d * top)


def test_mc_with_rain_agrees(terms):
    r = model_a.contract_rates(terms, ["average"])[0]
    A, mu, q, own, G = overlap.family(5, 2, 0.5, r, model_a.TERM_YEARS)
    rain = rain_of(model_a.average_portfolio(terms, 5))
    ex = overlap.exact(A, mu, G, rain)[0]
    est, se = overlap.mc(A, mu, q, own, model_a.TERM_YEARS, 100_000, np.random.default_rng(1), rain)
    ok = se > 0
    assert np.abs((est - ex)[ok] / se[ok]).max() < 5
