"""compare/all_cases with rain: exact moments given hits against listing every payout and rain
pattern, and the reference sum over shocks against the Portfolio."""

import itertools
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from analysis.compare import all_cases as ac
from analysis.model import limits, model_a, overlap
from quantum.portfolio import exact_targets, rain_of

DATA = Path(os.environ.get("ADB_HARNESS", Path(__file__).parents[2] / "adb-challenge-quantum-joint-loss-scenario-public-main")) / "data"
pytestmark = pytest.mark.skipif(not (DATA / "seismic.npz").exists(), reason="harness data not found (set ADB_HARNESS)")
Q = model_a.Q


@pytest.fixture(scope="module")
def setup():
    terms = json.loads((DATA / "adb_terms.json").read_text())
    r = model_a.contract_rates(terms, ["average"])[0]
    A, mu, _, _, G = overlap.family(4, 2, 0.5, r, model_a.TERM_YEARS)
    return terms, A, mu, G, rain_of(model_a.average_portfolio(terms, 4))


def targets_for(n: int, lim: float) -> dict:
    t = 0.5 * n * Q
    return {"loss": ac.target("loss", None, n, lim), "pay 2": ac.target("pay", 2, n), "pay all": ac.target("pay", n, n),
            "tail": ac.target("tail", t, n, lim), "stop": ac.target("stop", t, n, lim), "full 1": ac.target("full", 1, n),
            "full all": ac.target("full", n, n)}


@pytest.mark.parametrize("with_rain", [False, True])
def test_moments_match_listing(setup, with_rain):
    terms, A, mu, G, rain = setup
    rain = rain if with_rain else None
    n, lim = A.shape[1], 0.0 if rain is None else rain[2]
    targets = targets_for(n, lim)
    hits = np.array([[0, 0, 0, 0], [1, 0, 2, 0], [4, 3, 1, 2], [2, 2, 2, 2]])
    m1, m2 = ac.moments(hits, G, targets, rain)
    f = ac.path_values(targets, lim)
    xs = np.array(list(itertools.product(range(Q + 1), repeat=n)))
    wets = [np.zeros(n, bool)] if rain is None else [np.array(w) for w in itertools.product((False, True), repeat=n)]
    for h, a, b in zip(hits, m1, m2, strict=True):
        px = np.prod(G[h][np.arange(n), xs], axis=1)
        e1, e2 = 0.0, 0.0
        for w in wets:
            pw = 1.0 if rain is None else sum(pj * np.where(w, pr, 1 - pr).prod() for pj, pr in model_a.rain_states(rain, n))
            v = f(xs, None if rain is None else np.broadcast_to(w, xs.shape))
            e1, e2 = e1 + pw * px @ v, e2 + pw * px @ v**2
        np.testing.assert_allclose(a, e1, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(b, e2, rtol=1e-9, atol=1e-12)


def test_reference_matches_portfolio(setup):
    terms, A, mu, G, rain = setup
    n = A.shape[1]
    targets = targets_for(n, rain[2])
    ref = ac.reference(A, mu, G, targets, np.random.default_rng(0), samples=1000, rain=rain)
    assert all(x["listed"] for x in ref)  # 4 countries: every landing is listed, so this is exact
    got = sum(x["weight"] * x["mean"] for x in ref)
    pf = replace(model_a.average_portfolio(terms, n), groups=tuple((tuple(np.flatnonzero(a)), mu / model_a.TERM_YEARS) for a in A))
    want, top = exact_targets(pf), pf.total_principal
    dropped = 1e-12  # Poisson tail past max_shocks
    assert got[0] == pytest.approx(want["expected_loss"], rel=1e-9, abs=dropped * top)
    assert got[2] == pytest.approx(want["all_pay"], rel=1e-9, abs=dropped)
    assert got[3] == pytest.approx(want["exceedance"], rel=1e-9, abs=dropped)
    assert got[4] == pytest.approx(want["stop_loss"], rel=1e-9, abs=dropped * top)
    assert got[6] == pytest.approx(want["all_exhausted"], rel=1e-9, abs=dropped)


def test_rb_mc_listed_is_exact(setup):
    """4 countries: every landing is listed, so RB-MC is the reference sum with no samples."""
    terms, A, mu, G, rain = setup
    n = A.shape[1]
    targets = targets_for(n, rain[2])
    ref = ac.reference(A, mu, G, targets, np.random.default_rng(0), samples=1000, rain=rain)
    want = sum(x["weight"] * x["mean"] for x in ref)
    for i, tg in enumerate(targets.values()):
        est, se, used = ac.rb_mc(A, mu, G, tg, np.random.default_rng(1), 0.01, rain)
        assert est == pytest.approx(want[i], rel=1e-12) and se == 0 and used == 0


def test_rb_mc_sampled_matches_exact(setup):
    """12 countries in groups of 3, 5 times ADB's paying rates, loss > 70%: most of the answer
    comes from sampled landings. 20 runs at 2% against story merging (tightened, as in corner):
    their relative RMSE is within the 2% and the error bars are about right."""
    terms = setup[0]
    n, w = 12, 3
    r = model_a.contract_rates(terms, ["average"])[0] * 5
    _, mu, _, _, G = overlap.family(n, w, 0.5, r, model_a.TERM_YEARS)
    A, rain = limits.groups("mixed", n, w, 0), rain_of(model_a.average_portfolio(terms, n))
    saved = limits.DELTA
    try:
        limits.DELTA = 1e-12
        dist, _ = limits.merged_exact(A, mu, G, 60)
    finally:
        limits.DELTA = saved
    tg = ac.target("tail", 0.7 * n * Q, n, rain[2])
    exact = float(dist @ ac.loss_values(tg, len(dist), n, rain)[0])
    runs = np.array([ac.rb_mc(A, mu, G, tg, np.random.default_rng(s), 0.02, rain) for s in range(20)])
    assert (runs[:, 2] > 0).all()
    assert np.sqrt(np.mean((runs[:, 0] / exact - 1) ** 2)) < 0.02
    assert np.sqrt(np.mean(((runs[:, 0] - exact) / runs[:, 1]) ** 2)) < 2


def test_exact_by_listing_matches_portfolio(setup):
    """The border's fast exact solver (listing every landing, rain on) against exact_targets;
    and it breaks when the states pass MAX_STATES."""
    from quantum.rb_iqae import rb_iqae

    terms, A, mu, G, rain = setup
    n = A.shape[1]
    targets = targets_for(n, rain[2])
    got, _ = rb_iqae.exact_by_listing(A, mu, G, targets, rain, delta=1e-12)
    pf = replace(model_a.average_portfolio(terms, n), groups=tuple((tuple(np.flatnonzero(a)), mu / model_a.TERM_YEARS) for a in A))
    want, top = exact_targets(pf), pf.total_principal
    assert got[0] == pytest.approx(want["expected_loss"], rel=1e-9, abs=1e-12 * top)
    assert got[2] == pytest.approx(want["all_pay"], rel=1e-9, abs=1e-12)
    assert got[3] == pytest.approx(want["exceedance"], rel=1e-9, abs=1e-12)
    assert got[4] == pytest.approx(want["stop_loss"], rel=1e-9, abs=1e-12 * top)
    assert got[6] == pytest.approx(want["all_exhausted"], rel=1e-9, abs=1e-12)
    saved = rb_iqae.MAX_STATES
    try:
        rb_iqae.MAX_STATES = 5
        with pytest.raises(limits.TooHard):
            rb_iqae.exact_by_listing(A, mu, G, targets, rain, delta=1e-12)
    finally:
        rb_iqae.MAX_STATES = saved
