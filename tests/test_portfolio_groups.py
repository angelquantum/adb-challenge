"""Shared quake sources that hit only some countries (Portfolio.groups)."""

from dataclasses import replace

import numpy as np
import pytest

from quantum import portfolio
from quantum.portfolio import adb_portfolio, brute_force, exact_targets, shock_model


def with_groups(pf, groups):
    return replace(pf, groups=tuple((tuple(g[0]), *g[1:]) for g in groups))


def marginals(pf):
    """P(country i outcome x), summed over the shock states."""
    pz, cond = shock_model(pf)
    return np.einsum("z,izx->ix", pz, cond)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_default_equals_one_group_over_all(n):
    pf = adb_portfolio(n)
    rate = pf.quake_sources()[1]
    pz0, cond0 = shock_model(pf)
    pz1, cond1 = shock_model(with_groups(pf, [(range(n), rate[0])]))
    np.testing.assert_array_equal(pz0, pz1)
    np.testing.assert_array_equal(cond0, cond1)


def test_brief_base_case_unchanged():
    t = exact_targets(adb_portfolio(2))
    assert t["expected_loss"] == pytest.approx(10.06e6, rel=1e-3)
    assert t["all_pay"] == pytest.approx(0.04414, rel=1e-3)
    assert t["exceedance"] == pytest.approx(0.01205, rel=1e-3)


@pytest.mark.parametrize("groups", [
    [((0, 1), 0.004), ((1, 2), 0.003)],        # neighbouring pairs
    [((0, 1, 2), 0.002), ((0, 2), 0.005)],     # overlapping sizes
    [],                                         # no shared quakes at all
    [((0, 1), 0.004, ((0, 0, 0.3, 0.7), (0.5, 0, 0, 0.5)))],  # own payout sizes per member
])
def test_grouped_exact_matches_brute_force(groups):
    pf = with_groups(adb_portfolio(3), groups)
    ours, ref = exact_targets(pf), brute_force(pf)
    for k in ours:
        assert ours[k] == pytest.approx(ref[k], rel=1e-9, abs=1e-15), k


def test_grouping_keeps_each_country_marginal():
    pf = adb_portfolio(3)
    grouped = with_groups(pf, [((0, 1), 0.004), ((1, 2), 0.003)])
    np.testing.assert_allclose(marginals(grouped), marginals(with_groups(pf, [])), atol=1e-14)


def test_rates_are_checked():
    pf = adb_portfolio(2)
    with pytest.raises(ValueError):
        shock_model(with_groups(pf, [((0, 1), 1.0)]))  # more than Lambda_i


@pytest.mark.parametrize("groups", [None, [((0, 1), 0.004), ((1, 2), 0.003)]])
def test_actual_values_fallback_equals_grid(monkeypatch, groups):
    """Limits with no useful common unit use the actual loss values; same targets as the grid."""
    pf = replace(adb_portfolio(3), groups=groups)
    grid = exact_targets(pf)
    monkeypatch.setattr(portfolio, "MAX_GRID", 0)
    sparse = exact_targets(pf)
    for k, v in grid.items():
        assert sparse[k] == pytest.approx(v, rel=1e-12, abs=1e-15), k
