"""The same comparison for every portfolio: ADB's two bonds (from queries_adb), five Central
Asian countries (model_a_pairs.npz from model/model_a) and 40 countries in groups of 5.

Five targets each: expected loss, joint payment, loss > T, stop-loss, joint exhaustion.
At 40 countries "joint" becomes "at least k of 40": all 40 exhausted has P ~ 4e-31.
Earthquakes and rain (the brief's rain model), unless run with with_rain=False.
Methods: the brief's four samplers (organisers' own on five countries; carried over for 40:
Sobol over all shocks and payouts, stratified by the number of shared shocks, importance
year by year), IQAE with one circuit, IQAE split by shocks, Rao-Blackwell MC (RB-MC) and
Rao-Blackwell inside IQAE (RB+IQAE: IQAE only locates the mean inside each case's proven range).
Accuracy = relative RMSE; query = one path or one call of A or A-dagger; IQAE is noiseless.
Parts: five, forty, and robust (forty again on other random group layouts).
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.stats import poisson, qmc

from analysis.compare.common import BRIEF, budget_for, distributed_curve, estimates_by_budget, kept
from analysis.model import limits, model_a
from analysis.model.model_a import (
    SUBLIMIT_USD,
    TERM_YEARS,
    Q,
    Rain,
    average_portfolio,
    contract_rates,
    count_pmf,
    rain_states,
    sample_rain,
)
from analysis.model.overlap import family, landings, loss_pmf, max_shocks
from quantum.portfolio import rain_of
from quantum.resources import t_count, t_count_rb
from quantum.stratified.iqae import ideal, queries_for

RELS = [0.05, 0.01, 0.001]
UNIT = SUBLIMIT_USD / Q
BUDGETS = np.unique((2 ** np.arange(8, 22.01, 0.5)).astype(int))
T_RATE = 1e6  # logical T gates per second (as corner.py); "split100" = 100 times faster

# 40 countries: three levels of rarity, P about 1e-3, 1e-5 and 1e-7 per question (earthquake and
# rain, layout 0, from the robustness grid); joint payment stays near 1.5% at any k (the shared
# rain event), so its levels are open (FIGURE_CHANGES.md, decision E1).
# T = loss threshold share, pay / full = "at least this many countries pay / are exhausted".
LEVELS = [dict(T=0.3, pay=20, full=5), dict(T=0.45, pay=25, full=9), dict(T=0.55, pay=30, full=13)]
SINGLE = [dict(T=0.5)]  # T = 50% of the total limit, for the single-level figures 6 and 8 (A1)
GRID = dict(  # the whole range of rarity, for the robustness test
    T=[0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5], pay=[14, 17, 20, 23, 25, 27, 30], full=[6, 8, 9, 10, 11, 13, 15, 17])


# ---------------------------------------------------------------- targets
def target(kind: str, x: float | None, n: int, rain_limit: float = 0.0) -> tuple[str, float | None, float]:
    """kind: loss, tail, stop (x = threshold in quarters), pay, full (x = number of countries).
    Returns (kind, x, largest value); largest value turns the target into an amplitude."""
    top = n * (UNIT * Q + rain_limit)  # largest loss
    return kind, x, {"loss": top, "stop": top - UNIT * x if x is not None else None}.get(kind, 1.0)


def of_loss(tg: tuple, L: np.ndarray) -> np.ndarray:
    """Value of a loss target (loss, tail, stop) for every total loss L in USD."""
    kind, x, _ = tg
    t = UNIT * (x or 0)
    return {"loss": L, "tail": (L > t + 1e-3).astype(float), "stop": np.maximum(L - t, 0)}[kind]  # 1e-3 USD: T can be reached


def loss_values(tg: tuple, size: int, n: int, rain: Rain | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mean and mean square of a loss target given a = 0..size-1 earthquake quarters,
    rain summed out: loss = quarter * a + rain limit * (rain triggers)."""
    L = UNIT * np.arange(size)[:, None] + (0.0 if rain is None else rain[2]) * np.arange(n + 1)
    g, v1, v2 = of_loss(tg, L), 0.0, 0.0
    for pj, pr in rain_states(rain, n):
        R = count_pmf(pr)
        v1, v2 = v1 + pj * g @ R, v2 + pj * g**2 @ R
    return v1, v2


def moments(hits: np.ndarray, G: np.ndarray, targets: dict, rain: Rain | None = None) -> tuple[np.ndarray, np.ndarray]:
    """For every row of country hits: exact mean and mean square of every target given
    those hits. A country pays on earthquake or rain, and is exhausted by both."""
    n, kinds, Gh = hits.shape[1], {t[0] for t in targets.values()}, G[hits]
    loss = loss_pmf(hits, G) if kinds & {"loss", "tail", "stop"} else None
    states = rain_states(rain, n)
    counts = {}  # (kind, J) -> pmf of how many countries pay / are exhausted
    for j, (_, pr) in enumerate(states):
        if "pay" in kinds:
            counts["pay", j] = count_pmf(1 - Gh[:, :, 0] * (1 - pr))
        if "full" in kinds:
            counts["full", j] = count_pmf(Gh[:, :, Q] * (pr if rain is not None else 1.0))
    m1, m2 = np.zeros((len(hits), len(targets))), np.zeros((len(hits), len(targets)))
    for i, t in enumerate(targets.values()):
        if t[0] in ("pay", "full"):
            m1[:, i] = m2[:, i] = sum(pj * counts[t[0], j][:, t[1]:].sum(axis=1) for j, (pj, _) in enumerate(states))
        else:
            v1, v2 = loss_values(t, loss.shape[1], n, rain)
            m1[:, i], m2[:, i] = loss @ v1, loss @ v2
    return m1, m2


# ---------------------------------------------------------------- reference
def reference(
    A: np.ndarray, mu: float, G: np.ndarray, targets: dict, rng: np.random.Generator, samples: int = 40_000,
    chunk: int = 4000, rain: Rain | None = None,
) -> list[dict]:
    """For every number of shared shocks: weight, mean and mean square of every target,
    and the spread of one Rao-Blackwell sample."""
    K, n = A.shape
    out = []
    for S in range(max_shocks(K, mu) + 1):
        hits, w, listed = landings(A, mu, S, rng, samples)
        a, b, c = (np.zeros(len(targets)) for _ in range(3))
        for i in range(0, len(hits), chunk):
            m1, m2 = moments(hits[i : i + chunk], G, targets, rain)
            v = w[i : i + chunk]
            a, b, c = a + v @ m1, b + v @ m2, c + v @ m1**2
        sd = np.zeros(len(targets)) if listed else np.sqrt(np.maximum(c - a**2, 0))
        out.append(dict(S=S, weight=poisson.pmf(S, K * mu), mean=a, square=b, sd=sd, listed=listed))
    return out


def rb_mc(
    A: np.ndarray, mu: float, G: np.ndarray, tg: tuple, rng: np.random.Generator, rel: float, rain: Rain | None = None,
    pilot: int = 50, batch: int = 500, max_samples: int = 5_000_000, chunk: int = 4000,
) -> tuple[float, float, int]:
    """Rao-Blackwell MC (RB-MC) for one target. Per number of shared shocks S: list where they
    land exactly when the ways are few, else draw landings (Neyman allocation) and finish each
    exactly. Stops at standard error <= rel x estimate. Returns estimate, standard error, samples."""
    K = len(A)
    t = {"t": tg}
    fixed, todo, w, N, m1, m2 = 0.0, [], [], [], [], []
    for S in range(max_shocks(K, mu) + 1):
        hits, v, listed = landings(A, mu, S, rng, pilot)
        g = np.concatenate([moments(hits[i : i + chunk], G, t, rain)[0][:, 0] for i in range(0, len(hits), chunk)])
        if listed:
            fixed += poisson.pmf(S, K * mu) * (v @ g)
        else:
            todo.append(S)
            w.append(poisson.pmf(S, K * mu))
            N.append(len(g))
            m1.append(g.sum())
            m2.append((g**2).sum())
    w, N, m1, m2 = (np.array(x, float) for x in (w, N, m1, m2))
    while True:
        sd = np.sqrt(np.maximum(m2 / N - (m1 / N) ** 2, 0))
        est, se = fixed + w @ (m1 / N), np.sqrt((w**2 * sd**2 / N).sum())
        if se <= rel * est or N.sum() >= max_samples or w @ sd == 0:
            return float(est), float(se), int(N.sum())
        share = w * sd / (w @ sd)  # Neyman allocation
        for j in np.flatnonzero(share * batch >= 0.5):
            count = int(np.ceil(share[j] * batch))
            g = moments(landings(A, mu, todo[j], rng, count)[0], G, t, rain)[0][:, 0]
            N[j] += count
            m1[j] += g.sum()
            m2[j] += (g**2).sum()


# ---------------------------------------------------------------- brief's samplers
def yearly_tilt(
    A: np.ndarray, mu: float, q: np.ndarray, own: np.ndarray, targets: dict, rng: np.random.Generator, samples: int = 20_000,
    rain: Rain | None = None,
) -> np.ndarray:
    """Second moment of one importance sample, as in qjlb/bond.py: every year half true,
    half tilted to large losses. Found by fixing the shared shocks of each year (S1, S2, S3),
    because large losses come from many shocks and would be missed by plain paths. Rain is
drawn once per path, untilted."""
    K, n = A.shape
    jq = np.arange(Q + 1)

    def year(S: int, count: int) -> np.ndarray:
        """count samples of one year's capped payouts given S shared shocks that year."""
        x = np.zeros((count, n), dtype=np.int64)
        for _ in range(S):
            rows = A[rng.integers(0, K, count)] > 0
            x[rows] += rng.choice(jq, size=int(rows.sum()), p=q)
        for j in range(1, Q + 1):
            x += j * rng.poisson(own[j], size=(count, n))
        return np.minimum(x, Q)

    lam = K * mu / TERM_YEARS  # shared shocks per year
    pS = poisson.pmf(np.arange(30), lam)
    mean_loss = sum(pS[S] * year(S, 20_000).sum(axis=1).mean() for S in range(8))
    f, top, total = path_values(targets, 0.0 if rain is None else rain[2]), max_shocks(K, mu), np.zeros(len(targets))
    for c in itertools.combinations_with_replacement(range(top + 1), TERM_YEARS):
        if sum(c) > top:
            continue
        orders = len(set(itertools.permutations(c)))  # year orders giving the same multiset
        x, r = 0, 1.0
        for S in c:
            y = year(S, samples)
            x, r = x + y, r / (0.5 + 0.5 * y.sum(axis=1) / mean_loss)
        wet = None if rain is None else sample_rain(rain, samples, n, rng)
        total += orders * pS[list(c)].prod() * (f(np.minimum(x, Q), wet) ** 2 * r[:, None]).mean(axis=0)
    return total


def brief_base(weights: np.ndarray, mean: np.ndarray, square: np.ndarray, tilted: np.ndarray) -> dict[str, np.ndarray]:
    """Queries for a relative error of 1 (divide by the square of the wanted error)."""
    W, m = np.asarray(weights), weights @ mean
    strat = len(W) * (W[:, None] ** 2 * np.maximum(square - mean**2, 0)).sum(axis=0)
    return {"Monte Carlo": (W @ square - m**2) / m**2, "stratified": strat / m**2, "importance": (tilted - m**2) / m**2}


def sobol_curve(
    draw, dims: int, values, truth: np.ndarray, reps: int = 20, powers: range = range(4, 15)
) -> tuple[np.ndarray, np.ndarray]:
    """Budgets and measured relative RMSE of 8-scramble Sobol averages.
    draw(u) -> (payouts, rain triggers or None), values(x, r) -> targets."""
    budgets, rmse = [], []
    for pw in powers:
        est = []
        for rep in range(reps):
            means = []
            for child in np.random.SeedSequence((rep, pw)).spawn(8):
                u = qmc.Sobol(dims, scramble=True, seed=int(child.generate_state(1)[0])).random_base2(pw)
                means.append(values(*draw(u)).mean(axis=0))
            est.append(np.mean(means, axis=0))
        budgets.append(8 * 2**pw)
        rmse.append(np.sqrt(np.mean((np.array(est) / truth - 1) ** 2, axis=0)))
    return np.array(budgets), np.array(rmse)


def path_values(targets: dict, rain_limit: float = 0.0) -> Callable[..., np.ndarray]:
    """Function (x[path, country] payouts in quarters, r = rain triggers or None) -> targets[path, target]."""
    def f(x: np.ndarray, r: np.ndarray | None = None) -> np.ndarray:
        """Targets of every path; a country pays on earthquake or rain, is exhausted by both."""
        wet = np.zeros(x.shape, bool) if r is None else r
        L = UNIT * x.sum(axis=1) + rain_limit * wet.sum(axis=1)
        full = (x == Q) & (wet if r is not None else True)
        col = {"pay": lambda k: ((x > 0) | wet).sum(axis=1) >= k, "full": lambda k: full.sum(axis=1) >= k}
        return np.column_stack([col[t[0]](t[1]).astype(float) if t[0] in col else of_loss(t, L) for t in targets.values()])
    return f


# ---------------------------------------------------------------- quantum
def iqae_curve(weights, amps, fixed: float, p: float, reps: int, seed: int) -> list[np.ndarray]:
    """[mean queries spent, relative RMSE] at each of BUDGETS, over reps runs. With no case
    left for IQAE the value is known: one query (the floor of the log scale), its exact error."""
    if len(weights) == 0:
        return [np.ones(len(BUDGETS)), np.full(len(BUDGETS), abs(fixed / p - 1) if p > 0 else 0.0)]
    e = np.array([estimates_by_budget(weights, amps, fixed, BUDGETS, np.random.default_rng(seed + i)) for i in range(reps)])
    rmse = np.sqrt(np.mean((e[:, :, 0] / p - 1) ** 2, axis=0))
    return [np.maximum(e[:, :, 1].mean(axis=0), 1.0), rmse]


def quantum_parts(weights: np.ndarray, amps: np.ndarray, listed: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Split cases into IQAE ones (common.kept: not listed, not negligible) and the exactly
    known part. Returns their weights, amplitudes, the known part, and the total p."""
    p = weights @ amps
    keep = kept(weights, amps, listed)
    return weights[keep], amps[keep], (weights * amps)[listed].sum(), p


def rb_iqae_parts(
    weights: np.ndarray, amps: np.ndarray, lo: np.ndarray, hi: np.ndarray, listed: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """RB+IQAE (quantum/rb_iqae): in each case the target lies in a proven range [lo, hi], so
    IQAE only estimates where the mean sits, amplitude (a - lo) / (hi - lo) with weight
    w (hi - lo); lo is known for free. Same cases as quantum_parts; a case of zero width is
    known. Returns the IQAE weights and amplitudes, the known part, and p."""
    p, width = weights @ amps, hi - lo
    known = listed | (width <= 1e-15)
    keep = ~known & kept(weights, amps, listed)
    amp = np.clip((amps - lo)[keep] / width[keep], 1e-12, 1 - 1e-12)
    return weights[keep] * width[keep], amp, (weights * amps)[known].sum() + weights[keep] @ lo[keep], p


def analyse(
    name: str, tg: tuple, weights, mean, listed, base: dict, sobol: list, sd: float | None, pilot: int,
    reps: int, seed: int, depth: bool = True, lo=None, hi=None,
) -> dict:
    """Everything about one target of one portfolio: queries of every method at each of
    RELS, and the deepest circuit (kmax) of the IQAE variants: [one, split(, RB+IQAE)].
    lo, hi = proven range of the target in each case (RB+IQAE); None where every case is exact."""
    weights, listed = np.asarray(weights), np.asarray(listed)
    w, a, fixed, p = quantum_parts(weights, mean / tg[2], listed)
    one, split = iqae_curve([1.0], [p], 0.0, p, reps, seed), iqae_curve(w, a, fixed, p, reps, seed + 10_000)
    row = dict(target=name, kind=tg[0], x=tg[1], value=p * tg[2], scale=tg[2], base=base, sobol=sobol, one=one, split=split,
               sd=sd, pilot=pilot)
    rbq = None
    if lo is not None:
        rbq = rb_iqae_parts(weights, mean / tg[2], np.asarray(lo) / tg[2], np.asarray(hi) / tg[2], listed)
        row["rb_iqae"] = iqae_curve(rbq[0], rbq[1], rbq[2], p, reps, seed + 20_000)
    row["queries"] = {}
    for rel in RELS:
        q = {k: v / rel**2 for k, v in base.items()}
        x, y = sobol
        q["Sobol"] = budget_for(x, y, rel) if y[-1] < 0.8 else np.nan
        q["IQAE one"], q["IQAE split"] = (budget_for(*c, rel) for c in (one, split))
        q["RB-MC"] = (sd / rel) ** 2 + pilot if sd is not None else None
        q["RB+IQAE"] = budget_for(*row["rb_iqae"], rel) if rbq is not None else None
        row["queries"][str(rel)] = q
    if depth:  # longest circuit, 95% interval of +- the wanted error
        row["kmax"] = {}
        for rel in (0.05, 0.01):
            k1 = queries_for([1.0], [ideal(p)], 0.0, p, rel, 1000, runs=40)[1]
            k2 = queries_for(list(w), [ideal(x) for x in a], fixed, p, rel, 2000, runs=40)[1]
            row["kmax"][str(rel)] = [k1, k2]
            if rbq is not None:
                row["kmax"][str(rel)].append(queries_for(list(rbq[0]), [ideal(x) for x in rbq[1]], rbq[2], p, rel, 3000, runs=40)[1]
                                             if len(rbq[0]) else 0)
    return row


def show(title: str, rows: list[dict], rel: float = 0.01) -> None:
    """Print the queries table at one accuracy; gain = best brief sampler / best IQAE."""
    print(f"\n{title}: queries for {rel:.0%} relative error")
    print(f"  {'target':>26} {'value':>10} {'MC':>9} {'Sobol':>9} {'strat.':>9} {'import.':>9} {'IQAE one':>9} {'split':>9} {'RB-MC':>9} {'gain':>7}")
    for r in rows:
        q = r["queries"][str(rel)]
        best = np.nanmin([q[k] for k in BRIEF])
        gain = best / min(q["IQAE one"], q["IQAE split"])
        print(f"  {r['target']:>26} {r['value']:>10.3g} {q['Monte Carlo']:>9.2g} {q['Sobol']:>9.2g} {q['stratified']:>9.2g} {q['importance']:>9.2g} "
              f"{q['IQAE one']:>9.2g} {q['IQAE split']:>9.2g} {'exact' if q['RB-MC'] is None else format(q['RB-MC'], '.2g'):>9} {gain:>6.1f}x", flush=True)


# ---------------------------------------------------------------- five countries
def state_probs(f: np.ndarray, states: np.ndarray) -> np.ndarray:
    """prob[case, state] = prod_c f[case, c, states[state, c]] (countries independent per case)."""
    prob = np.ones((len(f), len(states)))
    for c in range(states.shape[1]):
        prob *= f[:, c][:, states[:, c]]
    return prob


def organisers_samplers(
    m: np.ndarray, q: np.ndarray, stream: np.ndarray, years: int, states: np.ndarray, g: np.ndarray, g2: np.ndarray,
    truth: np.ndarray, values: Callable, rain: Rain | None,
) -> tuple[dict, tuple[np.ndarray, np.ndarray]]:
    """The four samplers of qjlb/bond.py, unchanged in method, on five countries: one draw
    per year, from the list of all payout states of a year.
      stratified   by the first year with a payment, equal budget per year
      importance   every year half true, half tilted to large losses
    Monte Carlo, stratified and importance come from the exact variance of one path;
    g, g2 = mean and mean square of the targets per state over rain (drawn once per path).
    Returns their queries at relative error 1, and the Sobol curve."""
    n = states.shape[1]
    counts, w = model_a.count_cases(m, 1, tail=1e-15)  # one year
    year = w @ state_probs(model_a.conditional_pmf(counts, m, q, stream, 1), states)
    year /= year.sum()
    shape = (Q + 1,) * n

    def add(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Distribution after two independent spells of years."""
        out, live = np.zeros(len(states)), np.flatnonzero(x > 1e-30)
        for i in live:
            out += x[i] * np.bincount(np.ravel_multi_index(np.minimum(states + states[i], Q).T, shape), weights=y, minlength=len(states))
        return out

    term = [year]
    for _ in range(years - 1):
        term.append(add(term[-1], year))
    gap = np.abs(term[-1] @ g / truth - 1).max()
    print(f"check: year by year against the three-year formula: largest gap {gap:.1e} -> {'pass' if gap < 1e-9 else 'FAIL'}")
    first = year.copy()
    first[0] = 0.0
    p0, first = year[0], first / first.sum()
    strat = np.zeros(g.shape[1])
    for y in range(years):  # first payment in year y, later years free
        d = first if y == years - 1 else add(first, term[years - 2 - y])
        strat += years * (p0**y * (1 - p0)) ** 2 * (d @ g2 - (d @ g) ** 2)
    loss = states.sum(axis=1)
    ratio = year / (0.5 + 0.5 * loss / (year @ loss))  # true^2 / proposal, one year
    tilted = ratio
    for _ in range(years - 1):
        tilted = add(tilted, ratio)
    base = {"Monte Carlo": (term[-1] @ g2 - truth**2) / truth**2, "stratified": strat / truth**2, "importance": (tilted @ g2 - truth**2) / truth**2}
    cdf = np.cumsum(year)
    cdf[-1] = 1.0

    def draw(u: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Uniforms -> payouts (one per year, by inverse CDF) and rain (shared, then own)."""
        x = np.minimum(states[np.searchsorted(cdf, u[:, :years], side="right")].sum(axis=1), Q)
        return x, None if rain is None else (u[:, years, None] < rain[0][1]) | (u[:, years + 1 :] < rain[1])

    return base, sobol_curve(draw, years + (0 if rain is None else n + 1), values, truth, powers=range(4, 16))


def distributed_inputs(
    m: np.ndarray, q: np.ndarray, stream: np.ndarray, years: float, rain: Rain | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The model_a portfolio as distributed IQAE's input (quantum.distributed.distributed_iqae):
    shock states z = (shared-source counts, shared rain J), pz[z], cond[i, z, x] for country
    outcomes x = 2 * quarters + rain, losses[i, x] in USD."""
    counts, w = model_a.count_cases(m, years)
    g = model_a.conditional_pmf(counts, m, q, stream, years).transpose(1, 0, 2)  # [country, case, quarters]
    states = rain_states(rain, len(stream))
    cond = np.zeros(g.shape[:2] + (len(states), Q + 1, 2))
    for J, (_, pr) in enumerate(states):
        cond[:, :, J, :, 1] = g * pr[:, None, None]
        cond[:, :, J, :, 0] = g * (1 - pr)[:, None, None]
    x = np.arange(2 * (Q + 1))
    losses = np.tile(UNIT * (x // 2) + (0.0 if rain is None else rain[2]) * (x % 2), (len(stream), 1))
    pz = np.outer(w, [pj for pj, _ in states]).ravel()
    return pz, cond.reshape(len(stream), len(pz), 2 * (Q + 1)), losses


def five_countries(path: Path, reps: int, rain: Rain | None, T: float = 0.5, dist_reps: int = 8) -> list[dict]:
    """Central Asia from model_a_pairs.npz. Every case can be listed, so no RB-MC. Distributed
    IQAE runs at oracle level (each local circuit's exact statistics): 420 shock states x 5
    countries are too many circuits to simulate."""
    f = np.load(path, allow_pickle=False)
    m, q, stream, years = f["shared_rate"], f["shared_q"], f["stream_rate"], float(f["years"])
    n, t, lim = len(stream), T * len(stream) * Q, 0.0 if rain is None else rain[2]
    targets = {"expected loss": target("loss", None, n, lim), "all five pay": target("pay", n, n), "loss > T": target("tail", t, n, lim),
               "stop-loss": target("stop", t, n, lim), "all five exhausted": target("full", n, n)}
    counts, w = model_a.count_cases(m, years)
    states = np.array(list(np.ndindex((Q + 1,) * n)))
    prob = state_probs(model_a.conditional_pmf(counts, m, q, stream, years), states)
    values = path_values(targets, lim)
    if rain is None:
        g = values(states)
        g2 = g**2
    else:  # every rain pattern, weighted by its probability
        g, g2 = 0.0, 0.0
        for wet in itertools.product((False, True), repeat=n):
            wet = np.array(wet)
            pw = sum(pj * np.where(wet, pr, 1 - pr).prod() for pj, pr in rain_states(rain, n))
            v = values(states, np.broadcast_to(wet, states.shape))
            g, g2 = g + pw * v, g2 + pw * v**2
    S = counts.sum(axis=1)
    shocks = [s for s in np.unique(S) if w[S == s].sum() > 1e-16]
    W = np.array([w[S == s].sum() for s in shocks])
    P = np.array([w[S == s] @ prob[S == s] / w[S == s].sum() for s in shocks])
    truth = w @ prob @ g
    base, (bx, by) = organisers_samplers(m, q, stream, int(years), states, g, g2, truth, values, rain)
    known = model_a.exact(m, q, stream, years, rain)[0]
    gap = np.abs(truth / known[[0, 1, 5, 8, 2]] - 1).max()
    print(f"check: five countries: largest gap from model_a.exact {gap:.1e} -> {'pass' if gap < 1e-9 else 'FAIL'}")
    rows = [analyse(nm, tg, W, (P @ g)[:, i], np.zeros(len(W), bool), {k: float(v[i]) for k, v in base.items()},
                    [bx, by[:, i]], None, 0, reps, 100 * i) for i, (nm, tg) in enumerate(targets.items())]
    from quantum.distributed.distributed_iqae import distributed_iqae

    pz, cond, losses = distributed_inputs(m, q, stream, years, rain)
    dist = distributed_curve(lambda eps, sd: distributed_iqae(pz, cond, losses, UNIT * t, epsilon=eps, seed=sd, device="oracle"),
                             truth, dist_reps, 7000, "5 countries")
    for row, curve in zip(rows, dist):
        row["distributed"] = curve
        for rel, qs in row["queries"].items():
            qs["IQAE distributed"] = budget_for(*curve, float(rel))
    show("Central Asia, 5 countries" + ("" if rain is None else ", earthquake + rain"), rows)
    return rows


# ---------------------------------------------------------------- forty countries
def forty_targets(n: int, levels: list[dict], rain_limit: float = 0.0) -> dict[str, tuple]:
    """Expected loss plus, per rarity level, the "at least k pay", tail, stop-loss and
    "at least k exhausted" targets."""
    out = {"expected loss": target("loss", None, n, rain_limit)}
    for lv in levels:
        if "pay" in lv:
            out[f"{lv['pay']}+ of {n} pay"] = target("pay", lv["pay"], n)
        if "T" in lv:
            out[f"loss > {lv['T']:.0%}"] = target("tail", lv["T"] * n * Q, n, rain_limit)
            out[f"stop-loss {lv['T']:.0%}"] = target("stop", lv["T"] * n * Q, n, rain_limit)
        if "full" in lv:
            out[f"{lv['full']}+ of {n} exhausted"] = target("full", lv["full"], n)
    return out


def proven_ranges(S_max: int, n: int, size: int, G: np.ndarray, targets: dict, rain: Rain | None) -> tuple[np.ndarray, np.ndarray]:
    """lo[S, target], hi[S, target]: lowest and highest value of every target given S shared
    shocks, over every hit pattern S shocks of `size` countries can leave (quantum/rb_iqae)."""
    from quantum.rb_iqae.rb_iqae import pattern_table  # rb_iqae imports this module

    scale = np.array([t[2] or 1.0 for t in targets.values()])
    _, lo, hi = pattern_table(S_max, n, G, targets, rain, size)
    return lo * scale, hi * scale


def rb_seconds(
    A: np.ndarray, mu: float, G: np.ndarray, tg: tuple, ref: list[dict], i: int, value: float, rel: float,
    rng: np.random.Generator, rain: Rain | None = None,
) -> float:
    """Measured time of a Rao-Blackwell run: list the few-shock cases, sample the rest."""
    t0 = time.perf_counter()
    todo = []
    for x in ref:
        if x["listed"]:
            moments(landings(A, mu, x["S"], rng, 1)[0], G, {"t": tg}, rain)
        elif x["weight"] * tg[2] > 1e-4 * rel * value:
            todo.append(x)
    ws = np.array([x["weight"] * x["sd"][i] for x in todo])
    N = (ws.sum() / (rel * value)) ** 2
    for x, v in zip(todo, ws):
        moments(landings(A, mu, x["S"], rng, int(50 + N * v / ws.sum()))[0], G, {"t": tg}, rain)
    return time.perf_counter() - t0


def forty_countries(
    terms: dict, reps: int, n: int = 40, size: int = 5, shared: float = 0.5, seed: int = 0, rain: bool = True
) -> list[dict]:
    """40 countries in groups of 5: check against plain paths, then every method per target."""
    r = contract_rates(terms, ["average"])[0]
    _, mu, q, own, G = family(n, size, shared, r, TERM_YEARS)
    A, rng = limits.groups("mixed", n, size, seed), np.random.default_rng(seed)
    K, rain = len(A), rain_of(average_portfolio(terms, n)) if rain else None
    targets = forty_targets(n, LEVELS + SINGLE, 0.0 if rain is None else rain[2])
    ref = reference(A, mu, G, targets, rng, rain=rain)
    W, mean, square, sd = (np.array([x[k] for x in ref]) for k in ("weight", "mean", "square", "sd"))
    listed = np.array([x["listed"] for x in ref])
    truth = W @ mean
    # check: plain Monte Carlo must agree within its own noise
    cdf, steps = np.cumsum(G, axis=1), poisson.cdf(np.arange(8), mu)

    def draw(u: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Uniforms -> capped payouts by inverse CDF (shock counts, then payouts), and rain (shared, then own)."""
        hits = np.minimum(np.searchsorted(steps, u[:, :K], side="right") @ A, Q)
        x = np.minimum((u[:, K : K + n, None] > cdf[hits]).sum(axis=2), Q)
        return x, None if rain is None else (u[:, K + n, None] < rain[0][1]) | (u[:, K + n + 1 :] < rain[1])

    dims, values = K + n + (0 if rain is None else n + 1), path_values(targets, 0.0 if rain is None else rain[2])
    t0 = time.perf_counter()
    x = np.concatenate([values(*draw(np.random.default_rng(9000 + i).random((20_000, dims)))) for i in range(50)])
    per_path = (time.perf_counter() - t0) / len(x)  # seconds per plain-MC path, all targets
    z = (x.mean(axis=0) - truth) / np.sqrt((W @ square - truth**2) / len(x))
    seen = truth / np.array([t[2] for t in targets.values()]) > 1e-4
    print(f"check: 40 countries against {len(x):,} plain paths: largest |z| = {np.abs(z[seen]).max():.1f} over {seen.sum()} targets "
          f"-> {'pass' if np.abs(z[seen]).max() < 3.5 else 'FAIL'}", flush=True)
    base = brief_base(W, mean, square, yearly_tilt(A, mu, q, own, targets, rng, rain=rain))
    bx, by = sobol_curve(draw, dims, values, truth)
    pilot = 50 * int((~listed).sum())
    lo, hi = proven_ranges(len(ref) - 1, n, size, G, targets, rain)
    rows = []
    for i, (nm, tg) in enumerate(targets.items()):
        row = analyse(nm, tg, W, mean[:, i], listed, {k: float(v[i]) for k, v in base.items()}, [bx, by[:, i]],
                      float(W @ sd[:, i] / truth[i]), pilot, reps, 100 * i, lo=lo[:, i], hi=hi[:, i])
        row["rb_seconds"] = rb_seconds(A, mu, G, tg, ref, i, truth[i], 0.05, rng, rain)
        row["seconds"] = seconds_to(row, per_path, n, size, K, rain is not None)
        share = None if tg[1] is None or tg[0] not in ("tail", "stop") else tg[1] / (n * Q)  # T as a share of all sub-limits
        row["strata"] = dict(S=[x["S"] for x in ref], W=W, a=mean[:, i], T=share, listed=listed, scale=tg[2])  # P(S), E[target | S]
        if "rb_iqae" in row["seconds"]:
            row["seconds"]["rb_iqae"] = rb_iqae_seconds(row, n, size, K)
        rows.append(row)
    show("40 countries in groups of 5" + ("" if rain is None else ", earthquake + rain"), rows)
    print(f"  chance that all {n} are exhausted: {W @ np.array([_all_full(A, mu, G, x['S'], rng, rain) for x in ref]):.0e}")
    return rows


def seconds_to(row: dict, per_path: float, n: int, size: int, K: int, rain: bool, rel: float = 0.05) -> dict[str, float]:
    """Time to `rel` relative error per method: plain MC = paths x measured time per path;
    IQAE = queries x T gates per call of A (quantum.resources.t_count at that run's deepest
    power) / T_RATE; RB-MC = measured (rb_seconds)."""
    q, (k_one, k_split) = row["queries"][str(rel)], row["kmax"][str(rel)][:2]
    one = q["IQAE one"] * t_count(n, size, K, k_one, rain=rain)[0] / T_RATE
    split = q["IQAE split"] * t_count(n, size, K, k_split, rain=rain)[0] / T_RATE
    out = dict(mc=per_path * row["base"]["Monte Carlo"] / rel**2, one=one, split=split, split100=split / 100, rb=row["rb_seconds"])
    if q.get("RB+IQAE") is not None and len(row["kmax"][str(rel)]) > 2:  # replaced by rb_iqae_seconds once strata are known
        out["rb_iqae"] = np.nan
    return out


def rb_iqae_seconds(row: dict, n: int, size: int, K: int, rel: float = 0.05) -> float:
    """Time of RB+IQAE to `rel`: its queries x the T gates of its own loader U_S
    (quantum.resources.t_count_rb, at its own deepest power) / T_RATE. Every call is costed
    at the largest shock count it runs on (the most histograms to look up): an upper bound."""
    from quantum.rb_iqae.rb_iqae import patterns

    st = row["strata"]
    W, a, listed = np.asarray(st["W"], float), np.asarray(st["a"], float) / st["scale"], np.asarray(st["listed"], bool)
    S = np.asarray(st["S"])[kept(W, a, listed)]
    m = len(patterns(int(S.max()), n, size)) if len(S) else 1
    return float(row["queries"][str(rel)]["RB+IQAE"] * t_count_rb(n, size, K, row["kmax"][str(rel)][2], m)[0] / T_RATE)


def _all_full(A: np.ndarray, mu: float, G: np.ndarray, S: int, rng: np.random.Generator, rain: Rain | None = None) -> float:
    """P(all countries exhausted | S shared shocks); with rain, exhausted = earthquake and rain."""
    hits, w, _ = landings(A, mu, S, rng, 4000)
    full = G[hits][:, :, Q]
    if rain is None:
        return w @ full.prod(axis=1)
    return sum(pj * (w @ (full * pr).prod(axis=1)) for pj, pr in rain_states(rain, A.shape[1]))


# ---------------------------------------------------------------- robustness
def robust(
    terms: dict, seeds: int, reps: int = 30, n: int = 40, size: int = 5, shared: float = 0.5, rain: bool = True
) -> list[dict]:
    """The 40-country test again on other random groups, over the whole range of rarity."""
    r = contract_rates(terms, ["average"])[0]
    _, mu, q, own, G = family(n, size, shared, r, TERM_YEARS)
    rain = rain_of(average_portfolio(terms, n)) if rain else None
    targets = forty_targets(n, [{k: v} for k, vs in GRID.items() for v in vs], 0.0 if rain is None else rain[2])
    out, ranges = [], None
    for seed in range(seeds):
        A, rng = limits.groups("mixed", n, size, seed), np.random.default_rng(seed)
        ref = reference(A, mu, G, targets, rng, samples=20_000, rain=rain)
        if ranges is None or len(ranges[0]) < len(ref):  # patterns do not depend on the layout
            ranges = proven_ranges(len(ref) - 1, n, size, G, targets, rain)
        W, mean, square, sd = (np.array([x[k] for x in ref]) for k in ("weight", "mean", "square", "sd"))
        listed = np.array([x["listed"] for x in ref])
        truth = W @ mean
        base = brief_base(W, mean, square, yearly_tilt(A, mu, q, own, targets, rng, samples=8000, rain=rain))
        for i, (nm, tg) in enumerate(targets.items()):
            w, a, fixed, p = quantum_parts(W, mean[:, i] / tg[2], listed)
            rw, ra, rf, _ = rb_iqae_parts(W, mean[:, i] / tg[2], ranges[0][: len(ref), i] / tg[2], ranges[1][: len(ref), i] / tg[2], listed)
            out.append(dict(seed=seed, target=nm, kind=tg[0], x=tg[1], value=float(truth[i]), base={k: float(v[i]) for k, v in base.items()},
                            sd=float(W @ sd[:, i] / truth[i]), pilot=50 * int((~listed).sum()), split=iqae_curve(w, a, fixed, p, reps, 1000 * seed + i),
                            rb_iqae=iqae_curve(rw, ra, rf, p, reps, 1000 * seed + i + 500)))
        print(f"  layout {seed + 1} of {seeds} done", flush=True)
    return out


# ---------------------------------------------------------------- run
def run(
    data_dir: Path, out: Path, reps: int = 100, layouts: int = 5, parts: list[str] = ("five", "forty", "robust"),
    with_rain: bool = True,
) -> dict[str, list[dict]]:
    """Run the chosen parts (five needs model_a_pairs.npz in out); write all_cases_<part>.json.
    layouts = random group layouts for the robustness test."""
    out.mkdir(parents=True, exist_ok=True)
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    to_list = lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o)  # json can't write arrays
    rain5 = rain_of(average_portfolio(terms, 5)) if with_rain else None  # the brief's rain is the same for every country
    jobs = dict(five=lambda: five_countries(out / "model_a_pairs.npz", reps, rain5),
                forty=lambda: forty_countries(terms, reps, rain=with_rain), robust=lambda: robust(terms, layouts, rain=with_rain))
    results = {}
    for name in parts:
        result = results[name] = jobs[name]()
        (out / f"all_cases_{name}.json").write_text(json.dumps(result, default=to_list))
        print(f"wrote {out}/all_cases_{name}.json", flush=True)
    return results
