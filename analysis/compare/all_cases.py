"""The same comparison for every portfolio: ADB's two bonds (from queries_adb), five Central
Asian countries (model_a_pairs.npz from model/model_a) and 40 countries in groups of 5.

Five targets each: expected loss, joint payment, loss > T, stop-loss, joint exhaustion.
At 40 countries "joint" becomes "at least k of 40": all 40 exhausted has P ~ 4e-31.
Methods: the brief's four samplers (organisers' own on five countries; carried over for 40:
Sobol over all shocks and payouts, stratified by the number of shared shocks, importance
year by year), IQAE with one circuit, IQAE split by shocks, and Rao-Blackwell MC (RB-MC).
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

from analysis.compare.queries_adb import budget_for, estimates_by_budget
from analysis.model import limits, model_a
from analysis.model.model_a import SUBLIMIT_USD, TERM_YEARS, Q, contract_rates
from analysis.model.overlap import family, landings, loss_pmf, max_shocks
from quantum.stratified.iqae import ideal, queries_for

RELS = [0.05, 0.01, 0.001]
UNIT = SUBLIMIT_USD / Q
BUDGETS = np.unique((2 ** np.arange(8, 22.01, 0.5)).astype(int))

# 40 countries: three levels of rarity, about 1 in 2-4 thousand, 100 thousand, 15 million.
# T = loss threshold share, pay / full = "at least this many countries pay / are exhausted".
LEVELS = [dict(T=0.3, pay=20, full=10), dict(T=0.4, pay=25, full=13), dict(T=0.5, pay=30, full=17)]
GRID = dict(  # the whole range of rarity, for the robustness test
    T=[0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5], pay=[14, 17, 20, 23, 25, 27, 30], full=[6, 8, 9, 10, 11, 13, 15, 17])


# ---------------------------------------------------------------- targets
def target(kind: str, x: float | None, n: int) -> tuple[str, float | None, float]:
    """kind: loss, tail, stop (x = threshold in quarters), pay, full (x = number of countries).
    Returns (kind, x, largest value); largest value turns the target into an amplitude."""
    return kind, x, {"loss": UNIT * n * Q, "stop": UNIT * (n * Q - x) if x is not None else None}.get(kind, 1.0)


def of_loss(tg: tuple, s: np.ndarray) -> np.ndarray:
    """Value of a loss target (loss, tail, stop) for every total loss s in quarters."""
    kind, x, _ = tg
    return {"loss": UNIT * s, "tail": (s > (x or 0) + 1e-9).astype(float), "stop": UNIT * np.maximum(s - (x or 0), 0)}[kind]


def count_dist(p: np.ndarray) -> np.ndarray:
    """pmf of how many countries succeed, per sample; p[sample, country] = P(success)."""
    d = np.ones((len(p), 1))
    for c in range(p.shape[1]):
        e = np.zeros((len(p), d.shape[1] + 1))
        e[:, :-1] += d * (1 - p[:, c, None])
        e[:, 1:] += d * p[:, c, None]
        d = e
    return d


def moments(hits: np.ndarray, G: np.ndarray, targets: dict) -> tuple[np.ndarray, np.ndarray]:
    """For every row of country hits: exact mean and mean square of every target given
    those hits. Only the distributions some target needs are computed."""
    kinds = {t[0] for t in targets.values()}
    loss = loss_pmf(hits, G) if kinds & {"loss", "tail", "stop"} else None
    pay = count_dist(1 - G[hits][:, :, 0]) if "pay" in kinds else None
    full = count_dist(G[hits][:, :, Q]) if "full" in kinds else None
    m1, m2 = np.empty((len(hits), len(targets))), np.empty((len(hits), len(targets)))
    for i, t in enumerate(targets.values()):
        if t[0] in ("pay", "full"):
            m1[:, i] = m2[:, i] = (pay if t[0] == "pay" else full)[:, t[1]:].sum(axis=1)
        else:
            g = of_loss(t, np.arange(loss.shape[1]))
            m1[:, i], m2[:, i] = loss @ g, loss @ g**2
    return m1, m2


# ---------------------------------------------------------------- reference
def reference(
    A: np.ndarray, mu: float, G: np.ndarray, targets: dict, rng: np.random.Generator, samples: int = 40_000,
    chunk: int = 4000,
) -> list[dict]:
    """For every number of shared shocks: weight, mean and mean square of every target,
    and the spread of one Rao-Blackwell sample."""
    K, n = A.shape
    out = []
    for S in range(max_shocks(K, mu) + 1):
        hits, w, listed = landings(A, mu, S, rng, samples)
        a, b, c = (np.zeros(len(targets)) for _ in range(3))
        for i in range(0, len(hits), chunk):
            m1, m2 = moments(hits[i : i + chunk], G, targets)
            v = w[i : i + chunk]
            a, b, c = a + v @ m1, b + v @ m2, c + v @ m1**2
        sd = np.zeros(len(targets)) if listed else np.sqrt(np.maximum(c - a**2, 0))
        out.append(dict(S=S, weight=poisson.pmf(S, K * mu), mean=a, square=b, sd=sd, listed=listed))
    return out


# ---------------------------------------------------------------- brief's samplers
def yearly_tilt(
    A: np.ndarray, mu: float, q: np.ndarray, own: np.ndarray, targets: dict, rng: np.random.Generator, samples: int = 20_000
) -> np.ndarray:
    """Second moment of one importance sample, as in qjlb/bond.py: every year half true,
    half tilted to large losses. Found by fixing the shared shocks of each year (S1, S2, S3),
    because large losses come from many shocks and would be missed by plain paths."""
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
    f, top, total = path_values(targets), max_shocks(K, mu), np.zeros(len(targets))
    for c in itertools.combinations_with_replacement(range(top + 1), TERM_YEARS):
        if sum(c) > top:
            continue
        orders = len(set(itertools.permutations(c)))  # year orders giving the same multiset
        x, r = 0, 1.0
        for S in c:
            y = year(S, samples)
            x, r = x + y, r / (0.5 + 0.5 * y.sum(axis=1) / mean_loss)
        total += orders * pS[list(c)].prod() * (f(np.minimum(x, Q)) ** 2 * r[:, None]).mean(axis=0)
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
    draw(u) -> payouts, values(x) -> targets."""
    budgets, rmse = [], []
    for pw in powers:
        est = []
        for rep in range(reps):
            means = []
            for child in np.random.SeedSequence((rep, pw)).spawn(8):
                u = qmc.Sobol(dims, scramble=True, seed=int(child.generate_state(1)[0])).random_base2(pw)
                means.append(values(draw(u)).mean(axis=0))
            est.append(np.mean(means, axis=0))
        budgets.append(8 * 2**pw)
        rmse.append(np.sqrt(np.mean((np.array(est) / truth - 1) ** 2, axis=0)))
    return np.array(budgets), np.array(rmse)


def path_values(targets: dict) -> Callable[[np.ndarray], np.ndarray]:
    """Function x[path, country] (payouts in quarters) -> targets[path, target]."""
    def f(x: np.ndarray) -> np.ndarray:
        """Targets of every path; "pay"/"full" count countries, the rest use the total."""
        s = x.sum(axis=1)
        col = {"pay": lambda k: (x > 0).sum(axis=1) >= k, "full": lambda k: (x == Q).sum(axis=1) >= k}
        return np.column_stack([col[t[0]](t[1]).astype(float) if t[0] in col else of_loss(t, s) for t in targets.values()])
    return f


# ---------------------------------------------------------------- quantum
def iqae_curve(weights, amps, fixed: float, p: float, reps: int, seed: int) -> list[np.ndarray]:
    """[mean queries spent, relative RMSE] at each of BUDGETS, over reps runs."""
    e = np.array([estimates_by_budget(weights, amps, fixed, BUDGETS, np.random.default_rng(seed + i)) for i in range(reps)])
    rmse = np.sqrt(np.mean((e[:, :, 0] / p - 1) ** 2, axis=0))
    return [np.maximum(e[:, :, 1].mean(axis=0), 1.0), rmse]


def quantum_parts(weights: np.ndarray, amps: np.ndarray, listed: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Split cases into IQAE ones (not listed, not negligible) and the exactly known part.
    Returns their weights, amplitudes, the known part, and the total p."""
    p = weights @ amps
    keep = ~listed & (weights > 1e-4 * p) & (amps > 0)
    return weights[keep], amps[keep], (weights * amps)[listed].sum(), p


def analyse(
    name: str, tg: tuple, weights, mean, listed, base: dict, sobol: list, sd: float | None, pilot: int,
    reps: int, seed: int, depth: bool = True,
) -> dict:
    """Everything about one target of one portfolio: queries of every method at each of
    RELS, and the deepest circuit (kmax) of both IQAE variants."""
    weights, listed = np.asarray(weights), np.asarray(listed)
    w, a, fixed, p = quantum_parts(weights, mean / tg[2], listed)
    one, split = iqae_curve([1.0], [p], 0.0, p, reps, seed), iqae_curve(w, a, fixed, p, reps, seed + 10_000)
    row = dict(target=name, kind=tg[0], x=tg[1], value=p * tg[2], base=base, sobol=sobol, one=one, split=split, sd=sd, pilot=pilot)
    row["queries"] = {}
    for rel in RELS:
        q = {k: v / rel**2 for k, v in base.items()}
        x, y = sobol
        q["Sobol"] = budget_for(x, y, rel) if y[-1] < 0.8 else np.nan
        q["IQAE one"], q["IQAE split"] = (budget_for(*c, rel) for c in (one, split))
        q["RB-MC"] = (sd / rel) ** 2 + pilot if sd is not None else None
        row["queries"][str(rel)] = q
    if depth:  # longest circuit, 95% interval of +- the wanted error
        row["kmax"] = {}
        for rel in (0.05, 0.01):
            k1 = queries_for([1.0], [ideal(p)], 0.0, p, rel, 1000, runs=40)[1]
            k2 = queries_for(list(w), [ideal(x) for x in a], fixed, p, rel, 2000, runs=40)[1]
            row["kmax"][str(rel)] = [k1, k2]
    return row


def show(title: str, rows: list[dict], rel: float = 0.01) -> None:
    """Print the queries table at one accuracy; gain = best brief sampler / best IQAE."""
    print(f"\n{title}: queries for {rel:.0%} relative error")
    print(f"  {'target':>26} {'value':>10} {'MC':>9} {'Sobol':>9} {'strat.':>9} {'import.':>9} {'IQAE one':>9} {'split':>9} {'RB-MC':>9} {'gain':>7}")
    for r in rows:
        q = r["queries"][str(rel)]
        best = np.nanmin([q[k] for k in ("Monte Carlo", "Sobol", "stratified", "importance")])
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
    m: np.ndarray, q: np.ndarray, stream: np.ndarray, years: int, states: np.ndarray, g: np.ndarray, truth: np.ndarray
) -> tuple[dict, tuple[np.ndarray, np.ndarray]]:
    """The four samplers of qjlb/bond.py, unchanged in method, on five countries: one draw
    per year, from the list of all payout states of a year.
      stratified   by the first year with a payment, equal budget per year
      importance   every year half true, half tilted to large losses
    Monte Carlo, stratified and importance come from the exact variance of one path.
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
        strat += years * (p0**y * (1 - p0)) ** 2 * (d @ g**2 - (d @ g) ** 2)
    loss = states.sum(axis=1)
    ratio = year / (0.5 + 0.5 * loss / (year @ loss))  # true^2 / proposal, one year
    tilted = ratio
    for _ in range(years - 1):
        tilted = add(tilted, ratio)
    base = {"Monte Carlo": (term[-1] @ g**2 - truth**2) / truth**2, "stratified": strat / truth**2, "importance": (tilted @ g**2 - truth**2) / truth**2}
    cdf = np.cumsum(year)
    cdf[-1] = 1.0
    draw = lambda u: np.minimum(states[np.searchsorted(cdf, u, side="right")].sum(axis=1), Q)
    index = lambda x: np.ravel_multi_index(x.T, shape)
    return base, sobol_curve(draw, years, lambda x: g[index(x)], truth, powers=range(4, 16))


def five_countries(path: Path, reps: int, T: float = 0.5) -> list[dict]:
    """Central Asia from model_a_pairs.npz. Every case can be listed, so no RB-MC."""
    f = np.load(path, allow_pickle=False)
    m, q, stream, years = f["shared_rate"], f["shared_q"], f["stream_rate"], float(f["years"])
    n, t = len(stream), T * len(stream) * Q
    targets = {"expected loss": target("loss", None, n), "all five pay": target("pay", n, n), "loss > T": target("tail", t, n),
               "stop-loss": target("stop", t, n), "all five exhausted": target("full", n, n)}
    counts, w = model_a.count_cases(m, years)
    states = np.array(list(np.ndindex((Q + 1,) * n)))
    prob = state_probs(model_a.conditional_pmf(counts, m, q, stream, years), states)
    g = path_values(targets)(states)
    S = counts.sum(axis=1)
    shocks = [s for s in np.unique(S) if w[S == s].sum() > 1e-16]
    W = np.array([w[S == s].sum() for s in shocks])
    P = np.array([w[S == s] @ prob[S == s] / w[S == s].sum() for s in shocks])
    truth = w @ prob @ g
    base, (bx, by) = organisers_samplers(m, q, stream, int(years), states, g, truth)
    known = model_a.exact(m, q, stream, years)[0]
    gap = np.abs(truth / known[[0, 1, 5, 8, 2]] - 1).max()
    print(f"check: five countries: largest gap from model_a.exact {gap:.1e} -> {'pass' if gap < 1e-9 else 'FAIL'}")
    rows = [analyse(nm, tg, W, (P @ g)[:, i], np.zeros(len(W), bool), {k: float(v[i]) for k, v in base.items()},
                    [bx, by[:, i]], None, 0, reps, 100 * i) for i, (nm, tg) in enumerate(targets.items())]
    show("Central Asia, 5 countries", rows)
    return rows


# ---------------------------------------------------------------- forty countries
def forty_targets(n: int, levels: list[dict]) -> dict[str, tuple]:
    """Expected loss plus, per rarity level, the "at least k pay", tail, stop-loss and
    "at least k exhausted" targets."""
    out = {"expected loss": target("loss", None, n)}
    for lv in levels:
        if "pay" in lv:
            out[f"{lv['pay']}+ of {n} pay"] = target("pay", lv["pay"], n)
        if "T" in lv:
            out[f"loss > {lv['T']:.0%}"] = target("tail", lv["T"] * n * Q, n)
            out[f"stop-loss {lv['T']:.0%}"] = target("stop", lv["T"] * n * Q, n)
        if "full" in lv:
            out[f"{lv['full']}+ of {n} exhausted"] = target("full", lv["full"], n)
    return out


def rb_seconds(
    A: np.ndarray, mu: float, G: np.ndarray, tg: tuple, ref: list[dict], i: int, value: float, rel: float,
    rng: np.random.Generator,
) -> float:
    """Measured time of a Rao-Blackwell run: list the few-shock cases, sample the rest."""
    t0 = time.perf_counter()
    todo = []
    for x in ref:
        if x["listed"]:
            moments(landings(A, mu, x["S"], rng, 1)[0], G, {"t": tg})
        elif x["weight"] * tg[2] > 1e-4 * rel * value:
            todo.append(x)
    ws = np.array([x["weight"] * x["sd"][i] for x in todo])
    N = (ws.sum() / (rel * value)) ** 2
    for x, v in zip(todo, ws):
        moments(landings(A, mu, x["S"], rng, int(50 + N * v / ws.sum()))[0], G, {"t": tg})
    return time.perf_counter() - t0


def forty_countries(
    terms: dict, reps: int, n: int = 40, size: int = 5, shared: float = 0.5, seed: int = 0
) -> list[dict]:
    """40 countries in groups of 5: check against plain paths, then every method per target."""
    r = contract_rates(terms, ["average"])[0]
    _, mu, q, own, G = family(n, size, shared, r, TERM_YEARS)
    A, rng = limits.groups("mixed", n, size, seed), np.random.default_rng(seed)
    K = len(A)
    targets = forty_targets(n, LEVELS)
    ref = reference(A, mu, G, targets, rng)
    W, mean, square, sd = (np.array([x[k] for x in ref]) for k in ("weight", "mean", "square", "sd"))
    listed = np.array([x["listed"] for x in ref])
    truth = W @ mean
    # check: plain Monte Carlo must agree within its own noise
    cdf, steps = np.cumsum(G, axis=1), poisson.cdf(np.arange(8), mu)

    def draw(u: np.ndarray) -> np.ndarray:
        """Uniforms -> capped payouts by inverse CDF (shock counts, then payouts)."""
        hits = np.minimum(np.searchsorted(steps, u[:, :K], side="right") @ A, Q)
        return np.minimum((u[:, K:, None] > cdf[hits]).sum(axis=2), Q)

    x = np.concatenate([path_values(targets)(draw(np.random.default_rng(9000 + i).random((20_000, K + n)))) for i in range(50)])
    z = (x.mean(axis=0) - truth) / np.sqrt((W @ square - truth**2) / len(x))
    seen = truth / np.array([t[2] for t in targets.values()]) > 1e-4
    print(f"check: 40 countries against {len(x):,} plain paths: largest |z| = {np.abs(z[seen]).max():.1f} over {seen.sum()} targets "
          f"-> {'pass' if np.abs(z[seen]).max() < 3.5 else 'FAIL'}", flush=True)
    base = brief_base(W, mean, square, yearly_tilt(A, mu, q, own, targets, rng))
    bx, by = sobol_curve(draw, K + n, path_values(targets), truth)
    pilot = 50 * int((~listed).sum())
    rows = []
    for i, (nm, tg) in enumerate(targets.items()):
        row = analyse(nm, tg, W, mean[:, i], listed, {k: float(v[i]) for k, v in base.items()}, [bx, by[:, i]],
                      float(W @ sd[:, i] / truth[i]), pilot, reps, 100 * i)
        row["rb_seconds"] = rb_seconds(A, mu, G, tg, ref, i, truth[i], 0.05, rng)
        rows.append(row)
    show("40 countries in groups of 5", rows)
    print(f"  chance that all {n} are exhausted: {W @ np.array([_all_full(A, mu, G, x['S'], rng) for x in ref]):.0e}")
    return rows


def _all_full(A: np.ndarray, mu: float, G: np.ndarray, S: int, rng: np.random.Generator) -> float:
    """P(all countries exhausted | S shared shocks)."""
    hits, w, _ = landings(A, mu, S, rng, 4000)
    return w @ G[hits][:, :, Q].prod(axis=1)


# ---------------------------------------------------------------- robustness
def robust(
    terms: dict, seeds: int, reps: int = 30, n: int = 40, size: int = 5, shared: float = 0.5
) -> list[dict]:
    """The 40-country test again on other random groups, over the whole range of rarity."""
    r = contract_rates(terms, ["average"])[0]
    _, mu, q, own, G = family(n, size, shared, r, TERM_YEARS)
    targets = forty_targets(n, [{k: v} for k, vs in GRID.items() for v in vs])
    out = []
    for seed in range(seeds):
        A, rng = limits.groups("mixed", n, size, seed), np.random.default_rng(seed)
        ref = reference(A, mu, G, targets, rng, samples=20_000)
        W, mean, square, sd = (np.array([x[k] for x in ref]) for k in ("weight", "mean", "square", "sd"))
        listed = np.array([x["listed"] for x in ref])
        truth = W @ mean
        base = brief_base(W, mean, square, yearly_tilt(A, mu, q, own, targets, rng, samples=8000))
        for i, (nm, tg) in enumerate(targets.items()):
            w, a, fixed, p = quantum_parts(W, mean[:, i] / tg[2], listed)
            out.append(dict(seed=seed, target=nm, kind=tg[0], x=tg[1], value=float(truth[i]), base={k: float(v[i]) for k, v in base.items()},
                            sd=float(W @ sd[:, i] / truth[i]), pilot=50 * int((~listed).sum()), split=iqae_curve(w, a, fixed, p, reps, 1000 * seed + i)))
        print(f"  layout {seed + 1} of {seeds} done", flush=True)
    return out


# ---------------------------------------------------------------- run
def run(
    data_dir: Path, out: Path, reps: int = 100, layouts: int = 5, parts: list[str] = ("five", "forty", "robust")
) -> dict[str, list[dict]]:
    """Run the chosen parts (five needs model_a_pairs.npz in out); write all_cases_<part>.json.
    layouts = random group layouts for the robustness test."""
    out.mkdir(parents=True, exist_ok=True)
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    to_list = lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o)  # json can't write arrays
    jobs = dict(five=lambda: five_countries(out / "model_a_pairs.npz", reps),
                forty=lambda: forty_countries(terms, reps), robust=lambda: robust(terms, layouts))
    results = {}
    for name in parts:
        result = results[name] = jobs[name]()
        (out / f"all_cases_{name}.json").write_text(json.dumps(result, default=to_list))
        print(f"wrote {out}/all_cases_{name}.json", flush=True)
    return results
