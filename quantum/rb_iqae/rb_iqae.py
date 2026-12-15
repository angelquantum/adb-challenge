"""Rao-Blackwell inside IQAE, and how far exact listing really goes (40-100 countries).

Parts:
  list     exact targets at 40 countries, earthquake and rain, by listing every way the
           shared shocks can land (up to P(more shocks) <= limits.DELTA); also the border step's solver
  queries  RB-MC against RB+IQAE and the plain split, 40 countries
  regions  100 regions, twice the shocks, several group layouts (about 10 min)

All contracts are identical, so f(H) = P(event | landing case H) depends only on how many
countries were hit 0, 1, 2, 3 and 4+ times (the "pattern"). RB+IQAE: given S shocks, f lies
in a proven range [lo, hi] over all patterns, so IQAE only has to estimate where inside that
range the mean sits: (a - lo) / (hi - lo), a larger amplitude with a smaller weight.
Prints its tables; writes no files. Uses the helpers of analysis/compare/all_cases.py.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from scipy.stats import poisson

from analysis.compare import all_cases as ac
from analysis.model import limits
from analysis.model.model_a import TERM_YEARS, Q, average_portfolio, contract_rates
from analysis.model.overlap import family, landings
from quantum.portfolio import rain_of

MAX_STATES = 10_000_000  # distinct hit vectors kept per number of shocks (n bytes each; peak ~3x)
CHUNK = 20_000  # states expanded at once: CHUNK x K new rows


def portfolio(
    terms: dict, n: int, freq: float = 1.0, w: int = 5, shared: float = 0.5, seed: int = 0
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Groups A, mu, q, own, G of n countries in mixed groups of w at freq x ADB frequency."""
    r = contract_rates(terms, ["average"])[0] * freq
    _, mu, q, own, G = family(n, w, shared, r, TERM_YEARS)
    return limits.groups("mixed", n, w, seed), mu, q, own, G


# ---------------------------------------------------------------- f range per S
def patterns(S: int, n: int, w: int = 5) -> list[tuple[int, int, int, int, int]]:
    """Every (n0, n1, n2, n3, n4+) that S shocks of w countries each could leave. A superset of
    what the real groups allow, so the range it gives is safe."""
    out, cap = [], min(S, Q)
    for n4 in range(n + 1) if cap == 4 else [0]:
        for n3 in range(n + 1 - n4) if cap >= 3 else [0]:
            for n2 in range(n + 1 - n4 - n3) if cap >= 2 else [0]:
                for n1 in range(n + 1 - n4 - n3 - n2):
                    left = w * S - 3 * n3 - 2 * n2 - n1  # hits left for the 4+ countries
                    if left < 0:
                        break
                    if (n4 == 0 and left == 0) or (n4 > 0 and 4 * n4 <= left <= S * n4):
                        out.append((n - n1 - n2 - n3 - n4, n1, n2, n3, n4))
    return out


def pattern_table(
    S_max: int, n: int, G: np.ndarray, targets: dict, rain=None, w: int = 5
) -> tuple[dict, np.ndarray, np.ndarray]:
    """f (scaled to [0, 1]) for every pattern, and its lowest and highest value for every S.
    A pattern is evaluated once and reused for every S that allows it. Rain is the same for
    every country, so f still depends only on the pattern."""
    scale = np.array([t[2] or 1.0 for t in targets.values()])
    table, lo, hi = {}, [], []
    for S in range(S_max + 1):
        P = patterns(S, n, w)
        new = [h for h in P if h not in table]
        for i in range(0, len(new), 4000):
            # one representative hit vector per pattern: h[j] countries with j hits
            hits = np.array([np.repeat(np.arange(Q + 1), h) for h in new[i : i + 4000]])
            table.update(zip(new[i : i + 4000], ac.moments(hits, G, targets, rain)[0] / scale))
        v = np.array([table[h] for h in P])
        lo.append(v.min(axis=0))
        hi.append(v.max(axis=0))
    return table, np.array(lo), np.array(hi)


# ---------------------------------------------------------------- exact listing
def landing_states(A: np.ndarray, S_top: int, deadline: float = np.inf) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """For S = 0, 1, ..., S_top: every distinct capped hit vector H after S shocks and its
    probability P. Given S, each shock lands on one of the K groups uniformly, so one more
    shock sends every state to K new ones with probability 1/K each; equal vectors are merged
    (by a random 64-bit hash of the row) as the chunks come in, so memory stays near
    3 x MAX_STATES rows. Stops early when the states exceed MAX_STATES or past the deadline
    (time.perf_counter())."""
    K, n = A.shape
    A8 = A.astype(np.int8)
    hash_vec = np.random.default_rng(12345).integers(1, 2**62, n, dtype=np.int64) | 1

    def merge(keys: list, rows: list, probs: list) -> tuple[list, list, list]:
        u, first, inv = np.unique(np.concatenate(keys), return_index=True, return_inverse=True)
        return [u], [np.concatenate(rows)[first]], [np.bincount(inv.ravel(), weights=np.concatenate(probs))]

    H, P = np.zeros((1, n), np.int8), np.ones(1)
    yield 0, H, P
    for S in range(1, S_top + 1):
        keys, rows, probs = [], [], []
        for i in range(0, len(H), CHUNK):
            new = np.minimum(H[i : i + CHUNK, None, :] + A8[None], Q).reshape(-1, n)
            key = sum(new[:, c].astype(np.int64) * hash_vec[c] for c in range(n))  # column by column: low memory
            u, first, inv = np.unique(key, return_index=True, return_inverse=True)
            keys.append(u)
            rows.append(new[first])
            probs.append(np.bincount(inv.ravel(), weights=np.repeat(P[i : i + CHUNK] / K, K)))
            if sum(len(x) for x in keys) > 2 * MAX_STATES:
                keys, rows, probs = merge(keys, rows, probs)
                if len(keys[0]) > MAX_STATES:
                    print(f"  {S} shocks: more than {MAX_STATES:,} states, stopping here", flush=True)
                    return
            if time.perf_counter() > deadline:
                return
        keys, rows, probs = merge(keys, rows, probs)
        if len(keys[0]) > MAX_STATES:
            print(f"  {S} shocks: {len(keys[0]):,} states > {MAX_STATES:,}, stopping here", flush=True)
            return
        H, P = rows[0], probs[0]
        yield S, H, P


def exact_by_listing(
    A: np.ndarray, mu: float, G: np.ndarray, targets: dict, rain=None, budget: float = 60.0,
    delta: float = limits.DELTA, verbose: bool = False,
) -> tuple[np.ndarray, int]:
    """Every target exactly, from every landing of up to S_top shared shocks: S_top is the
    fewest with P(more shocks) <= delta (the same neglected probability as limits.merged_exact).
    Returns the values and S_top. Raises limits.TooHard past `budget` seconds or MAX_STATES."""
    t0, K = time.perf_counter(), len(A)
    S_top = 0
    while poisson.sf(S_top, K * mu) > delta:
        S_top += 1
    weight: dict[tuple, float] = {}  # pattern (countries hit 0, 1, 2, 3, 4+ times) -> probability
    for S, H, P in landing_states(A, S_top, t0 + budget):
        pats = np.stack([(H == j).sum(axis=1) for j in range(Q + 1)], axis=1)
        u, inv = np.unique(pats, axis=0, return_inverse=True)
        for row, pr in zip(u, poisson.pmf(S, K * mu) * np.bincount(inv.ravel(), weights=P, minlength=len(u))):
            weight[tuple(row)] = weight.get(tuple(row), 0.0) + pr
        if verbose:
            print(f"  {S} shocks: {len(H):>10,} distinct hit vectors, {time.perf_counter() - t0:6.2f} s", flush=True)
        if time.perf_counter() - t0 > budget:
            raise limits.TooHard
        if S == S_top:
            break
    else:
        raise limits.TooHard  # landing_states stopped: MAX_STATES or deadline
    # f depends only on the pattern: one representative hit vector per pattern
    pats = list(weight)
    hits = np.array([np.repeat(np.arange(Q + 1), h) for h in pats])
    f = np.concatenate([ac.moments(hits[i : i + 4000], G, targets, rain)[0] for i in range(0, len(hits), 4000)])
    if time.perf_counter() - t0 > budget:
        raise limits.TooHard
    return np.array([weight[h] for h in pats]) @ f, S_top


def part_list(terms: dict, n: int = 40) -> None:
    """Exact targets at n countries (earthquake and rain) by listing every landing."""
    A, mu, _, _, G = portfolio(terms, n)
    rain = rain_of(average_portfolio(terms, n))
    targets = ac.forty_targets(n, ac.LEVELS, rain[2])
    t0 = time.perf_counter()
    p, S_top = exact_by_listing(A, mu, G, targets, rain, budget=np.inf, verbose=True)
    print(f"  {time.perf_counter() - t0:.1f} s; left out (more than {S_top} shocks): at most {poisson.sf(S_top, len(A) * mu):.1e}")
    for (name, t), v in zip(targets.items(), p):
        print(f"  {name:>22}: {v:.4e}" + ("  USD" if t[0] in ("loss", "stop") else ""))


# ---------------------------------------------------------------- query costs
def strata(
    A: np.ndarray, mu: float, G: np.ndarray, targets: dict, samples: int, seed: int, tail: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per number of shocks S (rows): weight, mean and mean square of f, RB spread, lowest and
    highest f seen, listed or not. Values are scaled to [0, 1]."""
    K, rng, rows = len(A), np.random.default_rng(seed), []
    scale = np.array([t[2] or 1.0 for t in targets.values()])
    for S in range(int(poisson.isf(tail, K * mu)) + 2):
        hits, w, listed = landings(A, mu, S, rng, samples)
        parts = [ac.moments(hits[i : i + 1500], G, targets) for i in range(0, len(hits), 1500)]
        m1, m2 = (np.concatenate([x[j] for x in parts]) for j in (0, 1))
        m1, m2 = m1 / scale, m2 / scale**2
        a = w @ m1
        sd = np.zeros_like(a) if listed else np.sqrt(np.maximum(w @ m1**2 - a**2, 0))
        rows.append((poisson.pmf(S, K * mu), a, w @ m2, sd, m1.min(axis=0), m1.max(axis=0), listed))
    W, a, sq, sd, lo, hi, L = (np.array([x[j] for x in rows]) for j in range(7))
    return W, a, sq, sd, lo, hi, L.astype(bool)


def costs(
    W: np.ndarray, a: np.ndarray, sd: np.ndarray, lo: np.ndarray, hi: np.ndarray, L: np.ndarray, i: int, seed: int, reps: int,
    rels: tuple[float, ...] = (0.01, 0.001),
) -> tuple[float, dict[float, tuple[float, float, float]]]:
    """p and, per relative error, queries of (RB-MC, RB+IQAE, plain split) for target i."""
    p = W @ a[:, i]
    q = ~L & (W > 1e-4 * p) & (a[:, i] > 0)
    known = W[L] @ a[L, i]
    rw, amp, fixed, _ = ac.rb_iqae_parts(W, a[:, i], lo[:, i], hi[:, i], L)  # RB+IQAE: mean inside [lo, hi]
    rb_iqae = ac.iqae_curve(rw, amp, fixed, fixed + rw @ amp, reps, seed)
    split = ac.iqae_curve(W[q], a[q, i], known, known + W[q] @ a[q, i], reps, seed + 5000)
    rb = lambda d: (W[~L] @ sd[~L, i] / p / d) ** 2 + 50 * (~L).sum()  # Neyman allocation + pilots
    return p, {d: (rb(d), ac.budget_for(*rb_iqae, d), ac.budget_for(*split, d)) for d in rels}


def part_queries(terms: dict, reps: int) -> None:
    """RB-MC against RB+IQAE at 1% and 0.1%, 40 countries (pattern range is proven)."""
    A, mu, _, _, G = portfolio(terms, 40)
    targets = ac.forty_targets(40, ac.LEVELS)
    W, a, _, sd, _, _, L = strata(A, mu, G, targets, 40_000, 0, 1e-13)
    _, lo, hi = pattern_table(len(W) - 1, 40, G, targets)
    print(f"  {'question':>22} {'1%: RB-MC':>11} {'RB+IQAE':>9} {'gain':>6}   {'0.1%: RB-MC':>12} {'RB+IQAE':>9} {'gain':>6}")
    for i, (name, t) in enumerate(targets.items()):
        if t[0] == "loss":
            continue
        _, c = costs(W, a, sd, lo, hi, L, i, 7000 + i, reps)
        (r1, q1, _), (r2, q2, _) = c[0.01], c[0.001]
        print(f"  {name:>22} {r1:>11,.0f} {q1:>9,.0f} {r1 / q1:>5.1f}x   {r2:>12,.0f} {q2:>9,.0f} {r2 / q2:>5.1f}x", flush=True)


# ---------------------------------------------------------------- 100 regions
def part_regions(terms: dict, layouts: int, reps: int, samples: int, n: int = 100, freq: float = 2) -> None:
    """RB-MC / RB+IQAE gains for 100 regions at twice the frequency, over several layouts.
    Here the f range comes from the samples, not from all patterns."""
    targets = {}
    for k, T, e in ((46, 28, 20), (56, 36, 26), (64, 42, 32)):  # about 1 in 1 thousand, 100 thousand, 10 million
        targets[f"{k}+ pay"] = ac.target("pay", k, n)
        targets[f"loss > {T}%"] = ac.target("tail", T / 100 * n * Q, n)
        targets[f"stop-loss {T}%"] = ac.target("stop", T / 100 * n * Q, n)
        targets[f"{e}+ exhausted"] = ac.target("full", e, n)
    gains = {k: [] for k in targets}
    for seed in range(layouts):
        A, mu, _, _, G = portfolio(terms, n, freq, seed=seed)
        W, a, _, sd, lo, hi, L = strata(A, mu, G, targets, samples, seed, 1e-11)
        for i, name in enumerate(targets):
            _, c = costs(W, a, sd, lo, hi, L, i, 1000 * seed + i, reps)
            gains[name].append([c[d][0] / c[d][1] for d in (0.01, 0.001)])
        print(f"  layout {seed} done", flush=True)
    print(f"  RB-MC queries / RB+IQAE queries, median (lowest-highest) over {layouts} layouts")
    for name, g in gains.items():
        g = np.array(g)
        print(f"  {name:>16}  " + "   ".join(f"{d}: {np.median(x):5.1f}x ({x.min():.1f}-{x.max():.1f})" for d, x in zip(("1%", "0.1%"), g.T)))


# ---------------------------------------------------------------- run
def run(
    data_dir: Path, out: Path, parts: list[str] = ("list", "queries", "regions"),
    layouts: int = 5, reps: int = 30, samples: int = 6000,
) -> None:
    """Run the chosen parts."""
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    for part in parts:
        print(f"\n{part}")
        if part == "list":
            part_list(terms)
        elif part == "queries":
            part_queries(terms, reps)
        else:
            part_regions(terms, layouts, reps, samples)
