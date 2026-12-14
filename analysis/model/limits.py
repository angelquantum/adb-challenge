"""Where does each classical method break? Same contracts as overlap.py, more settings.

Settings: w (countries per shared shock), f (payment frequency: f times ADB's paying rates,
payout sizes unchanged, so f raises each country's own risk) and layout ("neighbours":
groups of w neighbours on a ring; "mixed": irregular groups of w, as quakes group countries
by fault and floods by river). Each country is in w groups in both layouts.

Exact = story merging: walk through the groups, keep one entry per hit record of the
countries that can still be hit, merge equal records, and close countries with no group
left into the running total. Neglected probability <= DELTA, ten times below the harness
floor. "Breaks" = more than `budget` seconds (60 = harness limit) or MAX_STATES entries.
MC time = paths for the harness tolerance on every target, and for a 1-in-a-million loss.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import poisson

from analysis.model.model_a import (
    SUBLIMIT_USD,
    TERM_YEARS,
    Q,
    Rain,
    average_portfolio,
    contract_rates,
    loss_targets_of,
    target_names,
)
from analysis.model.overlap import family, mc, windows
from quantum.portfolio import Portfolio, rain_of

DELTA = 1e-5
MAX_STATES = 300_000
RARE_P = 1e-6  # the "rare loss" for the MC time: rarer than anything the harness scores


# --------------------------------------------------------------- layout
def groups(layout: str, n: int, w: int, seed: int = 0) -> np.ndarray:
    """0/1 matrix A[group, country]. "mixed" scrambles the ring groups with swaps that keep
    every group size w and every country in w groups (a 2x2 swap keeps row and column sums)."""
    A = windows(n, w)
    if layout == "mixed" and 1 < w < n:
        rng = np.random.default_rng(seed)
        for _ in range(50 * n * w):
            (a, b), (c, d) = rng.integers(0, n, 2), rng.integers(0, n, 2)
            if A[a, c] and A[b, d] and not A[a, d] and not A[b, c]:
                A[a, c] = A[b, d] = 0
                A[a, d] = A[b, c] = 1
    return A


def group_portfolio(
    terms: dict, n: int, size: int, shared: float, freq: float = 1.0, layout: str = "mixed", seed: int = 0,
    t_fraction: float = 0.3, rain: bool = True,
) -> Portfolio:
    """n average countries in groups of `size`; the groups carry a share `shared` of every
    country's earthquake rate, freq multiplies the rates. T = t_fraction x all quake sub-limits."""
    pf = replace(average_portfolio(terms, n, rain), eq_freq=freq, threshold=t_fraction * n * SUBLIMIT_USD)
    A = groups(layout, n, size, seed)
    rate = shared * pf.rates()[1][0] / (A.sum(axis=0)[0] if len(A) else 1)  # each country is in the same number of groups
    return replace(pf, groups=tuple((tuple(np.flatnonzero(a)), rate) for a in A))


def order_groups(A: np.ndarray, starts: int = 6) -> list[int]:
    """Group order that keeps few countries open at once (greedy, best of a few starts).
    "Open" = already hit by a processed group and still in a later one."""
    K = len(A)
    best, best_seq = None, None
    for first in range(min(K, starts)):
        seq, left, worst = [first], set(range(K)) - {first}, 0
        while left:
            def n_open(k: int) -> int:
                """Countries left open if group k is processed next."""
                rest = [x for x in left if x != k]
                return int((A[seq + [k]].any(axis=0) & A[rest].any(axis=0)).sum()) if rest else 0
            k = min(sorted(left), key=n_open)
            worst = max(worst, n_open(k))
            seq.append(k)
            left.discard(k)
        if best is None or worst < best:
            best, best_seq = worst, seq
    return best_seq


# ------------------------------------------------------------ exact solver
class TooHard(Exception):
    """The exact solver ran over its time or state budget."""


def merge_rows(H: np.ndarray, P: np.ndarray, hash_vec: np.ndarray) -> tuple[np.ndarray, csr_matrix]:
    """Merge entries with the same hit record H, summing their rows of P.
    H @ hash_vec is a random 64-bit hash of each record (unique() on one int is much faster
    than on rows); the sparse matrix M adds every entry into its merged row."""
    _, first, inv = np.unique(H @ hash_vec, return_index=True, return_inverse=True)
    M = csr_matrix((np.ones(len(H)), (inv.ravel(), np.arange(len(H)))), shape=(len(first), len(H)))
    return H[first], M @ P


def merged_exact(A: np.ndarray, mu: float, G: np.ndarray, budget: float) -> tuple[np.ndarray, int]:
    """Distribution of the portfolio loss in quarters (index 0..n*Q), and the largest number
    of entries kept. Raises TooHard."""
    t0 = time.perf_counter()
    A = A[order_groups(A)]
    K, n = A.shape
    L = n * Q + 1
    hash_vec = np.random.default_rng(12345).integers(1, 2**62, n, dtype=np.int64) | 1
    pj = np.r_[poisson.pmf(np.arange(Q), mu), poisson.sf(Q - 1, mu)]  # 4+ shocks = cap
    H = np.zeros((1, n), dtype=np.int64)  # hits so far of every open country, at most 4
    P = np.zeros((1, L))  # P[entry, total loss of the closed countries]
    P[0, 0] = 1.0
    closed = np.zeros(n, dtype=bool)
    peak = 1
    for k in range(K):
        # this group has 0, 1, 2, 3 or 4+ shocks: every entry branches 5 ways
        if len(H) * (Q + 1) > 8 * MAX_STATES:
            raise TooHard
        prob = P.sum(axis=1)
        Hj = np.concatenate([np.minimum(H + j * A[k], Q) for j in range(Q + 1)])
        src = np.tile(np.arange(len(H)), Q + 1)  # parent entry of each branch
        wj = np.repeat(pj, len(H))
        # drop the least likely branches, at most DELTA / K per group
        pr = wj * prob[src]
        o = np.argsort(pr)
        keep = np.ones(len(pr), dtype=bool)
        keep[o[np.cumsum(pr[o]) <= DELTA / K]] = False
        Hj, src, wj = Hj[keep], src[keep], wj[keep]
        _, first, inv = np.unique(Hj @ hash_vec, return_index=True, return_inverse=True)
        if len(first) > MAX_STATES:
            raise TooHard
        M = csr_matrix((wj, (inv.ravel(), src)), shape=(len(first), len(H)))
        H, P = Hj[first], M @ P
        # countries with no group left: convolve their payout into the closed total
        future = A[k + 1 :].any(axis=0) if k + 1 < K else np.zeros(n, dtype=bool)
        for c in np.flatnonzero(~future & ~closed):
            new = np.zeros_like(P)
            g = G[H[:, c]]
            for j in range(Q + 1):
                new[:, j:] += g[:, j, None] * P[:, : L - j]
            H[:, c] = 0  # forget its record, so more entries merge
            closed[c] = True
            H, P = merge_rows(H, new, hash_vec)
        peak = max(peak, len(H))
        if time.perf_counter() - t0 > budget:
            raise TooHard
    return P.sum(axis=0), peak


def loss_targets(dist: np.ndarray, n: int, rain: Rain | None = None) -> np.ndarray:
    """Expected loss, P(loss > T) and stop-loss for each T, from the distribution of total
    earthquake quarters (rain added exactly, see model_a.loss_targets_of)."""
    return np.array(loss_targets_of(dist, n, rain), dtype=float)


# ---------------------------------------------------------------- MC cost
def mc_time(
    A: np.ndarray, mu: float, q: np.ndarray, own: np.ndarray, years: float, paths: int, seed: int,
    rain: Rain | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """MC estimates and standard errors, seconds to reach the harness tolerance on every
    target, seconds for a 1-in-a-million loss at 5%, and the harness floors."""
    n, names = A.shape[1], target_names()
    t0 = time.perf_counter()
    est, se = mc(A, mu, q, own, years, paths, np.random.default_rng(seed), rain)
    per_path = (time.perf_counter() - t0) / paths
    # harness tolerance per target: relative, but never below an absolute floor
    usd = np.array([x.startswith(("exp", "stop")) for x in names])
    rel = np.array([0.01 if x == "expected_loss_usd" else 0.10 if x == "all_exhausted" else 0.05 for x in names])
    floor = np.where(usd, 1e-5, 1e-4) * np.where(usd, SUBLIMIT_USD * n, 1.0)
    floor[0] *= 10  # expected loss: 1e-4 of principal
    floor[names.index("all_exhausted")] = 1e-6
    need = ((se * np.sqrt(paths)) / np.maximum(rel * est, floor)) ** 2  # paths needed per target
    return est, se, per_path * need.max(), per_path * (1 - RARE_P) / (RARE_P * 0.05**2), floor


# ---------------------------------------------------------------- run
def run(
    data_dir: Path, out: Path, ns: list[int] = (20, 40), ws: list[int] = (2, 3, 5, 10),
    fs: list[float] = (1, 3, 10), share: float = 0.5, budget: float = 60.0, paths: int = 200_000,
    seed: int = 0, with_rain: bool = True,
) -> list[dict]:
    """Map exact and MC cost over layout x n x f x w; write limits.json. Rain: the brief's
    model for every country (added exactly to the earthquake solver's loss distribution)."""
    out.mkdir(parents=True, exist_ok=True)
    years, names = TERM_YEARS, target_names()
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    base = contract_rates(terms, ["average"])[0]
    pick = [names.index(x) for x in names if x.startswith(("expected", "exceed", "stop"))]

    rows = []
    for layout in ("neighbours", "mixed"):
        for n in ns:
            rain = rain_of(average_portfolio(terms, n)) if with_rain else None
            print(f"\n{layout}, n = {n}, s = {share}, {'earthquake + rain' if with_rain else 'earthquake only'}")
            print(f"{'f':>4} {'pay/yr':>7} {'w':>3} {'entries':>8} {'exact s':>8} {'P(loss>50%)':>12} {'MC s':>7} {'MC rare s':>9} {'|z|':>5}", flush=True)
            for f in fs:
                r = base * f
                for w in ws:
                    _, mu, q, own, G = family(n, w, share, r, years)
                    A = groups(layout, n, w, seed)
                    t0 = time.perf_counter()
                    try:
                        dist, peak = merged_exact(A, mu, G, budget)
                        sec, ex = time.perf_counter() - t0, loss_targets(dist, n, rain)
                    except TooHard:
                        dist, peak, sec, ex = None, None, None, None
                    est, se, t_mc, t_rare, floor = mc_time(A, mu, q, own, years, paths, seed + 1, rain)
                    z = None
                    if ex is not None:  # check exact against MC on targets above the harness floor
                        ok = (ex >= floor[pick]) & (se[pick] > 0)
                        z = float(np.abs((est[pick] - ex)[ok] / se[pick][ok]).max())
                    p50 = ex[2] if ex is not None else est[names.index("exceed_50%")]
                    print(f"{f:>4g} {1 - np.exp(-r.sum()):>7.0%} {w:>3} "
                          + (f"{peak:>8,} {sec:>8.2f}" if ex is not None else f"{'-':>8} {'BREAKS':>8}")
                          + f" {f'{p50:.2g}' if p50 >= 10 * DELTA else '<1e-4':>12} {t_mc:>7.2f} {t_rare:>9.0f} " + (f"{z:>5.1f}" if z is not None else f"{'-':>5}"), flush=True)
                    rows.append(dict(layout=layout, n=n, f=f, w=w, s=share, entries=peak, exact_seconds=sec,
                                     p_exceed_50=float(p50), mc_seconds=float(t_mc), mc_rare_seconds=float(t_rare), z=z))
    (out / "limits.json").write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {out}/limits.json")
    return rows
