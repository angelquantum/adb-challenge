"""Where does each classical method break? Same contracts as overlap.py, more settings.

Settings: w (countries per shared shock), f (payment frequency: f times ADB's paying rates,
payout sizes unchanged, so f raises each country's own risk) and layout ("neighbours":
groups of w neighbours on a ring; "mixed": irregular groups of w, as quakes group countries
by fault and floods by river). Each country is in w groups in both layouts.

Map (run): exact = the faster of two solvers: the compiled listing of quantum/rb_iqae (every
way the shared shocks land, merged by hit vector, then by pattern: fast with few shocks) and
story merging (merged_exact: fast on narrow country-shock graphs). "Breaks" = both take more
than `budget` seconds (60 = the harness deadline); their state caps (rb_iqae.MAX_STATES,
MAX_STATES here) are memory guards. Each cell also gets the treewidth of its country-shock graph and the cost of a
standard exact method, 5^treewidth; a brute-force cross-check on small portfolios is written to
limits_check.json. Story merging (merged_exact: walk through the groups, keep one entry per hit
record of the open countries, merge equal records) stays for run_border. Neglected probability
<= DELTA, ten times below the harness floor.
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
def border(ok, ns: list[int], f_lo: float = 0.05, f_hi: float = 30.0, steps: int = 6) -> list[tuple[int, float]]:
    """For each n: the largest payment frequency f with ok(n, f) (the exact solver finishes),
    by bisection on log f (steps tries per n). The border falls with n, so each n starts below
    the last."""
    out, hi = [], f_hi
    for n in ns:
        lo, top = np.log(f_lo), np.log(hi)
        if ok(n, hi):
            out.append((n, hi))
            continue
        if not ok(n, f_lo):
            out.append((n, 0.0))
            hi = f_lo
            continue
        for _ in range(steps):
            mid = 0.5 * (lo + top)
            lo, top = (mid, top) if ok(n, np.exp(mid)) else (lo, mid)
        out.append((n, float(np.exp(lo))))
        hi = float(np.exp(top))
        print(f"  n = {n}: exact finishes up to f = {np.exp(lo):.3g}", flush=True)
    return out


def finishes(A: np.ndarray, mu: float, G: np.ndarray, budget: float) -> bool:
    """Does the story-merging solver finish within the budget?"""
    try:
        merged_exact(A, mu, G, budget)
        return True
    except (TooHard, MemoryError):
        return False


def run_border(
    data_dir: Path, out: Path, ns: list[int] = (5, 10, 15, 20, 30, 40, 50, 60), ws: list[int] = (5, 3),
    share: float = 0.5, budget: float = 60.0, seed: int = 0, solvers: tuple[str, ...] = ("merge", "list"),
) -> dict:
    """Where exact breaks, as a function of portfolio size, for irregular groups of w; update
    limits_border.json (method-map figure): border{w} for story merging (merged_exact),
    list{w} for listing every landing with rain on (quantum/rb_iqae exact_by_listing).
    Breaks = over `budget` seconds, the solver's state cap, or out of memory. Slow."""
    from analysis.compare import all_cases as ac  # both import this module
    from quantum.rb_iqae.rb_iqae import exact_by_listing, portfolio

    out.mkdir(parents=True, exist_ok=True)
    path = out / "limits_border.json"
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    base = contract_rates(terms, ["average"])[0]
    countries = np.load(data_dir / "seismic.npz")["countries"].tolist()
    ca = contract_rates(terms, countries).sum(axis=1)  # the five countries' paying rates per year
    result = json.loads(path.read_text()) if path.exists() else {}
    result.update(rate=float(base.sum()), ca=float(100 * np.mean(-np.expm1(-ca))))

    def merge_ok(n: int, f: float, w: int) -> bool:
        _, mu, _, _, G = family(n, w, share, base * f, TERM_YEARS)
        return finishes(groups("mixed", n, w, seed), mu, G, budget)

    def list_ok(n: int, f: float, w: int) -> bool:
        A, mu, _, _, G = portfolio(terms, n, f, w, share, seed)
        rain = rain_of(average_portfolio(terms, n))
        try:
            exact_by_listing(A, mu, G, ac.forty_targets(n, ac.LEVELS, rain[2]), rain, budget)
            return True
        except (TooHard, MemoryError):
            return False

    for name, ok in (("merge", merge_ok), ("list", list_ok)):
        if name not in solvers:
            continue
        for w in ws:
            print(f"border ({name}), irregular groups of {w}, s = {share}, {budget:g} s per try", flush=True)
            key = f"border{w}" if name == "merge" else f"list{w}"
            result[key] = border(lambda n, f, w=w, ok=ok: ok(n, f, w), [n for n in ns if n > w])
            path.write_text(json.dumps(result, indent=2))
    print(f"wrote {path}")
    return result


# ---------------------------------------------------------------- treewidth
def treewidth(A: np.ndarray) -> int:
    """Upper bound on the treewidth of the country-shock graph, moralised: one node per shock
    group (its count, 5 values: 0..4+), an edge where two groups share a country (a country's
    payout depends on all its groups together). networkx min-fill-in heuristic. A standard
    exact method (variable elimination, junction tree) costs about 5^treewidth."""
    import networkx as nx
    from networkx.algorithms.approximation import treewidth_min_fill_in

    share = (A @ A.T) > 0
    g = nx.Graph()
    g.add_nodes_from(range(len(A)))
    g.add_edges_from((i, j) for i, j in zip(*np.nonzero(np.triu(share, 1))))
    return int(treewidth_min_fill_in(g)[0])


def brute_force(A: np.ndarray, mu: float, G: np.ndarray, targets: dict, rain: Rain | None) -> np.ndarray:
    """Every target by plain enumeration of every group's shock count (0, 1, 2, 3, 4+: a
    country hit 4 times is capped, so 4+ is exact). 5^K rows: small portfolios only."""
    from analysis.compare import all_cases as ac

    K = len(A)
    pj = np.r_[poisson.pmf(np.arange(Q), mu), poisson.sf(Q - 1, mu)]
    total = np.zeros(len(targets))
    for start in range(0, (Q + 1) ** K, 50_000):
        idx = np.arange(start, min(start + 50_000, (Q + 1) ** K))
        counts = (idx[:, None] // (Q + 1) ** np.arange(K)) % (Q + 1)
        hits = np.minimum(counts @ A, Q)
        total += pj[counts].prod(axis=1) @ ac.moments(hits, G, targets, rain)[0]
    return total


def cross_check(terms: dict, cells=(("neighbours", 8, 2), ("mixed", 8, 2), ("neighbours", 8, 3), ("mixed", 7, 3)),
                f: float = 3.0, share: float = 0.5, seed: int = 0) -> list[dict]:
    """The listing solver against brute force on small portfolios (rain on): largest
    difference per cell, which must stay below the listing's neglected probability DELTA."""
    from analysis.compare import all_cases as ac
    from quantum.rb_iqae.rb_iqae import exact_by_listing

    rows = []
    for layout, n, w in cells:
        _, mu, _, _, G = family(n, w, share, contract_rates(terms, ["average"])[0] * f, TERM_YEARS)
        A, rain = groups(layout, n, w, seed), rain_of(average_portfolio(terms, n))
        tg = {"loss": ac.target("loss", None, n, rain[2]), "tail": ac.target("tail", 0.5 * n * Q, n, rain[2]),
              "stop": ac.target("stop", 0.5 * n * Q, n, rain[2])}
        scale = np.array([t[2] or 1.0 for t in tg.values()])
        listed = exact_by_listing(A, mu, G, tg, rain, budget=np.inf)[0] / scale
        brute = brute_force(A, mu, G, tg, rain) / scale
        diff = float(np.abs(listed - brute).max())
        print(f"  cross-check {layout}, n = {n}, w = {w}: listing - brute force = {diff:.1e} (DELTA = {DELTA:g})"
              f" -> {'pass' if diff <= DELTA else 'FAIL'}", flush=True)
        rows.append(dict(layout=layout, n=n, w=w, f=f, listing=listed.tolist(), brute=brute.tolist(), max_diff=diff))
    return rows


def run(
    data_dir: Path, out: Path, ns: list[int] = (20, 40), ws: list[int] = (2, 3, 5, 10),
    fs: list[float] = (1, 3, 10), share: float = 0.5, budget: float = 60.0, paths: int = 200_000,
    seed: int = 0, with_rain: bool = True, part: str = "map",
) -> list[dict] | dict:
    """Map exact and MC cost over layout x n x f x w; write limits.json. Rain: the brief's
    model for every country (added exactly to the earthquake solver's loss distribution).
    part="border": run_border instead (where exact breaks against portfolio size; slow)."""
    if part == "border":
        return run_border(data_dir, out, budget=budget, seed=seed)
    out.mkdir(parents=True, exist_ok=True)
    years, names = TERM_YEARS, target_names()
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    base = contract_rates(terms, ["average"])[0]

    from analysis.compare import all_cases as ac  # both import this module
    from quantum.rb_iqae.rb_iqae import exact_by_listing

    rows = []
    for layout in ("neighbours", "mixed"):
        for n in ns:
            rain = rain_of(average_portfolio(terms, n)) if with_rain else None
            lim = 0.0 if rain is None else rain[2]
            tg = {"loss": ac.target("loss", None, n, lim), "tail": ac.target("tail", 0.5 * n * Q, n, lim)}
            print(f"\n{layout}, n = {n}, s = {share}, {'earthquake + rain' if with_rain else 'earthquake only'}; exact = compiled listing")
            print(f"{'f':>4} {'pay/yr':>7} {'w':>3} {'tw':>3} {'5^tw':>8} {'exact s':>8} {'P(loss>50%)':>12} {'MC s':>7} {'MC rare s':>9} {'|z|':>5}", flush=True)
            for f in fs:
                r = base * f
                for w in ws:
                    _, mu, q, own, G = family(n, w, share, r, years)
                    A = groups(layout, n, w, seed)
                    tw = treewidth(A)
                    t0 = time.perf_counter()
                    try:  # breaks = past the 60 s harness deadline (or the listing's memory guard)
                        ex = exact_by_listing(A, mu, G, tg, rain, budget)[0]
                        t_list = time.perf_counter() - t0
                    except (TooHard, MemoryError):
                        t_list, ex = None, None
                    t0 = time.perf_counter()
                    try:  # story merging: fast on narrow graphs (small treewidth), where listing has too many cases
                        dist, entries = merged_exact(A, mu, G, budget)
                        t_merge = time.perf_counter() - t0
                        if ex is None:
                            ex = loss_targets(dist, n, rain)[[0, 2]]  # expected loss, P(loss > 50%)
                    except (TooHard, MemoryError):
                        t_merge, entries = None, None
                    done = [(t, nm) for t, nm in ((t_list, "listing"), (t_merge, "merging")) if t is not None]
                    sec, solver = min(done) if done else (None, None)
                    est, se, t_mc, t_rare, floor = mc_time(A, mu, q, own, years, paths, seed + 1, rain)
                    z, i50 = None, names.index("exceed_50%")
                    if ex is not None:  # check exact against MC: expected loss and P(loss > 50%)
                        ok = (ex >= floor[[0, i50]]) & (se[[0, i50]] > 0)
                        z = float(np.abs((est[[0, i50]] - ex)[ok] / se[[0, i50]][ok]).max()) if ok.any() else None
                    p50 = ex[1] if ex is not None else est[i50]
                    print(f"{f:>4g} {1 - np.exp(-r.sum()):>7.0%} {w:>3} {tw:>3} {5.0**tw:>8.1e} "
                          + (f"{sec:>8.2f}" if ex is not None else f"{'BREAKS':>8}")
                          + f" {f'{p50:.2g}' if p50 >= 10 * DELTA else '<1e-4':>12} {t_mc:>7.2f} {t_rare:>9.0f} " + (f"{z:>5.1f}" if z is not None else f"{'-':>5}"), flush=True)
                    rows.append(dict(layout=layout, n=n, f=f, w=w, s=share, solver=solver, exact_seconds=sec, list_seconds=t_list,
                                     merge_seconds=t_merge, entries=entries, treewidth=tw,
                                     ve_cost=5.0**tw, p_exceed_50=float(p50), mc_seconds=float(t_mc), mc_rare_seconds=float(t_rare), z=z))
    check = cross_check(terms, share=share, seed=seed)
    (out / "limits.json").write_text(json.dumps(rows, indent=2))
    (out / "limits_check.json").write_text(json.dumps(check, indent=2))
    print(f"\nwrote {out}/limits.json and limits_check.json")
    return rows
