"""The overlap family: Model A's contracts with synthetic shared shocks.

n identical countries on a ring. A shared shock hits a window of w neighbours and pays in
each of them with its own payout size. w = 1 is independent, w = 2 is neighbouring pairs
(like the real data), w = n is one common shock. s is the share of each country's paying
earthquakes that are shared; each country's own risk stays at the average ADB rates for
every (n, w, s). A ring, not a line: on a line the end countries sit in fewer windows.

The exact solver lists every way to place up to S shocks with P(more than S) <= DELTA.
That stays cheap because a country has only ~0.12 paying earthquakes per term, so a term
holds about n * 0.12 shared shocks whatever the overlap.
"""

from __future__ import annotations

import itertools
import json
import time
from collections.abc import Iterator
from math import comb, lgamma
from pathlib import Path

import numpy as np
from scipy.stats import poisson

from analysis.model.model_a import (
    SUBLIMIT_USD,
    TERM_YEARS,
    Q,
    Rain,
    average_portfolio,
    cap_conv,
    contract_rates,
    powers,
    sample_rain,
    stream_pmf,
    target_names,
    targets_given_pmf,
    targets_of_paths,
)
from quantum.portfolio import Portfolio, rain_of

DELTA = 1e-6  # neglected probability; the harness floor for probabilities is 1e-4
CHUNK = 20_000  # placements per batch, to bound memory
LOG_FACT = np.array([lgamma(i + 1) for i in range(60)])  # log(i!) for the Poisson weights


# ---------------------------------------------------------------- model
def windows(n: int, w: int) -> np.ndarray:
    """Footprints as a 0/1 matrix A[window, country], one row per distinct window."""
    if w <= 1:
        return np.zeros((0, n), dtype=np.int64)
    if w >= n:
        return np.ones((1, n), dtype=np.int64)
    A = np.zeros((n, n), dtype=np.int64)
    for k in range(n):
        A[k, (k + np.arange(w)) % n] = 1  # % n wraps around the ring
    return A


def family(
    n: int, w: int, s: float, r: np.ndarray, years: float
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Windows A, mean shocks per window per term mu, payout pmf of one shock q, own-stream
    rates own, and G[m] = payout pmf of a country hit by m shared shocks plus its own stream.
    Four shocks already reach the cap, so m = 0..4 is enough."""
    A = windows(n, w)
    lam = r.sum()
    if len(A) == 0:
        s = 0.0
    cover = A.sum(axis=0)[0] if len(A) else 1  # windows per country
    mu = s * lam * years / cover
    q = np.r_[0.0, r / lam]
    own = np.r_[0.0, (1 - s) * r][None, :]
    G = cap_conv(stream_pmf(own, years), powers(q[None, :], Q))[:, 0, :]
    return A, mu, q, own[0], G


def as_family(pf: Portfolio) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """(A, mu, q, own, G) as family() gives them, for a Portfolio of identical countries whose
    shared sources have one rate and the default sizes. ValueError for any other Portfolio."""
    lam = pf.rates()[0]
    A, rate, size, own = pf.quake_sources()
    w = lam[0] / lam[0].sum()
    if not (len(rate) and np.allclose(lam, lam[0]) and np.allclose(rate, rate[0])
            and np.allclose(size[A > 0], w) and np.allclose(own, own[0])):
        raise ValueError("not a group family: countries, source rates or sizes differ")
    q, own0 = np.r_[0.0, w], np.r_[0.0, own[0]]
    G = cap_conv(stream_pmf(own0[None, :], pf.years), powers(q[None, :], Q))[:, 0, :]
    return A, rate[0] * pf.years, q, own0, G


# ------------------------------------------------------------ exact solver
def shocks_needed(mu_total: float, delta: float = DELTA) -> int:
    """Smallest S with P(more than S shocks) <= delta."""
    return int(poisson.isf(delta, mu_total)) if mu_total > 0 else 0


def placements(K: int, S: int) -> Iterator[np.ndarray]:
    """Batches of count vectors: every way to place 0..S shocks on K windows.
    combinations_with_replacement gives each multiset of windows once."""
    buf = []
    for total in range(S + 1):
        for pick in itertools.combinations_with_replacement(range(K), total):
            buf.append(np.bincount(pick, minlength=K) if total else np.zeros(K, dtype=np.int64))
            if len(buf) == CHUNK:
                yield np.array(buf)
                buf = []
    if buf:
        yield np.array(buf)


def exact(A: np.ndarray, mu: float, G: np.ndarray, rain: Rain | None = None) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Sum over placements of Poisson weight x exact targets given the placement.
    Returns targets, the standard deviation of one conditional-MC sample, S, and the
    number of placements."""
    K, n = A.shape
    S = shocks_needed(K * mu)
    total, second = 0.0, 0.0
    for counts in placements(K, S):
        # independent Poisson counts per window, computed in logs
        w = np.exp(counts.sum(axis=1) * np.log(mu) - K * mu - LOG_FACT[counts].sum(axis=1))
        g = targets_given_pmf(G[np.minimum(counts @ A, Q)], rain)  # counts @ A = hits per country
        total, second = total + w @ g, second + w @ g**2
    sd = np.sqrt(np.maximum(second - total**2, 0))
    return total, sd, S, comb(K + S, S)


# ------------------------------------------------- shared by compare/ and engine
LIST_MAX = 1000  # list where S shocks land exactly when there are at most this many ways


def max_shocks(K: int, mu: float, tail: float = 1e-13) -> int:
    """Largest number of shared shocks worth considering: P(more) <= tail."""
    return int(poisson.isf(tail, K * mu)) + 1


def landings(
    A: np.ndarray, mu: float, S: int, rng: np.random.Generator, samples: int
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Where S shocks land: hits per country (capped), weight of each row, listed or not.
    Listed when there are at most LIST_MAX ways; otherwise `samples` uniform draws."""
    K, n = A.shape
    if comb(K + S - 1, S) <= LIST_MAX:  # ways to place S identical shocks on K groups
        picks = itertools.combinations_with_replacement(range(K), S)
        counts = np.array([np.bincount(p, minlength=K) if S else np.zeros(K, int) for p in picks])
        w = poisson.pmf(counts, mu).prod(axis=1)
        return np.minimum(counts @ A, Q), w / w.sum(), True
    hits = np.minimum(sum(A[rng.integers(0, K, samples)] for _ in range(S)), Q)
    return hits, np.full(samples, 1 / samples), False


def loss_pmf(hits: np.ndarray, G: np.ndarray) -> np.ndarray:
    """pmf of the portfolio loss in quarters for each row of country hits. Countries are
    independent given their hits, so their payout pmfs G[hits] are convolved one at a time."""
    total = np.ones((len(hits), 1))
    for c in range(hits.shape[1]):
        g = G[hits[:, c]]
        new = np.zeros((len(hits), total.shape[1] + Q))
        for j in range(Q + 1):
            new[:, j : j + total.shape[1]] += total * g[:, j, None]
        total = new
    return total


def independent(n: int, G0: np.ndarray, rain: Rain | None = None) -> np.ndarray:
    """Targets of n independent countries, each with payout pmf G0."""
    return targets_given_pmf(np.repeat(G0[None, :], n, axis=0), rain)


# ---------------------------------------------------------------- sampling
def cmc(
    A: np.ndarray, mu: float, G: np.ndarray, paths: int, rng: np.random.Generator, rain: Rain | None = None
) -> np.ndarray:
    """Conditional MC: sample shocks per window, finish exactly. Equal hit vectors are solved once."""
    counts = rng.poisson(mu, size=(paths, len(A)))
    cells, reps = np.unique(np.minimum(counts @ A, Q), axis=0, return_counts=True)
    g = np.concatenate([targets_given_pmf(G[cells[i : i + CHUNK]], rain) for i in range(0, len(cells), CHUNK)])
    return reps @ g / paths


def mc(
    A: np.ndarray, mu: float, q: np.ndarray, own: np.ndarray, years: float, paths: int,
    rng: np.random.Generator, rain: Rain | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Plain MC of every shock: mean and standard error of each target."""
    n, jq = A.shape[1], np.arange(Q + 1)
    m = rng.poisson(mu, size=(paths, len(A))) @ A  # shared shocks per country
    x = rng.multinomial(m, q) @ jq + rng.poisson(own * years, size=(paths, n, Q + 1)) @ jq
    r = sample_rain(rain, paths, n, rng) if rain is not None else None
    g = targets_of_paths(np.minimum(x, Q), r, rain[2] if rain is not None else 0.0)
    return g.mean(axis=0), g.std(axis=0, ddof=1) / np.sqrt(paths)


# ---------------------------------------------------------------- run
def run(
    data_dir: Path, out: Path, ns: list[int] = (5, 10, 20), shares: list[float] = (0.05, 0.5),
    paths: int = 200_000, seed: int = 0, with_rain: bool = True,
) -> list[dict]:
    """Sweep n, share s and window w; check exact against MC and CMC; write overlap.json.
    Rain: the brief's model for every country, added exactly (model_a.loss_targets_of).
    Real events share 0.043 on average; ADB's KGZ-TJK pair shares 0.075."""
    out.mkdir(parents=True, exist_ok=True)
    years = TERM_YEARS
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    r = contract_rates(terms, ["average"])[0]
    nu = r.sum() * years
    names = target_names()
    show = [names.index(t) for t in ("two_plus_attached", "exceed_30%", "exceed_50%")]
    print(f"each country: {nu:.3f} paying earthquakes per {years}-year term, fixed for all w and s")

    rows = []
    for s in shares:
        for n in ns:
            rain = rain_of(average_portfolio(terms, n)) if with_rain else None
            ind = independent(n, family(n, 1, 0.0, r, years)[4][0], rain)
            print(f"\nn = {n}, shared fraction s = {s}")
            print(f"{'w':>3} {'shocks':>7} {'S':>2} {'placements':>10} {'seconds':>8} " + " ".join(f"{names[i]:>17}" for i in show)
                  + f" {'exp. loss gap':>13} {'|z| mc':>7} {'cmc':>5}")
            ws = [1, 2, 3, 5] if n == 5 else sorted({1, 2, 3, n // 4, n // 2, 3 * n // 4, n - 1, n} - {0})
            for w in ws:
                A, mu, q, own, G = family(n, w, s, r, years)
                t0 = time.perf_counter()
                if len(A):
                    ex, sd, S, N = exact(A, mu, G, rain)
                else:
                    ex, S, N = ind, 0, 1
                dt = time.perf_counter() - t0
                zs = []
                if len(A):
                    # only test targets above the harness floors (EVALUATION.md):
                    # smaller ones count as zero and are too rare to test by sampling
                    usd = np.array([x.startswith(("exp", "stop")) for x in names])
                    test = ex >= np.where(usd, 1e-5 * SUBLIMIT_USD * n, 1e-4)
                    est, se = mc(A, mu, q, own, years, paths, np.random.default_rng(seed), rain)
                    zs.append((np.abs(est - ex)[test] / se[test]).max())
                    est = cmc(A, mu, G, paths, np.random.default_rng(seed + 1), rain)
                    zs.append((np.abs(est - ex)[test] * np.sqrt(paths) / sd[test]).max())
                gap = ex[0] / ind[0] - 1  # expected loss must not depend on the overlap
                print(f"{w:>3} {len(A) * mu if len(A) else 0:>7.3f} {S:>2} {N:>10,} {dt:>8.2f} "
                      + " ".join(f"{ex[i]:>17.4g}" for i in show)
                      + f" {gap:>13.1e} " + (f"{zs[0]:>7.1f} {zs[1]:>5.1f}" if zs else f"{'-':>7} {'-':>5}"))
                rows.append(dict(n=n, s=s, w=w, mean_shared_shocks=float(len(A) * mu) if len(A) else 0.0, S=S,
                                 placements=N, exact_seconds=dt, max_z=zs, **dict(zip(names, ex.tolist()))))
    (out / "overlap.json").write_text(json.dumps(rows, indent=2, default=float))
    print(f"\nwrote {out}/overlap.json")
    return rows
