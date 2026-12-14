"""Quantum against Monte Carlo where the exact solver breaks and losses are rare.

Portfolio: n countries in irregular groups of w at ADB payment frequency (see limits.py).
Target: P(portfolio loss > T) at 5% relative error, for rarer and rarer T; earthquakes and
the brief's rain unless with_rain=False.
  plain MC  simulate every shock and payout
  smart MC  stratify by the number of shared shocks, draw only where they land, finish
            exactly (given the landing spots the countries are independent)
  IQAE      ideal (noiseless) statistics; time = T gates (quantum.resources.t_count) / T-gate rate
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import poisson

from analysis.compare.all_cases import UNIT, loss_values, moments, target
from analysis.model import limits
from analysis.model.model_a import TERM_YEARS, Q, Rain, average_portfolio, contract_rates, sample_rain
from analysis.model.overlap import family, max_shocks
from quantum.portfolio import rain_of
from quantum.resources import t_count
from quantum.stratified.iqae import ideal, one_case

REL = 0.05  # relative error wanted
T_RATES = (1e6, 1e8)  # logical T gates per second


def smart_mc(
    A: np.ndarray, mu: float, G: np.ndarray, t: float, rng: np.random.Generator, rel: float = REL,
    pilot: int = 300, batch: int = 2000, max_samples: int = 2_000_000, rain: Rain | None = None,
) -> tuple[float, float, int]:
    """P(L > T) = sum_S P(S shared shocks) * E[exact tail | where S shocks land]; t in quarters.
    Returns estimate, standard error and samples used."""
    K, n = A.shape
    top = max_shocks(K, mu)
    w = poisson.pmf(np.arange(top + 1), K * mu)  # total shocks over all groups is Poisson(K mu)
    N, m1, m2 = np.zeros(top + 1), np.zeros(top + 1), np.zeros(top + 1)  # count, sum, sum of squares
    tail = {"tail": target("tail", t, n)}

    def draw(S: int, count: int) -> None:
        """count samples of where S shocks land (each picks a group uniformly)."""
        hits = np.zeros((count, n), dtype=np.int64)
        for _ in range(S):
            hits += A[rng.integers(0, K, count)]
        g = moments(np.minimum(hits, Q), G, tail, rain)[0][:, 0]
        N[S] += count
        m1[S] += g.sum()
        m2[S] += (g**2).sum()

    draw(0, 1)  # no shocks: one landing, exact
    for S in range(1, top + 1):
        draw(S, pilot)
    while True:
        mean = m1 / N
        var = np.maximum(m2 / N - mean**2, 0)
        est = w @ mean
        se = np.sqrt((w**2 * var / N).sum())
        if se <= rel * est or N.sum() >= max_samples:
            return est, se, int(N.sum())
        share = w * np.sqrt(var)  # Neyman allocation: samples in proportion to weight x spread
        for S in np.flatnonzero(share > 0):
            k = int(np.ceil(batch * share[S] / share.sum()))
            draw(S, k)


def plain_mc_speed(
    A: np.ndarray, mu: float, q: np.ndarray, own: np.ndarray, years: float, rng: np.random.Generator,
    paths: int = 200_000, rain: Rain | None = None,
) -> float:
    """Seconds per plain-MC path, counting only the total loss."""
    n, jq = A.shape[1], np.arange(Q + 1)
    t0 = time.perf_counter()
    m = rng.poisson(mu, size=(paths, len(A))) @ A
    x = rng.multinomial(m, q) @ jq + rng.poisson(own * years, size=(paths, n, Q + 1)) @ jq
    loss = np.minimum(x, Q).sum(axis=1)
    if rain is not None:
        loss = loss + rain[2] / UNIT * sample_rain(rain, paths, n, rng).sum(axis=1)
    return (time.perf_counter() - t0) / paths


def iqae(p: float, eps_rel: float, rng: np.random.Generator) -> tuple[float, int, int]:
    """IQAE on ideal statistics until the interval half-width is eps_rel * estimate.
    Returns estimate, calls of A or A-dagger, largest Grover power."""
    r = one_case(ideal(p))
    while r.half > eps_rel * r.mid:
        r.step(rng)
    return r.mid, r.calls, r.k


def iqae_cost(p: float, rng: np.random.Generator, runs: int = 60) -> tuple[float, int, float]:
    """Average calls and largest power for a relative RMSE of REL: tighten the interval
    target until the measured RMSE is good enough. Also returns that RMSE."""
    for eps in (0.4, 0.3, 0.2, 0.15, 0.1, 0.075, 0.05):
        out = np.array([iqae(p, eps, rng) for _ in range(runs)])
        rmse = np.sqrt(np.mean((out[:, 0] / p - 1) ** 2))
        if rmse <= REL:
            break
    return out[:, 1].mean(), out[:, 2].max(), rmse


def run(
    data_dir: Path, out: Path, n: int = 40, w: int = 5, f: float = 1.0, share: float = 0.5,
    fractions: list[float] = (0.2, 0.3, 0.4, 0.5, 0.6), seed: int = 0, with_rain: bool = True,
) -> list[dict]:
    """Check smart MC against exact on 14 countries, then time plain MC, smart MC and IQAE
    on n countries for each threshold fraction; write corner.json."""
    out.mkdir(parents=True, exist_ok=True)
    years = TERM_YEARS
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    r = contract_rates(terms, ["average"])[0] * f
    rain_for = lambda k: rain_of(average_portfolio(terms, k)) if with_rain else None  # one entry per country

    # smart MC against the exact solver on a smaller portfolio, 10 repeats
    nc = 14
    _, mu, q, own, G = family(nc, w, share, r, years)
    A, rain = limits.groups("mixed", nc, w, seed), rain_for(nc)
    saved = limits.DELTA, limits.MAX_STATES
    try:  # a tighter exact solver for this check only; later steps get the defaults back
        limits.DELTA, limits.MAX_STATES = 1e-10, 1_000_000
        dist, _ = limits.merged_exact(A, mu, G, 600)
    finally:
        limits.DELTA, limits.MAX_STATES = saved
    print(f"check: smart MC against exact, n = {nc}, 10 repeats each")
    for frac in (0.3, 0.5, 0.6):
        t = frac * nc * Q
        p = dist @ loss_values(target("tail", t, nc), len(dist), nc, rain)[0]
        e = np.array([smart_mc(A, mu, G, t, np.random.default_rng(100 + i), rain=rain)[0] for i in range(10)])
        print(f"  T = {frac:.0%}: exact {p:.3e}, smart MC mean {e.mean():.3e}, relative RMSE {np.sqrt(np.mean((e / p - 1) ** 2)):.1%}")

    _, mu, q, own, G = family(n, w, share, r, years)
    A, rain = limits.groups("mixed", n, w, seed), rain_for(n)
    K = len(A)
    per_path = plain_mc_speed(A, mu, q, own, years, np.random.default_rng(seed), rain=rain)
    print(f"\nn = {n}, groups of {w}, f = {f:g}, s = {share}; {REL:.0%} relative error; seconds")
    print(f"{'T':>5} {'P(L>T)':>9} {'plain MC':>9} {'smart MC':>9} {'samples':>8} {'IQAE calls':>10} {'kmax':>7} {'T per A':>8} "
          + " ".join(f"{'IQAE@' + f'{x / 1e6:g}MHz':>12}" for x in T_RATES), flush=True)
    rows = []
    for i, frac in enumerate(fractions):
        rng = np.random.default_rng(seed + 10 + i)
        t0 = time.perf_counter()
        p, se, N = smart_mc(A, mu, G, frac * n * Q, rng, rain=rain)
        t_smart = time.perf_counter() - t0
        calls, kmax, rmse = iqae_cost(p, rng)
        tc, rot, tof, qubits = t_count(n, w, K, kmax, rain=rain is not None)
        t_plain = per_path * (1 - p) / (p * REL**2)  # paths for 5% error on a Bernoulli(p)
        t_q = [calls * tc / x for x in T_RATES]
        print(f"{frac:>5.0%} {p:>9.2e} {t_plain:>9.3g} {t_smart:>9.2f} {N:>8,} {calls:>10.3g} {kmax:>7.0f} {tc:>8.3g} "
              + " ".join(f"{x:>12.3g}" for x in t_q), flush=True)
        rows.append(dict(T=frac, p=p, se=se, plain_mc_s=t_plain, smart_mc_s=t_smart, samples=N, iqae_calls=calls,
                         kmax=kmax, iqae_rmse=rmse, t_per_A=tc, rotations=rot, toffoli=tof, qubits=qubits,
                         iqae_s={f"{x:g}": v for x, v in zip(T_RATES, t_q)}))
    print(f"  circuit A: {qubits} logical qubits, {rot:,} rotations, {tof:,} Toffoli; plain MC {per_path * 1e6:.1f} us per path")
    print("  queries alone, plain MC paths / IQAE calls: "
          + ", ".join(f"{(1 - x['p']) / (x['p'] * REL**2) / x['iqae_calls']:.3g}x" for x in rows))
    (out / "corner.json").write_text(json.dumps(rows, indent=2, default=float))
    print(f"wrote {out}/corner.json")
    return rows
