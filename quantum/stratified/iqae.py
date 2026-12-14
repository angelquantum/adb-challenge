"""Stratified IQAE: the adaptive version of quantum.iqae over many cases.

Stratified IQAE estimates p = fixed + sum_S w_S a_S: the part known exactly (fixed) plus,
for every number of shared shocks S, IQAE on a circuit that always loads exactly S shocks.
A rare loss needs many shocks; once S is fixed the loss is no longer rare, so a_S is large
and IQAE needs fewer queries. Each round goes to the case whose interval matters most per
query, until the combined interval is within +- the wanted accuracy.
Query = one call of A or A-dagger. ideal() gives noiseless statistics sin^2((2k+1) theta);
circuit_strata.py feeds probabilities from real (simulated) circuits instead.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from quantum.iqae import Iqae, from_prob

SHOTS = 100
ALPHA = 2e-4  # chance per round that an interval misses the truth: 95% over all rounds and cases


# ---------------------------------------------------------------- IQAE
def one_case(prob: Callable[[int], float], max_k: float = 10**9) -> Iqae:
    """A round-at-a-time IQAE (quantum.iqae) on prob(k), with this module's shots and alpha."""
    return Iqae(from_prob(prob), ALPHA, SHOTS, max_k=max_k)


def ideal(a: float) -> Callable[[int], float]:
    """prob(k) of a noiseless circuit with amplitude a: sin^2((2k+1) theta)."""
    theta = np.arcsin(np.sqrt(a))
    return lambda k: np.sin((2 * k + 1) * theta) ** 2


# ---------------------------------------------------------------- adaptive
def adaptive(
    weights: list[float], probs: list[Callable[[int], float]], fixed: float, rel: float,
    rng: np.random.Generator, max_k: int = 10**9,
) -> tuple[float, int, int, float]:
    """Estimate fixed + sum_i weights[i] * a_i. probs[i] = prob(k) of case i; fixed = the
    exactly known part. Returns estimate, queries, largest power, half-width."""
    runs = [one_case(p, max_k) for p in probs]
    w = np.asarray(weights)
    for _ in range(20000):
        est = fixed + sum(x * r.mid for x, r in zip(w, runs))
        half = np.sqrt(sum((x * r.half) ** 2 for x, r in zip(w, runs)))
        if half <= rel * est:
            break
        gain = [x * r.half / (2 * r.next_k() + 1) for x, r in zip(w, runs)]  # width per query
        # skip cases that are already far below the target
        live = [g if x * r.half > 0.1 * rel * est / np.sqrt(len(runs)) else 0.0 for g, x, r in zip(gain, w, runs)]
        runs[int(np.argmax(live if max(live) > 0 else gain))].step(rng)
    return est, sum(r.calls for r in runs), max(r.k for r in runs), half


def queries_for(
    weights: list[float], probs: list[Callable[[int], float]], fixed: float, truth: float, rel: float,
    seed: int, runs: int = 100, max_k: int = 10**9,
) -> tuple[float, int, float]:
    """Over `runs` repeats: average queries, largest power, share of results within rel of truth."""
    out = np.array([adaptive(weights, probs, fixed, rel, np.random.default_rng(seed + i), max_k)[:3] for i in range(runs)])
    return out[:, 1].mean(), int(out[:, 2].max()), np.mean(np.abs(out[:, 0] / truth - 1) <= rel)
