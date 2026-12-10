"""Iterative QAE (IQAE), one round at a time, and the adaptive stratified version.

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
from scipy.stats import beta

SHOTS = 100
ALPHA = 2e-4  # chance per round that an interval misses the truth: 95% over all rounds and cases


# ---------------------------------------------------------------- IQAE
class Iqae:
    """Iterative QAE, one round at a time, on theta with a = sin^2(theta).
    prob(k) = P(flag = 1) after k Grover steps (ideal or from a simulated circuit)."""

    def __init__(self, prob: Callable[[int], float], max_k: int = 10**9) -> None:
        self.prob, self.max_k = prob, max_k
        # [lo, hi] = interval for theta; pool[k] = (flags seen, shots) at power k
        self.lo, self.hi, self.k, self.calls, self.pool = 0.0, np.pi / 2, 0, 0, {}

    def next_k(self) -> int:
        """Largest usable power (its scaled interval stays in one quarter turn), if at least
        double the last one; otherwise repeat the last power. Candidates are checked 2000
        at a time with numpy instead of one by one."""
        last, half = 2 * self.k + 1, np.pi / 2
        top = int(min(half / max(self.hi - self.lo, 1e-15), 2 * self.max_k + 1))
        top -= 1 - top % 2  # make it odd: 2k + 1
        while top >= 2 * last:
            cand = np.arange(top, max(top - 4000, 2 * last - 1), -2)
            ok = np.floor(cand * self.lo / half) == np.floor(cand * self.hi / half)
            if ok.any():
                return (int(cand[np.argmax(ok)]) - 1) // 2
            top = int(cand[-1]) - 2
        return self.k

    def step(self, rng: np.random.Generator) -> None:
        """One round: SHOTS measurements at the next power, then narrow [lo, hi]."""
        self.k = self.next_k()
        m, half = 2 * self.k + 1, np.pi / 2
        h, s = self.pool.get(self.k, (0, 0))
        h, s = h + rng.binomial(SHOTS, min(max(self.prob(self.k), 0.0), 1.0)), s + SHOTS
        self.pool[self.k] = (h, s)
        self.calls += SHOTS * m
        # Clopper-Pearson interval for P(flag), via the beta distribution
        pl = beta.ppf(ALPHA / 2, h, s - h + 1) if h > 0 else 0.0
        pu = beta.ppf(1 - ALPHA / 2, h + 1, s - h) if h < s else 1.0
        tl, tu = np.arcsin(np.sqrt(pl)), np.arcsin(np.sqrt(pu))
        # back to theta: in odd quarter turns sin^2 decreases, so the bounds swap
        quarter = int(np.floor(m * (self.lo + self.hi) / 2 / half))
        l, u = (quarter * half + tl, quarter * half + tu) if quarter % 2 == 0 else \
               ((quarter + 1) * half - tu, (quarter + 1) * half - tl)
        l, u = max(self.lo, l / m), min(self.hi, u / m)
        if l <= u:
            self.lo, self.hi = l, u

    @property
    def mid(self) -> float:
        """Middle of the interval for a."""
        return (np.sin(self.lo) ** 2 + np.sin(self.hi) ** 2) / 2

    @property
    def half(self) -> float:
        """Half-width of the interval for a."""
        return (np.sin(self.hi) ** 2 - np.sin(self.lo) ** 2) / 2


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
    runs = [Iqae(p, max_k) for p in probs]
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
