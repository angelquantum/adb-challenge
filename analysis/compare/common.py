"""Shared by the compare steps, the engine and the figures: the brief's sampler names, and
simulated stratified IQAE (one adaptive run, and the queries for a wanted error)."""

from __future__ import annotations

import numpy as np

from quantum.iqae import Iqae
from quantum.stratified.iqae import SHOTS, ideal, one_case

BRIEF = ("Monte Carlo", "Sobol", "stratified", "importance")  # the brief's four samplers
KEEP = 1e-4  # a shock count S is kept if P(S) a_S >= KEEP x P(event)
DIST_EPS = (0.04, 0.02, 0.01, 0.005, 0.0025)  # local accuracies of the distributed IQAE curve, loosest first


def kept(weights: np.ndarray, amps: np.ndarray, listed: np.ndarray) -> np.ndarray:
    """The one rule for which shock counts S an IQAE method runs on (figures 6, 13, 14 and the
    code): not listed exactly, and P(S) a_S >= KEEP x P(event), P(event) = sum_S P(S) a_S.
    The ones dropped add at most (number dropped) x KEEP to the relative error."""
    weights, amps = np.asarray(weights, float), np.asarray(amps, float)
    return ~np.asarray(listed, bool) & (weights * amps >= KEEP * (weights @ amps)) & (amps > 0)


def budget_for(budgets: np.ndarray, rmse: np.ndarray, rel: float) -> float:
    """First budget whose error stays below rel (log-log interpolation). Beyond the largest
    budget: extend the line through the last 5 points (inf if it barely falls)."""
    x, y = np.log(budgets), np.log(np.maximum(rmse, 1e-12))
    y = np.maximum.accumulate(y[::-1])[::-1]  # worst error from here on
    t = np.log(rel)
    below = np.flatnonzero(y <= t)
    if len(below) == 0:
        slope, icpt = np.polyfit(x[-5:], y[-5:], 1)
        return float(np.exp((t - icpt) / slope)) if slope < -0.2 else np.inf
    i = below[0]
    if i == 0:
        return float(budgets[0])
    return float(np.exp(np.interp(-t, [-y[i - 1], -y[i]], [x[i - 1], x[i]])))


def best_fit(r: Iqae) -> float:
    """Posterior-mean amplitude inside the IQAE interval, from the likelihood of all rounds
    (a better point estimate than the interval middle)."""
    if not r.pool:
        return r.mid
    th = np.linspace(r.lo, r.hi, 801)
    ll = np.zeros_like(th)
    for k, (h, s) in r.pool.items():
        pr = np.clip(np.sin((2 * k + 1) * th) ** 2, 1e-12, 1 - 1e-12)
        ll += h * np.log(pr) + (s - h) * np.log(1 - pr)
    like = np.exp(ll - ll.max())  # subtract the max so exp() does not underflow
    return float(like @ np.sin(th) ** 2 / like.sum())


def estimates_by_budget(
    weights: np.ndarray, amps: np.ndarray, fixed: float, budgets: np.ndarray, rng: np.random.Generator
) -> list[tuple[float, int]]:
    """One adaptive run of stratified IQAE (cases weights, amplitudes amps, known part fixed):
    (estimate, queries actually spent) each time the next budget would be exceeded."""
    runs = [one_case(ideal(a)) for a in amps]
    w, out, used = np.asarray(weights), [], 0
    while True:
        gain = [x * r.half / (2 * r.next_k() + 1) for x, r in zip(w, runs)]
        r = runs[int(np.argmax(gain))]
        cost = SHOTS * (2 * r.next_k() + 1)
        while len(out) < len(budgets) and used + cost > budgets[len(out)]:
            out.append((fixed + sum(x * best_fit(z) for x, z in zip(w, runs)), used))
        if len(out) == len(budgets):
            return out
        r.step(rng)
        used += cost


def distributed_curve(run, exact: np.ndarray, reps: int, seed: int, label: str) -> list[list[np.ndarray]]:
    """Distributed IQAE (quantum.distributed): per target [mean queries, relative RMSE] over
    `reps` runs at each local accuracy of DIST_EPS. run(eps, seed) -> DistributedIQAEResult;
    exact = the five targets in quantum.portfolio.TARGETS order. Queries are the ones spent on
    that target (QPUWork.target_queries)."""
    from quantum.portfolio import TARGETS

    queries, rmse = [], []
    for eps in DIST_EPS:
        runs = [run(eps, seed + i) for i in range(reps)]
        est = np.array([[r.targets[k].value for k in TARGETS] for r in runs])
        queries.append(np.mean([np.sum([w.target_queries for w in r.qpus], axis=0) for r in runs], axis=0))
        rmse.append(np.sqrt(np.mean((est / exact - 1) ** 2, axis=0)))
        print(f"  distributed IQAE ({label}), local accuracy {eps}: {reps} runs done", flush=True)
    queries, rmse = np.array(queries), np.array(rmse)
    return [[queries[:, t], rmse[:, t]] for t in range(len(TARGETS))]
