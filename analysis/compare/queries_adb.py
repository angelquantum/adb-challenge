"""Queries on ADB's two-country benchmark, all five targets.

Baselines: the organisers' own samplers from qjlb (mc, qmc, stratified, importance).
Quantum: IQAE with one circuit ("today"), and IQAE split by shared shocks (shared quakes
0..4+ x shared rain yes/no: 10 cases weighted by formula). IQAE is noiseless.
For each method: the budget (queries) at which the relative RMSE over repeated runs reaches
each wanted accuracy. Query = one sampled 3-year path, or one call of A or A-dagger.

budget_for and estimates_by_budget are reused by all_cases and engine.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.stats import poisson

from analysis.model.model_a import Q, cap_conv, powers, stream_pmf

if TYPE_CHECKING:  # qjlb is imported only where it is used, so other steps run without it
    from qjlb.bond import BondModel
from quantum.iqae import Iqae
from quantum.stratified.iqae import SHOTS, ideal, one_case

SHORT = ["expected loss", "both pay", "loss > T", "stop-loss", "both exhausted"]
BASELINES = ("mc", "qmc", "stratified", "importance")
NAME = dict(mc="Monte Carlo", qmc="Sobol", stratified="stratified", importance="importance")


# ------------------------------------------------- split into exact cases
def split_cases(model: BondModel) -> tuple[np.ndarray, np.ndarray]:
    """Weight of every case (s shared quakes 0..4+, h shared rain 0/1) and the exact five
    targets in that case. Given the case, the two countries are independent."""
    years, c = model.dimension, model.earthquake_common_rate
    rates = model.earthquake_rates
    lam = rates.sum(axis=1)
    own = np.column_stack([np.zeros(2), rates * (1 - c / lam)[:, None]])
    q = np.column_stack([np.zeros(2), rates / lam[:, None]])
    eq = cap_conv(stream_pmf(own, years), powers(q, Q))  # eq[s, country, quarters]: own stream + s shared
    ws = np.r_[poisson.pmf(np.arange(Q), c * years), poisson.sf(Q - 1, c * years)]
    cfg = model.config
    nu = -np.log1p(-np.array(cfg["precipitation_annual_trigger_probability"])) * cfg["precipitation_rate_multiplier"]
    cr = cfg["precipitation_common_rate_share"] * nu.min()
    wh = np.array([np.exp(-cr * years), 1 - np.exp(-cr * years)])
    rain1 = np.array([1 - np.exp(-(nu - cr) * years), np.ones(2)])  # [h, country]
    g = model.observables(model.states)  # the five targets for every joint state of the two bonds
    weights, values = [], []
    for s, h in itertools.product(range(Q + 1), range(2)):
        if ws[s] * wh[h] <= 0:
            continue
        a, b, x, y = model.states.T  # quake quarters and rain flag of each country
        pr = eq[s, 0, a] * eq[s, 1, b]
        pr = pr * np.where(x == 1, rain1[h, 0], 1 - rain1[h, 0]) * np.where(y == 1, rain1[h, 1], 1 - rain1[h, 1])
        weights.append(ws[s] * wh[h])
        values.append(pr @ g)
    return np.array(weights), np.array(values)


# ---------------------------------------------------------------- baselines
def baseline_budget(
    model: BondModel, exact: np.ndarray, rels: list[float], reps: int = 200, big: int = 2**21
) -> dict[str, np.ndarray]:
    """Queries [rel, target] per sampler. Unbiased samplers: from the variance of one large
    run (error ~ 1/sqrt(budget)). Sobol is not 1/sqrt: measured at growing budgets instead."""
    from qjlb.bond import BOND_METHODS

    out = {}
    for m in BASELINES:
        if m != "qmc":
            r = BOND_METHODS[m](model, big, 12345)["estimates"]
            se = np.array([v["standard_error"] for v in r.values()])
            out[m] = np.array([(se * np.sqrt(big) / (rel * exact)) ** 2 for rel in rels])
            continue
        budgets = 2 ** np.arange(6, 18)
        rmse = []
        for b in budgets:
            n = reps if b < 2**14 else 60  # fewer repeats for the large budgets
            e = np.array([[v["estimate"] for v in BOND_METHODS[m](model, int(b), i)["estimates"].values()] for i in range(n)])
            rmse.append(np.sqrt(np.mean((e / exact - 1) ** 2, axis=0)))
        out[m] = np.array([[budget_for(budgets, np.array(rmse)[:, t], rel) for t in range(5)] for rel in rels])
    return out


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


# ---------------------------------------------------------------- quantum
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


def quantum_budget(
    weights: np.ndarray, amps: np.ndarray, fixed: float, truth: float, rels: list[float], reps: int, seed: int
) -> np.ndarray:
    """Queries stratified IQAE needs for each relative error, from reps runs."""
    budgets = np.unique((2 ** np.arange(10, 22.01, 0.5)).astype(int))
    e = np.array([estimates_by_budget(weights, amps, fixed, budgets, np.random.default_rng(seed + i)) for i in range(reps)])
    rmse = np.sqrt(np.mean((e[:, :, 0] / truth - 1) ** 2, axis=0))
    spent = np.maximum(e[:, :, 1].mean(axis=0), 1.0)
    return np.array([budget_for(spent, rmse, rel) for rel in rels])


# ---------------------------------------------------------------- run
def run_scenario(path: Path, rels: list[float], reps: int, seed: int) -> list[dict]:
    """All methods on one ADB scenario file; prints one table per accuracy."""
    from qjlb.bond import BOND_METHODS, BondModel

    model = BondModel.load(path)
    exact = np.array([v["estimate"] for v in BOND_METHODS["exact"](model)["estimates"].values()])
    w, vals = split_cases(model)
    # largest possible value of each target turns it into an amplitude
    scale = np.array([model.principal.sum(), 1, 1, model.principal.sum() - model.threshold, 1])
    gap = np.abs(w @ vals / exact - 1).max()
    print(f"\n{path.stem}: check: split reproduces the exact values, largest gap {gap:.1e} -> {'pass' if gap < 1e-9 else 'FAIL'}", flush=True)
    base = baseline_budget(model, exact, rels)
    today, split = np.empty((len(rels), 5)), np.empty((len(rels), 5))
    for t in range(5):
        p = exact[t] / scale[t]
        today[:, t] = quantum_budget([1.0], [p], 0.0, p, rels, reps, seed)
        amps = np.clip(vals[:, t] / scale[t], 0, 1)
        sure = amps >= 1 - 1e-12  # certain cases need no queries
        keep = ~sure & (amps > 0) & (w > 1e-4 * p)  # the rest is too unlikely to matter
        split[:, t] = quantum_budget(w[keep], amps[keep], w[sure].sum(), p, rels, reps, seed + 10_000)
    rows = []
    for i, rel in enumerate(rels):
        print(f"queries for {rel:.0%} relative error")
        print(f"  {'target':>14} {'exact':>10} " + " ".join(f"{NAME[m]:>11}" for m in BASELINES)
              + f" {'IQAE today':>11} {'IQAE split':>11} {'best classical':>14} {'ratio today':>11} {'ratio split':>11}")
        for t, nm in enumerate(SHORT):
            b = [base[m][i, t] for m in BASELINES]
            j = int(np.argmin(b))
            print(f"  {nm:>14} {exact[t]:>10.3g} " + " ".join(f"{x:>11.3g}" for x in b)
                  + f" {today[i, t]:>11.3g} {split[i, t]:>11.3g} {NAME[BASELINES[j]]:>14} {b[j] / today[i, t]:>10.2f}x {b[j] / split[i, t]:>10.2f}x")
            rows.append(dict(scenario=path.stem, rel=rel, target=nm, exact=exact[t], **{m: x for m, x in zip(BASELINES, b)},
                             iqae_today=today[i, t], iqae_split=split[i, t]))
    return rows


def run(
    data_dir: Path, out: Path, scenarios: list[Path] = (), rels: list[float] = (0.05, 0.01), reps: int = 200,
    seed: int = 0,
) -> list[dict]:
    """run_scenario for each ADB scenario (default: <harness>/scenarios/adb-base.json, next to
    data_dir); write queries_adb.json."""
    out.mkdir(parents=True, exist_ok=True)
    scenarios = scenarios or [data_dir.parent / "scenarios" / "adb-base.json"]
    rows = [x for s in scenarios for x in run_scenario(s, rels, reps, seed)]
    (out / "queries_adb.json").write_text(json.dumps(rows, indent=2, default=float))
    print(f"\nwrote {out}/queries_adb.json")
    return rows
