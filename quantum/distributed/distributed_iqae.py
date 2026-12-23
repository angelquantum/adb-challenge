"""Distributed IQAE with independent conditional circuits and classical portfolio aggregation.

run_distributed_iqae takes an ADB-style Portfolio; distributed_iqae takes any shock model
(state probabilities pz, country outcome laws cond[i, z, x], losses[i, x] in USD and the
threshold), e.g. the five Central Asian countries of analysis/model/model_a. device="oracle"
draws each local circuit's measurements from its exact statistics (quantum.iqae.GroverModel)
instead of simulating it with PennyLane.
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from ..iqae import GroverModel, iqae
from ..monolithic.circuits import (
    DEFAULT_DEVICE,
    DEVICES,
    Circuit,
    CircuitSampler,
    cascade,
    grover_operator,
    multiplexed_ry,
)
from ..portfolio import (
    N_OUTCOME,
    TARGETS,
    X_EXHAUSTED,
    Portfolio,
    adb_portfolio,
    loss_unit,
    outcome_losses,
    shock_model,
)

# Mean loss (task 0, 1% target) and all-exhausted (task 2, rare product) need tighter local tolerances.
TASK_EPSILON_SCALE = {0: 0.25, 2: 0.25}


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    def endpoints(self) -> tuple[float, float, float]:
        return self.value, self.low, self.high


@dataclass(frozen=True)
class QPUWork:
    countries: tuple[int, ...]
    qubits: int
    tasks: int
    shots: int
    forward_preparations: int
    inverse_preparations: int
    # queries (A or A^dagger) spent on each target, in TARGETS order; exceedance and stop-loss
    # share the loss-distribution tasks, so both are charged all of them
    target_queries: tuple[int, ...] = ()


@dataclass(frozen=True)
class DistributedIQAEResult:
    targets: dict[str, Estimate]
    qpus: tuple[QPUWork, ...]
    shared_strata: int
    preprocessing_seconds: float
    local_execution_seconds: float
    aggregation_seconds: float


@dataclass(frozen=True)
class _Group:
    countries: tuple[int, ...]
    qubits: int
    probabilities: np.ndarray
    losses: np.ndarray
    support: np.ndarray
    payoffs: np.ndarray
    scale: int


def _groups(portfolio, assignment, capacities):
    groups = (
        tuple((i,) for i in range(portfolio.n))
        if assignment is None
        else tuple(tuple(group) for group in assignment)
    )
    if not groups or any(not group for group in groups):
        raise ValueError("Each QPU must have at least one country")
    if sorted(i for group in groups for i in group) != list(range(portfolio.n)):
        raise ValueError("Assign each country index exactly once")
    widths = tuple((N_OUTCOME ** len(group) - 1).bit_length() + 1 for group in groups)
    if capacities is not None:
        if len(capacities) != len(groups):
            raise ValueError("Supply one capacity per QPU")
        for i, (width, capacity) in enumerate(zip(widths, capacities, strict=True)):
            if capacity < width:
                raise ValueError(f"QPU {i + 1} requires {width} qubits; capacity is {capacity}")
    return groups, widths


def _group_law(group, width, cond, units):
    outcomes = np.indices((N_OUTCOME,) * len(group)).reshape(len(group), -1)
    countries = np.asarray(group)[:, None]
    probabilities = np.prod(cond[countries, outcomes], axis=0)
    paid = units[countries, outcomes]
    losses = paid.sum(axis=0)
    scale = int(units[list(group), X_EXHAUSTED].sum())
    payoffs = np.vstack((losses / scale, np.all(paid > 0, axis=0), np.all(outcomes == X_EXHAUSTED, axis=0)))
    support = np.unique(losses[probabilities > 0])
    return _Group(group, width, probabilities, losses, support, payoffs, scale)


def _tasks(law):
    yield from law.payoffs
    for cutoff in law.support[:-1]:
        yield law.losses <= cutoff


def _local_preparation(law):
    wires = range(law.qubits - 1)
    mass = np.zeros(1 << len(wires))
    mass[:len(law.probabilities)] = law.probabilities / law.probabilities.sum()
    ops = []
    cascade(ops, [], wires, mass[None, :])
    return ops


def _local_oracle(law, values, prep):
    obj = law.qubits - 1
    angles = np.zeros(1 << obj)
    angles[:len(values)] = 2 * np.arcsin(np.sqrt(values))
    ops = (*prep, *multiplexed_ry(angles, range(obj), obj))
    return Circuit(ops, law.qubits, obj)


def _run_group(laws, epsilon, alpha, shots, max_rounds, seed, device):
    rng = np.random.default_rng(seed)
    estimates = []
    paid_tasks = total_shots = queries = 0
    by_task = {"loss": 0, "pay": 0, "exhausted": 0, "distribution": 0}
    for law in laws:
        prep = _local_preparation(law)
        active = law.probabilities > 0
        row = []
        for t, values in enumerate(_tasks(law)):
            possible = values[active]
            if np.all(possible == possible[0]):
                value = float(possible[0])
                row.append(Estimate(value, value, value))
                continue
            if device == "oracle":  # the local circuit's exact statistics: amplitude = mean of values
                sampler = GroverModel(float(np.clip(law.probabilities @ values / law.probabilities.sum(), 0.0, 1.0)))
            else:
                circuit = _local_oracle(law, values, prep)
                sampler = CircuitSampler(circuit, grover_operator(circuit, aux=0), chunk=4, device=device)
            fitted = iqae(sampler, epsilon * TASK_EPSILON_SCALE.get(t, 1.0), alpha=alpha, shots=shots,
                          rng=rng, max_rounds=max_rounds)
            lo, hi = fitted.ci
            # Restore a conservative interval if IQAE returned a point.
            if hi <= lo:
                lo, hi = 0.0, 1.0
            row.append(Estimate(float(fitted.estimate), lo, hi))
            paid_tasks += 1
            total_shots += fitted.shots
            queries += fitted.queries
            by_task[("loss", "pay", "exhausted")[t] if t < 3 else "distribution"] += fitted.queries
        estimates.append(row)
    first = laws[0]
    work = QPUWork(
        first.countries,
        first.qubits,
        paid_tasks,
        total_shots,
        (queries + total_shots) // 2,
        (queries - total_shots) // 2,
        (by_task["loss"], by_task["pay"], by_task["distribution"], by_task["distribution"], by_task["exhausted"]),
    )
    return estimates, work


def _loss_masses(support, estimates):
    """Return point, stochastically smaller, and stochastically larger PMFs."""
    points, lower, upper = np.asarray([e.endpoints() for e in (*estimates, Estimate(1.0, 1.0, 1.0))]).T
    lower = np.maximum.accumulate(lower)
    upper = np.minimum.accumulate(upper[::-1])[::-1]
    if np.any(lower > upper):
        lower = np.r_[np.zeros(len(support) - 1), 1.0]
        upper = np.ones(len(support))
    points = np.maximum.accumulate(np.clip(points, lower, upper))
    # masses = np.zeros((3, int(support[-1]) + 1))
    # masses[:, support] = np.diff([points, upper, lower], axis=1, prepend=0.0)
    # return masses
    return np.diff([points, upper, lower], axis=1, prepend=0.0)


def _aggregate(portfolio, unit, weights, laws_by_qpu, estimates_by_qpu):
    totals = np.zeros((len(TARGETS), 3))
    for z, weight in enumerate(weights):
        laws = [laws[z] for laws in laws_by_qpu]
        estimates = [rows[z] for rows in estimates_by_qpu]
        loss = (
            np.sum(
                [np.array(row[0].endpoints()) * law.scale for law, row in zip(laws, estimates, strict=True)],
                axis=0,
            )
            * unit
        )
        attach = np.prod([row[1].endpoints() for row in estimates], axis=0)
        exhaust = np.prod([row[2].endpoints() for row in estimates], axis=0)
        # distribution = np.ones((3, 1))
        # for law, row in zip(laws, estimates, strict=True):
        #     masses = _loss_masses(law.support, row[3:])
        #     distribution = np.array([np.convolve(a, b) for a, b in zip(distribution, masses, strict=True)])
        # values = unit * np.arange(distribution.shape[1])
        values, distribution = np.zeros(1), np.ones((3, 1))
        for law, row in zip(laws, estimates, strict=True):
            masses = _loss_masses(law.support, row[3:])
            values, index = np.unique(np.add.outer(values, law.support).ravel(), return_inverse=True)
            distribution = np.stack([np.bincount(index, weights=np.outer(d, m).ravel(), minlength=len(values))
                                     for d, m in zip(distribution, masses, strict=True)])
        values = unit * values
        exceedance = distribution[:, values > portfolio.threshold + 0.5].sum(axis=1)
        stop = distribution @ np.maximum(values - portfolio.threshold, 0.0)
        totals += weight * np.array([loss, attach, exceedance, stop, exhaust])
    return {
        key: Estimate(float(value), float(min(value, lo)), float(max(value, hi)))
        for key, (value, lo, hi) in zip(TARGETS, totals, strict=True)
    }


def run_distributed_iqae(
    portfolio: Portfolio,
    *,
    groups: tuple[tuple[int, ...], ...] | None = None,
    capacities: tuple[int, ...] | None = None,
    epsilon: float = 0.02,
    alpha: float = 0.05,
    shots: int = 256,
    max_rounds: int = 12,
    seed: int = 1729,
    parallel: bool = False,
    device: str = DEFAULT_DEVICE,
) -> DistributedIQAEResult:
    """Estimate all targets using independent local circuits, with one QPU per group."""
    started = perf_counter()
    pz, cond = shock_model(portfolio)
    return distributed_iqae(pz, cond, outcome_losses(portfolio), portfolio.threshold, groups=groups, capacities=capacities,
                            epsilon=epsilon, alpha=alpha, shots=shots, max_rounds=max_rounds, seed=seed, parallel=parallel,
                            device=device, unit=loss_unit(portfolio), started=started)


def distributed_iqae(
    pz: np.ndarray,
    cond: np.ndarray,
    losses: np.ndarray,
    threshold: float,
    *,
    groups: tuple[tuple[int, ...], ...] | None = None,
    capacities: tuple[int, ...] | None = None,
    epsilon: float = 0.02,
    alpha: float = 0.05,
    shots: int = 256,
    max_rounds: int = 12,
    seed: int = 1729,
    parallel: bool = False,
    device: str = DEFAULT_DEVICE,
    unit: float | None = None,
    started: float | None = None,
) -> DistributedIQAEResult:
    """Distributed IQAE on any shock model: pz[z] = P(shock state z), cond[i, z, x] =
    P(country i has outcome x = 2q + r | z), losses[i, x] = its loss in USD, threshold in USD.
    unit: common loss unit (default: the gcd of the losses)."""
    if not 0 < epsilon < 0.5 or not 0 < alpha < 1:
        raise ValueError("Require 0 < epsilon < 0.5 and 0 < alpha < 1")
    if shots < 1 or max_rounds < 1:
        raise ValueError("Shots and max_rounds must be positive")
    started = perf_counter() if started is None else started
    shape = SimpleNamespace(n=cond.shape[0], threshold=threshold)  # what _groups and _aggregate read
    assignment, widths = _groups(shape, groups, capacities)
    occupied = np.flatnonzero(pz > 0)
    unit = float(math.gcd(*np.rint(losses).astype(np.int64).ravel())) if unit is None else unit
    units = np.rint(losses / unit).astype(np.int64)
    laws_by_qpu = [
        tuple(_group_law(group, width, cond[:, z], units) for z in occupied)
        for group, width in zip(assignment, widths, strict=True)
    ]
    max_tasks = sum(len(law.support) + 2 for laws in laws_by_qpu for law in laws)
    # Split the error budget across tasks and possible blocks of pooled rounds.
    local_alpha = alpha / (max_tasks * max_rounds * (max_rounds + 1) / 2)
    seeds = np.random.SeedSequence(seed).spawn(len(assignment))
    ready = perf_counter()

    def run_device(job):
        laws, child_seed = job
        return _run_group(laws, epsilon, local_alpha, shots, max_rounds, child_seed, device)

    jobs = list(zip(laws_by_qpu, seeds, strict=True))
    if parallel:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            runs = list(pool.map(run_device, jobs))
    else:
        runs = [run_device(job) for job in jobs]
    measured = perf_counter()
    estimates, work = zip(*runs, strict=True)
    targets = _aggregate(shape, unit, pz[occupied], laws_by_qpu, estimates)
    return DistributedIQAEResult(
        targets, work, len(occupied), ready - started, measured - ready, perf_counter() - measured
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="adb-base")
    parser.add_argument("--countries", type=int, default=2)
    parser.add_argument("--groups", nargs="+", help="Zero-based country groups, comma-separated within a QPU")
    parser.add_argument("--capacities", nargs="+", type=int, help="Maximum qubits on each QPU")
    parser.add_argument("--epsilon", type=float, default=0.02, help="Normalized local IQAE precision")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--shots", type=int, default=256, help="Shots per IQAE batch")
    parser.add_argument("--max-rounds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--device", choices=DEVICES, default=DEFAULT_DEVICE)
    args = parser.parse_args()
    groups = (
        None if args.groups is None else tuple(tuple(map(int, group.split(","))) for group in args.groups)
    )
    result = run_distributed_iqae(
        adb_portfolio(args.countries, args.scenario),
        groups=groups,
        capacities=args.capacities,
        epsilon=args.epsilon,
        alpha=args.alpha,
        shots=args.shots,
        max_rounds=args.max_rounds,
        seed=args.seed,
        parallel=args.parallel,
        device=args.device,
    )
    print(json.dumps(asdict(result), indent=2))


if __name__ == "__main__":
    main()