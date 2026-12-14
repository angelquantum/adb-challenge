"""Harness entry point: qjlb calls solve(model, samples, seed) and writes result.json."""

import os

import numpy as np
from qjlb.worker import run_solver

from adapters.qjlb import distributed_circuit_sha256, portfolio_from_qjlb, to_result
from quantum.distributed.distributed_iqae import run_distributed_iqae
from quantum.monolithic.circuits import DEFAULT_DEVICE
from quantum.portfolio import TARGETS, exact_targets

METHOD = os.environ.get("ANGELQ_METHOD", "distributed_iqae")  # or "exact"
EPSILON, SHOTS = 0.005, 256  # passes all ADB tolerances in local tests (E[L] is the tightest)


def solve(model, samples, seed):
    if model.config["track"] != "adb_drb":
        raise NotImplementedError("World Bank track not supported yet")
    pf = portfolio_from_qjlb(model)
    if METHOD == "exact":
        values = list(exact_targets(pf).values())  # the engine's exact solver
        return to_result(model.metric_names, values, values, values, {
            "method": "angelq_exact_factorised", "execution": "classical_cpu", "model_evaluations": 10})

    run = run_distributed_iqae(pf, epsilon=EPSILON, shots=SHOTS, seed=seed)
    est = np.array([[run.targets[k].value, run.targets[k].low, run.targets[k].high] for k in TARGETS])
    resources = {
        "method": "angelq_distributed_iqae",
        "execution": "hybrid",
        "shots": int(sum(q.shots for q in run.qpus)),
        "qubits": int(max(q.qubits for q in run.qpus)),
        "model_evaluations": int(sum(q.forward_preparations + q.inverse_preparations for q in run.qpus)),
    }
    evidence = {
        "provider": "local",
        "backend": f"pennylane {DEFAULT_DEVICE} (statevector, sampled shots)",
        "circuit_sha256": distributed_circuit_sha256(pf),
        "quantum_execution": "quantum_simulator",
    }
    return to_result(model.metric_names, est[:, 0], est[:, 1], est[:, 2], resources, evidence)


if __name__ == "__main__":
    run_solver(solve)