"""Compare A-operator resources: conditional (shared-shock) loader vs simulation loader.

Usage:  python -m benchmarks.simulation_loader_resources [n ...]   (default: 1 2 3)
"""
from __future__ import annotations

import sys
import time

from quantum.monolithic.circuits import gate_counts, oracle
from quantum.monolithic.simulation_loader import SimulationLoader
from quantum.portfolio import TARGETS, PortfolioModel, adb_portfolio


def rows(n: int):
    pf = adb_portfolio(n)
    m, sl = PortfolioModel(pf), SimulationLoader(pf)
    for t in TARGETS:
        cond, sim = gate_counts(oracle(m, t)), gate_counts(sl.oracle(t))
        yield n, t, cond, sim


def main(ns) -> None:
    print(f"{'n':>2} {'target':<14} {'loader':<11} {'qubits':>6} {'cx':>7} {'1q':>7} {'depth':>7}")
    for n in ns:
        t0 = time.time()
        for n_, t, cond, sim in rows(n):
            for name, c in (("conditional", cond), ("simulation", sim)):
                q, cx, one, d = c["qubits"], c["cx"], c["one_qubit"], c["depth"]
                print(f"{n_:>2} {t:<14} {name:<11} {q:>6} {cx:>7} {one:>7} {d:>7}")
        print(f"   ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [1, 2, 3])