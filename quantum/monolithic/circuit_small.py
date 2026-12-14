"""The simulation loader as a real circuit, on a portfolio small enough to simulate.

3 countries, 3 shared shocks (one per pair of neighbours), payouts in halves (0, 50, 100%).
A = load shocks -> count hits per country -> load payouts -> add them up -> flag total > T.
Payout probabilities depend only on the hit count, so the circuit never lists landing cases.
Wires: 3 shocks, 2 hit counter (reused per country), 6 payout bits, 3 total, 1 flag = 15.
Checks: P(flag) equals brute force, and k Grover steps give sin^2((2k+1) theta).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pennylane as qml

from analysis.model.model_a import TERM_YEARS, contract_rates
from analysis.model.overlap import family

# wire layout
N = 3
GROUPS = [(0, 1), (1, 2), (2, 0)]
SHOCK = [0, 1, 2]
COUNTER = [3, 4]  # most significant first
BITS = [(5, 6), (7, 8), (9, 10)]  # per country: pays at least half, pays in full
TOTAL = [11, 12, 13]  # most significant first, 0..6 half-sublimits
FLAG = 14
WIRES = list(range(15))


# ---------------------------------------------------------------- model
def half_steps(G: np.ndarray) -> np.ndarray:
    """Payout pmf in quarters -> in halves (1-2 quarters = half, 3-4 = full)."""
    return np.column_stack([G[:, 0], G[:, 1] + G[:, 2], G[:, 3] + G[:, 4]])


def small_model(r: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """P(a shock happens); P(pays at least half | hits) and P(pays in full | pays at least
    half, hits) for hits 0, 1, 2 (3 unused, padded for the 2-bit counter); half[hits, 0/1/2]."""
    _, mu, _, _, G = family(N, 2, 0.5, r, TERM_YEARS)
    half = half_steps(G)
    any_ = 1 - half[:, 0]
    full = half[:, 2] / any_
    return 1 - np.exp(-mu), np.r_[any_[:3], 0.0], np.r_[full[:3], 0.0], half


def brute_force(ps: float, half: np.ndarray, threshold: int) -> float:
    """P(total half-sublimits >= threshold) by listing every shock and payout combination."""
    total = 0.0
    for shocks in itertools.product((0, 1), repeat=3):
        w = np.prod([ps if x else 1 - ps for x in shocks])
        hits = [sum(x for x, g in zip(shocks, GROUPS) if c in g) for c in range(N)]
        for pay in itertools.product((0, 1, 2), repeat=N):
            if sum(pay) >= threshold:
                total += w * np.prod([half[hits[c], pay[c]] for c in range(N)])
    return total


# -------------------------------------------------------------- circuit
def increment(register: list[int], controls: list[int]) -> None:
    """register += 1 if all controls are 1 (register: most significant wire first).
    Ripple: bit i flips when all lower bits are 1, highest bit first so the lower ones are unchanged."""
    for i in range(len(register)):
        qml.MultiControlledX(wires=list(controls) + register[i + 1 :] + [register[i]])


def count_hits(c: int) -> None:
    """COUNTER += number of shocks whose pair contains country c."""
    for s, g in zip(SHOCK, GROUPS):
        if c in g:
            increment(COUNTER, [s])


def A(ps: float, any_: np.ndarray, full: np.ndarray) -> None:
    """The state preparation A; the flag qubit is 1 when the loss exceeds 75%."""
    for s in SHOCK:  # each shock happens with probability ps
        qml.RY(2 * np.arcsin(np.sqrt(ps)), wires=s)
    for c in range(N):
        count_hits(c)
        # payout bits: RY angle chosen by the counter value (a multiplexed rotation)
        for wire, prob in zip(BITS[c], (any_, full)):
            qml.SelectPauliRot(2 * np.arcsin(np.sqrt(prob)), control_wires=COUNTER, target_wire=wire, rot_axis="Y")
        qml.adjoint(count_hits)(c)  # uncompute, so the counter is 0 for the next country
    for half_bit, full_bit in BITS:  # total += payout in halves (1 or 2)
        increment(TOTAL, [half_bit])
        increment(TOTAL, [half_bit, full_bit])
    # flag: total >= 5, i.e. loss > 75%: binary 101 or 110 (111 cannot occur)
    qml.MultiControlledX(wires=[TOTAL[0], TOTAL[1], FLAG])
    qml.MultiControlledX(wires=[TOTAL[0], TOTAL[2], FLAG])


def grover(args: tuple) -> None:
    """Grover step Q = A S0 A^dagger S_flag (applied right to left)."""
    qml.PauliZ(FLAG)
    qml.adjoint(A)(*args)
    qml.FlipSign([0] * len(WIRES), wires=WIRES)
    A(*args)


# ---------------------------------------------------------------- run
def run(data_dir: Path, out: Path, f: float = 1.0, kmax: int = 30) -> float:
    """Check the circuit against brute force and Grover theory at every k <= kmax and count
    its CNOTs. f = payment frequency (1 = ADB). Writes circuit_small.json (flag probability
    per k, for the circuit figure); returns the largest gap."""
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    r = contract_rates(terms, ["average"])[0] * f
    ps, any_, full, half = small_model(r)
    p = brute_force(ps, half, 5)
    theta = np.arcsin(np.sqrt(p))
    dev = qml.device("lightning.qubit", wires=len(WIRES))

    def circuit(k: int) -> None:
        """A followed by k Grover steps."""
        A(ps, any_, full)
        for _ in range(k):
            grover((ps, any_, full))

    @qml.qnode(dev)
    def flag_prob(k: int):
        """Probabilities of the flag qubit (0, 1) after k Grover steps."""
        circuit(k)
        return qml.probs(wires=FLAG)

    print(f"P(loss > 75%), 3 countries, f = {f:g}: brute force {p:.6e}")
    print(f"{'k':>3} {'circuit':>13} {'sin^2((2k+1)th)':>16} {'gap':>9}")
    prob = [float(flag_prob(k)[1]) for k in range(kmax + 1)]
    gaps = np.abs(np.array(prob) - np.sin((2 * np.arange(kmax + 1) + 1) * theta) ** 2)
    for k in sorted({0, 1, 2, 4, 8, kmax}):
        print(f"{k:>3} {prob[k]:>13.6e} {np.sin((2 * k + 1) * theta) ** 2:>16.6e} {gaps[k]:>9.1e}")
    worst = float(gaps.max())
    print(f"check: largest gap over k = 0..{kmax} {worst:.1e}  ->  {'pass' if worst < 1e-9 else 'FAIL'}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "circuit_small.json").write_text(json.dumps(dict(a=p, prob=prob, qubits=len(WIRES), gap=worst)))

    for name, k in (("A", 0), ("Q", 1)):
        ops = qml.tape.make_qscript(circuit)(k)
        base = qml.tape.make_qscript(circuit)(0)
        def counts(tape) -> int:
            """CNOTs after decomposing to a standard gate set."""
            [t], _ = qml.transforms.decompose(tape, gate_set={"RX", "RY", "RZ", "CNOT", "PauliX", "PauliZ", "Hadamard", "T", "Adjoint(T)", "S", "Adjoint(S)", "PhaseShift", "GlobalPhase"})
            names = [o.name for o in t.operations]
            return names.count("CNOT")
        c = counts(ops) - (counts(base) if k else 0)
        print(f"{name}: {len(WIRES)} qubits, {c} CNOTs (no ancillas, not optimised)")
    return worst
