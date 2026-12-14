"""Stratified IQAE on real (simulated) circuits, 3 countries.

Same portfolio as circuit_small.py, but the number of shared shocks S is fixed: each shock
gets a 2-qubit pointer to one of the 3 pairs of neighbours, all equally likely. Payouts in
halves, flag: loss > 75%. Then the method runs end to end: P(S) by formula, S = 0 exactly,
S = 1..3 by IQAE with every measurement probability taken from the simulated circuit.
Wires for S shocks: 2S pointers, 2 hit counter, 6 payout bits, 3 total, 1 flag.
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pennylane as qml
from scipy.stats import poisson

from analysis.model.model_a import TERM_YEARS, contract_rates
from analysis.model.overlap import family
from quantum.monolithic.circuit_small import GROUPS, N, half_steps, increment
from quantum.stratified.iqae import ideal, queries_for

S_MAX = 3
POINTER = [(0, 0), (0, 1), (1, 0)]  # pointer value for each pair of neighbours
THRESHOLD = 5  # out of 6 half-sublimits: loss > 75%


# ---------------------------------------------------------------- model
def exact_given(S: int, half: np.ndarray) -> float:
    """P(flag | S shocks) by listing all 3^S landing spots."""
    total = 0.0
    for spots in itertools.product(range(3), repeat=S):
        hits = [min(sum(c in GROUPS[k] for k in spots), 4) for c in range(N)]
        for pay in itertools.product((0, 1, 2), repeat=N):
            if sum(pay) >= THRESHOLD:
                total += np.prod([half[hits[c], pay[c]] for c in range(N)])
    return total / 3**S


# --------------------------------------------------------------- circuit
class Circuit:
    """The circuit A for exactly S shocks, with wires numbered in order of use."""

    def __init__(self, S: int, half: np.ndarray) -> None:
        any_ = 1 - half[:4, 0]
        self.angles = [2 * np.arcsin(np.sqrt(x)) for x in (any_, half[:4, 2] / any_)]
        w = iter(range(2 * S + 12))  # hands out the next free wire
        self.point = [(next(w), next(w)) for _ in range(S)]
        self.counter = [next(w), next(w)]
        self.bits = [(next(w), next(w)) for _ in range(N)]
        self.total = [next(w) for _ in range(3)]
        self.flag = next(w)
        self.wires = list(range(2 * S + 12))

    def count_hits(self, c: int) -> None:
        """Counter += 1 for every shock whose pointer names a pair containing country c.
        Two-bit increment: flip the high bit if the low bit is 1, then flip the low bit."""
        for hi, lo in self.point:
            for k, g in enumerate(GROUPS):
                if c in g:
                    qml.MultiControlledX(wires=[hi, lo, self.counter[1], self.counter[0]], control_values=[*POINTER[k], 1])
                    qml.MultiControlledX(wires=[hi, lo, self.counter[1]], control_values=POINTER[k])

    def A(self) -> None:
        """State preparation; the flag qubit is 1 when the loss exceeds 75%."""
        for hi, lo in self.point:  # pointer = 00, 01 or 10, each with probability 1/3
            qml.RY(2 * np.arcsin(np.sqrt(1 / 3)), wires=hi)
            qml.ctrl(qml.Hadamard, control=hi, control_values=0)(wires=lo)
        for c in range(N):
            self.count_hits(c)
            for wire, ang in zip(self.bits[c], self.angles):  # RY angle chosen by the counter
                qml.SelectPauliRot(ang, control_wires=self.counter, target_wire=wire, rot_axis="Y")
            qml.adjoint(self.count_hits)(c)
        for half_bit, full_bit in self.bits:  # total += payout in halves
            increment(self.total, [half_bit])
            increment(self.total, [half_bit, full_bit])
        qml.MultiControlledX(wires=[self.total[0], self.total[1], self.flag])  # flag: total 5 or 6
        qml.MultiControlledX(wires=[self.total[0], self.total[2], self.flag])

    def grover(self) -> None:
        """Grover step Q = A S0 A^dagger S_flag."""
        qml.PauliZ(self.flag)
        qml.adjoint(self.A)()
        qml.FlipSign([0] * len(self.wires), wires=self.wires)
        self.A()

    def flag_probs(self, kmax: int) -> np.ndarray:
        """P(flag = 1) after 0..kmax Grover steps, from one state-vector simulation with a
        snapshot of the flag probability after every step."""
        dev = qml.device("lightning.qubit", wires=len(self.wires))

        @qml.qnode(dev)
        def circuit():
            """A, then kmax Grover steps, recording P(flag) after each."""
            self.A()
            qml.Snapshot("0", measurement=qml.probs(wires=self.flag))
            for k in range(1, kmax + 1):
                self.grover()
                qml.Snapshot(str(k), measurement=qml.probs(wires=self.flag))
            return qml.probs(wires=self.flag)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # lightning re-runs the circuit per snapshot
            snaps = qml.snapshots(circuit)()
        return np.array([float(snaps[str(k)][1]) for k in range(kmax + 1)])


# ---------------------------------------------------------------- run
def run(data_dir: Path, out: Path, kmax: int = 30, rel: float = 0.02, runs: int = 100) -> None:
    """Check each S circuit against theory, then compare queries of stratified IQAE (on the
    circuits), IQAE today and plain MC for a 95% interval of +- rel. Writes circuit_strata.json
    (flag probability per k of each S circuit, and the query comparison)."""
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    r = contract_rates(terms, ["average"])[0]
    _, mu, _, _, G = family(N, 2, 0.5, r, TERM_YEARS)
    half = half_steps(G)
    W = poisson.pmf(np.arange(S_MAX + 1), N * mu)
    a = np.array([exact_given(S, half) for S in range(S_MAX + 1)])
    p = W @ a
    print(f"P(loss > 75%), 3 countries = {p:.4e}  (S > {S_MAX} left out: at most {poisson.sf(S_MAX, N * mu):.0e})")

    print(f"\ncheck: circuit against theory, up to {kmax} Grover steps")
    print(f"{'shocks':>7} {'P(S)':>9} {'a_S':>9} {'qubits':>7} {'largest gap':>12}")
    print(f"{0:>7} {W[0]:>9.2e} {a[0]:>9.2e} {'-':>7} {'formula':>12}")
    tables, circuits = [], {}
    for S in range(1, S_MAX + 1):
        circ = Circuit(S, half)
        probs = circ.flag_probs(kmax)
        gap = np.abs(probs - ideal(a[S])(np.arange(kmax + 1))).max()
        tables.append(probs)
        circuits[f"S{S}"] = dict(a=float(a[S]), W=float(W[S]), prob=[float(x) for x in probs], qubits=len(circ.wires), gap=float(gap))
        print(f"{S:>7} {W[S]:>9.2e} {a[S]:>9.2e} {len(circ.wires):>7} {gap:>12.1e}  {'pass' if gap < 1e-9 else 'FAIL'}", flush=True)

    print(f"\nend to end: average queries for a 95% interval of +-{rel:.0%}, {runs} runs each")
    probs = [lambda k, t=t: t[k] for t in tables]  # t=t binds each table now, not the last one
    split = queries_for(W[1:], probs, W[0] * a[0], p, rel, 0, runs, kmax)
    today = queries_for([1.0], [ideal(p)], 0.0, p, rel, 0, runs)
    for name, (calls, k, inside) in (("split by shocks (circuits)", split), ("IQAE today (ideal)", today)):
        print(f"  {name:>26}: {calls:>8,.0f} queries, deepest power {k:>4}, {inside:.0%} of runs inside")
    mc = 1.96**2 * (1 - p) / (p * rel**2)
    print(f"  {'plain MC':>26}: {mc:>8,.0f} paths")
    out.mkdir(parents=True, exist_ok=True)
    end = {name: dict(queries=float(c), kmax=int(k), inside=float(i)) for name, (c, k, i) in (("split", split), ("one", today))}
    (out / "circuit_strata.json").write_text(json.dumps(dict(p=float(p), rel=rel, circuits=circuits, end_to_end=end, plain_mc=mc)))

