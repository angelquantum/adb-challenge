"""Which circuits can run on today's hardware?

Both-pay: the chance that both ADB bonds pay, exactly, on 3 qubits:
  qubit 0 = a shared event happened in the term (shared quake or rain), qubit 1 = Kyrgyz bond
  pays, qubit 2 = Tajik bond pays. A shared event makes both pay; without one they are
  independent. "Good" = both pay, so a Grover step needs one CZ (oracle) and one CCZ (reflection).
Noise: how many Grover steps survive a given two-qubit error rate, and what a noisy both-pay
run would measure. Model: depolarizing noise on the two qubits after every two-qubit gate;
one-qubit and readout errors are left out, so real devices do somewhat worse.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CZ = np.diag([1, 1, 1, -1]).astype(complex)
X = np.array([[0, 1], [1, 0]], complex)


def ry(t: float) -> np.ndarray:
    """RY(t) matrix."""
    return np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]], complex)


def rz(t: float) -> np.ndarray:
    """RZ(t) matrix."""
    return np.diag([np.exp(-1j * t / 2), np.exp(1j * t / 2)])


# ---------------------------------------------------------------- both-pay circuit
def both_pay_model(path: Path) -> tuple[float, np.ndarray, float]:
    """P(shared event), P(each bond pays | no shared event), and the organisers' exact
    P(both pay), from an ADB scenario file."""
    from qjlb.bond import BOND_METHODS, BondModel

    m = BondModel.load(path)
    cfg, years = m.config, m.dimension
    nu = -np.log1p(-np.array(cfg["precipitation_annual_trigger_probability"])) * cfg["precipitation_rate_multiplier"]
    cr = cfg["precipitation_common_rate_share"] * nu.min()
    c, lam = m.earthquake_common_rate, m.earthquake_rates.sum(axis=1)
    shared = 1 - np.exp(-(c + cr) * years)
    pay = 1 - np.exp(-(lam - c + nu - cr) * years)
    exact = BOND_METHODS["exact"](m)["estimates"]["term_joint_attachment_probability"]["estimate"]
    return shared, pay, exact


class Sim:
    """Density matrix of a few qubits; qubit 0 is the leftmost. Counts two-qubit gates.
    err = two-qubit gate error (average infidelity), applied after every CZ."""

    def __init__(self, n: int, err: float) -> None:
        self.n, self.err, self.gates = n, err, 0
        self.rho = np.zeros((2**n, 2**n), complex)
        self.rho[0, 0] = 1

    def one(self, u: np.ndarray, q: int) -> None:
        """One-qubit gate u on qubit q: rho -> U rho U^dagger, U = I x u x I."""
        full = np.kron(np.kron(np.eye(2**q), u), np.eye(2 ** (self.n - q - 1)))
        self.rho = full @ self.rho @ full.conj().T

    def cz(self, a: int, b: int) -> None:
        """CZ is diagonal (+-1), so it is applied as a sign on rows and columns."""
        idx = np.arange(2**self.n)
        both = ((idx >> (self.n - 1 - a)) & 1) & ((idx >> (self.n - 1 - b)) & 1)
        s = 1 - 2.0 * both
        self.rho = s[:, None] * self.rho * s[None, :]
        self.gates += 1
        if self.err:  # two-qubit depolarizing: rho -> (1 - lam) rho + lam (trace over a,b) x I/4
            lam = self.err * 4 / 3
            t = self.rho.reshape((2,) * (2 * self.n))  # one axis per qubit, rows then columns
            ax = [a, b, self.n + a, self.n + b]
            t = np.moveaxis(t, ax, [0, 1, 2, 3])
            red = np.einsum("abab...->...", t)  # partial trace over qubits a, b
            mix = np.einsum("ac,bd,...->abcd...", np.eye(2) / 2, np.eye(2) / 2, red)
            t = np.moveaxis((1 - lam) * t + lam * mix, [0, 1, 2, 3], ax)
            self.rho = t.reshape(2**self.n, 2**self.n)

    def h(self, q: int) -> None:
        """Hadamard."""
        self.one(np.array([[1, 1], [1, -1]], complex) / np.sqrt(2), q)

    def cnot(self, a: int, b: int) -> None:
        """CNOT = H CZ H on the target."""
        self.h(b)
        self.cz(a, b)
        self.h(b)

    def cry(self, theta: float, a: int, b: int) -> None:
        """Controlled RY from two CNOTs and two half-angle RYs."""
        self.one(ry(theta / 2), b)
        self.cnot(a, b)
        self.one(ry(-theta / 2), b)
        self.cnot(a, b)

    def ccz(self, a: int, b: int, c: int) -> None:
        """The standard 6-CNOT Toffoli without its outer Hadamards."""
        t, td = rz(np.pi / 4), rz(-np.pi / 4)
        self.cnot(b, c); self.one(td, c); self.cnot(a, c); self.one(t, c)
        self.cnot(b, c); self.one(td, c); self.cnot(a, c); self.one(t, b); self.one(t, c)
        self.cnot(a, b); self.one(t, a); self.one(td, b); self.cnot(a, b)


def both_pay_probability(shared: float, pay: np.ndarray, k: int, err: float) -> tuple[float, int]:
    """P(both = 1) after k Grover steps, and the number of two-qubit gates."""
    ts = 2 * np.arcsin(np.sqrt(shared))
    t0 = [2 * np.arcsin(np.sqrt(x)) for x in pay]
    s = Sim(3, err)

    def A() -> None:
        """Load the shared event, then each bond (pays for sure if the event happened)."""
        s.one(ry(ts), 0)
        for q in (1, 2):  # no shared event: RY(t0); shared event: RY(pi), the bond pays
            s.one(ry(t0[q - 1]), q)
            s.cry(np.pi - t0[q - 1], 0, q)

    def Ad() -> None:
        """A^dagger: the gates of A reversed and inverted."""
        for q in (2, 1):
            s.cry(-(np.pi - t0[q - 1]), 0, q)
            s.one(ry(-t0[q - 1]), q)
        s.one(ry(-ts), 0)

    A()
    for _ in range(k):
        s.cz(1, 2)  # oracle: sign flip on "both pay"
        Ad()
        for q in range(3):  # reflection about |000>: X, CCZ, X
            s.one(X, q)
        s.ccz(0, 1, 2)
        for q in range(3):
            s.one(X, q)
        A()
    d = np.real(np.diag(s.rho))
    return d[0b011] + d[0b111], s.gates  # both bonds pay, with or without the shared event


# ---------------------------------------------------------------- noise
def accuracy(
    shared: float, pay: np.ndarray, p: float, err: float, ks: list[int], shots: int, seeds: int = 400
) -> tuple[float, int]:
    """Relative error of the estimate when the decay of the signal is fitted along with p:
    P_k = 1/4 + r^k (sin^2((2k+1) theta) - 1/4), r unknown. Returns error and queries spent."""
    probs = np.array([both_pay_probability(shared, pay, k, err)[0] for k in ks])
    th = np.arcsin(np.sqrt(np.linspace(0.6 * p, 1.5 * p, 901)))
    rs = np.linspace(0.6, 1, 161) if err else np.array([1.0])
    ideal = np.sin((2 * np.array(ks)[:, None] + 1) * th) ** 2
    model = 0.25 + rs[:, None, None] ** np.array(ks)[None, :, None] * (ideal[None] - 0.25)
    model = np.clip(model, 1e-9, 1 - 1e-9)
    lg, lm = np.log(model), np.log(1 - model)
    rng, est = np.random.default_rng(0), []
    for _ in range(seeds):
        h = rng.binomial(shots, probs)
        ll = np.einsum("k,rkt->rt", h, lg) + np.einsum("k,rkt->rt", shots - h, lm)
        est.append(np.sin(th[np.unravel_index(ll.argmax(), ll.shape)[1]]) ** 2)
    e = np.sqrt(np.mean((np.array(est) / p - 1) ** 2))
    return e, shots * int(sum(2 * k + 1 for k in ks))


# ---------------------------------------------------------------- run
def run(data_dir: Path, out: Path, scenario: Path | None = None) -> dict:
    """Check the 3-qubit circuit, then simulate noisy runs; write hardware.json.
    scenario defaults to <harness>/scenarios/adb-base.json (next to data_dir)."""
    scenario = scenario or data_dir.parent / "scenarios" / "adb-base.json"
    shared, pay, exact = both_pay_model(scenario)
    p = shared + (1 - shared) * pay.prod()
    print(f"both pay: P(shared event) = {shared:.5f}, P(pays | none) = {pay[0]:.5f}, {pay[1]:.5f}")
    print(f"  3-qubit model {p:.8f}, organisers' exact {exact:.8f} -> {'pass' if abs(p - exact) < 1e-12 else 'FAIL'}")
    th = np.arcsin(np.sqrt(p))
    gap = max(abs(both_pay_probability(shared, pay, k, 0)[0] - np.sin((2 * k + 1) * th) ** 2) for k in range(13))
    gA, gQ = both_pay_probability(shared, pay, 0, 0)[1], both_pay_probability(shared, pay, 1, 0)[1] - both_pay_probability(shared, pay, 0, 0)[1]
    print(f"  circuit against sin^2((2k+1) theta), k up to 12: largest gap {gap:.1e} -> {'pass' if gap < 1e-9 else 'FAIL'}; {gA} + {gQ} k two-qubit gates")
    curve = {str(e): [both_pay_probability(shared, pay, k, e)[0] for k in range(25)] for e in (0.0, 0.001, 0.003, 0.013)}
    print("\nnoise: both-pay run, 2,000 shots at each k")
    result = dict(p=p, exact=exact, gates=[gA, gQ], curve=curve, runs=[])
    for e in (0.0, 0.001, 0.003, 0.013):
        for ks in ([0], [0, 1, 2], [0, 1, 2, 4], [0, 1, 2, 4, 8], [0, 1, 2, 4, 8, 16]):
            err, q = accuracy(shared, pay, p, e, ks, 2000)
            mc = np.sqrt((1 - p) / p / q)
            print(f"  gate error {e:.1%}, k = {ks}: error {err:.2%} with {q:,} queries; sampling with as many queries {mc:.2%}")
            result["runs"].append(dict(err=e, ks=ks, error=err, queries=q, sampling=mc))
    out.mkdir(exist_ok=True)
    (out / "hardware.json").write_text(json.dumps(result, indent=1, default=float))
    return result
