"""Tests for the simulation loader (independent inputs + reversible arithmetic).

Validation chain:
1. every Block's gates equal its classical action on random basis states (n = 1 and n = 2);
2. full gate-level statevector at n = 1 (19-23 qubits) reproduces the exact amplitudes;
3. propagating the whole input support through the actions at n = 2 (30-35 qubits, beyond
   the statevector) reproduces the exact amplitudes, for every scenario and horizon;
4. IQAE on the n = 1 circuit returns an interval that contains the exact value.
"""
import dataclasses

import numpy as np
import pennylane as qml
import pytest

from classical import SCENARIOS
from quantum.iqae import hit_probability, iqae
from quantum.monolithic.circuits import CircuitSampler, objective_probability
from quantum.monolithic.simulation_loader import SimulationLoader
from quantum.portfolio import TARGETS, adb_portfolio


def _run_block_on_basis(block, work, bits_in: np.ndarray) -> np.ndarray:
    """Apply the block's gates to one basis state on a compact register; return the output bits."""
    wires = sorted(set(block.wires) | set(work))
    local = {w: k for k, w in enumerate(wires)}
    ops = [qml.map_wires(op, local) for op in block.ops]
    state = [int(bits_in[w]) for w in wires]
    dev = qml.device("lightning.qubit", wires=len(wires))
    tape = qml.tape.QuantumScript([qml.BasisState(np.array(state), wires=range(len(wires))), *ops],
                                  [qml.probs(wires=range(len(wires)))])
    probs = qml.execute((tape,), dev, diff_method=None)[0]
    k = int(np.argmax(probs))
    assert probs[k] == pytest.approx(1.0, abs=1e-9), f"{block.name}: output is not a basis state"
    out = bits_in.copy()
    for j, w in enumerate(wires):
        out[w] = (k >> (len(wires) - 1 - j)) & 1
    return out


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("target", TARGETS)
def test_block_gates_match_actions(n, target):
    sl = SimulationLoader(adb_portfolio(n))
    blocks, _, _, nq, work = sl.target_blocks(target)
    rng = np.random.default_rng(7)
    for block in sl.blocks + blocks:
        for _ in range(12):
            bits = rng.integers(0, 2, size=(1, nq), dtype=np.uint8)
            bits[0, list(work)] = 0
            bits[0, sl.core_qubits:] = 0  # target registers start fresh (zero) inside A
            expected = bits.copy()
            block.action(expected)
            got = _run_block_on_basis(block, work, bits[0])
            np.testing.assert_array_equal(got, expected[0], err_msg=block.name)
            assert not got[list(work)].any(), f"{block.name}: work wires not returned to zero"


def test_inputs_load_their_marginals():
    sl = SimulationLoader(adb_portfolio(1))
    for inp in sl.inputs:
        dev = qml.device("default.qubit", wires=inp.wires)
        tape = qml.tape.QuantumScript(list(inp.ops), [qml.probs(wires=tuple(reversed(inp.wires)))])
        probs = qml.execute((tape,), dev, diff_method=None)[0]  # reversed: index = LSB-first value
        np.testing.assert_allclose(probs, inp.probs, atol=1e-12, err_msg=inp.name)


@pytest.mark.parametrize("target", TARGETS)
def test_statevector_n1_matches_exact(target):
    sl = SimulationLoader(adb_portfolio(1))
    A = sl.oracle(target)
    assert objective_probability(A) == pytest.approx(sl.amplitude(target), rel=1e-10)


@pytest.mark.parametrize("years", [1, 3, 10])
@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_propagation_n2_matches_exact(scenario, years):
    pf = dataclasses.replace(adb_portfolio(2, scenario), years=years)
    sl = SimulationLoader(pf)
    for t in TARGETS:
        assert sl.propagate(t) == pytest.approx(sl.amplitude(t), rel=1e-10, abs=1e-15), t


def test_statevector_and_propagation_agree_n1():
    sl = SimulationLoader(adb_portfolio(1))
    for t in ("exceedance", "all_pay"):
        assert objective_probability(sl.oracle(t)) == pytest.approx(sl.propagate(t), rel=1e-10)


def test_qubit_count_is_independent_of_horizon():
    pfs = [dataclasses.replace(adb_portfolio(2), years=y) for y in (1, 3, 10)]
    counts = {SimulationLoader(pf).oracle("exceedance").num_qubits for pf in pfs}
    assert len(counts) == 1


@pytest.mark.parametrize("target", ["all_exhausted", "all_pay"])
def test_grover_powers_follow_sin2_law_n1(target):
    """Garbage (inputs, s, f, flags) is inside the reflection: Q^k A gives sin^2((2k+1) theta)."""
    sl = SimulationLoader(adb_portfolio(1))
    sampler = CircuitSampler(sl.oracle(target), chunk=6)
    theta = np.arcsin(np.sqrt(sl.amplitude(target)))
    for k in range(6):
        assert sampler.probability(k) == pytest.approx(hit_probability(theta, k), abs=1e-10), k


def test_iqae_on_simulation_loader_n1():
    sl = SimulationLoader(adb_portfolio(1))
    res = iqae(CircuitSampler(sl.oracle("all_exhausted")), epsilon=0.001, alpha=0.05, shots=256, rng=11)
    assert res.ci[0] - 1e-12 <= sl.amplitude("all_exhausted") <= res.ci[1] + 1e-12