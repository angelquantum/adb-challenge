"""Simulation loader: load the independent random inputs, compute the outcomes with adders.

Unlike the cascade in circuits.py, no conditional law P(x | z) is precomputed. Inputs:
shared quake count K (thermometer t_e = [K >= e]) and rain J; per country own quake steps
E_i, shared-quake severities k_{i,e} (capped at 5 - e) and own rain R_i. Then
s_i += k_{i,e} for e <= K, f_i = [s_i >= 4] (cap), r_i = J or R_i. Exact vs shock_model.

LSB first. A leaves garbage wires; A^dagger in the Grover operator undoes them.
Each Block = gates + classical action; propagate() runs the actions to get P exactly
beyond statevector sizes.
"""
from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pennylane as qml
from scipy.stats import poisson

from ..portfolio import K_CAP, TARGETS, Portfolio, PortfolioModel, _own_eq_pmf, loss_unit
from .circuits import Circuit, _cascade, _mcx, multiplexed_ry

S_BITS = 4  # s_i <= 4 + 4 + 3 + 2 + 1 = 14
MARK_CAPS = (4, 3, 2, 1)  # k_{i,e} capped at 5 - e
MARK_BITS = (2, 2, 1, 0)


@dataclass(frozen=True)
class Input:
    """An independent input register: P(register = v) for v encoded LSB-first on `wires`."""
    name: str
    wires: tuple[int, ...]
    probs: np.ndarray
    ops: tuple


@dataclass(frozen=True)
class Block:
    """Reversible step: gates and their action on basis states (bits[:, wire], in place)."""
    name: str
    ops: tuple
    action: Callable[[np.ndarray], None]

    @property
    def wires(self) -> tuple[int, ...]:
        return tuple(sorted({int(w) for op in self.ops for w in op.wires}))


def value(bits: np.ndarray, wires) -> np.ndarray:
    """Integer held on `wires` (LSB first) for every basis state."""
    return sum(bits[:, w].astype(np.int64) << j for j, w in enumerate(wires))


def set_value(bits: np.ndarray, wires, v: np.ndarray) -> None:
    for j, w in enumerate(wires):
        bits[:, w] = (v >> j) & 1


def add_constant(ops: list, reg, c: int, controls=(), values=None) -> None:
    """Add c (mod 2^len(reg)) to `reg`, which must be in the Fourier basis; optional controls."""
    N = 2 ** len(reg)
    for j, w in enumerate(reg):
        angle = 2 * np.pi * ((c * 2**j) % N) / N
        if angle < 1e-12:
            continue
        gate = qml.PhaseShift(angle, wires=w)
        ops.append(qml.ctrl(gate, control=list(controls), control_values=values) if controls else gate)


def qft(reg) -> qml.operation.Operation:
    return qml.QFT(wires=tuple(reversed(reg)))


def _ry(p: float) -> float:
    return 2 * np.arcsin(np.sqrt(np.clip(p, 0.0, 1.0)))


class SimulationLoader:
    """Wire layout, inputs and arithmetic blocks for one portfolio."""

    def __init__(self, pf: Portfolio):
        if pf.groups is not None:
            raise NotImplementedError("the simulation loader models one shared quake source; groups are not supported")
        self.pf, self.n = pf, pf.n
        self.model = PortfolioModel(pf)
        lam, Lam, c, mu, c_r = pf.rates()
        Y = pf.years
        nxt = itertools.count()

        def take(k):
            return tuple(next(nxt) for _ in range(k))

        # ---- shared inputs
        pK = poisson.pmf(np.arange(K_CAP), c * Y)
        pK = np.append(pK, max(0.0, 1 - pK.sum()))
        self.t = take(K_CAP)
        (self.J,) = take(1)
        therm = np.zeros(2**K_CAP)
        therm[(1 << np.arange(K_CAP + 1)) - 1] = pK  # K = k  <->  t_1..t_k = 1
        tail = pK[::-1].cumsum()[::-1]  # P(K >= e), e = 0..4
        ops = [qml.RY(_ry(tail[1]), wires=self.t[0])]
        for e in range(1, K_CAP):
            if tail[e] > 0:
                ops.append(qml.CRY(_ry(tail[e + 1] / tail[e]), wires=(self.t[e - 1], self.t[e])))
        self.inputs = [Input("K", self.t, therm, tuple(ops))]
        pJ = -np.expm1(-c_r * Y)
        self.inputs.append(Input("J", (self.J,), np.array([1 - pJ, pJ]), (qml.RY(_ry(pJ), wires=self.J),)))

        # ---- per-country inputs
        self.s, self.marks, self.R, self.f = [], [], [], []
        for i in range(self.n):
            w = lam[i] / Lam[i]
            s = take(S_BITS)
            marks = [take(b) for b in MARK_BITS]
            (R,) = take(1)
            (f,) = take(1)
            self.s.append(s)
            self.marks.append(marks)
            self.R.append(R)
            self.f.append(f)
            pE = np.zeros(8)
            pE[:5] = _own_eq_pmf((Lam[i] - c) * w, Y)
            self.inputs.append(self._cascade_input(f"E{i}", s[:3], pE))
            for e, (reg, cap) in enumerate(zip(marks, MARK_CAPS, strict=True)):
                if not reg:
                    continue
                pk = np.zeros(2 ** len(reg))
                pk[: cap - 1] = w[: cap - 1]
                pk[cap - 1] = w[cap - 1:].sum()  # value v = k - 1, top value means k >= cap
                self.inputs.append(self._cascade_input(f"k{i},{e + 1}", reg, pk))
            p_own = -np.expm1(-(mu[i] - c_r) * Y)
            self.inputs.append(Input(f"R{i}", (R,), np.array([1 - p_own, p_own]),
                                     (qml.RY(_ry(p_own), wires=R),)))
        self.core_qubits = next(nxt)
        self.blocks = []
        for i in range(self.n):
            self.blocks.append(self._shared_quakes(i))
            self.blocks.append(self._saturation(i))

        u = loss_unit(pf)
        self.u = u
        self.w = [(round(ci.eq_limit / 4 / u), round(ci.rain_limit / u)) for ci in pf.countries]
        self.s_max = sum(4 * wq + wr for wq, wr in self.w)

    @staticmethod
    def _cascade_input(name, wires, probs) -> Input:
        ops = []
        _cascade(ops, [], list(wires), probs[None, :])
        return Input(name, tuple(wires), probs, tuple(ops))

    # ---------------------------------------------------------------- core arithmetic
    def _shared_quakes(self, i: int) -> Block:
        """s_i += sum_{e <= K} k_{i,e}: one QFT, controlled constant adds, one inverse QFT."""
        s, marks, t = self.s[i], self.marks[i], self.t
        ops = [qft(s)]
        for e in range(K_CAP):
            add_constant(ops, s, 1, controls=(t[e],))  # k = 1 + v
            for j, m in enumerate(marks[e]):
                add_constant(ops, s, 2**j, controls=(t[e], m))
        ops.append(qml.adjoint(qft(s)))

        def action(bits):
            add = sum(bits[:, t[e]].astype(np.int64) * (1 + value(bits, marks[e])) for e in range(K_CAP))
            set_value(bits, s, (value(bits, s) + add) % 2**S_BITS)

        return Block(f"s{i} += shared quakes", tuple(ops), action)

    def _saturation(self, i: int) -> Block:
        """f_i ^= [s_i >= 4] = s_i[2] or s_i[3]."""
        s, f = self.s[i], self.f[i]
        ops = (qml.MultiControlledX(wires=(s[2], s[3], f), control_values=[0, 0]), qml.X(wires=f))

        def action(bits):
            bits[:, f] ^= bits[:, s[2]] | bits[:, s[3]]

        return Block(f"f{i} = [s{i} >= 4]", ops, action)

    # ---------------------------------------------------------------- objectives
    def _loss_register(self, start: int) -> tuple[tuple[int, ...], Block]:
        """L += sum_i wq q_i + wr r_i (units of u), with q_i from (s_i, f_i) and r_i = J or R_i."""
        b = int(np.ceil(np.log2(self.s_max + 1)))
        L = tuple(range(start, start + b))
        ops = [qml.Hadamard(wires=x) for x in L]  # QFT|0> (L starts at zero)
        terms = []  # (constant, controls, control values)
        for i, (wq, wr) in enumerate(self.w):
            s, f = self.s[i], self.f[i]
            terms += [(wq, (s[0], f), [1, 0]), (2 * wq, (s[1], f), [1, 0]), (4 * wq, (f,), [1]),
                      (wr, (self.J,), [1]), (wr, (self.J, self.R[i]), [0, 1])]
        for cst, ctrl, vals in terms:
            add_constant(ops, L, cst, ctrl, vals)
        ops.append(qml.adjoint(qft(L)))

        def action(bits):
            tot = value(bits, L)
            for cst, ctrl, vals in terms:
                hit = np.all([bits[:, q] == v for q, v in zip(ctrl, vals, strict=True)], axis=0)
                tot = tot + cst * hit
            set_value(bits, L, tot % 2**b)

        return L, Block("L += loss / u", tuple(ops), action)

    def loss_objective(self, target: str, L) -> np.ndarray:
        """P(objective = 1 | loss register = l) for every l."""
        m = self.model
        Lusd = np.arange(2 ** len(L)) * self.u
        if target == "expected_loss":
            v = Lusd / m.total
        elif target == "exceedance":
            v = (Lusd > m.T + 0.5).astype(float)
        elif target == "stop_loss":
            v = np.maximum(Lusd - m.T, 0.0) / (m.total - m.T)
        else:
            raise ValueError(target)
        v[np.arange(2 ** len(L)) > self.s_max] = 0.0
        return np.clip(v, 0.0, 1.0)

    def target_blocks(self, target: str):
        """(blocks, objective wire, objective table or None, total qubits, work wires)."""
        start = self.core_qubits
        if target in ("expected_loss", "exceedance", "stop_loss"):
            L, block = self._loss_register(start)
            obj = L[-1] + 1
            return [block], obj, (L, self.loss_objective(target, L)), obj + 1, ()
        if target == "all_pay":
            flags = tuple(range(start, start + self.n))
            obj = start + self.n
            anc = tuple(range(obj + 1, obj + 3))
            blocks = []
            for i in range(self.n):
                ctrl = (*self.s[i], self.J, self.R[i])
                ops = (qml.MultiControlledX(wires=(*ctrl, flags[i]), control_values=[0] * len(ctrl),
                                            work_wires=anc), qml.X(wires=flags[i]))

                def act(bits, ctrl=ctrl, p=flags[i]):
                    bits[:, p] ^= np.any(bits[:, list(ctrl)], axis=1)

                blocks.append(Block(f"p{i} = country {i} pays", ops, act))

            def act_obj(bits):
                bits[:, obj] ^= np.all(bits[:, list(flags)], axis=1)

            blocks.append(Block("obj = all pay", (_mcx(flags, obj, anc),), act_obj))
            return blocks, obj, None, obj + 1 + len(anc), anc
        if target == "all_exhausted":
            obj = start
            anc = tuple(range(obj + 1, obj + 3))
            fs = tuple(self.f)
            # AND_i f_i (J or R_i) = AND_i f_i and (J or AND_i R_i): two disjoint MCX terms
            ops = (qml.MultiControlledX(wires=(*fs, self.J, obj), work_wires=anc),
                   qml.MultiControlledX(wires=(*fs, self.J, *self.R, obj),
                                        control_values=[1] * self.n + [0] + [1] * self.n,
                                        work_wires=anc))

            def act(bits):
                allf = np.all(bits[:, list(fs)], axis=1)
                allr = np.all(bits[:, list(self.R)], axis=1)
                bits[:, obj] ^= allf & ((bits[:, self.J] == 1) | ((bits[:, self.J] == 0) & allr))

            return [Block("obj = all exhausted", ops, act)], obj, None, obj + 1 + len(anc), anc
        raise ValueError(f"unknown target {target!r}")

    # ---------------------------------------------------------------- outputs
    def oracle(self, target: str) -> Circuit:
        """A = input loaders + arithmetic + objective, as a circuits.Circuit (IQAE-ready)."""
        blocks, obj, table, nq, work = self.target_blocks(target)
        ops = [op for inp in self.inputs for op in inp.ops]
        ops += [op for blk in self.blocks + blocks for op in blk.ops]
        if table is not None:
            L, v = table
            ops += multiplexed_ry(2 * np.arcsin(np.sqrt(v)), L, obj)
        return Circuit(tuple(ops), nq, obj, work)

    def support(self, width: int) -> tuple[np.ndarray, np.ndarray]:
        """All input basis states with nonzero probability: (bits over `width` wires, weights)."""
        regs = [(inp.wires, np.flatnonzero(inp.probs > 0)) for inp in self.inputs]
        idx = np.array(list(itertools.product(*[range(len(v)) for _, v in regs])), dtype=np.int64)
        bits = np.zeros((len(idx), width), dtype=np.uint8)
        weights = np.ones(len(idx))
        for col, ((wires, vals), inp) in enumerate(zip(regs, self.inputs, strict=True)):
            v = vals[idx[:, col]]
            set_value(bits, wires, v)
            weights *= inp.probs[v]
        return bits, weights

    def propagate(self, target: str) -> float:
        """Exact P(objective = 1) after A, by pushing every input basis state through the actions."""
        blocks, obj, table, nq, _ = self.target_blocks(target)
        bits, weights = self.support(nq)
        for blk in self.blocks + blocks:
            blk.action(bits)
        if table is not None:
            L, v = table
            return float(weights @ v[value(bits, L)])
        return float(weights @ bits[:, obj])

    def amplitude(self, target: str) -> float:
        """The exact amplitude the oracle must produce: exact target / its scale."""
        return self.model.amplitude(TARGETS.index(target))

    def scale(self, target: str) -> float:
        return self.model.scale(TARGETS.index(target))