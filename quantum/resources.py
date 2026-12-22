"""Logical resource estimate for an IQAE run.

Measured inputs: Clifford+T counts of the oracle A and of the Grover operator Q (circuits.ft_counts)
and, from the IQAE benchmark, the oracle calls and the deepest Grover power k_max for a target
accuracy. Everything else is an explicit assumption:

* arbitrary rotations are synthesised to precision delta with ~3 log2(1/delta) T gates
  (Ross & Selinger 2016); delta is set so the deepest circuit's total synthesis error is <= 1e-3;
* run time = total T count / logical T rate, at an optimistic 1 MHz and a conservative 10 kHz.
  The shots of one round can run in parallel on several machines; the estimate is serial.
"""
from __future__ import annotations

import numpy as np

T_RATES = (1e6, 1e4)


def rotation_t_cost(rotations: float, budget: float = 1e-3) -> int:
    delta = budget / max(rotations, 1.0)
    return int(np.ceil(3 * np.log2(1 / delta)))


def logical_estimate(qubits: int, t_A: int, rot_A: int, t_Q: int, rot_Q: int, queries: float,
                k_max: float) -> dict:
    rot_deepest = rot_A + k_max * rot_Q
    t_rot = rotation_t_cost(rot_deepest)
    T_A = t_A + rot_A * t_rot
    T_Q = t_Q + rot_Q * t_rot
    deepest = T_A + k_max * T_Q
    total = queries * T_A  # one oracle call ~ one A or A^dagger
    out = dict(logical_qubits=qubits, t_per_rotation=t_rot, T_per_query=T_A, T_per_grover=T_Q,
               T_deepest_circuit=deepest, T_total=total)
    for r in T_RATES:
        out[f"runtime_s_at_{int(r)}Hz"] = total / r
    return out


def t_count(n: int, w: int, K: int, kmax: int, quarters: int = 4, rain: bool = False) -> tuple[float, int, int, int]:
    """T gates, rotations, Toffolis and logical qubits of one call of the simulation loader A
    for n countries in K shared groups of w (payouts in quarters, uncompiled).
    Per source: 2 qubits (0..3 shocks), 3 rotations. Per country: a 3-bit hit counter (w
    additions, computed and undone), 4 payout bits set by counter-controlled RYs (8 rotations),
    an addition into the total. One final comparison. Rotations cost 3 log2(1/delta) T with a
    1e-3 budget over the deepest circuit, a Toffoli 4 T; routing and QEC overhead left out.
    rain: one shared-rain qubit J (1 rotation); per country a rain bit set by an RY controlled
    on J = 0 (2 rotations) and a CNOT from J, and a second addition into the total. The total
    then counts in 2.5m units (quarter = 7, rain = 4), so its register is wider."""
    top = n * (7 * quarters + 4) if rain else n * quarters  # largest total in register units
    bits = int(np.ceil(np.log2(top + 1)))  # width of the total-loss register
    rotations = 3 * K + 32 * n + (1 + 2 * n if rain else 0)
    toffoli = n * (2 * 3 * w + 3 + bits * (2 if rain else 1)) + bits
    delta_s = 1e-3 / (rotations * (2 * kmax + 1))  # error per rotation
    t = rotations * 3 * np.log2(1 / delta_s) + 4 * toffoli
    qubits = 2 * K + 6 + 7 * n + 2 * bits + 1 + (1 + n if rain else 0)
    return t, rotations, toffoli, qubits


def t_count_rb(n: int, w: int, K: int, kmax: int, patterns: int) -> tuple[float, int, int, int]:
    """T gates, rotations, Toffolis and logical qubits of one call of the RB+IQAE loader U_S
    (figure 13): land the shocks, count hits per country, histogram of hit counts, look-up R_y
    on the flag. No payout registers, no adder, no rain qubits: payouts and rain are averaged
    inside f(pattern), which the look-up loads.
    Shocks as t_count (2 qubits, 3 rotations per source). Per country a 3-bit hit counter
    (w additions, computed and undone, 3 Toffolis each) sorted into the histogram: how many
    countries were hit 1, 2, 3 and 4+ times, 4 registers of ceil(log2(n + 1)) bits, one
    controlled increment of about bits + 2 Toffolis per country and bin. Look-up: unary
    iteration over the `patterns` histograms the shocks can leave (4 T each, loaded and
    unloaded) writes the angle into b bits, b from the same rotation budget as t_count; a
    phase-gradient addition (2b Toffolis) turns it into R_y on the flag."""
    rotations = 3 * K + 1
    delta_s = 1e-3 / (rotations * (2 * kmax + 1))
    b = int(np.ceil(np.log2(1 / delta_s)))  # angle bits
    bits = int(np.ceil(np.log2(n + 1)))  # one histogram bin
    toffoli = n * (2 * 3 * w + 4 * (bits + 2)) + 2 * b
    t = 3 * K * 3 * np.log2(1 / delta_s) + 4 * toffoli + 2 * 4 * patterns
    qubits = 2 * K + 3 * n + 4 * bits + 1 + 2 * b + int(np.ceil(np.log2(max(patterns, 2))))
    return t, rotations, toffoli, qubits
