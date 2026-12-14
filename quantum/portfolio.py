"""Extend the two-country loss model to an arbitrary number of countries.

Countries are independent once we know the shared shocks: how many earthquakes each shared
source produced and whether shared rain occurred. By default one source hits every country
(the brief's model): 10 shock states z = 2K + J. With `groups`, each source hits only its
member countries (a fault line, a basin), so the state is (K_1..K_G, J): 2 * 5^G states.
K_g is capped at 4 because four shared quakes exhaust every member's sub-limit. Each
country keeps its contract rates (brief step 3): its own-only events are what is left after
its groups. A group's quakes pay with the member's own size mix w_i unless the group gives
its own sizes (shared catalogue events tend to be larger). The exact solver, the samplers
and distributed IQAE all use this factorization.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import expm
from scipy.stats import poisson

from classical import TARGETS as BRIEF_TARGETS
from classical import Scenario, compound_poisson_rates, get_scenario

K_CAP = 4  # K >= 4 regional quakes exhaust every earthquake sub-limit
N_SHOCK = 10  # shock states z = 2K + J
N_OUTCOME = 10  # country outcomes x = 2q + r
X_EXHAUSTED = 9  # q = 4, r = 1: the country's full principal is lost
MAX_GRID = 2_000_000  # loss grid cells; beyond this the exact solver uses the actual loss values

TARGETS = ("expected_loss", "all_pay", "exceedance", "stop_loss", "all_exhausted")
LABELS = {
    "expected_loss": "E[L]",
    "all_pay": "P(all pay)",
    "exceedance": "P(L > T)",
    "stop_loss": "E[(L - T)+]",
    "all_exhausted": "P(all exhausted)",
}
# At n = 2 the generalised targets are the brief's five focus targets (Table 3).
TO_BRIEF = dict(zip(TARGETS, BRIEF_TARGETS, strict=True))
PROBABILITY_TARGETS = ("all_pay", "exceedance", "all_exhausted")


@dataclass(frozen=True)
class Country:
    name: str
    eq_tail: tuple[float, ...]  # annual P(EQ payout >= 25/50/75/100% of the sub-limit)
    rho: float  # P(other country triggers | this one triggers), same quake
    rain_prob: float = 0.02  # annual precipitation trigger probability q
    eq_limit: float = 70e6
    rain_limit: float = 10e6

    @property
    def principal(self) -> float:
        return self.eq_limit + self.rain_limit


@dataclass(frozen=True)
class Portfolio:
    countries: tuple[Country, ...]
    eq_m: float = 1.0  # shared earthquake multiplier m (eq. 4)
    eq_freq: float = 1.0  # multiplies every earthquake rate (payment frequency)
    rain_m: float = 1.0  # precipitation rate multiplier
    rain_share: float = 0.25  # c_r = share * min_i mu_i
    years: int = 3
    threshold: float = 80e6  # T
    # shared quake sources: ((member indices), rate per year[, sizes]); None = one source over
    # all countries at rate c. sizes[j] = P(1..4 quarter steps) in member j; default w_i.
    groups: tuple[tuple, ...] | None = None

    @property
    def n(self) -> int:
        return len(self.countries)

    @property
    def total_principal(self) -> float:
        return float(sum(c.principal for c in self.countries))

    def rates(self):
        """(lambda[i, k], Lambda[i], c, mu[i], c_r)."""
        lam, Lam = zip(*(compound_poisson_rates(c.eq_tail) for c in self.countries), strict=True)
        lam, Lam = self.eq_freq * np.array(lam), self.eq_freq * np.array(Lam)
        c = self.eq_m * float(np.mean([ci.rho * L for ci, L in zip(self.countries, Lam, strict=True)]))
        if not 0 <= c <= Lam.min():
            raise ValueError(f"shared EQ rate c={c:.4g} must lie in [0, min Lambda={Lam.min():.4g}]")
        mu = np.array([-np.log(1 - ci.rain_prob) * self.rain_m for ci in self.countries])
        return np.array(lam), Lam, c, mu, self.rain_share * mu.min()


    def quake_sources(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Shared quake sources and what is left for each country:
        A[g, i] membership, rate[g] per year, size[g, i, k-1] = P(k quarter steps in member i)
        and own[i, k-1] = rate of country i's own-only events paying k steps."""
        lam, Lam, c, _, _ = self.rates()
        w = lam / Lam[:, None]
        groups = [(range(self.n), c)] if self.groups is None else self.groups
        A = np.zeros((len(groups), self.n), dtype=int)
        rate = np.array([g[1] for g in groups], dtype=float).reshape(-1)
        size = np.zeros((len(groups), self.n, K_CAP))
        for g, grp in enumerate(groups):
            members = list(grp[0])
            A[g, members] = 1
            size[g, members] = np.asarray(grp[2], dtype=float) if len(grp) > 2 else w[members]
        own = lam - np.einsum("g,gik->ik", rate, size)
        if (rate < 0).any() or (own < -1e-12).any():
            raise ValueError("shared quake rates must be >= 0 and leave each country nonnegative own rates")
        return A, rate, size, np.maximum(own, 0.0)


def adb_portfolio(n: int, scenario: str | Scenario = "adb-base") -> Portfolio:
    """n countries alternating the brief's Kyrgyz Republic and Tajikistan parameters.

    The threshold scales with the portfolio: T = half the total principal (USD 80m at n = 2).
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    s = get_scenario(scenario)
    proto = (Country("KGZ", s.eq_tail_1, s.cond_2_given_1, s.pr_annual_prob, s.eq_limit, s.pr_limit),
             Country("TJK", s.eq_tail_2, s.cond_1_given_2, s.pr_annual_prob, s.eq_limit, s.pr_limit))
    countries = tuple(replace(proto[i % 2], name=f"{proto[i % 2].name}{i // 2 + 1}") for i in range(n))
    return Portfolio(countries, eq_m=s.eq_m, rain_m=s.pr_m, rain_share=s.pr_cr, years=s.years,
                     threshold=s.threshold * n / 2)


def _own_eq_pmf(lam_own: np.ndarray, years: int) -> np.ndarray:
    """Capped quarter steps (0..4) from the country's own-only compound-Poisson stream."""
    G = np.zeros((5, 5))
    for a in range(5):
        for k in range(1, 5):
            G[a, min(a + k, 4)] += lam_own[k - 1]
    np.fill_diagonal(G, 0.0)
    np.fill_diagonal(G, -G.sum(axis=1))
    return expm(years * G)[0]


def _add_event(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Add one event of size k ~ w (k = 1..4) to a capped step count p over 0..4."""
    out = np.zeros(5)
    for a in range(5):
        for k in range(1, 5):
            out[min(a + k, 4)] += p[a] * w[k - 1]
    return out


MAX_SHOCK_STATES = 2 * 5**8  # exact listing limit: beyond this many shock states use sampling


def _cap_conv(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """pmf of min(X + Y, 4) for independent X, Y on 0..4 (last axis; other axes broadcast)."""
    out = np.zeros(np.broadcast_shapes(x.shape, y.shape))
    for a in range(K_CAP + 1):
        for b in range(K_CAP + 1):
            out[..., min(a + b, K_CAP)] += x[..., a] * y[..., b]
    return out


def shock_model(pf: Portfolio) -> tuple[np.ndarray, np.ndarray]:
    """(P(z) over the shock states, cond[i, z, x] = P(country i outcome x | z)).
    z = 2 * (K_1 + 5 K_2 + 25 K_3 + ...) + J, so one source gives z = 2K + J (10 states)."""
    _, _, _, mu, c_r = pf.rates()
    A, rate, size, own = pf.quake_sources()
    G, Y = len(rate), pf.years
    if 2 * 5**G > MAX_SHOCK_STATES:
        raise ValueError(f"{G} shared sources = {2 * 5**G:,} shock states: too many to list exactly")
    pK = np.array([poisson.pmf(np.arange(K_CAP), r * Y) for r in rate]).reshape(G, K_CAP)
    pK = np.column_stack([pK, np.maximum(0.0, 1 - pK.sum(axis=1))])  # K >= 4 lumped into 4
    Ks = np.array(list(itertools.product(range(K_CAP + 1), repeat=G)), dtype=int).reshape(5**G, G)[:, ::-1]
    pKs = np.prod(pK[np.arange(G), Ks], axis=1) if G else np.ones(1)
    pJ = np.array([np.exp(-c_r * Y), -np.expm1(-c_r * Y)])
    pz = np.outer(pKs, pJ).ravel()

    cond = np.zeros((pf.n, 5**G, 2, 5, 2))  # [i, K_1..K_G (K_1 fastest), J, q, r]
    for i in range(pf.n):
        quake = _own_eq_pmf(own[i], Y)[None, :]  # quake steps given the counts of groups so far
        for g in range(G):
            if A[g, i]:  # pw[K] = steps after K events of this group's size in country i
                pw = [np.eye(K_CAP + 1)[0]]
                for _ in range(K_CAP):
                    pw.append(_add_event(pw[-1], size[g, i]))
                quake = _cap_conv(quake[None, :, :], np.array(pw)[:, None, :])
            else:
                quake = np.broadcast_to(quake, (K_CAP + 1,) + quake.shape)
            quake = quake.reshape(-1, K_CAP + 1)  # K_g becomes the slowest index
        p_own = -np.expm1(-(mu[i] - c_r) * Y)
        cond[i, :, 0] = quake[:, :, None] * np.array([1 - p_own, p_own])
        cond[i, :, 1] = quake[:, :, None] * np.array([0.0, 1.0])
    return pz, cond.reshape(pf.n, len(pz), N_OUTCOME)


def rain_of(pf: Portfolio) -> tuple[np.ndarray, np.ndarray, float]:
    """Rain over the term: P(shared rain J = 0, 1), p_own[i] = P(country i's own rain
    triggers) and the rain sub-limit (must be the same for every country)."""
    _, _, _, mu, c_r = pf.rates()
    limits = {c.rain_limit for c in pf.countries}
    if len(limits) != 1:
        raise ValueError("rain_of needs one rain sub-limit for all countries")
    Y = pf.years
    return np.array([np.exp(-c_r * Y), -np.expm1(-c_r * Y)]), -np.expm1(-(mu - c_r) * Y), limits.pop()


def outcome_losses(pf: Portfolio) -> np.ndarray:
    """loss[i, x]: principal loss of country i for term outcome x = 2q + r (brief eq. 7)."""
    q, r = np.arange(N_OUTCOME) // 2, np.arange(N_OUTCOME) % 2
    return np.array([c.eq_limit * q / 4 + c.rain_limit * r for c in pf.countries])


def loss_unit(pf: Portfolio) -> float:
    """Largest unit u such that every country loss is an integer multiple of u (USD 2.5m)."""
    return float(math.gcd(*[round(c.eq_limit / 4) for c in pf.countries],
                          *[round(c.rain_limit) for c in pf.countries]))


def loss_distribution(pf: Portfolio) -> tuple[np.ndarray, np.ndarray]:
    """Exact portfolio loss law: (loss values in USD, probabilities), cost O(10 n^2) on a grid
    of the common loss unit; on the actual loss values when that grid would be too large."""
    pz, cond = shock_model(pf)
    u = loss_unit(pf)
    units = np.rint(outcome_losses(pf) / u).astype(int)
    size = int(units[:, X_EXHAUSTED].sum()) + 1
    if size > MAX_GRID:  # limits share no useful unit
        return _sparse_loss_distribution(pf, pz, cond)
    pmf = np.zeros(size)
    for z in np.flatnonzero(pz > 0):
        cur = np.ones(1)
        for i in range(pf.n):
            ci = np.zeros(units[i].max() + 1)
            np.add.at(ci, units[i], cond[i, z])
            cur = np.convolve(cur, ci)
        pmf[: len(cur)] += pz[z] * cur
    return np.arange(size) * u, pmf


def _sparse_loss_distribution(pf: Portfolio, pz: np.ndarray, cond: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """loss_distribution by convolution over the loss values that occur (no grid)."""
    loss, vals_all, probs_all = outcome_losses(pf), [], []
    for z in np.flatnonzero(pz > 0):
        vals, prob = np.zeros(1), np.ones(1)
        for i in range(pf.n):
            vals, inv = np.unique((vals[:, None] + loss[i][None, :]).ravel(), return_inverse=True)
            prob = np.bincount(inv.ravel(), weights=np.outer(prob, cond[i, z]).ravel())
        vals_all.append(vals)
        probs_all.append(pz[z] * prob)
    vals, inv = np.unique(np.concatenate(vals_all), return_inverse=True)
    return vals, np.bincount(inv.ravel(), weights=np.concatenate(probs_all))


def exact_targets(pf: Portfolio) -> dict[str, float]:
    """The five generalised targets, exactly (reduce to the brief's Table 5 at n = 2)."""
    pz, cond = shock_model(pf)
    L, pmf = loss_distribution(pf)
    T = pf.threshold
    return {
        "expected_loss": float(pmf @ L),
        "all_pay": float(pz @ np.prod(1 - cond[:, :, 0], axis=0)),
        "exceedance": float(pmf[L > T + 0.5].sum()),
        "stop_loss": float(pmf @ np.maximum(L - T, 0.0)),
        "all_exhausted": float(pz @ np.prod(cond[:, :, X_EXHAUSTED], axis=0)),
    }


class PortfolioModel:
    """Everything the samplers and the oracles need, computed once per portfolio."""

    def __init__(self, pf: Portfolio):
        self.pf = pf
        self.n = pf.n
        self.pz, self.cond = shock_model(pf)
        self.loss = outcome_losses(pf)
        self.T = pf.threshold
        self.total = pf.total_principal
        self.exact = np.array(list(exact_targets(pf).values()))

    def scale(self, k: int) -> float:
        """Normaliser mapping target k to an amplitude in [0, 1]: f_max of its payoff."""
        return {0: self.total, 3: self.total - self.T}.get(k, 1.0)

    def amplitude(self, k: int) -> float:
        return float(self.exact[k] / self.scale(k))

    def values(self, x: np.ndarray) -> np.ndarray:
        """x: (N, n) outcomes -> (N, 5) per-path target values."""
        Li = self.loss[np.arange(self.n)[None, :], x]
        L = Li.sum(axis=1)
        return np.column_stack([
            L,
            (Li > 0.5).all(axis=1),
            L > self.T + 0.5,
            np.maximum(L - self.T, 0.0),
            (x == X_EXHAUSTED).all(axis=1),
        ]).astype(float)


def brute_force(pf: Portfolio) -> dict[str, float]:
    """Targets from the full joint chains on 5^n x 2^n states (small n only)."""
    if pf.n > 5:
        raise ValueError("brute force is limited to n <= 5")
    _, _, _, mu, c_r = pf.rates()
    A_src, rate, size, own = pf.quake_sources()
    n, Y = pf.n, pf.years

    states = list(itertools.product(range(5), repeat=n))
    index = {s: k for k, s in enumerate(states)}
    G = np.zeros((len(states), len(states)))
    sources = []  # per source: (rate, members, [(sizes, prob)])
    for g, (a, r) in enumerate(zip(A_src, rate, strict=True)):
        members = np.flatnonzero(a)
        combos = list(itertools.product(range(1, 5), repeat=len(members)))
        sources.append((r, members, [(ks, np.prod([size[g, i, k - 1] for i, k in zip(members, ks)]))
                                     for ks in combos]))
    for s in states:
        i0 = index[s]
        for i in range(n):
            for k in range(1, 5):
                t = list(s)
                t[i] = min(t[i] + k, 4)
                G[i0, index[tuple(t)]] += own[i, k - 1]
        for r, members, combos in sources:
            if r <= 0:
                continue
            for ks, pk in combos:
                t = list(s)
                for i, k in zip(members, ks):
                    t[i] = min(t[i] + k, 4)
                G[i0, index[tuple(t)]] += r * pk
    np.fill_diagonal(G, 0.0)
    np.fill_diagonal(G, -G.sum(axis=1))
    p_eq = expm(Y * G)[0]

    rstates = list(itertools.product(range(2), repeat=n))
    rindex = {s: k for k, s in enumerate(rstates)}
    R = np.zeros((len(rstates), len(rstates)))
    for s in rstates:
        for i in range(n):
            if s[i] == 0:
                t = list(s)
                t[i] = 1
                R[rindex[s], rindex[tuple(t)]] += mu[i] - c_r
        if c_r > 0 and 0 in s:
            R[rindex[s], rindex[(1,) * n]] += c_r
    np.fill_diagonal(R, -R.sum(axis=1))
    p_r = expm(Y * R)[0]

    A, B = np.array(states), np.array(rstates)
    eq = np.array([ci.eq_limit for ci in pf.countries])
    rn = np.array([ci.rain_limit for ci in pf.countries])
    Li = (eq * A / 4)[:, None, :] + (rn * B)[None, :, :]
    P = np.outer(p_eq, p_r)
    L = Li.sum(-1)
    full = np.array([ci.principal for ci in pf.countries])
    return {
        "expected_loss": float((P * L).sum()),
        "all_pay": float(P[(Li > 0.5).all(-1)].sum()),
        "exceedance": float(P[L > pf.threshold + 0.5].sum()),
        "stop_loss": float((P * np.maximum(L - pf.threshold, 0)).sum()),
        "all_exhausted": float(P[(Li >= full - 0.5).all(-1)].sum()),
    }
