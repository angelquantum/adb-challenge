"""Model A: ADB-style earthquake contracts for the five real countries.

Earthquakes only, 3-year term. Each earthquake pays 0..4 quarters of a country's sublimit;
quarters add up over the term and stop at 4 (ADB rule, qjlb/bond.py). Earthquake sources
are Poisson: shared sources (rate m_k; given the source, countries are independent) and one
own stream per country. The sources come from either
  pairs    one shared source per set of countries that real events pay together (no fit)
  classes  the shared LCA classes from catalogue/ (their bands end at USD 1.3bn, below the
           UZB and KAZ contract thresholds, so joint payments come out too low)

Checks: exact (condition on shared counts), mc (simulate every quake) and cmc (simulate
only the shared counts, finish exactly) must agree, and a second exact method on all 5^n
states must match. Compared with the real catalogue and with no dependence at all.

The other model/ and compare/ files import the payout helpers and targets defined here.
"""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import poisson

from analysis.catalogue.wb_stats import load_peril
from quantum.portfolio import Country, Portfolio, rain_of

Q = 4  # payout unit is a quarter of the sublimit; 4 = fully paid
SUBLIMIT_USD = 70e6  # earthquake sublimit per country, as in adb_terms.json
TERM_YEARS = 3
T_FRACTIONS = (0.3, 0.5, 0.8)  # portfolio threshold T as a share of all sublimits
COUNT_TAIL = 1e-13  # Poisson tail dropped per shared source in exact()


# --------------------------------------------------- contract terms -> rates
def jump_rates(tail: np.ndarray) -> np.ndarray:
    """Annual P(>= 1, 2, 3, 4 quarters paid) -> rates r_1..r_4 of events paying j quarters.
    Inverts the compound-Poisson series term by term, as earthquake_jump_rates in qjlb/bond.py."""
    p0, p1, p2, p3, _ = -np.diff(np.r_[1, tail, 0])  # P(exactly 0..4 quarters in a year)
    r1 = p1 / p0
    r2 = p2 / p0 - r1**2 / 2
    r3 = p3 / p0 - r1 * r2 - r1**3 / 6
    r = np.array([r1, r2, r3, -np.log(p0) - r1 - r2 - r3])
    if np.any(r < 0):
        raise ValueError("annual probabilities do not give nonnegative jump rates")
    return r


def contract_rates(terms: dict, countries: list[str]) -> np.ndarray:
    """rates[c, j-1] per country. Published for KGZ and TJK; other countries use their average."""
    tails = {c: np.array(v) for c, v in terms["annual_earthquake_exceedance_probabilities"].items()}
    mean = np.mean(list(tails.values()), axis=0)
    return np.array([jump_rates(tails.get(c, mean)) for c in countries])


# ------------------------------------------------- catalogue -> payouts
def loss_thresholds(loss: np.ndarray, row_rate: float, r: np.ndarray) -> np.ndarray:
    """a[c, q-1] = loss whose yearly exceedance rate equals r_q + ... + r_4, so the catalogue
    pays at the contract's rates. All seismic rows have the same rate row_rate, so a rate is
    a number of rows from the top."""
    a = np.empty_like(r)
    for c in range(loss.shape[1]):
        ordered = np.sort(loss[:, c])[::-1]
        for q in range(Q):
            a[c, q] = ordered[int(round(r[c, q:].sum() / row_rate)) - 1]
    return a


def payout_quarters(loss: np.ndarray, a: np.ndarray) -> np.ndarray:
    """J[row, c] = quarters paid by each event: how many thresholds its loss reaches."""
    return np.column_stack(
        [np.searchsorted(a[c], loss[:, c], side="right") for c in range(loss.shape[1])]
    )


# --------------------------------------------------- two ways to get sources
def sources_from_pairs(
    J: np.ndarray, rates: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[int]]]:
    """m[k], q[k, c, j], stream[c, j] and the member countries of each shared source.
    Events paying the same set of >= 2 countries form one shared source; events paying one
    country form its stream. Payout sizes inside a shared source are taken as independent."""
    n = J.shape[1]
    paid = J > 0
    codes = paid @ (1 << np.arange(n))  # set of paying countries as an integer
    m, q, labels, stream = [], [], [], np.zeros((n, Q + 1))
    for code in np.unique(codes[codes > 0]):
        e = codes == code
        members = [c for c in range(n) if code >> c & 1]
        hist = np.array([np.bincount(J[e, c], weights=rates[e], minlength=Q + 1) for c in range(n)])
        if len(members) == 1:
            stream[members[0]] += hist[members[0]]
        else:
            m.append(rates[e].sum())
            q.append(hist / rates[e].sum())
            labels.append(members)
    return np.array(m), np.array(q), stream, labels


def sources_from_classes(
    J: np.ndarray, W: np.ndarray, shared: list[int], background: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """m[k], q[k, c, j] for the shared LCA classes; stream[c, j] = rate of stream-c events
    paying j >= 1 quarters. W[row, k] = rate * P(class k | row) from the LCA fit."""
    n = J.shape[1]
    m = W[:, shared].sum(axis=0)
    q = np.array([[np.bincount(J[:, c], weights=W[:, k], minlength=Q + 1) for c in range(n)]
                  for k in shared]) / m[:, None, None]
    stream = np.array([np.bincount(J[:, c], weights=W[:, background], minlength=Q + 1) for c in range(n)])
    stream[:, 0] = 0.0  # a stream event that pays nothing is no event
    return m, q, stream


RAIN_PROB, RAIN_SHARE = 0.02, 0.25  # brief step 5, applied to every country (no rain data beyond KGZ/TJK)


def pair_sources(data_dir: Path) -> tuple[list[str], np.ndarray, np.ndarray, list[list[int]]]:
    """Countries, shared rates m[k], payout pmfs q[k, c, 0..4] and members of each shared
    source, from the seismic catalogue with thresholds set to the contract rates."""
    countries, rates, loss = load_peril(data_dir, "seismic")
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    J = payout_quarters(loss, loss_thresholds(loss, rates[0], contract_rates(terms, countries)))
    m, q, _, members = sources_from_pairs(J, rates)
    return countries, m, q, members


def average_portfolio(terms: dict, n: int, rain: bool = True) -> Portfolio:
    """n identical countries with the average published contract, no shared quakes; the
    synthetic families use it for their rain (quantum.portfolio.rain_of)."""
    tails = tuple(np.mean(list(terms["annual_earthquake_exceedance_probabilities"].values()), axis=0))
    c = Country("average", eq_tail=tails, rho=0.0, rain_prob=RAIN_PROB if rain else 0.0, eq_limit=SUBLIMIT_USD,
                rain_limit=float(terms["precipitation_sublimit_usd"][0]))
    return Portfolio((c,) * n, rain_share=RAIN_SHARE, years=TERM_YEARS, groups=(),
                     threshold=0.5 * n * SUBLIMIT_USD)


def build_portfolio(data_dir: Path, rain: bool = True, t_fraction: float = 0.5) -> Portfolio:
    """The five real countries as one Portfolio (earthquake + precipitation).
    Quakes: contract rates per country; shared sources = sets of countries real events pay
    together, with their catalogue payout sizes; own-only events are the rest of each
    contract. Rain: the brief's model (2% a year, 25% shared) for every country.
    threshold = t_fraction of all earthquake sub-limits."""
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    countries, m, q, members = pair_sources(data_dir)
    tails = terms["annual_earthquake_exceedance_probabilities"]
    mean = tuple(np.mean(list(tails.values()), axis=0))  # unpublished countries: average contract
    rain_limit = float(terms["precipitation_sublimit_usd"][0])
    cs = tuple(Country(c, eq_tail=tuple(tails.get(c, mean)), rho=0.0, rain_prob=RAIN_PROB if rain else 0.0,
                       eq_limit=SUBLIMIT_USD, rain_limit=rain_limit) for c in countries)
    groups = tuple((tuple(mem), float(m[k]), tuple(map(tuple, q[k, mem, 1:]))) for k, mem in enumerate(members))
    return Portfolio(cs, rain_share=RAIN_SHARE, years=TERM_YEARS, groups=groups,
                     threshold=t_fraction * len(cs) * SUBLIMIT_USD)


# ------------------------------------------- capped payout distributions
def cap_conv(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """pmf of min(X + Y, 4) for independent X, Y on 0..4 (last axis; other axes broadcast)."""
    out = np.zeros(np.broadcast_shapes(x.shape, y.shape))
    for i in range(Q + 1):
        for j in range(Q + 1):
            out[..., min(i + j, Q)] += x[..., i] * y[..., j]
    return out


def powers(q: np.ndarray, M: int) -> np.ndarray:
    """Capped payout after 0..M shocks, each paying with pmf q[c, j]: shape (M + 1, n, 5)."""
    out = np.zeros((M + 1,) + q.shape)
    out[0, :, 0] = 1.0
    for s in range(1, M + 1):
        out[s] = cap_conv(out[s - 1], q)
    return out


def stream_pmf(stream: np.ndarray, years: float) -> np.ndarray:
    """Capped payout per country from its own stream over the term: shape (n, 5)."""
    out = np.zeros_like(stream)
    out[:, 0] = 1.0
    for j in range(1, Q + 1):
        # quarters from size-j events: min(j * N, 4), N ~ Poisson(stream[:, j] * years)
        s = np.zeros_like(stream)
        for c in range(len(stream)):
            top = -(-Q // j)  # ceil(Q / j): this many events already reach the cap
            pr = poisson.pmf(np.arange(top), stream[c, j] * years)
            s[c, j * np.arange(top)] = pr
            s[c, Q] += 1 - pr.sum()
        out = cap_conv(out, s)
    return out


# ---------------------------------------------------------------- targets
def target_names() -> list[str]:
    """Names of the columns returned by targets_given_pmf and targets_of_paths."""
    return (["expected_loss_usd", "all_attached", "all_exhausted", "two_plus_attached"]
            + [f"exceed_{f:.0%}" for f in T_FRACTIONS]
            + [f"stop_loss_usd_{f:.0%}" for f in T_FRACTIONS])


def portfolio_levels(n: int) -> list[float]:
    """Total quarters that equal T, for each T fraction."""
    return [f * n * Q for f in T_FRACTIONS]


# Rain = (P(shared rain J = 0, 1), p_own[c], rain sub-limit USD), from quantum.portfolio.rain_of.
# Rain is independent of earthquakes, and given J the countries' rain is independent, so the
# solvers work in earthquake quarters and rain enters here, exactly, when targets are formed.
# rain=None: earthquakes only, and "exhausted" = all earthquake quarters paid.
Rain = tuple[np.ndarray, np.ndarray, float]


def count_pmf(p: np.ndarray) -> np.ndarray:
    """pmf of how many of the independent events p[..., c] happen (leading axes = cases)."""
    out = np.ones(p.shape[:-1] + (1,))
    for c in range(p.shape[-1]):
        up = np.zeros(out.shape[:-1] + (out.shape[-1] + 1,))
        up[..., :-1] += out * (1 - p[..., c, None])
        up[..., 1:] += out * p[..., c, None]
        out = up
    return out


def rain_states(rain: Rain | None, n: int) -> list[tuple[float, np.ndarray]]:
    """(P(J), P(country c's rain triggers | J)) for J = 0, 1; one dry state without rain."""
    if rain is None:
        return [(1.0, np.zeros(n))]
    pJ, p_own, _ = rain
    return [(pJ[0], p_own), (pJ[1], np.ones(n))]


def loss_targets_of(total: np.ndarray, n: int, rain: Rain | None) -> list[np.ndarray]:
    """Expected loss, P(loss > T) and stop-loss per T, from the pmf of total earthquake
    quarters (last axis). With rain, loss = quarter * a + rain limit * b, b = rain triggers:
    P(loss > T) = sum_b P(b) P(a > T/quarter - b * limit/quarter), the same for stop-loss."""
    unit, s = SUBLIMIT_USD / Q, np.arange(total.shape[-1])
    if rain is None:
        return ([unit * (total @ s)] + [total @ (s > t + 1e-9) for t in portfolio_levels(n)]  # 1e-9: T can be whole
                + [unit * (total @ np.maximum(s - t, 0)) for t in portfolio_levels(n)])
    limit = rain[2]
    cdf, m1 = np.cumsum(total, axis=-1), np.cumsum(total * s, axis=-1)
    E, mass = m1[..., -1], cdf[..., -1, None]  # mass < 1 when a solver dropped unlikely cases
    out = [0.0] * (1 + 2 * len(T_FRACTIONS))
    for pj, pr in rain_states(rain, n):
        R = count_pmf(pr)
        out[0] = out[0] + pj * (unit * E + limit * pr.sum())
        for i, t in enumerate(portfolio_levels(n)):
            x = t - np.arange(n + 1) * limit / unit  # quake quarters still needed, per b
            k = np.floor(x + 1e-9).astype(int)
            kk = np.clip(k, 0, total.shape[-1] - 1)
            tail = np.where(k < 0, mass, np.clip(mass - cdf[..., kk], 0, None))  # P(a > x)
            excess = np.where(k < 0, E[..., None], E[..., None] - m1[..., kk]) - x * tail  # E[(a - x)+]
            out[1 + i] = out[1 + i] + pj * (tail @ R)
            out[1 + len(T_FRACTIONS) + i] = out[1 + len(T_FRACTIONS) + i] + pj * unit * (excess @ R)
    return out


def targets_given_pmf(f: np.ndarray, rain: Rain | None = None) -> np.ndarray:
    """Targets when countries are independent with earthquake payout pmf f[..., c, j];
    leading axes are separate cases. Builds the pmf of the total quarters by adding one
    country at a time; payment counts per rain state from count_pmf."""
    n = f.shape[-2]
    total = np.ones(f.shape[:-2] + (1,))  # pmf of total quarters so far
    for c in range(n):
        new = np.zeros(total.shape[:-1] + (total.shape[-1] + Q,))
        for j in range(Q + 1):
            new[..., j : j + total.shape[-1]] += total * f[..., c, j, None]
        total = new
    attached, exhausted, two_plus = 0.0, 0.0, 0.0
    for pj, pr in rain_states(rain, n):
        pays = count_pmf(1 - f[..., 0] * (1 - pr))  # a country pays: quake or rain
        attached = attached + pj * pays[..., n]
        two_plus = two_plus + pj * pays[..., 2:].sum(axis=-1)
        exhausted = exhausted + pj * (f[..., Q] * (pr if rain is not None else 1.0)).prod(axis=-1)
    loss = loss_targets_of(total, n, rain)
    return np.stack([loss[0], attached, exhausted, two_plus] + loss[1:], axis=-1)


def sample_rain(rain: Rain, paths: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Rain triggers r[path, c]: shared rain (all countries) or the country's own."""
    pJ, p_own, _ = rain
    return (rng.random(paths) < pJ[1])[:, None] | (rng.random((paths, n)) < p_own)


def targets_of_paths(x: np.ndarray, r: np.ndarray | None = None, rain_limit: float = 0.0) -> np.ndarray:
    """Targets for simulated payouts x[path, c] in quarters (and rain triggers r), one row per path."""
    n, unit = x.shape[1], SUBLIMIT_USD / Q
    wet = np.zeros_like(x, dtype=bool) if r is None else r
    loss = unit * x.sum(axis=1) + rain_limit * wet.sum(axis=1)
    pays = (x > 0) | wet
    full = (x == Q) & (wet if r is not None else True)
    out = [loss, pays.all(axis=1), full.all(axis=1), pays.sum(axis=1) >= 2]
    out += [loss > unit * t + 1e-3 for t in portfolio_levels(n)]  # 1e-3 USD: T can be reached exactly
    out += [np.maximum(loss - unit * t, 0) for t in portfolio_levels(n)]
    return np.column_stack(out).astype(float)


# ------------------------------------------------------- exact, mc, cmc
def count_cases(m: np.ndarray, years: float, tail: float = COUNT_TAIL) -> tuple[np.ndarray, np.ndarray]:
    """Every combination of shared-source counts (rows) and its Poisson probability.
    Each source is cut where its Poisson tail drops below `tail`."""
    tops = [int(poisson.isf(tail, r * years)) + 1 for r in m]
    counts = np.array(list(itertools.product(*[range(t + 1) for t in tops])), dtype=int)
    w = np.prod([poisson.pmf(counts[:, k], m[k] * years) for k in range(len(m))], axis=0)
    return counts, w


def conditional_pmf(
    counts: np.ndarray, m: np.ndarray, q: np.ndarray, stream: np.ndarray, years: float
) -> np.ndarray:
    """Payout pmf f[case, country, quarters] given the shared-source counts of each case."""
    f = np.broadcast_to(stream_pmf(stream, years), (len(counts),) + stream.shape)
    for k in range(len(m)):
        # powers(...)[counts[:, k]] picks, per case, the payout after that many shocks of k
        f = cap_conv(f, powers(q[k], int(counts[:, k].max()))[counts[:, k]])
    return f


def conditional_targets(
    counts: np.ndarray, m: np.ndarray, q: np.ndarray, stream: np.ndarray, years: float, rain: Rain | None = None
) -> np.ndarray:
    """Exact targets given the shared-source counts, one row of counts per case."""
    return targets_given_pmf(conditional_pmf(counts, m, q, stream, years), rain)


def exact(
    m: np.ndarray, q: np.ndarray, stream: np.ndarray, years: float, rain: Rain | None = None
) -> tuple[np.ndarray, int]:
    """Sum over all shared-source counts, weighted by their Poisson probability.
    Returns the targets and the number of count combinations."""
    counts, w = count_cases(m, years)
    return w @ conditional_targets(counts, m, q, stream, years, rain), len(counts)


def mc(
    m: np.ndarray, q: np.ndarray, stream: np.ndarray, years: float, paths: int, rng: np.random.Generator,
    rain: Rain | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Plain Monte Carlo of every earthquake: mean and standard error of each target."""
    n = stream.shape[0]
    x = np.zeros((paths, n), dtype=np.int64)
    jq = np.arange(Q + 1)
    for k in range(len(m)):
        N = rng.poisson(m[k] * years, size=paths)  # shared by all countries
        for c in range(n):
            # split the N shocks by payout size, then sum the quarters
            x[:, c] += rng.multinomial(N, q[k, c]) @ jq
    for c in range(n):
        x[:, c] += rng.poisson(stream[c] * years, size=(paths, Q + 1)) @ jq
    r = sample_rain(rain, paths, n, rng) if rain is not None else None
    g = targets_of_paths(np.minimum(x, Q), r, rain[2] if rain is not None else 0.0)
    return g.mean(axis=0), g.std(axis=0, ddof=1) / np.sqrt(paths)


def cmc(
    m: np.ndarray, q: np.ndarray, stream: np.ndarray, years: float, paths: int, rng: np.random.Generator,
    rain: Rain | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Conditional MC: sample only the shared counts, finish each exactly. Repeated count
    vectors are solved once (np.unique) and weighted by how often they were drawn."""
    counts = np.column_stack([rng.poisson(r * years, size=paths) for r in m])
    cells, reps = np.unique(counts, axis=0, return_counts=True)
    g = conditional_targets(cells, m, q, stream, years, rain)
    mean = reps @ g / paths
    var = reps @ (g - mean) ** 2 / (paths - 1)
    return mean, np.sqrt(var / paths)


# ------------------------------------------------ independent exact check
def state_space_exact(vectors: np.ndarray, rates: np.ndarray, years: float) -> np.ndarray:
    """Second exact method, from event payout vectors and their rates only: compound Poisson
    on all 5^n capped payout states (sum over the number of events s)."""
    n = vectors.shape[1]
    shape = (Q + 1,) * n
    states = np.array(list(np.ndindex(shape)))
    keep = vectors.any(axis=1) & (rates > 0)
    vectors, rates = vectors[keep], rates[keep]
    lam = rates.sum()
    # dest[v][state] = flat index of the state after an event with payout vector v
    dest = [np.ravel_multi_index(np.minimum(states + v, Q).T, shape) for v in vectors]
    dist = np.zeros(len(states))  # state distribution after s events
    dist[0] = 1.0
    total, done, s = np.zeros_like(dist), 0.0, 0
    while done < 1 - 1e-15 and s < 200:
        w = poisson.pmf(s, lam * years)
        total, done, s = total + w * dist, done + w, s + 1
        step = np.zeros_like(dist)
        live = np.flatnonzero(dist)
        for d, r in zip(dest, rates):
            step += np.bincount(d[live], weights=dist[live] * r / lam, minlength=len(dist))
        dist = step
    return total @ targets_of_paths(states)


def class_vectors(m: np.ndarray, q: np.ndarray, stream: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All payout vectors the sources can produce, with their rates (input to state_space_exact)."""
    n = stream.shape[0]
    vecs = np.array(list(np.ndindex((Q + 1,) * n)))
    rate = sum(m[k] * np.prod(q[k][np.arange(n), vecs], axis=1) for k in range(len(m)))
    lookup = {tuple(v): i for i, v in enumerate(vecs)}
    for c in range(n):
        for j in range(1, Q + 1):
            v = [0] * n
            v[c] = j
            rate[lookup[tuple(v)]] += stream[c, j]
    return vecs, rate


# ---------------------------------------------------------------- run
def run(data_dir: Path, out: Path, source: str = "pairs", paths: int = 1_000_000, seed: int = 0) -> np.ndarray:
    """Build Model A, check the methods agree, compare with the catalogue, and save
    model_a_<source>.npz (read by engine and all_cases) and .json. Returns the exact targets.
    source="classes" needs lca's and split_background's files in out."""
    years = TERM_YEARS

    countries, rates, loss = load_peril(data_dir, "seismic")
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    r = contract_rates(terms, countries)
    a = loss_thresholds(loss, rates[0], r)
    J = payout_quarters(loss, a)
    if source == "pairs":
        m, q, stream, labels = sources_from_pairs(J, rates)
        labels = ["+".join(countries[c] for c in mem) for mem in labels]
    else:
        cal = np.load(out / "calibrated_seismic.npz", allow_pickle=False)
        fit = np.load(out / f"lca_seismic_K{int(cal['K'])}.npz", allow_pickle=False)
        if cal["countries"].tolist() != countries or fit["countries"].tolist() != countries:
            raise SystemExit("catalogue files list other countries than the data; rerun catalogue")
        W = rates[:, None] * fit["gamma_cells"][fit["row_cell"]]
        if not np.allclose(np.delete(W.sum(axis=0), cal["background_class"]), cal["shared_rate"], rtol=1e-4):
            raise SystemExit("calibrated_seismic.npz does not match the LCA fit; rerun split_background")
        m, q, stream = sources_from_classes(J, W, cal["shared_class"].tolist(), int(cal["background_class"]))
        labels = [f"class {k}" for k in cal["shared_class"]]
    n = len(countries)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Model A: {n} countries, earthquakes only, {years} years, USD {SUBLIMIT_USD:,.0f} per country, source = {source}")
    paying = (J > 0).sum(axis=1)
    print(f"  of {len(J):,} events, {(paying > 0).sum():,} pay and {(paying > 1).sum()} pay in more than one country")
    print("  shared sources (per 10,000 years): " + ", ".join(f"{l} {v / rates[0]:.0f}" for l, v in zip(labels, m)))
    print("\nthresholds: loss (USD m) that pays 1, 2, 3, 4 quarters, and yearly P(any payment)")
    for c, name in enumerate(countries):
        rate_c = rates[J[:, c] > 0].sum()
        src = "published" if name in terms["annual_earthquake_exceedance_probabilities"] else "average"
        print(f"  {name}  " + " ".join(f"{v / 1e6:>7.0f}" for v in a[c])
              + f"   P = {1 - np.exp(-rate_c):.4f} ({src} {1 - np.exp(-r[c].sum()):.4f})")

    names = target_names()
    t0 = time.perf_counter()
    ex, n_counts = exact(m, q, stream, years)
    t_ex = time.perf_counter() - t0
    t0 = time.perf_counter()
    mc_mean, mc_se = mc(m, q, stream, years, paths, np.random.default_rng(seed))
    t_mc = time.perf_counter() - t0
    t0 = time.perf_counter()
    cm_mean, cm_se = cmc(m, q, stream, years, paths, np.random.default_rng(seed + 1))
    t_cm = time.perf_counter() - t0
    ss = state_space_exact(*class_vectors(m, q, stream), years)

    def zscore(mean: np.ndarray, se: np.ndarray) -> np.ndarray:
        """(estimate - exact) / standard error, 0 where the estimate has no spread."""
        return np.divide(mean - ex, se, out=np.zeros_like(ex), where=se > 0)

    z_mc, z_cm = zscore(mc_mean, mc_se), zscore(cm_mean, cm_se)
    print(f"\nagreement: {n_counts} count combinations; {paths:,} paths; "
          f"exact {t_ex:.2f}s, mc {t_mc:.2f}s, cmc {t_cm:.2f}s")
    print(f"  {'target':>20} {'exact':>12} {'mc':>12} {'z':>6} {'cmc':>12} {'z':>6} {'se_mc/se_cmc':>12}")
    for i, nm in enumerate(names):
        gain = f"{mc_se[i] / cm_se[i]:.1f}" if mc_se[i] > 0 and cm_se[i] > 0 else "no hits"
        print(f"  {nm:>20} {ex[i]:>12.5g} {mc_mean[i]:>12.5g} {z_mc[i]:>6.1f} {cm_mean[i]:>12.5g} {z_cm[i]:>6.1f} {gain:>12}")
    gap = np.abs(ss / ex - 1).max()
    zmax = max(np.abs(z_mc).max(), np.abs(z_cm).max())
    print(f"  two exact methods: largest relative gap {gap:.1e}  ->  {'pass' if gap < 1e-8 else 'FAIL'}")
    print(f"  mc and cmc vs exact: largest |z| {zmax:.1f}  ->  {'pass' if zmax < 4 else 'FAIL'}")

    # reference points: the real events as they are, and the same marginals with no sharing
    vec, inv = np.unique(J, axis=0, return_inverse=True)
    cat = state_space_exact(vec, np.bincount(inv.ravel(), weights=rates), years)
    solo = np.array([np.bincount(J[:, c], weights=rates, minlength=Q + 1) for c in range(n)])
    solo[:, 0] = 0.0
    ind = targets_given_pmf(stream_pmf(solo, years))
    print("\ncross-check: Model A against the real events and against no dependence")
    print(f"  {'target':>20} {'independent':>12} {'Model A':>12} {'catalogue':>12} {'A/cat - 1':>10} {'A/ind - 1':>10}")
    for i, nm in enumerate(names):
        print(f"  {nm:>20} {ind[i]:>12.5g} {ex[i]:>12.5g} {cat[i]:>12.5g} {ex[i] / cat[i] - 1:>10.1%} {ex[i] / ind[i] - 1:>10.1%}")

    h = 1 - q[:, :, 0]  # P(country pays | shared source fires)
    lam2 = np.einsum("k,kc,kd->cd", m, h, h)
    lam = rates @ (J > 0)
    print("\n  same-earthquake payments per 10,000 years (pairs): Model A / real events")
    for c, d in itertools.combinations(range(n), 2):
        both = (J[:, c] > 0) & (J[:, d] > 0)
        print(f"    {countries[c]}-{countries[d]}  {lam2[c, d] / rates[0]:>6.1f} / {both.sum():>3d}")
    K, Tj = countries.index("KGZ"), countries.index("TJK")
    real = rates[(J[:, K] > 0) & (J[:, Tj] > 0)].sum() / lam[K]
    adb = terms["same_event_conditional_trigger_probabilities"]["TJK_given_KGZ"]
    print(f"  P(TJK pays | KGZ pays, same earthquake): Model A {lam2[K, Tj] / lam[K]:.4f}, real events {real:.4f}, ADB {adb:.4f}")

    # earthquake + rain: the brief's rain model for every country, added exactly (rain_of)
    rain = rain_of(average_portfolio(terms, n))
    ex_rain = exact(m, q, stream, years, rain)[0]
    rm, rse = mc(m, q, stream, years, paths, np.random.default_rng(seed + 2), rain)
    z_rain = np.divide(rm - ex_rain, rse, out=np.zeros_like(ex_rain), where=rse > 0)
    print(f"\nearthquake + rain (P(rain) {RAIN_PROB:.0%} a year per country, {RAIN_SHARE:.0%} shared)")
    print(f"  {'target':>20} {'earthquake':>12} {'+ rain':>12} {'mc':>12} {'z':>6}")
    for i, nm in enumerate(names):
        print(f"  {nm:>20} {ex[i]:>12.5g} {ex_rain[i]:>12.5g} {rm[i]:>12.5g} {z_rain[i]:>6.1f}")
    print(f"  mc vs exact with rain: largest |z| {np.abs(z_rain).max():.1f}  ->  {'pass' if np.abs(z_rain).max() < 4 else 'FAIL'}")

    np.savez_compressed(out / f"model_a_{source}.npz", countries=np.array(countries), years=years,
                        sublimit_usd=SUBLIMIT_USD, thresholds_usd=a, shared_rate=m, shared_q=q,
                        stream_rate=stream, targets=np.array(names), exact=ex, exact_rain=ex_rain)
    (out / f"model_a_{source}.json").write_text(json.dumps(
        {nm: dict(independent=ind[i], model_a=ex[i], catalogue=cat[i], mc=mc_mean[i], mc_se=mc_se[i],
                  cmc=cm_mean[i], cmc_se=cm_se[i], model_a_rain=ex_rain[i], mc_rain=rm[i], mc_rain_se=rse[i])
         for i, nm in enumerate(names)}, indent=2, default=float))
    print(f"\nwrote {out}/model_a_{source}.npz and .json")
    return ex
