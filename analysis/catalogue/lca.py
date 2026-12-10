"""Latent-class model (LCA) of the World Bank event loss tables, fitted per peril with EM.

Each row's loss in country c is binned to y_c in {0 (below threshold), 1..B (loss band)}, and
    f(y) = sum_k pi_k prod_c p_kc(y_c)
Class k is a shock source: a Poisson stream with rate Lambda * pi_k; given the class,
countries are independent. K = 1..K_MAX is fitted, and the smallest K that passes three
gates (hit patterns, pairwise correlation, contract targets) is selected.

    python -m analysis --steps catalogue.lca --data-dir <harness>/data [--scenario <file> ...]
"""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path

import numpy as np

from analysis.catalogue.wb_stats import DEFAULT_THRESHOLD_USD, PERILS, load_peril

B = 4  # loss bands above the threshold
K_MAX = 6
N_RESTARTS = 10  # EM finds local optima: keep the best of several random starts
EM_TOL = 1e-10
EM_MAX_ITER = 5000
ALPHA = 1e-8  # pseudo-count: a probability that reaches 0 could never recover in EM

# Gates a fit must pass (TV and RHO are our choices).
GATE_TV = 0.05  # total variation between model and data hit patterns
GATE_RHO = 0.02  # largest absolute error on a pairwise count correlation
# The catalogue is a finite simulation, so each data target has its own sampling error SE:
# pass if |model - data| <= 3 SE, or within the harness tolerance. The tolerance alone
# would demand 5% agreement with numbers that rest on 1-20 rows.
GATE_Z = 3.0
MIN_SUPPORT = 10  # a data target resting on fewer rows is reported but not gated
# Harness tolerances (EVALUATION.md, World Bank track): (relative, absolute floor).
TOL = {
    "economic_loss": (0.01, 1e3),
    "layer_payment": (0.01, 1e3),
    "joint_exceedance": (0.05, 1e-5),
    "portfolio_exceedance": (0.05, 1e-5),
    "stop_loss": (0.05, 1e2),
}
TARGETS = tuple(TOL)
GRID_USD = 1e4  # payout grid step for the portfolio convolution in model_targets

# Band edges follow the contract range of qjlb/holdout.py (attachments 5e7..4e8,
# exhaustion up to 4e8 + 9e8): band 1 = low attachments start paying, 2 = attachment
# region, 3 = paying region, 4 (>= 1.3e9) = exhausted in every possible layer.
# Quartile bands were tried first: the top band mixed moderate and catastrophic losses
# and lost the tail dependence.
BAND_EDGES_USD = (1.5e8, 4e8, 1.3e9)


def make_bins(loss: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """y[row, c] = 0 below the threshold, else band 1..B."""
    edges = np.tile(np.array(BAND_EDGES_USD), (loss.shape[1], 1))
    y = np.where(loss >= threshold, 1 + np.searchsorted(BAND_EDGES_USD, loss, side="right"), 0)
    return y.astype(np.int64), edges


# ---------------------------------------------------------------- EM fit
def compress(y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """EM only sees y, so rows with equal y are merged into one cell (weights summed).
    inverse[row] = its cell, to map results back to rows."""
    cells, inverse = np.unique(y, axis=0, return_inverse=True)
    return cells, np.bincount(inverse.ravel(), weights=w), inverse.ravel()


def log_class_lik(cells: np.ndarray, log_pi: np.ndarray, log_p: np.ndarray) -> np.ndarray:
    """log pi_k + sum_c log p_kc(y_c), shape (cells, K)."""
    n = cells.shape[1]
    out = np.tile(log_pi, (len(cells), 1))
    for c in range(n):
        # log_p[:, c, cells[:, c]] picks p_kc(y_c) for every class and cell: shape (K, cells)
        out += log_p[:, c, cells[:, c]].T
    return out


def em_fit(cells: np.ndarray, w: np.ndarray, K: int, rng: np.random.Generator) -> dict:
    """Maximise LL = sum_e w_e log f(y_e), w_e = rate / Lambda, from one random start.
    Returns dict(ll, pi[k], p[k, c, y], gamma[cell, k] = P(class k | cell), iters).


    Rows below the threshold everywhere are kept: they are observed small events, so no
    zero-truncation correction is needed (one class usually absorbs them)."""
    n, Y = cells.shape[1], B + 1
    pi = rng.dirichlet(np.ones(K))  # random start: uniform over the probability simplex
    p = rng.dirichlet(np.ones(Y), size=(K, n))  # p[k, c, y]
    ll_old = -np.inf
    for it in range(EM_MAX_ITER):
        L = log_class_lik(cells, np.log(pi), np.log(p))
        # log-sum-exp: subtract the row maximum before exp() so nothing underflows to 0
        top = L.max(axis=1, keepdims=True)
        lik = np.exp(L - top)
        ll = float(w @ (np.log(lik.sum(axis=1)) + top[:, 0]))
        gamma = lik / lik.sum(axis=1, keepdims=True)  # E-step: P(class k | cell)
        # M-step: pi_k and p_kc(y) are the gamma-weighted shares
        wg = w[:, None] * gamma
        pi = wg.sum(axis=0) + ALPHA
        pi /= pi.sum()
        for c in range(n):
            counts = np.stack(
                [np.bincount(cells[:, c], weights=wg[:, k], minlength=Y) for k in range(K)]
            )
            p[:, c, :] = (counts + ALPHA) / (counts + ALPHA).sum(axis=1, keepdims=True)
        if ll - ll_old < EM_TOL:
            break
        ll_old = ll
    return dict(ll=ll, pi=pi, p=p, gamma=gamma, iters=it + 1)


def fit_K(cells: np.ndarray, w: np.ndarray, K: int, seed: int) -> tuple[dict, list[dict]]:
    """Best of N_RESTARTS random starts; all fits are returned for ident_flag."""
    rng = np.random.default_rng(seed)
    fits = sorted((em_fit(cells, w, K, rng) for _ in range(N_RESTARTS)), key=lambda f: -f["ll"])
    return fits[0], fits


def ident_flag(fits: list[dict], ll_tol: float = 1e-7, p_tol: float = 0.05) -> bool:
    """Not identifiable: another restart reaches the same LL with different parameters.
    Class labels are arbitrary, so compare under the best relabelling (all permutations)."""
    best = fits[0]
    K = len(best["pi"])
    perms = list(itertools.permutations(range(K)))
    for f in fits[1:]:
        if best["ll"] - f["ll"] > ll_tol:
            continue
        diff = min(np.abs(best["p"] - f["p"][list(perm)]).max() for perm in perms)
        if diff > p_tol:
            return True
    return False


# ---------------------------------------------- model predictions vs data
def hit_matrix(p: np.ndarray) -> np.ndarray:
    """h[k, c] = P(country c hit | class k) = 1 - P(below threshold)."""
    return 1 - p[:, :, 0]


def pattern_probs_model(pi: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All 2^n hit patterns (rows of 0/1) and P(pattern b) = sum_k pi_k prod_c h^b (1-h)^(1-b)."""
    n = h.shape[1]
    pats = np.array(list(itertools.product((0, 1), repeat=n)))
    prob = np.array([(pi * np.prod(np.where(b, h, 1 - h), axis=1)).sum() for b in pats])
    return pats, prob


def pattern_probs_data(hit: np.ndarray, rates: np.ndarray, pats: np.ndarray) -> np.ndarray:
    """Share of the total rate that falls on each pattern in pats, from the data."""
    # pattern -> integer code (bit c = country c), then rate-weighted counts per code
    codes = hit.astype(np.int64) @ (1 << np.arange(hit.shape[1]))
    pcodes = pats @ (1 << np.arange(pats.shape[1]))
    tot = np.bincount(codes, weights=rates, minlength=1 << hit.shape[1])
    return tot[pcodes] / rates.sum()


def tv_material(p_model: np.ndarray, p_data: np.ndarray, pats: np.ndarray) -> float:
    """Total variation between pattern distributions, given at least one hit."""
    nz = pats.any(axis=1)
    a, b = p_model[nz] / p_model[nz].sum(), p_data[nz] / p_data[nz].sum()
    return 0.5 * np.abs(a - b).sum()


def count_corr_model(pi: np.ndarray, h: np.ndarray) -> np.ndarray:
    """rho_cd = lam_cd / sqrt(lam_c lam_d) (see wb_stats); Lambda cancels, so pi is enough."""
    lam = pi @ h
    lam2 = (pi[:, None, None] * h[:, :, None] * h[:, None, :]).sum(axis=0)
    return lam2 / np.sqrt(np.outer(lam, lam))


def count_corr_data(hit: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Pairwise count correlation rho[c, d] from the data (nan for never-hit countries)."""
    lam = rates @ hit
    lam2 = (hit * rates[:, None]).T @ hit
    with np.errstate(invalid="ignore", divide="ignore"):  # never-hit countries give 0/0 = nan
        return lam2 / np.sqrt(np.outer(lam, lam))


# ---------------------------------------------------------------- targets
def payouts(loss: np.ndarray, att: np.ndarray, exh: np.ndarray, lim: np.ndarray) -> np.ndarray:
    """Linear layer: 0 below attachment, full limit at exhaustion."""
    return lim * np.clip((loss - att) / (exh - att), 0, 1)


def data_targets(
    loss: np.ndarray, rates: np.ndarray, att: np.ndarray, exh: np.ndarray, lim: np.ndarray, T: float
) -> tuple[np.ndarray, np.ndarray]:
    """The five targets on the raw catalogue (same formulas as qjlb ELTModel), and how many
    rows each one rests on."""
    pay = payouts(loss, att, exh, lim)
    tot = pay.sum(axis=1)
    joint, over = np.all(pay > 0, axis=1), tot > T
    values = np.array(
        [
            rates @ loss.sum(axis=1),
            rates @ tot,
            rates @ joint,
            rates @ over,
            rates @ np.maximum(tot - T, 0),
        ]
    )
    support = np.array([len(rates), len(rates), joint.sum(), over.sum(), over.sum()])
    return values, support


def model_targets(
    loss: np.ndarray, W: np.ndarray, att: np.ndarray, exh: np.ndarray, lim: np.ndarray, T: float
) -> tuple[np.ndarray, np.ndarray]:
    """The five targets under the fitted model.

    Given class k, country c's loss is drawn from the real losses weighted by
    W[row, k] = rate * P(class k | row), independently across countries. Economic loss and
    payment are linear, so they equal the data exactly (the gammas of a row sum to 1); only
    the three nonlinear targets test the dependence. Also returns second moments for the SE."""
    pay = payouts(loss, att, exh, lim)
    out = np.zeros(5)
    m2 = np.zeros(5)
    for k in range(W.shape[1]):
        wk = W[:, k]
        mass = wk.sum()  # rate of class-k shocks = Lambda * pi_k
        if mass <= 0:
            continue
        out[0] += wk @ loss.sum(axis=1)
        out[1] += wk @ pay.sum(axis=1)
        out[2] += mass * np.prod((wk @ (pay > 0)) / mass)  # independent given k: product
        # Portfolio total = sum of independent country payouts: convolve their pmfs on a
        # GRID_USD grid. FFT convolution, zero-padded to a power of 2 (no wrap-around).
        pmf = np.array([1.0])
        for c in range(pay.shape[1]):
            idx = np.rint(pay[:, c] / GRID_USD).astype(np.int64)
            pc = np.bincount(idx, weights=wk) / mass
            size = len(pmf) + len(pc) - 1
            nfft = 1 << (size - 1).bit_length()
            pmf = np.fft.irfft(np.fft.rfft(pmf, nfft) * np.fft.rfft(pc, nfft), nfft)[:size]
            pmf = np.clip(pmf, 0, None)  # FFT round-off can give tiny negatives
        s = np.arange(len(pmf)) * GRID_USD
        out[3] += mass * pmf[s > T].sum()
        out[4] += mass * pmf @ np.maximum(s - T, 0)
        m2[4] += mass * pmf @ np.maximum(s - T, 0) ** 2
    m2[2:4] = out[2:4]  # indicators: g^2 = g
    return out, m2


def target_z(model: np.ndarray, m2: np.ndarray, data: np.ndarray, Lam: float, n_rows: int) -> np.ndarray:
    """z_j = |model - data| / SE_j for the three nonlinear targets.

    Rows are n_rows i.i.d. events with total rate Lam, so SE = Lam * sqrt(Var(g) / n_rows).
    Var comes from the model, so this works even when no data row supports the target.
    Within the harness tolerance -> z = 0. Linear targets match by construction -> z = 0."""
    tol = np.array([max(r * abs(d), a) for (r, a), d in zip(TOL.values(), data)])
    mean = model / Lam
    se = Lam * np.sqrt(np.maximum(m2 / Lam - mean**2, 0) / n_rows)
    z = np.zeros(5)
    for j in (2, 3, 4):
        err = abs(model[j] - data[j])
        z[j] = 0.0 if err <= tol[j] else (err / se[j] if se[j] > 0 else np.inf)
    return z


# ------------------------------------------------- contracts used in the gate
def synthetic_configs(countries: list[str], count: int, seed: int) -> list[dict]:
    """Random contracts drawn like qjlb/holdout.py (World Bank branch), so the gate tests
    the kind of layers the evaluation will use."""
    rng = random.Random(seed)
    cfgs = []
    for i in range(count):
        sel = rng.sample(countries, [2, 3, 5][i % 3])
        n = len(sel)
        att = [[round(rng.uniform(5e7, 4e8), 2) for _ in range(n)] for _ in range(2)]  # one row per peril
        lim = [rng.randint(40, 120) * 1e6 for _ in range(n)]
        cfgs.append(
            dict(
                name=f"synthetic-{i + 1:02d}",
                countries=sel,
                attachment_usd=att,
                exhaustion_usd=[[a + round(rng.uniform(2e8, 9e8), 2) for a in row] for row in att],
                limit_usd=lim,
                portfolio_threshold_usd=round(sum(lim) * rng.uniform(0.3, 0.8), 2),
            )
        )
    return cfgs


def layer_arrays(cfg: dict, countries: list[str], h: int) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray, float]:
    """Columns and layer terms of a contract for peril index h (0 = seismic, 1 = flood)."""
    cols = [countries.index(c) for c in cfg["countries"]]
    att = np.array(cfg["attachment_usd"][h], float)
    exh = np.array(cfg["exhaustion_usd"][h], float)
    lim = np.array(cfg["limit_usd"], float)
    return cols, att, exh, lim, float(cfg["portfolio_threshold_usd"])


# ---------------------------------------------------------------- main
def run_peril(
    peril: str, h: int, data_dir: Path, threshold: float, cfgs: list[dict], out: Path, seed: int
) -> int | None:
    """Fit K = 1..K_MAX for one peril, gate each fit, save lca_<peril>_K*.npz and the gate
    table. Returns the smallest K that passes all gates (None if none does)."""
    countries, rates, loss = load_peril(data_dir, peril)
    y, edges = make_bins(loss, threshold)
    hit = y > 0
    Lam = rates.sum()
    cells, w_cells, inverse = compress(y, rates / Lam)
    pats = np.array(list(itertools.product((0, 1), repeat=len(countries))))
    p_data = pattern_probs_data(hit, rates, pats)
    rho_data = count_corr_data(hit, rates)
    iu = np.triu_indices(len(countries), 1)  # each pair (c < d) once
    have_rho = np.isfinite(rho_data[iu])
    data_t = {  # contract name -> (values, supporting rows); the inner list just unpacks
        cfg["name"]: data_targets(loss[:, cols], rates, att, exh, lim, T)
        for cfg in cfgs
        for cols, att, exh, lim, T in [layer_arrays(cfg, countries, h)]
    }

    print(f"\n=== {peril.upper()}: {len(rates)} rows, {len(cells)} distinct y-vectors ===")
    print(f"{'K':>2} {'LL':>10} {'BIC':>12} {'TV':>7} {'max|drho|':>9} {'worst z':>8} {'median z':>8} {'(worst target)':>28} {'unident':>6} {'pass':>5}")
    rows, selected = [], None
    for K in range(1, K_MAX + 1):
        best, fits = fit_K(cells, w_cells, K, seed + K)
        pi, p = best["pi"], best["p"]
        hk = hit_matrix(p)
        # BIC, reported only: LL is per unit weight, so times R rows (all rows weigh the same)
        R = len(rates)
        n_par = (K - 1) + K * len(countries) * B
        bic = -2 * R * best["ll"] + n_par * np.log(R)
        tv = tv_material(pattern_probs_model(pi, hk)[1], p_data, pats)
        drho = np.abs(count_corr_model(pi, hk)[iu] - rho_data[iu])[have_rho].max()
        W = rates[:, None] * best["gamma"][inverse]  # W[row, k] = rate * P(class k | row)
        worst, worst_name, zs, n_thin, worst_thin = 0.0, "", [], 0, 0.0
        for cfg in cfgs:
            cols, att, exh, lim, T = layer_arrays(cfg, countries, h)
            mt, m2 = model_targets(loss[:, cols], W, att, exh, lim, T)
            values, support = data_t[cfg["name"]]
            z = target_z(mt, m2, values, Lam, len(rates))
            thin = support < MIN_SUPPORT  # too few rows to judge: not gated
            thin[:2] = False
            n_thin += int(thin.sum())
            worst_thin = max(worst_thin, float(z[thin].max(initial=0)))
            z[thin] = 0.0
            zs += list(z[2:][~thin[2:]])
            j = int(np.argmax(z))
            if z[j] > worst:
                worst, worst_name = float(z[j]), f"{TARGETS[j]}@{cfg['name']}"
        unident = ident_flag(fits)
        ok = tv <= GATE_TV and drho <= GATE_RHO and worst <= GATE_Z
        print(f"{K:>2} {best['ll']:>10.5f} {bic:>12.4g} {tv:>7.4f} {drho:>9.4f} {worst:>8.2f} {np.median(zs):>8.2f} {worst_name:>28.28} {str(unident):>6} {str(ok):>5}")
        rows.append(dict(K=K, ll=best["ll"], bic=bic, tv=tv, max_drho=drho, worst_z=worst,
                         median_z=float(np.median(zs)), worst_target=worst_name,
                         n_thin_checks=n_thin, worst_z_thin_not_gated=worst_thin,
                         unidentifiable=unident, passed=ok))
        # every K is saved: split_background.py and model_a.py load a chosen K later
        np.savez_compressed(out / f"lca_{peril}_K{K}.npz", pi=pi, p=p, edges=edges,
                            countries=np.array(countries), threshold=threshold,
                            cells=cells, gamma_cells=best["gamma"], row_cell=inverse.astype(np.int32))
        if ok and selected is None:
            selected = K  # smallest K that passes all gates
    (out / f"lca_{peril}_gate.json").write_text(json.dumps(dict(selected_K=selected, rows=rows), indent=2, default=float))
    print(f"{rows[0]['n_thin_checks']} of {3 * len(cfgs)} nonlinear checks rest on < {MIN_SUPPORT} rows (not gated)")
    print(f"selected {peril}: K = {selected}")
    if selected:
        f = np.load(out / f"lca_{peril}_K{selected}.npz")
        print(f"  classes (share pi_k, then P(hit) per country {countries}):")
        for k in np.argsort(-f["pi"]):
            print(f"   pi={f['pi'][k]:.4f}  hit=" + " ".join(f"{v:.3f}" for v in hit_matrix(f["p"])[k]))
    return selected


def run(
    data_dir: Path, out: Path, scenarios: list[Path] = (), n_synthetic: int = 24, seed: int = 0,
    threshold: float = DEFAULT_THRESHOLD_USD,
) -> dict[str, int | None]:
    """Fit both perils; the gate contracts are the given World Bank scenario files plus
    n_synthetic random ones. Returns {peril: selected K}."""
    countries = load_peril(data_dir, PERILS[0])[0]
    cfgs = [dict(json.loads(s.read_text()), name=s.stem) for s in scenarios]
    cfgs += synthetic_configs(countries, n_synthetic, seed)
    return {peril: run_peril(peril, h, data_dir, threshold, cfgs, out, seed) for h, peril in enumerate(PERILS)}
