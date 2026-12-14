"""Replace the seismic background class of the LCA fit by one independent stream per country.

The background class (largest pi) pools unrelated small sources. Inside a class countries
are independent, so one background event can hit two countries by chance, giving joint hits
the data does not have (KGZ-TJK, TJK-TKM). Each country c gets its own Poisson stream with
hit rate m0 * h0[c] and unchanged losses, so every country keeps its hit rate and loss
distribution; only the chance joint hits m0 * h0[c] * h0[d] disappear. The other classes are
untouched, nothing is refitted. Seismic only: flood rows are years, where several countries
per row is normal.

Needs lca's lca_seismic_K*.npz in the same out folder; writes calibrated_seismic.npz for model_a
and split_background_pairs.json (joint hits per pair before / after, for the calibration figure).
    python -m analysis --steps catalogue.split_background --data-dir <harness>/data [--scenario <file> ...]
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from analysis.catalogue.lca import (
    GATE_RHO,
    GATE_TV,
    GATE_Z,
    MIN_SUPPORT,
    TARGETS,
    count_corr_data,
    data_targets,
    hit_matrix,
    layer_arrays,
    model_targets,
    pattern_probs_data,
    pattern_probs_model,
    payouts,
    synthetic_configs,
    target_z,
    tv_material,
)
from analysis.catalogue.wb_stats import DEFAULT_THRESHOLD_USD, load_peril

# Extra per-pair test: |expected - observed| joint-hit rows <= 3 sqrt(expected) (Poisson).
# Needed because lca's max|drho| <= 0.02 is too loose when rho itself is about 0.03.
PAIR_Z = 3.0


def split_parts(pi: np.ndarray, p: np.ndarray, Lam: float) -> dict:
    """Background = class with the largest share; the rest stay shared classes.
    m = class rates per year, s[c] = rate of country c's new own stream."""
    h = hit_matrix(p)
    k0 = int(np.argmax(pi))
    shared = [k for k in range(len(pi)) if k != k0]
    m = Lam * pi
    return dict(k0=k0, shared=shared, m_shared=m[shared], h_shared=h[shared],
                m0=m[k0], h0=h[k0], s=m[k0] * h[k0])


def pattern_and_pairs(m_shared: np.ndarray, h_shared: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Yearly rates of all 2^n hit patterns, per-country hit rates lam, pair rates lam2."""
    n = len(s)
    pats = np.array(list(itertools.product((0, 1), repeat=n)))
    # pattern_probs_model takes rates instead of shares here, so it returns rates
    rate = pattern_probs_model(m_shared, h_shared)[1] if len(m_shared) else np.zeros(len(pats))
    for c in range(n):  # stream c only produces the pattern "c alone"
        rate[np.flatnonzero((pats == np.eye(n, dtype=int)[c]).all(axis=1))[0]] += s[c]
    lam2 = np.einsum("k,kc,kd->cd", m_shared, h_shared, h_shared)  # sum_k m_k h_kc h_kd
    lam = m_shared @ h_shared + s
    return pats, rate, lam, lam2


def stream_targets(
    loss: np.ndarray, w0: np.ndarray, att: np.ndarray, exh: np.ndarray, lim: np.ndarray, T: float
) -> tuple[np.ndarray, np.ndarray]:
    """Targets contributed by the streams. A stream event pays in one country only, so the
    portfolio total is that country's payout, and a joint payment is impossible (n > 1)."""
    pay = payouts(loss, att, exh, lim)
    over, stop = pay > T, np.maximum(pay - T, 0)
    out = np.array([
        w0 @ loss.sum(axis=1),
        w0 @ pay.sum(axis=1),
        0.0 if loss.shape[1] > 1 else w0 @ (pay[:, 0] > 0),
        (w0 @ over).sum(),  # sum over countries: one stream each
        (w0 @ stop).sum(),
    ])
    m2 = np.zeros(5)  # second moments, for the SE in target_z
    m2[2:4] = out[2:4]
    m2[4] = (w0 @ stop**2).sum()
    return out, m2


def check_targets(
    loss: np.ndarray, rates: np.ndarray, W_shared: np.ndarray, w0: np.ndarray, cfgs: list[dict], countries: list[str], split: bool
) -> tuple[float, str, int]:
    """Worst gated z over all contracts, its "target@contract" name, and the number of
    ungated (thin) checks. split=False: the background is still a normal class."""
    worst, name, n_thin = 0.0, "", 0
    for cfg in cfgs:
        cols, att, exh, lim, T = layer_arrays(cfg, countries, 0)  # 0 = seismic layer
        L = loss[:, cols]
        if split:
            mt, m2 = model_targets(L, W_shared, att, exh, lim, T)
            a, b = stream_targets(L, w0, att, exh, lim, T)
            mt, m2 = mt + a, m2 + b  # independent Poisson sources: rates add
        else:
            mt, m2 = model_targets(L, np.column_stack([W_shared, w0]), att, exh, lim, T)
        values, support = data_targets(L, rates, att, exh, lim, T)
        z = target_z(mt, m2, values, rates.sum(), len(rates))
        thin = support < MIN_SUPPORT
        thin[:2] = False
        n_thin += int(thin.sum())
        z[thin] = 0.0
        j = int(np.argmax(z))
        if z[j] > worst:
            worst, name = float(z[j]), f"{TARGETS[j]}@{cfg['name']}"
    return worst, name, n_thin


def evaluate(
    m_shared: np.ndarray, h_shared: np.ndarray, s: np.ndarray, lam2_chance: np.ndarray | float, hit: np.ndarray, rates: np.ndarray,
    row_rate: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Dependence diagnostics: patterns, their rates, hit rates lam, observed and expected
    joint-hit rows per pair, their z, and max|drho|.
    lam2_chance = background's chance joint hits (0 once split).
    Dividing a rate by row_rate (every seismic row has the same rate) gives a row count."""
    pats, rate, lam, lam2 = pattern_and_pairs(m_shared, h_shared, s)
    lam2 = lam2 + lam2_chance
    n = len(s)
    iu = np.triu_indices(n, 1)  # each pair (c < d) once
    obs = ((hit * rates[:, None]).T @ hit)[iu] / row_rate
    exp = lam2[iu] / row_rate
    z = (exp - obs) / np.sqrt(np.maximum(exp, 1e-12))
    z = np.where(np.maximum(exp, obs) < MIN_SUPPORT, 0.0, z)  # too few rows to judge
    rho = lam2[iu] / np.sqrt(np.outer(lam, lam))[iu]
    drho = np.abs(rho - count_corr_data(hit, rates)[iu]).max()
    return pats, rate, lam, obs, exp, z, drho


def run(
    data_dir: Path, out: Path, scenarios: list[Path] = (), n_synthetic: int = 24, seed: int = 0,
    K_saved: int = 5,
) -> list[dict]:
    """Compare every saved K before and after the split; save K_saved for model_a.
    Returns the summary rows."""
    countries, rates, loss = load_peril(data_dir, "seismic")
    hit = loss >= DEFAULT_THRESHOLD_USD
    Lam, row_rate = rates.sum(), rates[0]
    cfgs = [dict(json.loads(f.read_text()), name=f.stem) for f in scenarios]
    cfgs += synthetic_configs(countries, n_synthetic, seed)
    names = [f"{a}-{b}" for a, b in itertools.combinations(countries, 2)]

    # Every saved K, before and after the split, for comparison; only K_saved is saved.
    print(f"{'K':>2} {'split':>5} {'TV':>7} {'max|drho|':>9} {'worst pair z':>12} {'(pair)':>8} {'worst z':>8} {'(target)':>30} {'lca gates':>9} {'pairs':>6}")
    summary, detail = [], {}
    for K in range(2, 7):
        path = out / f"lca_seismic_K{K}.npz"
        if not path.exists():
            continue
        f = np.load(path, allow_pickle=False)
        if f["countries"].tolist() != countries or float(f["threshold"]) != DEFAULT_THRESHOLD_USD:
            raise SystemExit(f"{path}: countries or threshold differ from the data; rerun lca.py")
        parts = split_parts(f["pi"], f["p"], Lam)
        W = rates[:, None] * f["gamma_cells"][f["row_cell"]]  # W[row, k] = rate * P(class k | row)
        W_shared, w0 = W[:, parts["shared"]], W[:, parts["k0"]]
        chance = parts["m0"] * np.outer(parts["h0"], parts["h0"])
        for split in (False, True):
            pats, rate, lam, obs, exp, z, drho = evaluate(
                parts["m_shared"], parts["h_shared"], parts["s"],
                0.0 if split else chance, hit, rates, row_rate)
            if not split:  # patterns of the original K-class model
                rate = Lam * pattern_probs_model(f["pi"], hit_matrix(f["p"]))[1]
            tv = tv_material(rate, pattern_probs_data(hit, rates, pats), pats)
            wz, wname, _ = check_targets(loss, rates, W_shared, w0, cfgs, countries, split)
            i = int(np.argmax(np.abs(z)))
            ok = tv <= GATE_TV and drho <= GATE_RHO and wz <= GATE_Z
            okp = bool(np.abs(z).max() <= PAIR_Z)
            print(f"{K:>2} {str(split):>5} {tv:>7.4f} {drho:>9.4f} {z[i]:>12.1f} {names[i]:>8} {wz:>8.2f} {wname:>30} {'pass' if ok else 'FAIL':>9} {'pass' if okp else 'FAIL':>6}")
            summary.append(dict(K=K, split=split, tv=tv, max_drho=drho, worst_pair_z=float(z[i]),
                                worst_pair=names[i], worst_z=wz, worst_target=wname,
                                lca_gates_pass=bool(ok), pairs_pass=okp))
            detail[K, split] = (obs, exp, z, lam)
        if K == K_saved:
            # everything model_a.py needs; loss severities stay in lca_seismic_K{K}.npz
            np.savez_compressed(
                out / "calibrated_seismic.npz", K=K, countries=np.array(countries),
                shared_class=np.array(parts["shared"]), shared_rate=parts["m_shared"],
                shared_hit=parts["h_shared"], background_class=parts["k0"], stream_hit_rate=parts["s"])

    if (K_saved, True) not in detail:
        raise SystemExit(f"no lca_seismic_K{K_saved}.npz in {out}")
    obs, before, zb, lam = detail[K_saved, False]
    _, after, za, lam_s = detail[K_saved, True]
    print(f"\nK = {K_saved}: joint hits in {round(1 / row_rate)} simulated years")
    print(f"{'pair':>8} {'data':>6} {'before':>8} {'z':>6} {'after':>8} {'z':>6}")
    for i, nm in enumerate(names):
        print(f"{nm:>8} {obs[i]:>6.0f} {before[i]:>8.1f} {zb[i]:>6.1f} {after[i]:>8.1f} {za[i]:>6.1f}")
    print("\nhit rate per year   " + " ".join(f"{c:>8}" for c in countries))
    print("  data              " + " ".join(f"{v:>8.4f}" for v in rates @ hit))
    print("  before split      " + " ".join(f"{v:>8.4f}" for v in lam))
    print("  after split       " + " ".join(f"{v:>8.4f}" for v in lam_s))
    (out / "split_background.json").write_text(json.dumps(summary, indent=2))
    pairs = dict(K=K_saved, names=names, data=obs.tolist(), before=before.tolist(), after=after.tolist(),
                 z0=zb.tolist(), z1=za.tolist())  # joint-hit rows per pair and z = (model - data) / sqrt(model)
    (out / "split_background_pairs.json").write_text(json.dumps(pairs, indent=2))
    print(f"\nwrote {out}/calibrated_seismic.npz, split_background.json and split_background_pairs.json")
    return summary
