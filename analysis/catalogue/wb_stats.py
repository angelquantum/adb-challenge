"""Descriptive statistics of the World Bank event loss tables (seismic, flood).

Per peril: per-country hit rates and loss quantiles, how often each set of countries is
hit together, and pairwise co-hit statistics. Writes one CSV per table, and wb_stats.json
with what the dependence figure shows (figure_summary).

    python -m analysis --steps catalogue.wb_stats --data-dir <harness>/data
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

PERILS = ("seismic", "flood")

# A "hit" is loss >= USD 50m, not loss > 0: most seismic rows lose a few dollars and every
# flood row is positive in all countries, so "> 0" says nothing. 50m is the lowest
# attachment the holdout generator draws (qjlb/holdout.py), so smaller losses never pay.
DEFAULT_THRESHOLD_USD = 5e7
FADE_THRESHOLDS = (5e7, 7.5e7, 1e8, 1.5e8, 2e8, 3e8, 4e8)  # hit thresholds for correlation against loss size
FADE_PAIRS = ("KGZ-UZB", "TJK-UZB", "KGZ-KAZ", "KGZ-TJK")


def load_peril(data_dir: Path, peril: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """countries, annual_rate[row], loss_usd[row, country] from <peril>.npz."""
    with np.load(data_dir / f"{peril}.npz", allow_pickle=False) as d:
        # .copy(): the arrays must outlive the closed file
        return d["countries"].tolist(), d["annual_rate"].copy(), d["loss_usd"].copy()


def weighted_quantile(x: np.ndarray, w: np.ndarray, qs) -> np.ndarray:
    """Quantiles qs of x where row i counts with weight w[i]."""
    order = np.argsort(x)
    x, w = x[order], w[order]
    cw = np.cumsum(w) - 0.5 * w  # each value sits at the middle of its weight
    return np.interp(np.asarray(qs) * w.sum(), cw, x)


def weighted_ranks(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Ranks in [0, 1] by cumulative weight; tied values share their average rank."""
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cw = np.cumsum(ws)
    mid = (cw - 0.5 * ws) / cw[-1]
    _, start, counts = np.unique(xs, return_index=True, return_counts=True)
    for s, c in zip(start, counts):
        if c > 1:
            mid[s : s + c] = np.average(mid[s : s + c], weights=ws[s : s + c])
    ranks = np.empty_like(mid)
    ranks[order] = mid  # back to the original row order
    return ranks


def weighted_spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Spearman correlation = weighted Pearson correlation of the weighted ranks."""
    rx, ry = weighted_ranks(x, w), weighted_ranks(y, w)
    mx, my = np.average(rx, weights=w), np.average(ry, weights=w)
    cov = np.average((rx - mx) * (ry - my), weights=w)
    vx = np.average((rx - mx) ** 2, weights=w)
    vy = np.average((ry - my) ** 2, weights=w)
    return float(cov / np.sqrt(vx * vy)) if vx > 0 and vy > 0 else float("nan")


def pattern_label(bits, countries: list[str]) -> str:
    """Hit bits -> "KGZ+TJK" (or "none")."""
    return "+".join(c for c, b in zip(countries, bits) if b) or "none"


def analyse(peril: str, countries: list[str], rates: np.ndarray, loss: np.ndarray, threshold: float) -> dict:
    """Totals plus three tables (lists of row dicts): marginals, patterns, cohit."""
    n = len(countries)
    hit = loss >= threshold  # hit[row, country]
    material = hit.any(axis=1)  # rows that hit at least one country
    lam_total = rates.sum()
    lam_mat = rates[material].sum()
    out = {"peril": peril, "Lambda_all": lam_total, "Lambda_material": lam_mat}

    # Per country: hit rate = sum of the rates of rows that hit it; loss quantiles over those rows.
    marg = []
    for c, name in enumerate(countries):
        h = hit[:, c]
        lam_c = rates[h].sum()
        q50, q90, q99 = (
            weighted_quantile(loss[h, c], rates[h], [0.5, 0.9, 0.99])
            if h.any()
            else (np.nan,) * 3
        )
        marg.append(
            dict(
                country=name,
                hit_rate_per_yr=lam_c,
                return_period_yr=1 / lam_c if lam_c > 0 else np.inf,
                rows_hit=int(h.sum()),
                loss_q50=q50,
                loss_q90=q90,
                loss_q99=q99,
                eal_all=rates @ loss[:, c],  # expected annual loss, all rows
                eal_material_share=(rates[h] @ loss[h, c]) / (rates @ loss[:, c]),
            )
        )
    out["marginals"] = marg

    # Hit patterns: encode each row's hit vector as an integer (bit c = country c hit).
    codes = hit.astype(np.int64) @ (1 << np.arange(n))
    pat = []
    for code in np.unique(codes[material]):
        sel = codes == code
        bits = [(code >> c) & 1 for c in range(n)]
        lam_b = rates[sel].sum()
        pat.append(
            dict(
                pattern=pattern_label(bits, countries),
                n_hit=sum(bits),
                rate_per_yr=lam_b,
                share_of_material=lam_b / lam_mat,
                return_period_yr=1 / lam_b,
                rows=int(sel.sum()),
            )
        )
    pat.sort(key=lambda d: -d["rate_per_yr"])
    out["patterns"] = pat

    # Pairs. For a Poisson catalogue the yearly hit counts have Cov(N_c, N_d) = lam_cd and
    # Var(N_c) = lam_c, so count_corr = lam_cd / sqrt(lam_c lam_d) is their correlation.
    # Flood rows are 2000 simulated years (rate 1/2000 each), not events, so for flood
    # count_corr is only a rough guide; p_d_given_c and the Spearman column are the reliable ones.
    lam_c = np.array([m["hit_rate_per_yr"] for m in marg])
    cohit = []
    for c, d in itertools.combinations(range(n), 2):
        both = hit[:, c] & hit[:, d]
        lam_cd = rates[both].sum()
        cohit.append(
            dict(
                pair=f"{countries[c]}-{countries[d]}",
                cohit_rate_per_yr=lam_cd,
                p_d_given_c=lam_cd / lam_c[c] if lam_c[c] else np.nan,
                p_c_given_d=lam_cd / lam_c[d] if lam_c[d] else np.nan,
                count_corr=lam_cd / np.sqrt(lam_c[c] * lam_c[d])
                if lam_c[c] * lam_c[d]
                else np.nan,
                rows_both=int(both.sum()),
                # do losses move together when both countries are hit?
                spearman_both_hit=weighted_spearman(
                    loss[both, c], loss[both, d], rates[both]
                )
                if both.sum() >= 3
                else np.nan,
            )
        )
    out["cohit"] = cohit
    return out


def hit_correlation(rates: np.ndarray, hit: np.ndarray) -> np.ndarray:
    """rho[c, d] = lam_cd / sqrt(lam_c lam_d): correlation of the yearly hit counts (Poisson)."""
    lam_cd = (hit * rates[:, None]).T @ hit.astype(float)
    lam = np.diag(lam_cd)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(lam_cd / np.sqrt(np.outer(lam, lam)))


def figure_summary(countries: list[str], rates: np.ndarray, loss: np.ndarray, threshold: float) -> dict:
    """C = countries, rho = hit correlation, nhit[k] = rate of events hitting k countries,
    th = thresholds, fade[pair] = (correlation, co-hit rate per year) at each threshold."""
    hit = loss >= threshold
    nhit = np.bincount(hit.sum(axis=1), weights=rates, minlength=len(countries) + 1)
    fade = {}
    for pair in FADE_PAIRS:
        c, d = (countries.index(x) for x in pair.split("-"))
        rho, both = [], []
        for t in FADE_THRESHOLDS:
            h = loss >= t
            rho.append(float(hit_correlation(rates, h)[c, d]))
            both.append(float(rates[h[:, c] & h[:, d]].sum()))
        fade[pair.replace("-", "\u2013")] = (rho, both)  # en dash, as the figure labels them
    return dict(C=countries, rho=hit_correlation(rates, hit).tolist(), nhit=nhit.tolist(), th=list(FADE_THRESHOLDS), fade=fade)


def write_csv(path: Path, rows: list[dict]) -> None:
    """Rows of dicts -> CSV; the keys of the first row are the header."""
    keys = list(rows[0])
    lines = [",".join(keys)]
    for r in rows:
        lines.append(
            ",".join(f"{r[k]:.6g}" if isinstance(r[k], float) else str(r[k]) for k in keys)
        )
    path.write_text("\n".join(lines) + "\n")


def print_table(title: str, rows: list[dict], keys: list[str], top: int | None = None) -> None:
    """Print the given columns of rows (only the first `top` rows if set)."""
    print(f"\n  {title}")
    rows = rows[:top] if top else rows
    print("  " + " | ".join(f"{k:>18}" for k in keys))
    for r in rows:
        cells = [
            f"{r[k]:>18.4g}" if isinstance(r[k], (float, np.floating)) else f"{r[k]!s:>18}"
            for k in keys
        ]
        print("  " + " | ".join(cells))


def run(data_dir: Path, out: Path, threshold: float = DEFAULT_THRESHOLD_USD) -> None:
    """Write <peril>_{marginals,patterns,cohit}.csv and wb_stats.json to out; print the tables."""
    summary = {}
    for peril in PERILS:
        countries, rates, loss = load_peril(data_dir, peril)
        res = analyse(peril, countries, rates, loss, threshold)
        for part in ("marginals", "patterns", "cohit"):
            write_csv(out / f"{peril}_{part}.csv", res[part])
        summary[peril] = figure_summary(countries, rates, loss, threshold)

        print(f"\n=== {peril.upper()} (threshold USD {threshold:,.0f}) ===")
        print(
            f"  rows={len(rates)}  Lambda_all={res['Lambda_all']:.4g}/yr  "
            f"Lambda_material={res['Lambda_material']:.4g}/yr"
        )
        print_table(
            "per country",
            res["marginals"],
            ["country", "hit_rate_per_yr", "return_period_yr", "loss_q50", "loss_q99", "eal_material_share"],
        )
        print_table(
            f"hit patterns, top 12 of {len(res['patterns'])}",
            res["patterns"],
            ["pattern", "rate_per_yr", "share_of_material", "return_period_yr", "rows"],
            top=12,
        )
        print_table(
            "pairs",
            res["cohit"],
            ["pair", "cohit_rate_per_yr", "p_d_given_c", "count_corr", "rows_both", "spearman_both_hit"],
        )
    (out / "wb_stats.json").write_text(json.dumps(summary))
    print(f"\nCSV tables and wb_stats.json written to {out}/")
