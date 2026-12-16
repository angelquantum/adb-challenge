"""Collect the step outputs in <out> into figure_data.json, the one input of figures.py.

    python -m analysis --data-dir <harness>/data --steps figure_data figures

Each key comes from one step's output; a key whose output is missing is left out, and
figures.py skips the figures that need it (figures.NEEDS lists them).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.compare.common import BRIEF


def _read(out: Path, name: str):
    """A step's JSON output, or None if that step has not run."""
    path = out / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def overlap_keys(rows: list[dict]) -> dict:
    """overlap.json, largest portfolio only -> per shared fraction s: solver rows [w, mean
    shocks, S, placements, seconds, max z] and [w, P(loss > 50%)] points (None where exact
    was not run)."""
    n, by_s = max(r["n"] for r in rows), {}
    for r in rows:
        if r["n"] == n:
            by_s.setdefault(f"{r['s']:g}", []).append(r)
    work = {s: [[r["w"], r["mean_shared_shocks"], r["S"], r["placements"], r["exact_seconds"], r["max_z"]] for r in rs]
            for s, rs in by_s.items()}
    risk = {s: [[r["w"], r.get("exceed_50%")] for r in rs] for s, rs in by_s.items()}
    return dict(overlap=work, overlap_exact=risk)


def pair_keys(v: dict) -> dict:
    """split_background_pairs.json for figure 3: z = (model - data) / sqrt(model) for every
    pair, also where the catalogue gate skips it for too few rows (it stores 0 there);
    pair names with an en dash, as in figure 2."""

    def z(model: list) -> list:
        return ((np.array(model) - np.array(v["data"])) / np.sqrt(np.maximum(model, 1e-12))).tolist()

    return dict(v, names=[n.replace("-", "–") for n in v["names"]], z0=z(v["before"]), z1=z(v["after"]))


def shock_split_keys(forty: list[dict]) -> dict:
    """all_cases forty rows -> hard["<T>|loss > T"] = P(S), P(L > T | S) and p for each loss
    threshold, and strat_iqae = deepest circuit of one circuit and of the split, per threshold
    and accuracy."""
    hard, depth = {}, []
    for r in (r for r in forty if r["kind"] == "tail" and "strata" in r):
        T = r["strata"]["T"]
        hard[f"{T:g}|loss > T"] = dict(r["strata"], p=r["value"])
        depth += [dict(T=T, p=r["value"], rel=float(rel), iqae_kmax=k[0], strat_kmax=k[1]) for rel, k in r.get("kmax", {}).items()]
    return dict(hard=hard, strat_iqae=depth)


# wanted relative errors along panel (b) of the method map; 1% and 0.1% are on it, for panel (c)
ERRORS = np.unique(np.r_[np.geomspace(5e-2, 2e-4, 300), 1e-2, 1e-3])[::-1]
TIE = 1.3  # within this factor: a tie
FLOOR = 1.1  # RB-MC below FLOOR x its pilot and quantum at its first budget: both at their fixed minimum


def iqae_queries(curve: list, errors: np.ndarray) -> np.ndarray:
    """Queries an IQAE method needs for each wanted error, from its measured [queries, error]
    curve: monotone envelope, log-log interpolation, slope -1 past the finest measured error,
    the first budget above the coarsest."""
    x, y = np.array(curve[0], float), np.maximum(np.array(curve[1], float), 1e-12)
    y = np.maximum.accumulate(y[::-1])[::-1]  # worst error from here on
    out = []
    for e in np.atleast_1d(errors):
        below = np.flatnonzero(y <= e)
        if len(below) == 0:
            out.append(x[-1] * y[-1] / e)
        elif below[0] == 0:
            out.append(x[0])
        else:
            i = below[0]
            out.append(np.exp(np.interp(-np.log(e), [-np.log(y[i - 1]), -np.log(y[i])], np.log([x[i - 1], x[i]]))))
    return np.array(out)


def winners(r: dict, errors: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    """RB-MC against the better quantum method (IQAE split or RB+IQAE) at each wanted error,
    one 40-country row: codes RB, Q (split), RQ (RB+IQAE), tie, floor (both at their fixed
    minimum cost), and the RB-MC and quantum queries."""
    rb = (r["sd"] / errors) ** 2 + r["pilot"]
    curves = {k: iqae_queries(r[c], errors) for k, c in (("Q", "split"), ("RQ", "rb_iqae")) if c in r}
    qu = np.min(list(curves.values()), axis=0)
    who = np.where(curves["RQ"] <= curves["Q"], "RQ", "Q") if "RQ" in curves else np.full(len(errors), "Q")
    first = min(r[c][0][0] for c in ("split", "rb_iqae") if c in r)
    codes = []
    for j in range(len(errors)):
        if rb[j] < FLOOR * r["pilot"] and qu[j] <= first * 1.0001:
            codes.append("floor")
        elif rb[j] / qu[j] >= TIE:
            codes.append(str(who[j]))
        elif qu[j] / rb[j] >= TIE:
            codes.append("RB")
        else:
            codes.append("tie")
    return codes, rb, qu


def regime_keys(border: dict, cases: dict) -> dict:
    """The method map: exact border (limits_border.json); at 40 countries (one layout,
    cases.forty), per question and rarity, the winner along the wanted error (bars), at 1% and
    0.1% (best), and RB-MC / best quantum there (rb_gain, None at a floor tie); per use case,
    best brief sampler / best quantum at 1% (gain)."""
    from analysis.figures import by_kind

    bars, best, rb_gain = {}, [], []
    for lv in range(3):
        row_best, row_gain = [], []
        for r in by_kind(cases["forty"], lv):
            codes, rb, qu = winners(r, ERRORS)
            if r["kind"] != "loss":
                bars.setdefault(r["kind"], []).append(codes)
            at = [int(np.flatnonzero(np.isclose(ERRORS, e))[0]) for e in (1e-2, 1e-3)]
            row_best.append([codes[j] for j in at])
            row_gain.append([None if codes[j] == "floor" else float(rb[j] / qu[j]) for j in at])
        best.append(row_best)
        rb_gain.append(row_gain)

    def quantum(q: dict) -> float:
        return min(v for v in (q["IQAE one"], q["IQAE split"], q.get("RB+IQAE")) if v is not None)

    def gain(r: dict) -> float:
        q = r["queries"]["0.01"]
        return float(np.nanmin([q[m] for m in BRIEF]) / quantum(q))

    uses = [by_kind(cases["adb"]), by_kind(cases["five"])] + [by_kind(cases["forty"], lv) for lv in range(3)]
    rarity = [1 / next(r["value"] for r in rows if r["kind"] == "tail") for rows in uses[2:]]
    return dict(regime=dict(border, errors=ERRORS.tolist(), bars=bars, best=best, rb_gain=rb_gain, rarity=rarity,
                            gain=[[gain(r) for r in rows] for rows in uses]))


def collect(out: Path) -> dict:
    """Every key the step outputs in `out` can give."""
    data = {}
    if (v := _read(out, "wb_stats")) is not None:
        data["wb"] = v
    if (rows := _read(out, "overlap")) is not None:
        data.update(overlap_keys(rows))
    one, strata = _read(out, "circuit_small"), _read(out, "circuit_strata")
    if one is not None and strata is not None:
        data["grover"] = dict(one=one, **strata["circuits"])
    if (v := _read(out, "split_background_pairs")) is not None:
        data["pairs"] = pair_keys(v)
    for key in ("limits", "model_a_pairs", "model_a_classes"):
        if (v := _read(out, key)) is not None:
            data[key] = v
    cases = {part: v for part in ("five", "forty") if (v := _read(out, f"all_cases_{part}")) is not None}
    if (v := _read(out, "queries_adb_cases")) is not None and v:
        cases["adb"] = v.get("adb-base", next(iter(v.values())))  # the base scenario, else the first
    if cases:
        data["cases"] = cases
    if "forty" in cases:
        data.update({k: v for k, v in shock_split_keys(cases["forty"]).items() if v})  # older runs have no strata
    if (v := _read(out, "all_cases_robust")) is not None:
        data["robust7"] = v
    if (v := _read(out, "engine")) is not None and all("portfolio" in r for r in v.values()):
        data["engine"] = v  # older engine.json has no portfolio summary
    border = _read(out, "limits_border")
    if border is not None and {"adb", "five", "forty"} <= set(cases):
        data.update(regime_keys(border, cases))
    return data


def run(data_dir: Path, out: Path) -> dict:
    """Write <out>/figure_data.json and say which figures it is enough for."""
    from analysis.figures import missing

    data = collect(out)
    (out / "figure_data.json").write_text(json.dumps(data))
    print(f"wrote {out}/figure_data.json with {', '.join(sorted(data)) or 'nothing'}")
    for name, keys in missing(data).items():
        print(f"  {name}: needs {', '.join(keys)}")
    return data
