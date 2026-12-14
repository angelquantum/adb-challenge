"""Collect the step outputs in <out> into figure_data.json, the one input of figures.py.

    python -m analysis --data-dir <harness>/data --steps figure_data figures

Each key comes from one step's output; a key whose output is missing is left out, and
figures.py skips the figures that need it (figures.NEEDS lists them).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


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


BRIEF = ("Monte Carlo", "Sobol", "stratified", "importance")
CROSS_RELS = np.geomspace(0.05, 2e-4, 60)  # wanted relative errors scanned for the RB-MC / IQAE crossover


def crossover(r: dict) -> float:
    """Largest relative error below which the better quantum method (IQAE split or RB+IQAE)
    needs no more queries than RB-MC at every finer error (0 if it loses at the finest)."""
    from analysis.compare.queries_adb import budget_for

    curves = [tuple(map(np.array, r[k])) for k in ("split", "rb_iqae") if k in r]

    def quantum(rel: float) -> float:
        return min(budget_for(x, y, rel) for x, y in curves)

    edge = 0.0
    for rel in CROSS_RELS[::-1]:  # finest first; stop at the first error where RB-MC is cheaper
        if quantum(rel) > (r["sd"] / rel) ** 2 + r["pilot"]:
            break
        edge = rel
    return float(edge)


def regime_keys(border: dict, cases: dict, robust: list[dict]) -> dict:
    """The method map: exact border (limits_border.json), per question and rarity the median
    RB-MC / quantum crossover over layouts (cross), the best of RB-MC, IQAE split and RB+IQAE
    at 1% and 0.1% at 40 countries (best), and best brief sampler / best quantum at 1% per use
    case (gain)."""
    from analysis.figures import by_kind

    cross = {}
    for kind in ("pay", "tail", "stop", "full"):
        per_seed = {}
        for r in (r for r in robust if r["kind"] == kind):
            per_seed.setdefault(r["seed"], []).append(crossover(r))
        cross[kind] = dict(med=np.median(np.array(list(per_seed.values())), axis=0).tolist())

    def quantum(q: dict) -> tuple[float, str]:
        """Fewest quantum queries and who: Q (IQAE split) or RQ (RB+IQAE)."""
        return min((v, k) for k, v in (("Q", q["IQAE split"]), ("RQ", q.get("RB+IQAE"))) if v is not None)

    def pick(q: dict) -> str:
        """RB, Q, RQ or tie (within a factor 1.3) at one accuracy."""
        v, who = quantum(q)
        ratio = q["RB-MC"] / v if q["RB-MC"] is not None else 0.0
        return who if ratio >= 1.3 else "RB" if ratio <= 1 / 1.3 else "tie"

    def gain(r: dict) -> float:
        q = r["queries"]["0.01"]
        return float(np.nanmin([q[m] for m in BRIEF]) / min(q["IQAE one"], quantum(q)[0]))

    uses = [by_kind(cases["adb"]), by_kind(cases["five"])] + [by_kind(cases["forty"], lv) for lv in range(3)]
    best = [[[pick(r["queries"][rel]) for rel in ("0.01", "0.001")] for r in rows] for rows in uses[2:]]
    return dict(regime=dict(border, cross=cross, best=best, gain=[[gain(r) for r in rows] for rows in uses]))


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
        data["pairs"] = v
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
    border, robust = _read(out, "limits_border"), data.get("robust7")
    if border is not None and robust is not None and {"adb", "five", "forty"} <= set(cases):
        data.update(regime_keys(border, cases, robust))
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
