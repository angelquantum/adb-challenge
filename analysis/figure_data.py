"""Collect the step outputs in <out> into figure_data.json, the one input of figures.py.

    python -m analysis --data-dir <harness>/data --steps figure_data figures

Each key comes from one step's output; a key whose output is missing is left out, and
figures.py skips the figures that need it (figures.NEEDS lists them).
"""

from __future__ import annotations

import json
from pathlib import Path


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


def collect(out: Path) -> dict:
    """Every key the step outputs in `out` can give."""
    data = {}
    if (v := _read(out, "wb_stats")) is not None:
        data["wb"] = v
    if (rows := _read(out, "overlap")) is not None:
        data.update(overlap_keys(rows))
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
    if (v := _read(out, "all_cases_robust")) is not None:
        data["robust7"] = v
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
