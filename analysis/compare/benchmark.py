"""The full benchmark: every method on every portfolio, target and accuracy, in one table.

Reads the comparison rows of queries_adb (ADB scenarios) and all_cases (five, forty, robust)
and writes benchmark.csv / benchmark.json: per row the queries of all nine methods (distributed
IQAE on ADB and the five countries only), the best
classical and best quantum method, and the quantum gain over the brief's samplers and over
RB-MC. "exact" = every case is listed exactly, no sampling needed. Query = one path or one
call of A or A-dagger; IQAE statistics are noiseless.

    python -m analysis --data-dir <harness>/data --steps compare.benchmark
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analysis.compare.all_cases import RELS
from analysis.compare.common import BRIEF, budget_for

QUANTUM = ("IQAE one", "IQAE split", "RB+IQAE", "IQAE distributed")  # distributed: 2 and 5 countries only
METHODS = (*BRIEF, "RB-MC", *QUANTUM)


def _num(v) -> float | None:
    """A query count, or None for exact / not run / not reached."""
    return None if v is None or not np.isfinite(v) else float(v)


def rows_of(portfolio: str, rows: list[dict]) -> list[dict]:
    """Benchmark rows from all_cases.analyse rows (one per target)."""
    out = []
    for r in rows:
        for rel in RELS:
            q = r["queries"].get(str(rel))
            if q is None:
                continue
            row = dict(portfolio=portfolio, target=r["target"], kind=r["kind"], value=r["value"], rel=rel,
                       **{m: _num(q.get(m)) for m in METHODS})
            out.append(finish(row, exact_rb=q.get("RB-MC") is None))
    return out


def robust_rows(rows: list[dict]) -> list[dict]:
    """Benchmark rows of the robustness layouts (curves only, no brief Sobol)."""
    out = []
    for r in rows:
        for rel in RELS:
            row = dict(portfolio=f"40 countries, layout {r['seed']}", target=r["target"], kind=r["kind"], value=r["value"], rel=rel,
                       **{m: _num(r["base"][m] / rel**2) if m in r["base"] else None for m in BRIEF})
            row["RB-MC"] = (r["sd"] / rel) ** 2 + r["pilot"]
            row["IQAE one"] = None
            row["IQAE split"] = _num(budget_for(*map(np.array, r["split"]), rel))
            row["RB+IQAE"] = _num(budget_for(*map(np.array, r["rb_iqae"]), rel)) if "rb_iqae" in r else None
            row["IQAE distributed"] = None
            out.append(finish(row, exact_rb=False))
    return out


def finish(row: dict, exact_rb: bool) -> dict:
    """Best classical / quantum method and the gains. exact_rb: every case listed (exact)."""
    if exact_rb:
        row.update(best_classical="exact", best_quantum="exact", gain_vs_brief=None, gain_vs_rbmc=None)
        return row
    pick = lambda names: min(((row[m], m) for m in names if row[m] is not None), default=(None, None))
    (_, cm), (b, _), (qv, qm) = pick((*BRIEF, "RB-MC")), pick(BRIEF), pick(QUANTUM)
    row.update(best_classical=cm, best_quantum=qm,
               gain_vs_brief=b / qv if b is not None and qv else None,
               gain_vs_rbmc=row["RB-MC"] / qv if row["RB-MC"] is not None and qv else None)
    return row


def collect(out: Path) -> list[dict]:
    """Every benchmark row the comparison outputs in `out` give."""
    read = lambda name: json.loads((out / f"{name}.json").read_text()) if (out / f"{name}.json").exists() else None
    rows = []
    for scenario, rs in (read("queries_adb_cases") or {}).items():
        rows += rows_of(f"ADB {scenario}", rs)
    for part, title in (("five", "Central Asia, 5 countries"), ("forty", "40 countries")):
        if (rs := read(f"all_cases_{part}")) is not None:
            rows += rows_of(title, rs)
    if (rs := read("all_cases_robust")) is not None:
        rows += robust_rows(rs)
    return rows


def show(rows: list[dict], rel: float = 0.01) -> None:
    """Print the table at one accuracy (robust layouts left to the files)."""
    cols = ("best_classical", "best_quantum", "gain_vs_brief", "gain_vs_rbmc")
    print(f"\nqueries for {rel * 100:g}% relative error")
    print(f"  {'portfolio':>26} {'target':>22} {'value':>9} " + " ".join(f"{m:>10}" for m in METHODS) + "  best classical / quantum, gain vs brief, vs RB-MC")
    for r in rows:
        if r["rel"] != rel or "layout" in r["portfolio"]:
            continue
        cells = " ".join(f"{'exact' if r[m] is None and r['best_classical'] == 'exact' else '-' if r[m] is None else format(r[m], '.2g'):>10}" for m in METHODS)
        b, q, g1, g2 = (r[k] for k in cols)
        print(f"  {r['portfolio']:>26} {r['target']:>22} {r['value']:>9.3g} {cells}  {b} / {q}, "
              + (f"{g1:.2g}x, {g2:.2g}x" if g1 is not None and g2 is not None else "-"))


def run(data_dir: Path, out: Path) -> list[dict]:
    """Write benchmark.csv and benchmark.json from the comparison outputs in out."""
    rows = collect(out)
    if not rows:
        print(f"  no comparison outputs in {out}: run compare.queries_adb and compare.all_cases first")
        return rows
    for rel in (0.01, 0.001):
        show(rows, rel)
    keys = list(rows[0])
    lines = [",".join(keys)] + [",".join("" if r[k] is None else str(r[k]) for k in keys) for r in rows]
    (out / "benchmark.csv").write_text("\n".join(lines) + "\n")
    (out / "benchmark.json").write_text(json.dumps(rows, indent=1))
    print(f"\nwrote {out}/benchmark.csv and benchmark.json ({len(rows)} rows)")
    return rows
