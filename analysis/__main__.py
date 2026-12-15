"""Run the Phase 2 analysis, all of it or some steps, in pipeline order.

    python -m analysis --data-dir <harness>/data                          # every step
    python -m analysis --data-dir <harness>/data --steps catalogue        # one folder
    python -m analysis --data-dir <harness>/data --steps model.limits     # one step
    python -m analysis --list                                             # show the steps

Every step writes to the same --out folder, where later steps read earlier outputs.
<harness> is the organisers' repository: data/ holds the catalogues and adb_terms.json,
scenarios/ the ADB files (adb-base.json is the default for the ADB steps).
"""

from __future__ import annotations

import argparse
import importlib
import time
from collections.abc import Callable
from pathlib import Path

# (step, extra keyword arguments for its run(data_dir, out, ...)), in the order they must run.
# Steps are modules of analysis/, except quantum.* which live in the top-level quantum package.
# Modules are imported only when their step runs, so a step's dependencies (qjlb for the ADB
# steps, pennylane for the circuits) are needed only if that step is selected.
STEPS: list[tuple[str, Callable[[argparse.Namespace], dict]]] = [
    ("catalogue.wb_stats", lambda a: {}),                    # data statistics -> CSVs
    ("catalogue.lca", lambda a: dict(scenarios=a.scenario, seed=a.seed)),
    ("catalogue.split_background", lambda a: dict(scenarios=a.scenario, seed=a.seed)),
    ("model.model_a", lambda a: dict(seed=a.seed)),          # writes model_a_pairs.npz
    ("model.model_a", lambda a: dict(seed=a.seed, source="classes")),  # model_a_classes.json; needs catalogue
    ("model.overlap", lambda a: dict(seed=a.seed)),
    ("model.limits", lambda a: dict(seed=a.seed)),
    ("model.limits", lambda a: dict(seed=a.seed, part="border")),  # limits_border.json, both exact solvers; slow (~1 h)
    ("compare.corner", lambda a: dict(seed=a.seed)),
    ("compare.queries_adb", lambda a: dict(seed=a.seed)),    # needs qjlb
    ("compare.all_cases", lambda a: {}),                     # needs model_a_pairs.npz
    ("compare.benchmark", lambda a: {}),                     # every method x portfolio x target x accuracy
    ("quantum.rb_iqae.rb_iqae", lambda a: {}),               # regions part takes ~10 min
    ("quantum.monolithic.circuit_small", lambda a: {}),      # needs pennylane
    ("quantum.stratified.circuit_strata", lambda a: {}),
    ("quantum.hardware", lambda a: {}),                      # needs qjlb
    ("engine", lambda a: dict(portfolios=a.portfolio, seed=a.seed)),
    ("figure_data", lambda a: {}),                            # step outputs -> figure_data.json
    ("figures", lambda a: {}),                                # figure_data.json -> PDFs
]


def selected(patterns: list[str]) -> list[tuple[str, Callable[[argparse.Namespace], dict]]]:
    """Steps matching any pattern: a folder ("catalogue") or a full name ("catalogue.lca")."""
    if not patterns:
        return STEPS
    unknown = [p for p in patterns if not any(n == p or n.startswith(p + ".") for n, _ in STEPS)]
    if unknown:
        raise SystemExit(f"unknown step(s) {unknown}; see python -m analysis --list")
    return [(n, kw) for n, kw in STEPS if any(n == p or n.startswith(p + ".") for p in patterns)]


def main() -> None:
    """Parse the options and run the selected steps in order."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path,
                    help="harness data folder (seismic.npz, flood.npz, adb_terms.json)")
    ap.add_argument("--out", type=Path, default=Path("out"))
    ap.add_argument("--steps", nargs="+", default=[], help="folders or steps to run (default: all)")
    ap.add_argument("--scenario", type=Path, action="append", default=[],
                    help="World Bank scenario JSON, added to the catalogue gates (repeatable)")
    ap.add_argument("--portfolio", type=Path, action="append", default=[],
                    help="portfolio file for the engine (repeatable; default: adb-base, "
                         "central_asia, portfolio40)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="print the steps and exit")
    args = ap.parse_args()
    if args.list:
        print("\n".join(n for n, _ in STEPS))
        return
    if args.data_dir is None:
        ap.error("--data-dir is required")
    args.out.mkdir(parents=True, exist_ok=True)

    for name, kwargs in selected(args.steps):
        print(f"\n######## {name}")
        t0 = time.perf_counter()
        importlib.import_module(name if name.startswith("quantum.") else f"analysis.{name}").run(args.data_dir, args.out, **kwargs(args))
        print(f"######## {name} done in {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
