"""The risk engine: every portfolio file becomes one Portfolio (quantum.portfolio), with
earthquakes and rain, and each target gets the method that answers it:

  1. exact on the Portfolio's shock states, when they are few (ADB, the five countries)
  2. group portfolios: exact by story merging if it finishes within `budget` seconds (60 =
     harness limit); otherwise predict the queries of every method for the wanted accuracy
     and run the cheapest: the brief's samplers, Rao-Blackwell MC (RB-MC), IQAE split by shocks
     or RB+IQAE (IQAE inside the proven range of each number of shocks, quantum/rb_iqae)
Five targets: expected loss, joint payment, loss > T, stop-loss, joint exhaustion (= the full
principal: earthquake and rain); with many countries "joint" = at least k of them (half pay,
a quarter exhausted, unless the file sets joint_payment / joint_exhaustion).
Output: the harness result format (adapters.qjlb.to_result) with 95% intervals, per file.

Portfolio files, by "track":
  adb_drb        ADB's two-country bonds (organisers' format, needs qjlb)
  angelq_real    the five Central Asian countries (model/model_a.build_portfolio)
  angelq_groups  many countries hit in groups (model/limits.group_portfolio)
Quantum runs are SIMULATED: no computer can run 40 countries yet, so the circuit's success
probabilities come from a large RB-MC reference, without noise.
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import poisson

from adapters.qjlb import portfolio_from_qjlb, to_result
from analysis.compare import all_cases as ac
from analysis.compare.queries_adb import budget_for, estimates_by_budget
from analysis.model import limits, model_a
from analysis.model.model_a import Rain
from analysis.model.overlap import as_family, landings
from quantum.portfolio import TARGETS, Portfolio, exact_targets, rain_of
from quantum.resources import t_count

BRIEF = ("Monte Carlo", "stratified", "importance")  # Sobol gives no usable numbers for rare losses
QUANTUM_AND_RB = ("RB-MC", "IQAE split", "RB+IQAE")
PILOT = 4000  # reference samples per number of shocks, for the predictions
REPS = 60  # simulated quantum runs per prediction
EXACT_STATES = 2 * 5**4  # most shock states (2 x 5^sources) for the direct exact solver
Z95 = 1.96
HAS_QJLB = importlib.util.find_spec("qjlb") is not None


# ---------------------------------------------------------------- input
def load(path: Path, data_dir: Path) -> tuple[str, Portfolio, dict]:
    """Portfolio file -> (title, Portfolio, options: target names or joint counts)."""
    cfg = json.loads(path.read_text())
    track = cfg.get("track")
    if track == "adb_drb":
        if not HAS_QJLB:
            raise SystemExit(f"{path}: ADB files need qjlb; run inside the project's .venv (source .venv/bin/activate)")
        from qjlb.bond import BondModel  # only this input needs qjlb

        model = BondModel.load(path)
        return f"{path.stem}: ADB bonds, {len(model.countries)} countries", portfolio_from_qjlb(model), dict(names=list(model.metric_names))
    if track == "angelq_real":
        pf = model_a.build_portfolio(data_dir, cfg.get("rain", True), cfg.get("threshold_fraction", 0.5))
        return cfg["name"], pf, {}
    if track == "angelq_groups":
        n = cfg["countries"]
        terms = json.loads((data_dir / "adb_terms.json").read_text())
        pf = limits.group_portfolio(terms, n, cfg["group_size"], cfg["shared_fraction"], cfg["payment_frequency"],
                                    cfg["layout"], cfg["seed"], cfg["threshold_fraction"], cfg.get("rain", True))
        return cfg["name"], pf, dict(joint_payment=cfg.get("joint_payment", n // 2), joint_exhaustion=cfg.get("joint_exhaustion", n // 4))
    raise SystemExit(f"{path}: unknown portfolio type {track!r}")


def rain_or_none(pf: Portfolio) -> Rain | None:
    """The Portfolio's rain, or None when no country has rain cover."""
    return rain_of(pf) if any(c.rain_prob > 0 for c in pf.countries) else None


# ---------------------------------------------------------------- small portfolios: exact
def solve_exact(title: str, pf: Portfolio, names: list[str] | None = None) -> list[dict]:
    """Exact on the Portfolio's shock states; every interval has width 0."""
    t0 = time.perf_counter()
    values = list(exact_targets(pf).values())
    print(f"\n{title}\nexact finished in {time.perf_counter() - t0:.2f} s -> no sampling needed")
    rows = [dict(target=nm, estimate=float(v), low=float(v), high=float(v), method="exact", queries=0)
            for nm, v in zip(names or TARGETS, values, strict=True)]
    for r in rows:
        print(f"  {r['target']:>42} {r['estimate']:>12.5g}")
    return rows


# ---------------------------------------------------------------- large portfolios
def run_smart(
    A: np.ndarray, mu: float, G: np.ndarray, tg: tuple, i: int, ref: list[dict], rel: float, rng: np.random.Generator,
    rain: Rain | None = None, batch: int = 500,
) -> tuple[float, float, int]:
    """Rao-Blackwell MC: exact for few shocks, best-allocated samples for the rest.
    tg: the target, i: its column in ref. Returns estimate, standard error, samples."""
    fixed = sum(x["weight"] * x["mean"][i] for x in ref if x["listed"])
    todo = [x for x in ref if not x["listed"]]
    w = np.array([x["weight"] for x in todo])
    N, m1, m2 = (np.zeros(len(todo)) for _ in range(3))

    def draw(j: int, count: int) -> None:
        """count more samples of case j, accumulated into N, m1, m2."""
        v = ac.moments(landings(A, mu, todo[j]["S"], rng, count)[0], G, {"t": tg}, rain)[0][:, 0]
        N[j] += count
        m1[j] += v.sum()
        m2[j] += (v**2).sum()

    for j in range(len(todo)):
        draw(j, 50)
    while True:
        sd = np.sqrt(np.maximum(m2 / N - (m1 / N) ** 2, 0))
        est, se = fixed + w @ (m1 / N), np.sqrt((w**2 * sd**2 / N).sum())
        if se <= rel * est or N.sum() > 5e6:
            return est, se, int(N.sum())
        share = w * sd / (w @ sd)  # Neyman allocation
        for j in np.flatnonzero(share * batch >= 0.5):
            draw(j, int(np.ceil(share[j] * batch)))


def run_quantum(
    ref: list[dict], tg: tuple, i: int, queries: int, rng: np.random.Generator, ranges: tuple | None = None,
) -> tuple[float, int]:
    """One simulated run with this query budget: IQAE split by the number of shocks, or with
    ranges = (lo, hi) per number of shocks for this target, RB+IQAE. Estimate and queries spent."""
    w, listed = np.array([x["weight"] for x in ref]), np.array([x["listed"] for x in ref])
    a = np.array([x["mean"][i] for x in ref]) / tg[2]
    if ranges is None:
        w, a, fixed, _ = ac.quantum_parts(w, a, listed)
    else:
        w, a, fixed, _ = ac.rb_iqae_parts(w, a, ranges[0][: len(ref)] / tg[2], ranges[1][: len(ref)] / tg[2], listed)
    # a round of IQAE is not split, so ask for a little more and stop at the first result that spent enough
    runs = estimates_by_budget(w, a, fixed, np.unique((queries * np.linspace(1, 3, 41)).astype(int)), rng)
    est, used = next((x for x in runs if x[1] >= queries), runs[-1])
    return est * tg[2], used


def solve_groups(title: str, pf: Portfolio, kp: int, kf: int, accuracy: float, budget: float, seed: int) -> list[dict]:
    """Group portfolio: expected loss in closed form, exact if it fits the budget, else the
    cheapest predicted method per target, checked against a large reference."""
    A, mu, q, own, G = as_family(pf)
    n, size, rain = pf.n, int(A.sum(axis=1).max()), rain_or_none(pf)
    lim, T = 0.0 if rain is None else rain[2], pf.threshold / ac.UNIT  # T in quarters
    targets = {"expected loss": ac.target("loss", None, n, lim), f"{kp}+ pay": ac.target("pay", kp, n),
               "loss > T": ac.target("tail", T, n, lim), "stop-loss": ac.target("stop", T, n, lim),
               f"{kf}+ exhausted": ac.target("full", kf, n)}
    rng = np.random.default_rng(seed)
    ref = ac.reference(A, mu, G, targets, rng, samples=PILOT, rain=rain)
    W, mean, square, sd = (np.array([x[k] for x in ref]) for k in ("weight", "mean", "square", "sd"))
    listed, rough = np.array([x["listed"] for x in ref]), W @ mean
    print(f"\n{title}, loss threshold {pf.threshold / (n * model_a.SUBLIMIT_USD):.0%}, accuracy {accuracy:.1%}"
          + ("" if rain is None else ", earthquake + rain"))
    # neglected probability: well below the smallest target at the wanted accuracy
    limits.DELTA = min(1e-5, 0.1 * accuracy * min(v / t[2] for v, t in zip(rough[1:], list(targets.values())[1:])))
    print("expected loss: add up the average payout of every country, no sampling needed")
    hits = np.arange(40)  # shared shocks that hit one country (Poisson, mean mu x its groups)
    one = poisson.pmf(hits, mu * A.sum(axis=0)[:, None]) @ (G[np.minimum(hits, model_a.Q)] @ np.arange(model_a.Q + 1))
    wet = 0.0 if rain is None else lim * sum(pj * pr.sum() for pj, pr in model_a.rain_states(rain, n))
    el = float(one.sum()) * ac.UNIT + wet
    results = [dict(target="expected loss", estimate=el, low=el, high=el, method="exact", queries=0)]

    # exact: the two counts are not in the merging solver, so it is used for the loss questions only
    t0 = time.perf_counter()
    solved = {}
    try:
        dist, _ = limits.merged_exact(A, mu, G, budget)
        solved = {k: float(dist @ ac.loss_values(t, len(dist), n, rain)[0]) for k, t in targets.items() if t[0] in ("tail", "stop")}
        print(f"exact finished in {time.perf_counter() - t0:.2f} s for loss > T and stop-loss")
    except limits.TooHard:
        print(f"exact BREAKS (over {budget:g} s or {limits.MAX_STATES:,} stories in memory) -> sampling or quantum")

    # predict the queries of every method; RB+IQAE needs each target's proven range per number of shocks
    big = ac.reference(A, mu, G, targets, np.random.default_rng(seed + 1), rain=rain)
    lo, hi = ac.proven_ranges(max(len(ref), len(big)) - 1, n, size, G, targets, rain)
    base = ac.brief_base(W, mean, square, ac.yearly_tilt(A, mu, q, own, targets, rng, samples=4000, rain=rain))
    pilot, table = 50 * int((~listed).sum()), {}
    for i, (k, t) in enumerate(targets.items()):
        if t[0] == "loss" or k in solved:
            continue
        w, a, fixed, p = ac.quantum_parts(W, mean[:, i] / t[2], listed)
        x, y = ac.iqae_curve(w, a, fixed, p, REPS, seed)
        rw, ra, rf, _ = ac.rb_iqae_parts(W, mean[:, i] / t[2], lo[: len(ref), i] / t[2], hi[: len(ref), i] / t[2], listed)
        rx, ry = ac.iqae_curve(rw, ra, rf, p, REPS, seed)
        table[k] = dict({m: v[i] / accuracy**2 for m, v in base.items()}, **{"RB-MC": (W @ sd[:, i] / (accuracy * rough[i])) ** 2 + pilot,
                        "IQAE split": budget_for(x, y, accuracy), "RB+IQAE": budget_for(rx, ry, accuracy)})
    cols = [*BRIEF, *QUANTUM_AND_RB]
    if table:
        print("\npredicted queries")
        print(f"  {'target':>16} " + " ".join(f"{c:>11}" for c in cols))
        for k, row in table.items():
            print(f"  {k:>16} " + " ".join(f"{row[c]:>11.2g}" for c in cols))

    # pick the cheapest per target and run it; check against the larger reference
    check = np.array([x["weight"] for x in big]) @ np.array([x["mean"] for x in big])
    print("\nresults")
    print(f"  {'target':>16} {'best of brief':>13} {'quantum gain':>12} | {'picked':>11} {'estimate':>11} {'queries':>9} {'off by':>7}")
    for i, (k, t) in enumerate(targets.items()):
        if k not in table:
            est = results[0]["estimate"] if t[0] == "loss" else solved[k]
            if t[0] != "loss":
                results.append(dict(target=k, estimate=est, low=est, high=est, method="exact", queries=0))
            print(f"  {k:>16} {'-':>13} {'-':>12} | {'exact':>11} {est:>11.4g} {0:>9} {est / check[i] - 1:>+7.2%}")
            continue
        row = table[k]
        rival = min(BRIEF, key=lambda c: row[c])
        quantum = min(("IQAE split", "RB+IQAE"), key=lambda c: row[c])
        pick = min((*QUANTUM_AND_RB, rival), key=lambda c: row[c])
        if pick in ("IQAE split", "RB+IQAE"):  # simulated; its relative RMSE is the wanted accuracy
            ranges = (lo[:, i], hi[:, i]) if pick == "RB+IQAE" else None
            est, used = run_quantum(big, t, i, int(np.ceil(row[pick])), rng, ranges)
            half = Z95 * accuracy * est
        else:  # RB-MC also stands in for a brief sampler: same answer, fewer samples
            est, se, used = run_smart(A, mu, G, t, i, ref, accuracy, rng, rain)
            pick, half = "RB-MC", Z95 * se
        print(f"  {k:>16} {rival:>13} {row[rival] / row[quantum]:>11.1f}x | {pick:>11} {est:>11.4g} {used:>9,} {est / check[i] - 1:>+7.2%}")
        results.append(dict(target=k, estimate=float(est), low=float(max(est - half, 0)), high=float(est + half), method=pick,
                            queries=int(used), predicted=row, brief_best=rival))
    qubits = t_count(n, size, len(A), 100, rain=rain is not None)[3]
    print(f"  quantum gain = best of the brief's samplers / best of IQAE split and RB+IQAE, in queries. A real run needs about {qubits} logical qubits.")
    return results


def solve(path: Path, data_dir: Path, accuracy: float, budget: float, seed: int) -> dict:
    """One portfolio file -> result in the harness format, plus the method of every target."""
    t0 = time.perf_counter()
    title, pf, opts = load(path, data_dir)
    if 2 * 5 ** len(pf.quake_sources()[1]) <= EXACT_STATES:
        rows = solve_exact(title, pf, opts.get("names"))
    else:
        rows = solve_groups(title, pf, opts["joint_payment"], opts["joint_exhaustion"], accuracy, budget, seed)
    names = [r["target"] for r in rows]
    resources = dict(method="angelq_engine", execution="classical_cpu, quantum simulated", seconds=time.perf_counter() - t0,
                     methods={r["target"]: r["method"] for r in rows}, queries={r["target"]: r["queries"] for r in rows})
    return to_result(names, *(np.array([r[k] for r in rows]) for k in ("estimate", "low", "high")), resources)


# ---------------------------------------------------------------- run
def run(
    data_dir: Path, out: Path, portfolios: list[Path] = (), accuracy: float = 0.01, budget: float = 60.0,
    seed: int = 0,
) -> dict[str, dict]:
    """Solve each portfolio file; write engine.json. Default portfolios: adb-base.json (next to
    data_dir; only with qjlb), portfolios/central_asia.json and portfolios/portfolio40.json."""
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).parent / "portfolios"
    if not portfolios:
        portfolios = [here / "central_asia.json", here / "portfolio40.json"]
        if HAS_QJLB:
            portfolios.insert(0, data_dir.parent / "scenarios" / "adb-base.json")
        else:
            print("adb-base.json skipped: it needs qjlb (source .venv/bin/activate)")
    report = {}
    saved = limits.DELTA  # solve_groups changes it; later steps get the default back
    try:
        for path in portfolios:
            report[path.stem] = solve(path, data_dir, accuracy, budget, seed)
    finally:
        limits.DELTA = saved
    (out / "engine.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {out}/engine.json")
    return report
