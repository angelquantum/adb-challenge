"""The risk engine: give it a portfolio, it picks the method per target.

  1. exact, if it finishes within `budget` seconds (60 = harness limit)
  2. otherwise predict the queries of every method for the wanted accuracy and run the
     cheapest: the brief's samplers, Rao-Blackwell MC (RB-MC) or IQAE split by shocks
Five targets: expected loss, joint payment, loss > T, stop-loss, joint exhaustion; with many
countries "joint" = at least k of them (half pay, a quarter exhausted, unless the portfolio
file sets joint_payment / joint_exhaustion).

Portfolio files:
  adb-*.json         ADB's two-country bonds (organisers' format, needs qjlb)
  model_a_*.npz      the five real countries (written by model/model_a)
  portfolios/*.json  many countries hit in groups (our format, track "angelq_groups")
Quantum runs are SIMULATED: no computer can run 40 countries yet, so the circuit's success
probabilities come from a large RB-MC reference, without noise.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import poisson

from analysis.compare import all_cases as ac
from analysis.compare.queries_adb import budget_for, estimates_by_budget
from analysis.model import limits, model_a
from analysis.model.overlap import family, landings
from quantum.resources import t_count

BRIEF = ("Monte Carlo", "stratified", "importance")  # Sobol gives no usable numbers for rare losses
PILOT = 4000  # reference samples per number of shocks, for the predictions
REPS = 60  # simulated quantum runs per prediction


# ---------------------------------------------------------------- small portfolios: exact
def report_exact(title: str, names: list[str], values, seconds: float, why: str) -> list[dict]:
    """Print exact results and return them as result rows."""
    print(f"\n{title}\nexact finished in {seconds:.2f} s -> {why}")
    print(f"  {'target':>42} {'value':>12}")
    for nm, v in zip(names, values):
        print(f"  {nm:>42} {v:>12.5g}")
    return [dict(target=nm, estimate=float(v), method="exact", queries=0) for nm, v in zip(names, values)]


def solve_adb(path: Path) -> list[dict]:
    """ADB scenario file: the organisers' exact solver."""
    from qjlb.bond import BOND_METHODS, BondModel  # only this input needs qjlb

    t0 = time.perf_counter()
    model = BondModel.load(path)
    est = BOND_METHODS["exact"](model)["estimates"]
    return report_exact(f"{path.stem}: ADB bonds, 2 countries", list(est), [v["estimate"] for v in est.values()],
                        time.perf_counter() - t0, "no sampling needed")


def solve_real(path: Path) -> list[dict]:
    """model_a_*.npz: Model A's exact solver."""
    f = np.load(path, allow_pickle=False)
    t0 = time.perf_counter()
    values, _ = model_a.exact(f["shared_rate"], f["shared_q"], f["stream_rate"], float(f["years"]))
    return report_exact(f"{path.stem}: {len(f['countries'])} real countries, earthquakes", model_a.target_names(), values,
                        time.perf_counter() - t0, "no sampling needed")


# ---------------------------------------------------------------- large portfolios
def run_smart(
    A: np.ndarray, mu: float, G: np.ndarray, tg: tuple, i: int, ref: list[dict], rel: float, rng: np.random.Generator,
    batch: int = 500,
) -> tuple[float, float, int]:
    """Rao-Blackwell MC: exact for few shocks, best-allocated samples for the rest.
    tg: the target, i: its column in ref. Returns estimate, standard error, samples."""
    fixed = sum(x["weight"] * x["mean"][i] for x in ref if x["listed"])
    todo = [x for x in ref if not x["listed"]]
    w = np.array([x["weight"] for x in todo])
    N, m1, m2 = (np.zeros(len(todo)) for _ in range(3))

    def draw(j: int, count: int) -> None:
        """count more samples of case j, accumulated into N, m1, m2."""
        v = ac.moments(landings(A, mu, todo[j]["S"], rng, count)[0], G, {"t": tg})[0][:, 0]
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


def run_quantum(ref: list[dict], tg: tuple, i: int, queries: int, rng: np.random.Generator) -> tuple[float, int]:
    """One simulated run of IQAE split by the number of shocks with this query budget:
    estimate and queries spent."""
    w, listed = np.array([x["weight"] for x in ref]), np.array([x["listed"] for x in ref])
    w, a, fixed, _ = ac.quantum_parts(w, np.array([x["mean"][i] for x in ref]) / tg[2], listed)
    # a round of IQAE is not split, so ask for a little more and stop at the first result that spent enough
    runs = estimates_by_budget(w, a, fixed, np.unique((queries * np.linspace(1, 3, 41)).astype(int)), rng)
    est, used = next((x for x in runs if x[1] >= queries), runs[-1])
    return est * tg[2], used


def solve_groups(cfg: dict, data_dir: Path, accuracy: float, budget: float, seed: int) -> list[dict]:
    """Group portfolio: expected loss in closed form, exact if it fits the budget, else the
    cheapest predicted method per target, checked against a large reference."""
    n, size = cfg["countries"], cfg["group_size"]
    terms = json.loads((data_dir / "adb_terms.json").read_text())
    r = model_a.contract_rates(terms, ["average"])[0] * cfg["payment_frequency"]
    _, mu, q, own, G = family(n, size, cfg["shared_fraction"], r, model_a.TERM_YEARS)
    A = limits.groups(cfg["layout"], n, size, cfg["seed"])
    T = cfg["threshold_fraction"] * n * model_a.Q
    kp, kf = cfg.get("joint_payment", n // 2), cfg.get("joint_exhaustion", n // 4)
    targets = {"expected loss": ac.target("loss", None, n), f"{kp}+ pay": ac.target("pay", kp, n), "loss > T": ac.target("tail", T, n),
               "stop-loss": ac.target("stop", T, n), f"{kf}+ exhausted": ac.target("full", kf, n)}
    rng = np.random.default_rng(seed)
    ref = ac.reference(A, mu, G, targets, rng, samples=PILOT)
    W, mean, square, sd = (np.array([x[k] for x in ref]) for k in ("weight", "mean", "square", "sd"))
    listed, rough = np.array([x["listed"] for x in ref]), W @ mean
    print(f"\n{cfg['name']}, loss threshold {cfg['threshold_fraction']:.0%}, accuracy {accuracy:.1%}")
    # neglected probability: well below the smallest target at the wanted accuracy
    limits.DELTA = min(1e-5, 0.1 * accuracy * min(v / t[2] for v, t in zip(rough[1:], list(targets.values())[1:])))
    print("expected loss: add up the average payout of every country, no sampling needed")
    hits = np.arange(40)  # shared shocks that hit one country (Poisson, mean mu x its groups)
    one = poisson.pmf(hits, mu * A.sum(axis=0)[:, None]) @ (G[np.minimum(hits, model_a.Q)] @ np.arange(model_a.Q + 1))
    results = [dict(target="expected loss", estimate=float(one.sum()) * ac.UNIT, method="exact", queries=0)]

    # exact: the two counts are not in the merging solver, so it is used for the loss questions only
    t0 = time.perf_counter()
    solved = {}
    try:
        dist, _ = limits.merged_exact(A, mu, G, budget)
        s = np.arange(len(dist))
        solved = {k: float(dist @ ac.of_loss(t, s)) for k, t in targets.items() if t[0] in ("tail", "stop")}
        print(f"exact finished in {time.perf_counter() - t0:.2f} s for loss > T and stop-loss")
    except limits.TooHard:
        print(f"exact BREAKS (over {budget:g} s or {limits.MAX_STATES:,} stories in memory) -> sampling or quantum")

    # predict the queries of every method
    base = ac.brief_base(W, mean, square, ac.yearly_tilt(A, mu, q, own, targets, rng, samples=4000))
    pilot, table = 50 * int((~listed).sum()), {}
    for i, (k, t) in enumerate(targets.items()):
        if t[0] == "loss" or k in solved:
            continue
        w, a, fixed, p = ac.quantum_parts(W, mean[:, i] / t[2], listed)
        x, y = ac.iqae_curve(w, a, fixed, p, REPS, seed)
        table[k] = dict({m: v[i] / accuracy**2 for m, v in base.items()}, **{"RB-MC": (W @ sd[:, i] / (accuracy * rough[i])) ** 2 + pilot,
                        "IQAE split": budget_for(x, y, accuracy)})
    cols = [*BRIEF, "RB-MC", "IQAE split"]
    if table:
        print("\npredicted queries")
        print(f"  {'target':>16} " + " ".join(f"{c:>11}" for c in cols))
        for k, row in table.items():
            print(f"  {k:>16} " + " ".join(f"{row[c]:>11.2g}" for c in cols))

    # pick the cheapest per target and run it; check against a larger reference
    big = ac.reference(A, mu, G, targets, np.random.default_rng(seed + 1))
    check = np.array([x["weight"] for x in big]) @ np.array([x["mean"] for x in big])
    print("\nresults")
    print(f"  {'target':>16} {'best of brief':>13} {'quantum gain':>12} | {'picked':>11} {'estimate':>11} {'queries':>9} {'off by':>7}")
    for i, (k, t) in enumerate(targets.items()):
        if k not in table:
            est = results[0]["estimate"] if t[0] == "loss" else solved[k]
            if t[0] != "loss":
                results.append(dict(target=k, estimate=est, method="exact", queries=0))
            print(f"  {k:>16} {'-':>13} {'-':>12} | {'exact':>11} {est:>11.4g} {0:>9} {est / check[i] - 1:>+7.2%}")
            continue
        row = table[k]
        rival = min(BRIEF, key=lambda c: row[c])
        pick = min(("RB-MC", "IQAE split", rival), key=lambda c: row[c])
        if pick == "IQAE split":
            est, used = run_quantum(big, t, i, int(np.ceil(row[pick])), rng)  # simulated
        else:  # RB-MC also stands in for a brief sampler: same answer, fewer samples
            est, _, used = run_smart(A, mu, G, t, i, ref, accuracy, rng)
            pick = "RB-MC"
        print(f"  {k:>16} {rival:>13} {row[rival] / row['IQAE split']:>11.1f}x | {pick:>11} {est:>11.4g} {used:>9,} {est / check[i] - 1:>+7.2%}")
        results.append(dict(target=k, estimate=float(est), method=pick, queries=int(used), predicted=row, brief_best=rival))
    qubits = t_count(n, size, len(A), 100)[3]
    print(f"  quantum gain = best of the brief's samplers / IQAE split, in queries. A real run needs about {qubits} logical qubits.")
    return results


# ---------------------------------------------------------------- run
def run(
    data_dir: Path, out: Path, portfolios: list[Path] = (), accuracy: float = 0.01, budget: float = 60.0,
    seed: int = 0,
) -> dict[str, list[dict]]:
    """Solve each portfolio file; write engine.json. Default portfolios: adb-base.json (next to
    data_dir), out/model_a_pairs.npz and portfolios/portfolio40.json."""
    out.mkdir(parents=True, exist_ok=True)
    portfolios = portfolios or [data_dir.parent / "scenarios" / "adb-base.json", out / "model_a_pairs.npz",
                                Path(__file__).parent / "portfolios" / "portfolio40.json"]
    report = {}
    saved = limits.DELTA  # solve_groups changes it; later steps get the default back
    try:
        for path in portfolios:  # the file type decides the solver
            if path.suffix == ".npz":
                report[path.stem] = solve_real(path)
                continue
            cfg = json.loads(path.read_text())
            if cfg["track"] == "adb_drb":
                report[path.stem] = solve_adb(path)
            elif cfg["track"] == "angelq_groups":
                report[path.stem] = solve_groups(cfg, data_dir, accuracy, budget, seed)
            else:
                raise SystemExit(f"{path}: unknown portfolio type {cfg['track']!r}")
    finally:
        limits.DELTA = saved
    (out / "engine.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nwrote {out}/engine.json")
    return report
