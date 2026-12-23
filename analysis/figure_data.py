"""Collect the step outputs in <out> into figure_data.json, the one input of figures.py.

    python -m analysis --data-dir <harness>/data --steps figure_data figures

Each key comes from one step's output; a key whose output is missing is left out, and
figures.py skips the figures that need it (figures.NEEDS lists them).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import gammaln
from scipy.stats import poisson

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
        return min(v for v in (q["IQAE one"], q["IQAE split"], q.get("RB+IQAE"), q.get("IQAE distributed")) if v is not None)

    def gain(r: dict) -> float:
        q = r["queries"]["0.01"]
        return float(np.nanmin([q[m] for m in BRIEF]) / quantum(q))

    uses = [by_kind(cases["adb"]), by_kind(cases["five"])] + [by_kind(cases["forty"], lv) for lv in range(3)]
    prob = [next(r["value"] for r in rows if r["kind"] == "tail") for rows in uses[2:]]  # P(loss > T) per level
    formula = {f"formula{w}": formula_border(border["rate"], w) for w in (5, 3)}
    return dict(regime=dict(border, **formula, errors=ERRORS.tolist(), bars=bars, best=best, rb_gain=rb_gain, prob=prob,
                            gain=[[gain(r) for r in rows] for rows in uses]))


CASES_MAX = 2e9  # landing cases the compiled listing solver gets through in about 12 s
TAIL_CUT = 1e-10  # S* = smallest S with P(more than S* shocks) below this


def landing_cases(K: int, mean: float) -> float:
    """sum over S <= S* of C(K + S - 1, S): the ways S shocks can land on K groups, S* the
    smallest S with P(S > S*) < TAIL_CUT for S ~ Poisson(mean)."""
    top = int(poisson.isf(TAIL_CUT, mean)) + 1
    while poisson.sf(top, mean) >= TAIL_CUT:
        top += 1
    S = np.arange(top + 1)
    return float(np.exp(gammaln(K + S) - gammaln(K) - gammaln(S + 1)).sum())


def formula_border(rate: float, w: int, share: float = 0.5, ns=range(5, 61)) -> list[list[float]]:
    """Predicted exact border for irregular groups of w: per portfolio size n (n groups), the
    largest payment frequency f with landing_cases <= CASES_MAX (bisection on log f in
    [0.05, 30]); each group's shocks per term = share x rate x f x years / w, as model.overlap.family."""
    from analysis.model.model_a import TERM_YEARS

    out = []
    for n in ns:
        if n <= w:
            continue
        ok = lambda f: landing_cases(n, n * share * rate * f * TERM_YEARS / w) <= CASES_MAX
        lo, hi = np.log(0.05), np.log(30.0)
        if ok(30.0):
            out.append([n, 30.0])
            continue
        if not ok(0.05):
            out.append([n, 0.0])
            continue
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if ok(np.exp(mid)) else (lo, mid)
        out.append([n, float(np.exp(lo))])
    return out


def fixed_budget_table(cases: dict, budgets=(8192, 100_000)) -> list[dict]:
    """Table C: relative error of every method at a fixed budget of queries (the brief's metric).
    Brief samplers sqrt(base / N) (Sobol: its measured curve); RB-MC sd / sqrt(N - pilot);
    IQAE methods: their measured curves (monotone envelope, log-log, slope -1 past the end).
    None = not run, or the budget is below the method's first step; 0 = exact."""
    from analysis.figures import by_kind, single

    def curve_at(c, N):
        x, y = np.array(c[0], float), np.maximum.accumulate(np.maximum(np.array(c[1], float), 1e-12)[::-1])[::-1]
        if N < x[0]:
            return None
        if N >= x[-1]:
            return float(y[-1] * x[-1] / N)
        return float(np.exp(np.interp(np.log(N), np.log(x), np.log(y))))

    rows = []
    uses = [("ADB, 2 countries", by_kind(cases["adb"])), ("Central Asia, 5", by_kind(cases["five"]))]
    uses += [(f"40 countries, level {lv}", by_kind(cases["forty"], lv)) for lv in range(3)]
    uses += [("40 countries, T = 50%", single(cases["forty"]))]
    for name, rs in uses:
        for r in rs:
            if name.endswith("T = 50%") and r["kind"] not in ("tail", "stop"):
                continue
            for N in budgets:
                e = {m: float(np.sqrt(r["base"][m] / N)) for m in ("Monte Carlo", "stratified", "importance")}
                x, y = r["sobol"]
                e["Sobol"] = curve_at([x, y], N) if y[-1] < 0.8 else None
                e["RB-MC"] = 0.0 if r["sd"] is None else (float(r["sd"] / np.sqrt(N - r["pilot"])) if N > r["pilot"] else None)
                for k, m in (("one", "IQAE one"), ("split", "IQAE split"), ("rb_iqae", "RB+IQAE"), ("distributed", "IQAE distributed")):
                    e[m] = curve_at(r[k], N) if k in r else None
                rows.append(dict(portfolio=name, target=r["target"], kind=r["kind"], value=r["value"], budget=N, error=e))
    return rows


def refresh_rb_seconds(forty: list[dict]) -> None:
    """RB+IQAE time from its own loader (all_cases.rb_iqae_seconds), also for runs made before
    the fix (they costed it with the split loader's T gates)."""
    from analysis.compare.all_cases import rb_iqae_seconds

    for r in forty:
        if "rb_iqae" in r.get("seconds", {}) and "strata" in r and len(r["kmax"]["0.05"]) > 2:
            r["seconds"]["rb_iqae"] = rb_iqae_seconds(r, 40, 5, 40)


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
        refresh_rb_seconds(cases["forty"])
        data.update({k: v for k, v in shock_split_keys(cases["forty"]).items() if v})  # older runs have no strata
    if (v := _read(out, "all_cases_robust")) is not None:
        data["robust7"] = v
    if (v := _read(out, "engine")) is not None and all("portfolio" in r for r in v.values()):
        data["engine"] = v  # older engine.json has no portfolio summary
    border = _read(out, "limits_border")
    if border is not None and {"adb", "five", "forty"} <= set(cases):
        data.update(regime_keys(border, cases))
    if {"adb", "five", "forty"} <= set(cases):
        data["budget_table"] = fixed_budget_table(cases)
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
