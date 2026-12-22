"""figure_data collects step outputs; figures skips a figure whose data is missing."""

import json

import numpy as np
import pytest

from analysis import figure_data, figures


def row(n, s, w, p):
    return dict(n=n, s=s, w=w, mean_shared_shocks=0.1, S=3, placements=10 * w, exact_seconds=0.01, max_z=1.0, **{"exceed_50%": p})


def test_overlap_uses_the_largest_portfolio():
    rows = [row(5, 0.5, 2, 0.1), row(20, 0.5, 2, 0.2), row(20, 0.05, 3, 0.3)]
    d = figure_data.overlap_keys(rows)
    assert d["overlap_exact"] == {"0.5": [[2, 0.2]], "0.05": [[3, 0.3]]}
    assert d["overlap"]["0.5"][0][3] == 20  # placements sit at index 3, as fig_overlap reads them


def test_collect_and_missing(tmp_path):
    (tmp_path / "limits.json").write_text(json.dumps([{"layout": "mixed"}]))
    (tmp_path / "all_cases_forty.json").write_text(json.dumps([{"kind": "tail"}]))
    data = figure_data.collect(tmp_path)
    assert set(data) == {"limits", "cases"}
    miss = figures.missing(data)
    assert "fig5_exact_limits" not in miss and "fig9_queries_40countries" not in miss
    assert miss["fig10_runtime"] == ["cases.forty.0.seconds"]
    assert miss["fig8_queries_all"] == ["cases.adb", "cases.five"]


def test_wb_figure_summary_on_a_tiny_catalogue():
    import numpy as np

    from analysis.catalogue import wb_stats

    countries = ["KGZ", "TJK", "KAZ", "UZB"]
    rates = np.array([0.5, 0.25, 0.25])
    loss = np.array([[6e7, 0, 0, 6e7], [5e8, 0, 6e7, 0], [0, 6e7, 0, 0]])  # rows: KGZ+UZB, KGZ+KAZ, TJK
    d = wb_stats.figure_summary(countries, rates, loss, 5e7)
    assert d["nhit"] == [0.0, 0.25, 0.75, 0.0, 0.0]
    lam = np.array([0.75, 0.25, 0.25, 0.5])
    assert d["rho"][0][3] == np.float64(0.5 / np.sqrt(lam[0] * lam[3]))
    assert d["fade"]["KGZ–UZB"][0][-1] == 0.0  # at 400m only the KGZ+KAZ row still hits KGZ


def test_seconds_to_and_adb_rows(tmp_path):
    from analysis.compare import all_cases as ac
    from quantum.resources import t_count

    row = dict(queries={"0.05": {"IQAE one": 1e4, "IQAE split": 2e3}}, kmax={"0.05": [100, 10]},
               base={"Monte Carlo": 4.0}, rb_seconds=0.3)
    s = ac.seconds_to(row, 1e-6, 40, 5, 40, rain=True)
    assert s["mc"] == 1e-6 * 4.0 / 0.05**2 and s["rb"] == 0.3
    assert s["split"] == 2e3 * t_count(40, 5, 40, 10, rain=True)[0] / ac.T_RATE and s["split100"] == s["split"] / 100
    (tmp_path / "queries_adb_cases.json").write_text(json.dumps({"adb-base": [{"kind": "loss"}]}))
    assert figure_data.collect(tmp_path)["cases"]["adb"] == [{"kind": "loss"}]


def fake_row(kind, value, seed=0, T=None, level=0):
    """A row shaped like all_cases.analyse output (plus forty's extras), synthetic numbers."""
    q = {rel: {"Monte Carlo": 1e6, "Sobol": 1e5, "stratified": 5e5, "importance": 2e5, "IQAE one": 4e4,
               "IQAE split": 1e4 * (1 + level), "RB-MC": 2e4, "RB+IQAE": 3e3} for rel in ("0.05", "0.01", "0.001")}
    return dict(kind=kind, target=f"{kind}{level}", x=None if T is None else T * 160, value=value, seed=seed, queries=q,
                scale=1.0 if kind in ("pay", "tail", "full") else 1e9, rb_iqae=[[1e3, 1e5], [0.2, 0.002]],
                base={"Monte Carlo": 1e3, "stratified": 5e2, "importance": 2e2}, sobol=[[1e3, 1e4], [0.1, 0.05]],
                one=[[1e3, 1e5], [0.5, 0.005]], split=[[1e3, 1e5], [0.3, 0.003]], sd=0.5, pilot=500,
                kmax={"0.05": [400, 40], "0.01": [2000, 200]},
                strata=dict(S=list(range(12)), W=[0.5 ** s for s in range(12)], a=[min(1.0, 1e-6 * 4.0 ** s) for s in range(12)], T=T,
                            listed=[s < 2 for s in range(12)], scale=1.0))


def test_shock_split_and_regime_draw(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    levels = [(0.3, 20, 10), (0.4, 25, 13), (0.5, 30, 17)]
    forty = [fake_row("loss", 2e8)] + [r for lv, (T, _, _) in enumerate(levels) for r in
             (fake_row("pay", 1e-3, level=lv), fake_row("tail", 1e-3 / 10**lv, T=T, level=lv),
              fake_row("stop", 1e4, T=T, level=lv), fake_row("full", 1e-5, level=lv))]
    small = [fake_row(k, 0.01) for k in ("loss", "pay", "tail", "stop", "full")]
    robust = [fake_row(k, 1e-3, seed=s) for s in range(2) for k in ("pay", "tail", "stop") for _ in range(7)]
    robust += [fake_row("full", 1e-5, seed=s) for s in range(2) for _ in range(8)]
    files = {"all_cases_forty": forty, "all_cases_five": small, "queries_adb_cases": {"adb-base": small},
             "all_cases_robust": robust, "limits_border": dict(rate=0.08, ca=9.0, border5=[[10, 4.0], [60, 0.5]], border3=[[10, 9.0], [60, 1.0]])}
    for name, v in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(v))
    data = figure_data.collect(tmp_path)
    assert set(data["hard"]) == {"0.3|loss > T", "0.4|loss > T", "0.5|loss > T"}
    R = data["regime"]
    assert {k: len(v) for k, v in R["bars"].items()} == dict.fromkeys(("pay", "tail", "stop", "full"), 3) and len(R["gain"]) == 5
    # from the curves: RB-MC (0.5 / e)^2 + 500 against RB+IQAE 1e3 x 0.2 / e (slope -1 past its last point)
    assert R["best"][0][1] == ["RB", "tie"]  # 1%: 3,000 vs 20,000; 0.1%: 250,500 vs 200,000 (within 1.3x)
    assert R["rb_gain"][0][1][0] == pytest.approx(3000 / 2e4)
    assert "fig14_complexity" not in figures.missing(data)
    for draw in (figures.fig_split, figures.fig_regime, figures.fig_complexity):
        figures.style()
        draw(data)


def test_border_bisection_on_a_toy_solver():
    from analysis.model import limits

    # the toy "solver" finishes while n * f <= 40
    b = limits.border(lambda n, f: n * f <= 40, [10, 20], f_lo=0.5, f_hi=16.0, steps=12)
    assert abs(b[0][1] - 4.0) < 0.01 and abs(b[1][1] - 2.0) < 0.01


def test_benchmark_table(tmp_path):
    from analysis.compare import benchmark

    small = [fake_row(k, 0.01) for k in ("pay", "tail")]
    small[0]["queries"] = {rel: dict(q, **{"RB-MC": None, "RB+IQAE": None}) for rel, q in small[0]["queries"].items()}  # all exact
    (tmp_path / "all_cases_five.json").write_text(json.dumps(small))
    (tmp_path / "all_cases_robust.json").write_text(json.dumps([fake_row("tail", 1e-3, seed=3)]))
    rows = benchmark.run(None, tmp_path)
    five = [r for r in rows if r["portfolio"].startswith("Central") and r["rel"] == 0.01]
    assert five[0]["best_classical"] == "exact"
    t = five[1]  # brief best: Sobol 1e5; RB-MC 2e4; quantum best: RB+IQAE 3e3
    assert (t["best_classical"], t["best_quantum"]) == ("RB-MC", "RB+IQAE")
    assert t["gain_vs_brief"] == 1e5 / 3e3 and t["gain_vs_rbmc"] == 2e4 / 3e3
    lay = [r for r in rows if "layout 3" in r["portfolio"] and r["rel"] == 0.01][0]
    assert lay["RB-MC"] == (0.5 / 0.01) ** 2 + 500 and lay["RB+IQAE"] is not None
    assert (tmp_path / "benchmark.csv").read_text().count("\n") == len(rows) + 1


def test_pair_z_where_the_gate_skips():
    """Figure 3 z is (model - data) / sqrt(model) for every pair, also where the catalogue gate
    stores 0 (too few rows); names get an en dash. KAZ-TKM in the reference: 2.714 -> 0.0314."""
    v = dict(K=3, names=["KAZ-TKM"], data=[0.0], before=[2.714], after=[0.0314], z0=[0.0], z1=[0.0])
    P = figure_data.pair_keys(v)
    assert P["names"] == ["KAZ–TKM"] and P["z0"][0] == pytest.approx(1.647, abs=1e-3) and P["z1"][0] == pytest.approx(0.177, abs=1e-3)


def test_iqae_queries_and_fmt():
    curve = [[200, 1e3, 1e5], [0.5, 0.2, 0.002]]
    q = figure_data.iqae_queries(curve, np.array([0.9, 0.02, 0.001]))
    assert q[0] == 200 and q[1] == pytest.approx(1e4) and q[2] == pytest.approx(2e5)  # floor, interpolated, slope -1
    assert [figures.fmt(x) for x in (21.3, 589, 17231, 910188, 2e9)] == ["21", "590", "17k", "910k", "2B"]


def test_kept_rule_and_rb_t_count():
    from analysis.compare.common import kept
    from quantum.resources import t_count, t_count_rb

    W, a, L = np.array([0.5, 0.3, 0.2, 1e-3]), np.array([0.0, 1e-3, 1e-2, 1e-4]), np.array([True, False, False, False])
    # P(event) = W @ a = 2.3e-3; S=3: W a = 1e-7 < 1e-4 p, dropped; S=0 listed
    assert kept(W, a, L).tolist() == [False, True, True, False]
    t, rot, tof, qb = t_count_rb(40, 5, 40, 20, 3402)
    assert t < t_count(40, 5, 40, 20, rain=True)[0] and qb < t_count(40, 5, 40, 20, rain=True)[3]
    assert t_count_rb(40, 5, 40, 20, 9000)[0] - t == pytest.approx(8 * (9000 - 3402))  # look-up: 4 T per pattern, twice


def test_fmt_p_single_and_budget_table():
    rows = [fake_row("loss", 2e8)] + [fake_row(k, 1e-3, T=T, level=lv) for lv, T in enumerate((0.3, 0.4, 0.5))
                                     for k in ("pay", "tail", "stop", "full")]
    for r in rows:  # as all_cases: T only for the loss thresholds
        r["strata"]["T"] = r["x"] / 160 if r["kind"] in ("tail", "stop") else None
    assert figures.fmt_p(1.7e-3) == r"$1.7\times10^{-3}$" and figures.fmt_p(9.97e-4) == r"$1.0\times10^{-3}$"
    pick = figures.single(rows)
    assert [r["target"] for r in pick] == ["loss0", "pay1", "tail2", "stop2", "full1"]  # T = 50% for tail and stop
    small = [fake_row(k, 0.01) for k in ("loss", "pay", "tail", "stop", "full")]
    for r in small:
        r["sd"] = None
    tab = figure_data.fixed_budget_table(dict(adb=small, five=small, forty=rows), budgets=(8192,))
    r = next(t for t in tab if t["portfolio"] == "40 countries, level 0" and t["kind"] == "tail")
    assert r["error"]["Monte Carlo"] == pytest.approx(np.sqrt(1e3 / 8192)) and r["error"]["RB-MC"] == pytest.approx(0.5 / np.sqrt(8192 - 500))
    assert r["error"]["IQAE split"] == pytest.approx(0.3 * np.exp(np.log(0.01) * np.log(8.192) / np.log(100)))
    assert next(t for t in tab if t["portfolio"] == "ADB, 2 countries")["error"]["RB-MC"] == 0.0  # exact


def test_formula_border_falls_with_size():
    b = np.array(figure_data.formula_border(0.0398, 5, ns=(10, 20, 40, 60)))
    assert (np.diff(b[:, 1]) <= 0).all() and b[-1, 1] < b[0, 1]
    n, f = b[2]
    assert figure_data.landing_cases(int(n), n * 0.5 * 0.0398 * f * 3 / 5) <= figure_data.CASES_MAX
