"""figure_data collects step outputs; figures skips a figure whose data is missing."""

import json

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
