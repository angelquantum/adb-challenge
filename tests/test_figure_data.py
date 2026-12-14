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
