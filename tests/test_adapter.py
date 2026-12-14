"""Our exact solver, fed through the adapter, must equal the harness exact on every ADB case."""

import os
from pathlib import Path

import numpy as np
import pytest

qjlb_cli = pytest.importorskip("qjlb.cli")
from adapters.qjlb import portfolio_from_qjlb  # noqa: E402
from quantum.portfolio import exact_targets  # noqa: E402

HARNESS = Path(__file__).parents[2] / "adb-challenge-quantum-joint-loss-scenario-public-main"
SUITE = Path(os.environ.get("QJLB_SUITE", HARNESS / "private-evaluation" / "suite")) / "cases"
CASES = sorted(SUITE.glob("*.json"))


@pytest.mark.parametrize("path", CASES, ids=[p.stem for p in CASES])
def test_matches_harness_exact(path):
    model, _ = qjlb_cli.load_model(str(path))
    if model.config["track"] != "adb_drb":
        pytest.skip("World Bank track not modelled")
    ref = qjlb_cli.methods_for(model)["exact"](model, 0, 0)["estimates"]
    ours = list(exact_targets(portfolio_from_qjlb(model)).values())
    np.testing.assert_allclose(ours, [ref[n]["estimate"] for n in model.metric_names], rtol=1e-9)