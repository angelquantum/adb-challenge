"""How much do our five-country answers depend on our assumptions? Earthquakes + rain, exact solver.

    python check_assumptions.py <organisers repo>/data

(a) adds a KGZ-TJK shared source at ADB's own rate (each country's total rate stays the same)
(b) gives KAZ, TKM and UZB the contract of KGZ, then of TJK, instead of the average

Run it from the adb-challenge folder. It writes no files.
"""

import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from analysis.model.model_a import build_portfolio
from quantum.portfolio import exact_targets

PROBS = "annual_earthquake_exceedance_probabilities"
data = Path(sys.argv[1]).resolve()
terms = json.loads((data / "adb_terms.json").read_text())


def with_adb_pair(pf):
    """(a) one more shared source, KGZ + TJK, at the mean of (chance the other pays) * (rate)."""
    names = [c.name for c in pf.countries]
    k, t = names.index("KGZ"), names.index("TJK")
    cond = terms["same_event_conditional_trigger_probabilities"]
    rate_of = pf.rates()[1]  # all paying earthquakes per year, per country
    rate = float(np.mean([cond["TJK_given_KGZ"] * rate_of[k], cond["KGZ_given_TJK"] * rate_of[t]]))
    print(f"(a) KGZ-TJK rate: {rate:.3%} a year (expected: about 0.30%)")
    return replace(pf, groups=pf.groups + (((k, t), rate),))  # own events shrink by themselves


def with_contract_of(source):
    """(b) KAZ, TKM and UZB get the published contract of `source`; triggers are set again."""
    changed = json.loads(json.dumps(terms))
    for c in ("KAZ", "TKM", "UZB"):
        changed[PROBS][c] = terms[PROBS][source]
    with tempfile.TemporaryDirectory() as d:
        os.symlink(data / "seismic.npz", Path(d) / "seismic.npz")
        (Path(d) / "adb_terms.json").write_text(json.dumps(changed))
        return build_portfolio(Path(d))


base = build_portfolio(data)
cases = {
    "base": base,
    "(a) + KGZ-TJK": with_adb_pair(base),
    "(b) KGZ rates": with_contract_of("KGZ"),
    "(b) TJK rates": with_contract_of("TJK"),
}
ref = exact_targets(base)
print(f"\n{'case':<15} {'sources':>7} " + " ".join(f"{k:>22}" for k in ref))
for label, pf in cases.items():
    now = exact_targets(pf)
    cells = [f"{v:.4g} ({v / ref[k] - 1:+.1%})" for k, v in now.items()]
    print(f"{label:<15} {len(pf.groups):>7} " + " ".join(f"{c:>22}" for c in cells))
