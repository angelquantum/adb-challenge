"""The only module that knows the qjlb harness: harness model <-> our Portfolio and results."""

from dataclasses import dataclass

import numpy as np

from quantum.portfolio import X_EXHAUSTED, Country, Portfolio, shock_model


@dataclass(frozen=True)
class HarnessPortfolio(Portfolio):
    """Portfolio whose earthquake rates come from the harness instead of tail probabilities."""

    eq_rates: tuple = ()  # per-country quarter-step jump rates, shape (n, 4)
    eq_common: float = 0.0  # shared earthquake rate c

    def rates(self):
        lam = np.array(self.eq_rates)
        mu = np.array([-np.log1p(-c.rain_prob) for c in self.countries]) * self.rain_m
        return lam, lam.sum(axis=1), self.eq_common, mu, self.rain_share * mu.min()


def portfolio_from_qjlb(model) -> HarnessPortfolio:
    """Build our model from a qjlb BondModel (adb_drb track)."""
    c = model.config
    countries = tuple(
        Country(name, eq_tail=(), rho=0.0, rain_prob=q, eq_limit=float(e), rain_limit=float(r))
        for name, q, e, r in zip(model.countries, c["precipitation_annual_trigger_probability"],
                                 model.eq_limit, model.rain_limit, strict=True)
    )
    return HarnessPortfolio(
        countries,
        rain_m=c["precipitation_rate_multiplier"],
        rain_share=c["precipitation_common_rate_share"],
        years=c["term_years"],
        threshold=float(model.threshold),
        eq_rates=tuple(map(tuple, model.earthquake_rates)),
        eq_common=float(model.earthquake_common_rate),
    )


def exact_targets(pf: Portfolio) -> np.ndarray:
    """Exact five targets by sparse convolution over actual loss values (no loss grid)."""
    pz, cond = shock_model(pf)
    q, r = np.arange(10) // 2, np.arange(10) % 2
    loss = np.array([c.eq_limit * q / 4 + c.rain_limit * r for c in pf.countries])
    T, out = pf.threshold, np.zeros(5)
    for z in np.flatnonzero(pz > 0):
        vals, prob = np.zeros(1), np.ones(1)
        for i in range(pf.n):
            vals, inv = np.unique((vals[:, None] + loss[i][None, :]).ravel(), return_inverse=True)
            prob = np.bincount(inv, weights=np.outer(prob, cond[i, z]).ravel())
        pay = np.prod([1 - cond[i, z, 0] for i in range(pf.n)])
        exh = np.prod([cond[i, z, X_EXHAUSTED] for i in range(pf.n)])
        out += pz[z] * np.array([prob @ vals, pay, prob[vals > T].sum(),
                                 prob @ np.maximum(vals - T, 0), exh])
    return out


def to_result(names, est, lo, hi, resources, evidence=None) -> dict:
    """Package estimates in the harness result format; names[i] labels est[i], lo[i], hi[i]
    (for a qjlb model: model.metric_names, in our TARGETS order)."""
    result = {
        "estimates": {name: {"estimate": float(est[i]), "ci95_low": float(lo[i]),
                             "ci95_high": float(hi[i])}
                      for i, name in enumerate(names)},
        "resources": resources,
    }
    if evidence:
        result["evidence"] = evidence
    return result


def distributed_circuit_sha256(pf: Portfolio) -> str:
    """SHA-256 over every local IQAE circuit A (gate list) that distributed IQAE executes."""
    import hashlib

    from quantum.distributed.distributed_iqae import (
        _group_law,
        _groups,
        _local_oracle,
        _local_preparation,
        _tasks,
    )
    from quantum.portfolio import loss_unit, outcome_losses

    pz, cond = shock_model(pf)
    units = np.rint(outcome_losses(pf) / loss_unit(pf)).astype(np.int64)
    digest = hashlib.sha256()
    for group, width in zip(*_groups(pf, None, None), strict=True):
        for z in np.flatnonzero(pz > 0):
            law = _group_law(group, width, cond[:, z], units)
            prep, active = _local_preparation(law), law.probabilities > 0
            for values in _tasks(law):
                if np.all(values[active] == values[active][0]):
                    continue  # constant task: no circuit is run
                digest.update(repr(_local_oracle(law, values, prep).operations).encode())
    return digest.hexdigest()