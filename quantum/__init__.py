"""Quantum amplitude estimation for the joint-loss model.

Shared:       iqae (IQAE algorithm), portfolio (N-country model, exact values), resources
              (logical T counts), baselines (classical samplers for comparison), hardware
              (what survives noisy two-qubit gates)
monolithic/   one circuit A for the whole portfolio: circuits, simulation_loader,
              circuit_small (3-country loader check); python -m quantum.monolithic
distributed/  one circuit per country group, aggregated classically; python -m quantum.distributed
stratified/   IQAE split by the number of shared shocks (ideal statistics), circuit_strata
rb_iqae/      Rao-Blackwell inside stratified IQAE, and how far exact listing goes
"""
from .iqae import GroverModel, IQAEResult, iqae
from .portfolio import (
    LABELS,
    TARGETS,
    Portfolio,
    PortfolioModel,
    adb_portfolio,
    exact_targets,
    loss_distribution,
    shock_model,
)

__all__ = [
    "LABELS",
    "TARGETS",
    "GroverModel",
    "IQAEResult",
    "Portfolio",
    "PortfolioModel",
    "adb_portfolio",
    "exact_targets",
    "iqae",
    "loss_distribution",
    "shock_model",
]
