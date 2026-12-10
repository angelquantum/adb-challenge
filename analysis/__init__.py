"""Phase 2 research (N-country shock model). Run from the repo root: python -m analysis --help

Pipeline (each arrow = "imports from / reads the output of"):
  catalogue/  wb_stats -> lca -> split_background           World Bank data -> fitted shock model
  model/      model_a -> overlap -> limits                  N-country model, exact solvers, where they break
  compare/    corner, queries_adb -> all_cases              classical samplers vs (stratified) IQAE
  engine.py   portfolio file -> picks exact / RB-MC / IQAE  uses model/, compare/ and quantum/
  portfolios/ input files for engine.py
Quantum algorithms (stratified IQAE, RB-IQAE, circuits) live in the top-level quantum package.
"""
