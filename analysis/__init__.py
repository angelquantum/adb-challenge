"""Phase 2 research (N-country shock model). Run from the repo root: python -m analysis --help

Pipeline (each arrow = "imports from / reads the output of"):
  catalogue/  wb_stats -> lca -> split_background           Responsibility: World Bank data -> fitted shock model
  model/      model_a -> overlap -> limits                  Responsibility: N-country model, exact solvers, where they break
  compare/    corner, queries_adb -> all_cases -> benchmark Responsibility: every classical and quantum method, one table
  engine.py   portfolio file -> picks exact / RB-MC / IQAE  Responsibility: uses model/, compare/ and quantum/
  portfolios/ input files for engine.py
  figure_data.py, figures.py   step outputs -> out/figure_data.json -> report PDFs (fig1..fig14)
Quantum algorithms (stratified IQAE, RB-IQAE, circuits) live in the top-level quantum package.
"""
