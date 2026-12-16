# Phase 2 pipeline

Each step is a module with `run(data_dir, out, ...)`. `python -m analysis` runs the steps in the order below. They all write to one `--out` folder (default `out/`), and later steps read earlier outputs from it.

```bash
H=../adb-challenge-quantum-joint-loss-scenario-public-main     # the organisers' repository
python -m analysis --data-dir $H/data                          # every step
python -m analysis --data-dir $H/data --steps compare          # one folder
python -m analysis --data-dir $H/data --steps compare.all_cases figure_data figures
python -m analysis --list                                      # the step names
```

`--seed` (default 0) fixes every random draw. `--portfolio` adds a portfolio file for the engine, and `--scenario` adds a World Bank scenario to the catalogue gates.

Run the pipeline from the project `.venv`. The steps marked *qjlb* import the organisers' package, and the circuit steps need PennyLane.

## Steps

| Step | Reads from out/ | Writes to out/ | Notes |
|---|---|---|---|
| `catalogue.wb_stats` | | `seismic_*.csv`, `flood_*.csv`, `wb_stats.json` | data statistics |
| `catalogue.lca` | | `lca_{peril}_K*.npz`, `lca_{peril}_gate.json` | latent-class fit, K chosen by gates |
| `catalogue.split_background` | `lca_seismic_K*.npz` | `calibrated_seismic.npz`, `split_background*.json` | background class → one stream per country |
| `model.model_a` | | `model_a_pairs.npz/.json` | five countries, shared sources from joint pairs |
| `model.model_a` (classes) | `calibrated_seismic.npz` | `model_a_classes.npz/.json` | five countries, sources from the catalogue fit |
| `model.overlap` | | `overlap.json` | synthetic shared shocks: exact cost and risk |
| `model.limits` (map) | | `limits.json` | where exact breaks, by group size, frequency and layout |
| `model.limits` (border) | | `limits_border.json` | **slow, ~1 h or more**: exact border against portfolio size, for both exact solvers (story merging `border{w}`, listing with rain `list{w}`) |
| `compare.corner` | | `corner.json` | MC against RB-MC against IQAE on rare losses |
| `compare.queries_adb` | | `queries_adb.json`, `queries_adb_cases.json` | *qjlb*; ADB's two bonds, the organisers' samplers |
| `compare.all_cases` | `model_a_pairs.npz` | `all_cases_{five,forty,robust}.json` | every method on 5 and 40 countries, 7 layouts |
| `compare.benchmark` | `queries_adb_cases.json`, `all_cases_*.json` | `benchmark.csv`, `benchmark.json` | the full benchmark table (below) |
| `quantum.rb_iqae.rb_iqae` | | (prints only) | exact listing at 40 countries with rain (~45 s, ~3 GB); regions part **~10 min** |
| `quantum.monolithic.circuit_small` | | `circuit_small.json` | PennyLane; 15-wire circuit against brute force |
| `quantum.stratified.circuit_strata` | | `circuit_strata.json` | PennyLane; stratified IQAE end to end on circuits |
| `quantum.hardware` | | `hardware.json` | *qjlb*; which circuits fit today's noise |
| `engine` | | `engine.json` | the risk engine (below) |
| `figure_data` | all of the above | `figure_data.json` | the only input of `figures` |
| `figures` | `figure_data.json` | `figures/fig*.pdf` | a figure whose data is missing is skipped |

## Methods

All methods answer the same five targets: expected loss, joint payment, loss > T, stop-loss and joint exhaustion (the full principal, earthquake and rain). With 40 countries, "joint" means at least k of the 40.

| Method | Kind | Idea |
|---|---|---|
| Monte Carlo, Sobol, stratified, importance | classical | the brief's four samplers |
| RB-MC | classical | Rao–Blackwell: list few shared shocks exactly, Neyman-allocate samples over the rest |
| IQAE, one circuit | quantum | one amplitude for the whole target |
| IQAE split by shocks | quantum | one IQAE per number of shared shocks; the few-shock cases exactly |
| RB+IQAE | quantum | as the split, but IQAE only locates the mean inside the proven range [lo, hi] of each case |

The quantum runs are simulated without noise. A query is one sampled path, or one call of A or A†. `t_count` in `quantum/resources.py` gives the T gates, Toffoli gates and logical qubits of a real run.

## Benchmark

`compare.benchmark` takes the query counts from `queries_adb` and `all_cases` and joins them into one table. It has one row per portfolio, target and accuracy (5%, 1%, 0.1%), and lists every method together with the best classical method, the best quantum method and the quantum gain over the brief's samplers and over RB-MC. "exact" means that every case is listed exactly, so no sampling is needed (ADB and the five countries). The step takes about a second, so it can be re-run any time.

## Engine

```bash
python -m analysis --data-dir $H/data --steps engine                      # adb-base, central_asia, portfolio40
python -m analysis --data-dir $H/data --steps engine --portfolio my.json
```

Each portfolio file has a `track`:

- `adb_drb`: the organisers' format, needs qjlb.
- `angelq_real`: the five Central Asian countries, see [portfolios/central_asia.json](portfolios/central_asia.json).
- `angelq_groups`: many countries in groups, see [portfolios/portfolio40.json](portfolios/portfolio40.json).

The engine works in this order:

1. Small portfolios are solved exactly.
2. For group portfolios, the expected loss comes from a closed form. The loss targets are solved exactly when story merging finishes within `budget` seconds (60).
3. Otherwise the engine predicts the queries every method needs for the wanted accuracy and runs the cheapest.

Results use the harness format, with 95% intervals and the method and queries of each target.

## Figures

`figures.NEEDS` lists the data each figure reads.

| Figure | Data from |
|---|---|
| fig1 method, fig13 loader circuit | drawing only |
| fig2 dependence | `catalogue.wb_stats` |
| fig3 calibration | `catalogue.split_background`, both `model.model_a` runs |
| fig4 overlap | `model.overlap` |
| fig5 exact limits | `model.limits` (map) |
| fig6 shock split | `compare.all_cases` |
| fig7 circuit check | `circuit_small`, `circuit_strata` |
| fig8 queries, all portfolios | `compare.queries_adb`, `compare.all_cases` |
| fig9 queries, 40 countries | `compare.all_cases` |
| fig10 runtime | `compare.all_cases` |
| fig11 method map | `model.limits` (border), `compare.queries_adb`, `compare.all_cases` |
| fig12 scaling | `compare.all_cases` (robust) |
| fig14 complexity and RB+IQAE | `compare.queries_adb`, `compare.all_cases` |
| fig15 input cases (links and answers) | `engine` (its `portfolio` summary) |

To redraw from the outputs that already exist, without recomputing anything:

```bash
python -m analysis --data-dir $H/data --steps compare.benchmark figure_data figures
```

## Tests

```bash
python -m pytest                    # needs the harness next to this repository, or:
ADB_HARNESS=/path/to/harness python -m pytest
```

Tests that need the harness data are skipped when it is not found.
