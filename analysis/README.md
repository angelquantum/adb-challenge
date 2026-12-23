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
| `model.model_a` (classes) | `calibrated_seismic.npz` | `model_a_classes.npz/.json` | five countries, sources from the catalogue fit; run `catalogue.lca` and `catalogue.split_background` first, or `--steps model.model_a` alone fails here |
| `model.overlap` | | `overlap.json` | synthetic shared shocks: exact cost and risk |
| `model.limits` (map) | | `limits.json`, `limits_check.json` | where exact (compiled listing, 60 s) breaks, by group size, frequency and layout; treewidth and 5^treewidth per cell; brute-force cross-check on small portfolios. Up to ~1 h (48 cells, each up to 60 s), ~1.5 GB |
| `model.limits` (border) | | `limits_border.json` | **slow, ~1 h or more**: exact border against portfolio size, for both exact solvers (story merging `border{w}`, listing with rain `list{w}`) |
| `compare.corner` | | `corner.json` | MC against RB-MC against IQAE on rare losses |
| `compare.queries_adb` | | `queries_adb.json`, `queries_adb_cases.json` | *qjlb*; ADB's two bonds, the organisers' samplers, distributed IQAE (~4 min, PennyLane circuits) |
| `compare.all_cases` | `model_a_pairs.npz` | `all_cases_{five,forty,robust}.json` | every method on 5 and 40 countries, 7 layouts; distributed IQAE on 5 countries (~40 s) |
| `compare.benchmark` | `queries_adb_cases.json`, `all_cases_*.json` | `benchmark.csv`, `benchmark.json` | the full benchmark table (below) |
| `quantum.rb_iqae.rb_iqae` | | (prints only) | exact listing at 40 countries with rain (~45 s, ~3 GB); regions part **~10 min** |
| `quantum.monolithic.circuit_small` | | `circuit_small.json` | PennyLane; 15-wire circuit against brute force |
| `quantum.stratified.circuit_strata` | | `circuit_strata.json` | PennyLane; stratified IQAE end to end on circuits |
| `quantum.hardware` | | `hardware.json` | *qjlb*; which circuits fit today's noise |
| `engine` | | `engine.json` | the risk engine (below) |
| `figure_data` | all of the above | `figure_data.json` | the only input of `figures` |
| `figures` | `figure_data.json` | `figures/fig*.pdf`, `figures/captions.md`, `figures/table_fixed_budget.md` | a figure whose data is missing is skipped; captions and Table C (error at 8,192 and 10⁵ queries) are built from the data |

## Methods

All methods answer the same five targets: expected loss, joint payment, loss > T, stop-loss and joint exhaustion (the full principal, earthquake and rain). With 40 countries, "joint" means at least k of the 40.

| Method | Kind | Idea |
|---|---|---|
| Monte Carlo, Sobol, stratified, importance | classical | the brief's four samplers |
| RB-MC | classical | Rao–Blackwell: list few shared shocks exactly, Neyman-allocate samples over the rest |
| IQAE, one circuit | quantum | one amplitude for the whole target |
| IQAE split by shocks | quantum | one IQAE per number of shared shocks; the few-shock cases exactly |
| RB+IQAE | quantum | as the split, but IQAE only locates the mean inside the proven range [lo, hi] of each case |
| IQAE, distributed | quantum | 2 and 5 countries: one 5-qubit circuit per country and shock state, one QPU per country, combined classically |

The quantum runs are simulated without noise. A query is one sampled path, or one call of A or A†. `t_count` in `quantum/resources.py` gives the T gates, Toffoli gates and logical qubits of a real run.

## Benchmark

`compare.benchmark` takes the query counts from `queries_adb` and `all_cases` and joins them into one table. It has one row per portfolio, target and accuracy (5%, 1%, 0.1%), and lists every method together with the best classical method, the best quantum method and the quantum gain over the brief's samplers and over RB-MC. Distributed IQAE has numbers for ADB and the five countries. On ADB its circuits are simulated with PennyLane (10 shock states). On the five countries, 420 shock states × 5 countries are too many circuits to simulate, so each local circuit's measurements are drawn from its exact statistics, as for the other IQAE methods at 40 countries. It is not run on 40 countries, where it would have to list 2 × 5⁴⁰ shock states. Its queries for loss > T and stop-loss are those of the whole loss distribution, which both targets need. "exact" means that every case is listed exactly, so no sampling is needed (ADB and the five countries). The step takes about a second, so it can be re-run any time.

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
| fig1 method, fig13 RB+IQAE loader, fig16 Load of the two methods, fig17 QPU jobs | drawing only |
| fig2 dependence | `catalogue.wb_stats` |
| fig3 calibration | `catalogue.split_background`, both `model.model_a` runs |
| fig4 overlap | `model.overlap` |
| fig5 exact limits | `model.limits` (map) |
| Table C, fixed budget | `compare.queries_adb`, `compare.all_cases` |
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

## Reproduce the Phase 2 draft

`out/` is not in git: whoever reproduces the draft runs the steps below. Every step uses `--seed 0` by default. Timings (seconds) are from one machine and will differ.

| Draft item | Command (from `adb-challenge/`, `H` as above) | Output |
|---|---|---|
| Fig 1, shared events | `--steps catalogue.wb_stats` | `wb_stats.json` |
| Table 2, direct grouping | `--steps model.model_a` | `model_a_pairs.json` |
| Table 3, other assumptions | `python check_assumptions.py $H/data` | printed only |
| Overlap at 20 countries (Section 3) | `--steps model.overlap` | `overlap.json` |
| Table 4, exact solver; Section 9, engine and its run time | `--steps engine` | `engine.json` (`seconds`) |
| Listing at 40 countries, treewidth (Section 4, LATER) | `--steps model.limits` (slow, see above) | `limits_border.json`, `limits.json` |
| Section 4.2, 40-country reference | built inside `compare.all_cases` | `all_cases_forty.json` |
| Table 5, ADB and five countries | `--steps compare.queries_adb compare.all_cases` | `queries_adb_cases.json`, `all_cases_five.json` |
| Table 6, Fig 5, Tables 7 and 8 | `--steps compare.all_cases compare.benchmark` | `all_cases_forty.json`, `benchmark.csv` |
| Table 9, rarity exponents (five layouts) | `--steps compare.all_cases` | `all_cases_robust.json` |
| 3-qubit noise test | `--steps quantum.hardware` | `hardware.json` |
| Figures | `--steps figure_data figures` | `figures/` |
| Organisers' test, 10 repeats | see *Organisers' test* below | the organisers' report, not in `out/` |

All `--steps` lines are `python -m analysis --data-dir $H/data --steps ...`. The same seed and code give the same numbers on every run: a number that differs from the draft comes from a code change, not from chance.

### Organisers' test

The six cases (three ADB, three World Bank) are made by the organisers' generator, `qjlb holdout --output private-evaluation/suite`, which draws a new random seed each time. To repeat our run exactly, get `private-evaluation/suite` from us; a new suite is a new test.

```bash
ANGELQ_METHOD=exact qjlb evaluate $H/private-evaluation/suite \
  --output /tmp/team-report --execution classical_cpu --trusted-code \
  --pass-env ANGELQ_METHOD -- python "$PWD/team_solver.py"
```

`--pass-env ANGELQ_METHOD` is required: the evaluator passes only `PATH` and `LANG` to the solver. Without it, the ADB cases run the default `distributed_iqae`, which reports `hybrid` execution, and every ADB run is rejected as invalid ("execution differs from the declared entry"). The command also runs the organisers' four samplers on every case, so it takes about 10 minutes.

### Run times

Measured on 22 Dec 2026, one step at a time, on a laptop: Intel Core i5-1135G7 (4 cores, 8 threads, 2.4 GHz), 34 GiB RAM, Ubuntu 24.04, Python 3.12. No step used more than about 1.5 GB.

| Step | Time |
|---|---|
| `catalogue.wb_stats` | 1 s |
| `catalogue.lca` | 66 s |
| `catalogue.split_background` | 33 s |
| `model.model_a` (both) | 12 s |
| `model.overlap` | 60 s |
| `model.limits` (map, then border) | 23 min + 52 min |
| `compare.corner` | 4 s |
| `compare.queries_adb` | 31 s, plus about 4 min for distributed IQAE* |
| `compare.all_cases` | 8.5 min, plus about 40 s for distributed IQAE* |
| `compare.benchmark` | about 1 s |
| `quantum.rb_iqae.rb_iqae` | 7 min |
| `quantum.monolithic.circuit_small` | 13 s |
| `quantum.stratified.circuit_strata` | 48 s |
| `quantum.hardware` | 11 s |
| `engine` | 53 s |
| `figure_data`, `figures` | under 1 min |
| `check_assumptions.py` | under 1 min |
| tests (`pytest`) | 80 s |
| Organisers' test | about 10 min |

In total about 2 h 20 min, of which `model.limits` is 75 min.

*Distributed IQAE was added to `compare.queries_adb` and `compare.all_cases` on 23 Dec 2026. Its times were measured on a different machine (259 s for the whole of `compare.queries_adb` there), so the laptop figures may differ.

## Tests

```bash
python -m pytest                    # needs the harness next to this repository, or:
ADB_HARNESS=/path/to/harness QJLB_SUITE=/path/to/harness/private-evaluation/suite python -m pytest
```

Tests that need the harness data are skipped when it is not found, without an error: check the skip count (`-rs`). `tests/test_adapter.py` looks only next to this repository or at `QJLB_SUITE`, not at `ADB_HARNESS`. With both set, everything passes and only its three World Bank cases are skipped.
