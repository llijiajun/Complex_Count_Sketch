# Complex Count Sketch — code and registered results

This repository contains every script and registered result file needed to
reproduce the tables and figures of the paper

**Complex Count Sketch: Mergeable Frequency Moment and p-Star Join Size Estimation**
(Jiajun Li, Yanwei Xu, Zhewei Wei, Bin Cui).

The compiled paper is `paper/main.pdf`. Every number in the paper traces
to one of the result files below, and every result file is the stdout or CSV
of one committed script. Nothing was generated from random numbers without a
committed seed and script. Three caveats: the Table 14 error table is a re-registration under a
committed seed convention, the Table 6 and Figure 2 numbers are
re-registrations under committed protocols (the original generation scripts
were not archived, noted per row below), and the TPC-DS and MovieLens numbers
depend on the external datasets of `datasets/README.md`.

## Layout

```
ccs.py                the sketch library (star_rows, f_p_rows, join_rows,
                      stored_family, tmccs, exact verification utilities)
experiments/          all experiment scripts (one flat directory); shared
                      modules: ccs.py (sketch library), common.py (dataset
                      paths), kasandr_3star.py (Kasandr loader),
                      tmccs_estimators.py (T-MCCS reference implementation)
results/              all registered outputs (one flat directory)
cpp/                  C++ sources: the Table 2 update-throughput benchmark
                      (bench/, with common/MurmurHash.h) and the Table 11
                      JoinSketch runner (join2/, with countsketch.hpp)
paper/main.pdf        the compiled manuscript
datasets/             how to obtain every dataset (no data files shipped)
```

## Environment

Python 3.11 with numpy 1.26.4, scipy 1.16, sympy 1.13, pandas 2.0,
matplotlib 3.7 (`requirements.txt`). The C++ benchmark compiles with any
C++14 compiler. All registered runs were on an Apple M4 laptop (macOS 15).

## Datasets

No data files are shipped. See `datasets/README.md`: MovieLens 25M, Airlines
on-time performance, Kasandr, TPC-DS SF=1 generated with the official
dsdgen v2.13.0, and the TPC-H query templates. Point the loaders at them with

```
export CCS_DATASETS=<directory with the pre-split column files>
export TPCDS_DIR=<directory with the TPC-DS .dat files>
export TPCH_QUERIES=<directory with the TPC-H query templates>
```

Synthetic streams are generated inside the scripts with fixed seeds.

## Table and figure map

Naming scheme: scripts and registered outputs are named after the paper
object they produce — `tableNN_*` for the numbered tables, `figure2_*` for
Figure 2, `appendixA_*` / `appendixB_*` for the appendix evidence, and
descriptive names for the in-text claims that the paper marks as "archived
with the artifact".

| Paper item | Script(s) | Registered output |
|---|---|---|
| Table 2 (3-star update throughput, equal 4,096 B per column) | `cpp/bench/bench_star_update.cpp` (g++ -O2 -std=c++14 -Icpp/common) | `results/table02_hashbench.txt` |
| Table 3 (AMS vs CCS, F_p, equal bytes) | `experiments/table03_lpnorm_synth.py` + `experiments/table03_lpnorm_real.py` | `results/table03_lpnorm_synth.txt`, `results/table03_lpnorm_real.txt`, `results/table03_perseed.csv` (per-column per-seed records; each Table 3 cell is the equal-weight mean over that dataset's columns) |
| Table 4 (sizing rule vs fixed defaults) | `experiments/table04_sizing_fp.py` | `results/table04_sizing_fp.out` |
| Table 5 (plain / T-MCCS / Fixed20) | `experiments/table05_tmccs.py` (+ `experiments/tmccs_estimators.py`) | `results/table05_tmccs.txt` |
| Table 6 (3-star at one budget of 256 KB per column; re-registered under the committed protocol, per-family records included) | `experiments/table06_joinsweep.py` | `results/table06_joinsweep.txt`, `results/table06_perfamily.csv` |
| Table 7 (real stars, orders 3-5) | `experiments/table07_realstars.py` | `results/table07_realstars.txt` |
| Table 8 (TPC-DS stars, orders 3-4) | `experiments/table08_tpcds_stars.py` | `results/table08_tpcds_stars.txt` |
| Table 9 (TPC-DS stars, orders 5-6, 1-256 MB) | `experiments/table09_tpcds_high.py` | `results/table09_tpcds_high.csv`, `results/table09_floor_infeasible.csv`, `results/table09_selection_sha256.csv` |
| Table 10 (TPC-DS two-column joins, 7 templates) | `experiments/table10_parse_templates.py` + `experiments/table10_tpcds_2joins.py` | `results/table10_tpcds_2joins.csv`, `results/table10_selection.csv` |
| Table 11 (legacy 2-joins) | `experiments/table11_legacy_2joins.py` + `cpp/join2/MLjoin2_fixed.cpp` (compiles with `g++ -O2 -std=c++14 -Icpp/common -Icpp/join2`; the MovieLens driver is archived, the Airlines run used the same driver over the Airlines input) | `results/table11_legacy_2joins.out`, `results/table11_join2_*.txt` |
| Table 12 (star-chain, p=2 collapse; re-registered after the degree-2 key exponent fix, eD = p-1) | `experiments/multijoin_grids.py` (`starchain` mode) | `results/table12_starchain.txt` |
| Table 13 (real bridge chains) | `experiments/table13_bridge_real.py` | `results/table13_bridge_real.txt` |
| Table 14 (TPC-DS bridge sub-chain) | `experiments/table14_tpcds_bridge.py` | `results/table14_tpcds_bridge.csv`, `results/table14_instances.csv` |
| Table 15 (star sizing; pilot bytes re-charged per column, 28 KB) | `experiments/table15_joinsizing.py` | `results/table15_joinsizing.out` |
| Table 16 (one state, seven tasks) | `experiments/table16_jointdeploy.py` | `results/table16_jointdeploy.out` |
| Figure 1 (TikZ estimator diagram) | in the manuscript source | compiles with the paper |
| Figure 2 (misalignment, formal rerun: pairwise swaps preserving the frequency multisets, 10 independent layouts per cell) | `experiments/figure2_misalignment.py` (data) + `experiments/make_figure2.py` (reads the results file, draws the PDF) | `results/figure2_misalignment.txt`; the PDF is written into the paper's figures directory |

In-text evidence:

| Claim | Script(s) | Registered output |
|---|---|---|
| Aggregator comparison, mean / median-of-means (T-MCCS section) | `experiments/tmccs_aggregators.py` | `results/tmccs_aggregators.txt` |
| (w,d,p,alpha) truncated-to-plain sweep (T-MCCS section) | `experiments/tmccs_wdpa_sweep.py` | `results/tmccs_wdpa_sweep.txt` |
| p-star rows truncate for free (T-MCCS section) | `experiments/tmccs_pstar_grid.py` | `results/tmccs_pstar_grid.txt` |
| Chain grid, CCS p=2 equals per-edge convolution (multi-way section) | `experiments/multijoin_grids.py` (`chain` mode) | `results/multijoin_chaingrid.txt` |
| Ganguly 2x2 attribution (Section 5.2) | `experiments/ganguly2x2.py` | `results/ganguly2x2_cells.csv`, `results/ganguly2x2_ratios.csv` |
| Ganguly equal-bytes ordering (Section 5.1; re-registered under committed seeds) | `experiments/ganguly_equal_bytes.py` | `results/ganguly_equal_bytes.txt` |
| TPC-DS template counts in the introduction | `experiments/tpcds_template_counts.py` | `results/tpcds_template_counts.txt` |
| Real-column sizing sentence (Section 5.3) | `experiments/sizing_real_movielens.py` | `results/sizing_real_movielens.csv` |
| Mergeability, 16 sites (mergeability subsection) | `experiments/mergeability_16sites.py` | `results/mergeability_16sites.txt` |
| TPC-H degree audit (scope subsection) | `experiments/tpch_degree_audit.py` | `results/tpch_degree_audit.csv` |
| p-star counter-example (eq. pstar-counter) | `experiments/pstar_counter_check.py` | `results/pstar_counter_check.txt` |
| Oracle enumeration of every estimator | `experiments/oracle_test.py` | stdout (8/8 PASS) |
| Polynomial-hash validation (Appendix A) | `experiments/appendixA_polyhash.py` | `results/appendixA_polyhash_*.csv` |
| Real-form variance fit, c0/c1/c2 (Appendix A) | `experiments/appendixA_realform_fit.py` | `results/appendixA_realform_fit.txt` |
| gen-var-exact at p=4 and p=5 (Appendix A) | `experiments/appendixA_genvar_p4.py`, `experiments/appendixA_genvar_p5.py` | `results/appendixA_genvar_p4.csv`, `results/appendixA_genvar_p5.csv` |
| Real-multiplier ratios (Appendix B) | `experiments/appendixB_real_ratios.py` | `results/appendixB_real_ratios.txt` |
| mu6 = 5 minimality (Appendix B) | `experiments/appendixB_mu6_min.py` | `results/appendixB_mu6_min.csv`, `results/appendixB_phi_exact.txt`, `results/appendixB_multipliers.csv` |
| V_R identity (Appendix B) | `experiments/appendixB_vr_identity.py` | `results/appendixB_vr_identity.csv` |

Provenance notes:

- Tables 9, 10, 14 and the Ganguly 2x2 of Section 5.2 back onto the scripts
  `table09_tpcds_high.py`, `table10_tpcds_2joins.py`, `table14_tpcds_bridge.py`
  and `ganguly2x2.py`. Three of these were recovered from the original run
  archives and rerun against the regenerated TPC-DS SF=1 data (whose six
  table SHA-256s match `results/table09_selection_sha256.csv` exactly); the
  reruns reproduce the registered CSVs byte-for-byte (`table09_tpcds_high.csv`,
  `table09_floor_infeasible.csv`, `table10_tpcds_2joins.csv`,
  `ganguly2x2_cells.csv`, `ganguly2x2_ratios.csv`). The Table 14 run script
  was never archived, so `table14_tpcds_bridge.py` reconstructs the registered
  protocol: the instance statistics (`table14_instances.csv`: domains, pair
  count, truth) are byte-identical to the original registration, and the error
  table was re-registered from the committed seed convention
  (seed0 = 8100 + 100*q + budget_KB, one rng per row, seed0 + 1000*t + j).
- TPC-DS SF=1 is regenerated with the official dsdgen v2.13.0 at the default
  seed, which reproduces the registered data byte-for-byte; see
  `datasets/README.md`.
- `results/table09_tpcds_high.csv` is the full five-budget sweep (1, 4, 16,
  64, 256 MB); Table 9 prints the bracketing 1 MB / 256 MB budgets.
- `results/table10_tpcds_2joins.csv` marks the templates that reduce to a
  single fact table with a unique-key dimension (no estimable join) as
  degenerate.
- `results/table02_hashbench.txt` is one fresh run of the committed command on
  this machine; the update-throughput benchmark varies by roughly ten percent
  across runs with machine state, and every run we did preserves the ordering
  Count Sketch > per-edge > CCS that Table 2 reports.

## Independent verification

`verification/` contains the materials from an independent third-party
verification pass over the December 2026 manuscript and artifact: the
reviewer's own implementations, re-computed statistics, and the CSV/log
evidence behind their findings.  `verification/README.md` maps every file
to the claim it checks, lists the confirmed results, and records the open
items (Table 3 aggregation semantics, Table 11 JoinSketch configuration,
Table 16 real-valued composite) with our responses.  Reading it alongside
`results/` is the fastest way to audit the artifact.

## Reproducing a run

Every script is standalone and writes its registered outputs into `results/`
(the `.txt`/`.out` files are captured stdout). For example:

```
python3 experiments/table05_tmccs.py             > results/table05_tmccs.txt
python3 experiments/table04_sizing_fp.py         > results/table04_sizing_fp.out
python3 experiments/oracle_test.py               # 8/8 checks pass
g++ -O2 -std=c++14 -Icpp/common cpp/bench/bench_star_update.cpp -o bench && ./bench > results/table02_hashbench.txt
```

Scripts that read real datasets require the environment variables above.
