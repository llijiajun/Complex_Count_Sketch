# Independent verification materials

Files in this directory were produced by an independent reviewer's
verification pass over the December 2026 manuscript and artifact
(21-page PDF, sha256 1e7af377...324f1a).  They are third-party
re-computations: the reviewer downloaded MovieLens 25M, OpenML 42728
(Airlines), UCI KASANDR and regenerated TPC-DS SF=1 with DuckDB, wrote
their own implementations, and compared against the registered outputs in
`results/`.  We publish them here unchanged, together with the audit
summary below, so that every open item and every confirmed statistic is
checkable by the reader.

## What the verification confirmed (reviewer's own words, condensed)

- Theorem 1 odd/even boundary, Eq. (4) at p = 2..7 on 24 small buckets,
  Theorem 4's two forms (complex 40.5/w + 50/w^2, real 40.5 +
  97.625/w + 16.5/w^2), Eq. (12), Remark 1's two variances
  (2,076,300 and 2,999,700), and the Appendix C Hoeffding/convexity
  steps were independently re-derived and match.
- Table 4's MovieLens fixed-width sizing (w* = 10,570, d* = 37,
  6,110.78 KiB) re-derived from Eq. (21).
- Table 5's per-cell direction: 20 of 21 cells improve, sign tests
  support the p = 3 skewed gains (21.8%..54.4%).
- Table 6/15 ideal widths re-derived (uniform 5,731); aligned and mixed
  configurations match the registered magnitudes.
- Table 7/8: 13 of 13 per-edge cells lead; Kasandr order-4 spread
  (14.35/14.54/6.88 vs registered 15.2/15.2/6.80) consistent with the
  heavy-tail variance.
- Table 8/9 endpoint truths and per-edge leads confirmed (catalog_sales
  peak 208, store_returns 51, coverage 90.86/87.00/79.64%).
- Table 10 four column medians recomputed; Table 11 four truths match;
  Table 13 truths match (Airlines 313,267,004,619,661,202; Kasandr
  12,373,633,311,671,471); fresh bridge runs give 2.09%/2.84% mean
  error, same magnitude as the registered 2.35%/2.62%; TPC-DS bridge
  truth 801,023,149 re-derived.

## Open items the verification raised (with the reviewer's evidence)

| Item | Reviewer finding | Evidence file(s) | Our response |
|---|---|---|---|
| Table 3 Kasandr aggregation | Per-column records were not published; 7-column aggregations do not reproduce the rows | `kas_batches.csv`, `alternatives.csv`, `timestamp.csv` | The registered per-column output (`results/table03_lpnorm_real.txt`) averages the THREE columns userid/category/offerid with equal weight; every Table 3 cell traces to it (e.g. Kasandr p=5: (0.1057+0.02317+0.1043)/3 = 0.0777). `results/table03_perseed.csv` now adds the per-seed records, and the script prints each column's row count and truths. |
| Table 11 JoinSketch configuration | An independent JoinSketch run with the public default depth and different key encoding gives much smaller movieId errors than the registered 0.00394; ranking vs CCS can flip under a different configuration | `t11_summary.csv`, `t11_budget.csv`, `t11_holdout.csv`, `t11_js.csv` | The registered JoinSketch column comes from the archived driver `cpp/join2/MLjoin2_fixed.cpp` (MurmurHash32 over the full key string, 1 MiB per column, per-seed rows in `results/table11_join2_ML_fixed.txt`).  The paper's text claims only that the layered design is "competitive" and that the comparison "is about coverage rather than accuracy"; it does not claim a universal ranking. |
| Table 16 real-valued composite | A three-signature real-valued mergeable scheme (3 arrays per column) also passes 7/7 tasks at the same budget (200/200), so task coverage at equal bytes is not exclusive to CCS | `t16_new.csv`, `t16_widths.csv`, `algebra.txt` | The paper's claims are scoped to single shared-multiplier power-sum estimators ("in the configurations listed", "single-state real competitor"); Theorem 1 is unaffected.  We keep the scoping and register the reviewer's composite as third-party evidence. |
| acyclic vs incidence forest | alpha-acyclic (join tree exists) is broader than a table-key incidence forest; the recurrence and Proposition 1 need the forest | (analysis in the audit, section 4.1) | The paper now defines "acyclic" as the incidence-forest condition at first use (Preliminaries) and scopes the abstract, contribution 1, and Proposition 1 to it. |
| AMS reference naming | The registered implementation reads final frequencies (N f_i^{p-1}), unbiased but different from the in-stream suffix-count estimator N(r^p-(r-1)^p); on uniform data the resulting error ratios are 372/3,058/24,891, not "two orders of magnitude" | `t3_ams.csv`, `t3_new.csv` | The setup paragraph discloses the final-frequency readout and the excluded storage; the text now states the per-order factors explicitly. |

## File map

| File | Contents |
|---|---|
| `kas_batches.csv` | 20-batch, 7-column CCS/AMS error batches on UCI KASANDR raw columns |
| `timestamp.csv` | Timestamp-column errors, per draw |
| `alternatives.csv` | Alternative aggregation/subsetting results for Table 3 |
| `plain.log`, `klog` | Raw-field grouping logs for UCI KASANDR |
| `t11_summary.csv` | Reviewer's JoinSketch runs vs Table 11 values |
| `t11_budget.csv` | movieId budget/depth sweep with the public JoinSketch |
| `t11_holdout.csv` | 20 held-out seeds (11007-11026) at the paper's configuration |
| `t11_js.csv` | Airlines JoinSketch runs (two encodings, five seeds) |
| `t11_pairs.csv` | Reviewer's independent CCS and Count Sketch runs on Table 11 joins |
| `t16_new.csv` | Seven-task per-deployment results incl. the three-signature composite |
| `t16_widths.csv` | Fixed-byte width/depth sweep of the real-3 mean aggregator |
| `algebra.txt` | Enumeration of the composite's unbiasedness on the Appendix A instance |
| `t3_ams.csv` | Suffix-count vs final-frequency single-statistic comparison |
| `t3_new.csv` | Reviewer's synthetic-column and MovieLens runs |
| `fig2.csv` | Values recovered from the rendered Figure 2 vectors |
| `templates.csv` | DuckDB-side template statistics (95/24/25) discussed against the paper's 92/25 |
| `data.log`, `sizing.txt`, `verified.txt` | Truths, fixed-width check, numeric self-checks |
| `SHA256SUMS.txt` | Reviewer's checksums over these files |
| `README.txt` | The reviewer's own reproduction notes |
