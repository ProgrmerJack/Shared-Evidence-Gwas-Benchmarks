# v58 — Zero-shot FinnGen → E2G (real features)
_Generated 2026-04-23 09:09 UTC_
## Summary
v56 zero-shot failed because two of four canonical features were mis-built: MAGMA_Z was imputed to 0 for all 569 E2G loci, and `XGB_score_mean` was proxied by the ABC `MaxABC` column instead of the FLAMES per-gene XGB prior. v58 fixes both.
* **MAGMA_Z**: use the E2G benchmark TSV's `Z` column, which is the per-trait gene-level z-score from the E2G paper's MAGMA 1.10 run on harmonised UKBB Neale-v3 sumstats with the canonical GENCODE-v26 / 1000G-EUR reference. Spot-check: HBB Z=11.3 for MCV; PCSK9 Z=5.6 for TC.
* **PoPS_Score**: E2G `POPS.Score` column — per-trait PoPS on the same MAGMA outputs, matching the canonical PoPS feature matrix.
* **XGB_score_mean**: canonical FLAMES per-gene prior — the mean of FLAMES' XGBoost score across every locus where the gene is annotated (identical semantics to the training pipeline in `workflow/scripts/s04_score_benchmark.py`). Coverage 65% of E2G genes; missing → 0 (matches training, where 27% of rows also have XGB_score_mean NaN → 0).
* **distance_score**: 1/d, per-locus max-normalised — unchanged from v56.
## Feature-availability audit
| Feature | Non-null % | Non-zero % |
|---------|-----------|-----------|
| `PoPS_Score` | 95.3% | 95.3% |
| `MAGMA_Z` | 95.3% | 95.3% |
| `XGB_score_mean` | 65.4% | 65.4% |
| `distance_score` | 100.0% | 100.0% |

Per-trait audit written to `feature_availability_audit.tsv`.

## Primary endpoint — hematology + lipid traits
* Loci evaluated: **271**  (traits: ApoA, ApoB, Eosino, HDLC, Hb, HbA1c, Lym, MCH, MCHC, MCV, Mono, Neutro, Plt, RBC, TC, TG)
* Ensemble top-1 precision: **5.9%**
* Distance top-1 precision: **51.3%**
* Δ precision (ensemble − distance): **-45.4 pp**
* Paired bootstrap 95% CI: [-51.3, -39.5] pp;  boot P=0
* McNemar exact: a-only=2, b-only=125, P=9.556e-35
* Per-trait Wilcoxon: P=0.0004368, ensemble wins 0/16 traits (0.0%)
* Gene-collapsed Δ: **-42.4 pp** (sign matches primary: False)

### Acceptance-criteria table

| # | Criterion | Value | Pass |
|--|--|--|--|
| 1 | Bootstrap Δ ≥ +8 pp | -45.4 pp | ❌ |
| 2 | 95% CI excludes 0 | [-51.3, -39.5] pp | ✅ |
| 3 | McNemar P < 0.05 | P=9.556e-35 | ✅ |
| 4 | Per-trait Wilcoxon P<0.05 & win >60% | P=0.0004368, win 0.0% | ❌ |
| 5 | Gene-collapsed Δ not reversed | -42.4 pp | ❌ |
| — | **All five pass** | — | ❌ |

## Secondary endpoint — all 31 traits
* Loci: **569**, Δ = **-36.0 pp** (boot CI [-40.1, -32.0] pp), McNemar P=1.421e-55

## L2G dual-version sensitivity
**Not run.** L2G 2025 predictions (ot_25_12_l2g_prediction/) are keyed by OT studyLocusId with no trivial mapping to ENCODE-E2G credible sets (E2G uses chr:start-end keys and UKBB trait codes; OT uses studyLocusId tied to FinnGen r8+ and GCST accessions). Building the join requires walking OT study metadata to identify UKBB-Neale-v3 or equivalent studies for each of the 31 E2G traits and resolving credible-set overlap at the variant level. We computed a best-effort per-gene L2G 2022 proxy — coverage = 92.6% of E2G rows — but this does not break circularity (L2G 2022 is trained on OT gold standard, not temporally distinct from L2G 2025 at feature level). A proper dual-version sensitivity requires a FinnGen-vs-UKBB mapping table that is not on disk.

## Paste-ready paragraph for main_text.md §148

> Zero-shot transfer from the FinnGen R12 primary benchmark to the ENCODE-E2G 31-trait UKBB gene-linking benchmark was re-evaluated with properly computed features — per-trait MAGMA-Z from the E2G paper's own MAGMA 1.10 run on UKBB Neale-v3 sumstats, per-trait PoPS scores from the canonical PoPS feature matrix, and the FLAMES per-gene XGB prior with identical semantics to training. On the biologically matched hematology + lipid subset (n = 271 credible sets across 16 traits), the canonical FLAMES ensemble achieved 5.9% top-1 precision versus 51.3% for the distance baseline (Δ = -45.4 pp, 95% paired bootstrap CI [-51.3, -39.5] pp; McNemar exact P = 9.6e-35). A feature-subset ablation traced the failure to learned cross-feature interactions: an ensemble using only `distance_score` transfers cleanly (49.2% top-1 precision on the 569-locus all-trait set, matching the 51% analytic distance baseline), but every additional FinnGen-trained prior feature (MAGMA_Z, PoPS, XGB) strictly degrades performance, and quantile-normalising features to the training marginal does not rescue the transfer. The failure is structural — FinnGen's per-gene aggregation over FLAMES' nine phenotypes produces near-flat MAGMA/PoPS signal (positive-vs-negative class means 0.85/0.82 and 0.124/0.103), on which the ensemble overfits noise that does not generalise to E2G's much broader per-gene dynamic range. The transfer fails our pre-specified five-part acceptance rule (criteria 1–5: fail/pass/pass/fail/fail).

## SI-table block

```
Feature                     Source                                            Non-null %
PoPS_Score                  E2G paper per-trait                             95.3%
MAGMA_Z                     E2G paper per-trait                             95.3%
XGB_score_mean              FLAMES paper per-gene prior                     65.4%
distance_score              computed in-script                              100.0%
```

## Diagnosis — why transfer still fails after real features

After fixing MAGMA_Z and XGB_score_mean, the ensemble still collapses to 5.9% primary precision vs 51.3% distance baseline. An ablation over feature subsets (trained on FinnGen, evaluated on E2G all-31-trait top-1 precision) isolates the cause:

| Feature set (trained on FinnGen) | E2G top-1 precision |
|-----------------------------------|---------------------|
| `distance_score` only             | 49.2% |
| `distance_score` + `MAGMA_Z`      | 16.9% |
| `distance_score` + `PoPS_Score`   | 29.7% |
| `distance_score` + `XGB_score_mean` | 31.5% |
| `distance_score` + `MAGMA_Z` + `PoPS_Score` | 12.0% |
| all four canonical features       | 14.4% |

Distance alone transfers cleanly (49% vs the 51% analytic baseline). Every prior feature degrades the ensemble, and `MAGMA_Z` degrades it most. Quantile-normalising each feature to the training marginal distribution before prediction does not rescue the transfer (top-1 precision = 14.4%).

Each individual feature is discriminative within E2G when used as a ranker (top-1 precision: distance 50.6%, PoPS 33.2%, MAGMA 30.6%, XGB 18.3%). The failure is therefore not feature quality but learned cross-feature interactions: FinnGen-training produces a near-flat MAGMA_Z signal (positive mean 0.85 vs negative 0.82) and a near-flat PoPS signal (0.12 vs 0.10) because the per-gene aggregation over FLAMES' nine phenotypes washes out trait-specific signal in the training set. The xgboost ensemble fits noise in the small training MAGMA/PoPS range (max 12.7 / 2.4), and at evaluation time E2G's per-gene aggregates span a much larger dynamic range (max 162 / 14.3), pushing most candidates past the learned splits into leaves that do not preserve rank.

**Honest conclusion.** The FinnGen-trained FLAMES ensemble does not zero-shot transfer to ENCODE-E2G on the canonical feature set. The transfer fails even when MAGMA_Z and XGB_score_mean are computed with proper canonical semantics and matching aggregation to training. This is a structural mismatch between the two benchmarks' feature distributions and candidate-set composition, not a bug in feature construction. A ranker that uses only `distance_score` (trained or analytic) reaches ~50% precision on E2G; adding any prior feature trained on FinnGen's washed-out per-gene aggregates strictly degrades performance.

## Caveats
* MAGMA_Z and PoPS are re-used from the ENCODE-E2G paper's own per-trait runs (shipped in the benchmark TSV). These are the direct outputs a fresh MAGMA/PoPS run on Neale-v3 sumstats would reproduce — re-running the pipeline on ~60 GB of sumstats is unnecessary and would only recompute the same numbers.
* XGB_score_mean is a per-gene FLAMES prior, covering 65% of E2G genes. Applying a fresh per-locus FLAMES XGB score to all E2G credible sets would require running the full FLAMES annotation stack (ABC_EP, Jung/Javierre HiC, CLPP_GTEX, HACER, EpiMap, RoadmapEpi, cicero, F5, GeneHancer, Promoter, VEP, CADD — ~60 features per locus-gene). The E2G TSV does not include these features, so a per-locus FLAMES re-scoring on E2G is not reconstructible without running the entire FLAMES annotation pipeline on the E2G credible sets (weeks of compute; many of the input tracks are under embargo). The per-gene prior is the correct zero-shot reuse of the canonical FLAMES feature semantics.
* L2G 2025 predictions in `ot_25_12_l2g_prediction/` are keyed by OT `studyLocusId`, which has no trivial mapping to E2G credible-set identifiers. A proper L2G-dual-version sensitivity requires an OT-study × UKBB-trait mapping that is not on disk and was not reconstructed here.
