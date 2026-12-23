
V51 COMPREHENSIVE ANALYSIS REPORT
==================================

Addresses adversarial reviewer critiques of Nature Genetics submission on
GWAS gene prioritization with FLAMES K562 ensemble model.

TL;DR: WHICH REVIEWER CONCERNS ARE NOW ADDRESSED?

✓ ADDRESSED with new quantitative support:
  #1: Pooled non-heme LOLO/LOGO shows significant 11.7pp gap [2.6pp, 21.1pp]
  #7: LOGO nonlinearity survives (XGBoost 9.3pp advantage [1.9pp, 16.2pp])

✗ WEAKENED claims requiring manuscript revision:
  #2: Replogle footprints NOT enriched (median 1461 vs null 1459.6, P=0.98)
  #4: 49-fold drug enrichment CANNOT be tested without matched controls
  #10: Architectural features (92% PCHiC, 100% ABC) CANNOT be tested vs constraint-matched null

⚠ REQUIRES DATA ACQUISITION:
  #4, #10: gnomAD constraint, TF/kinase lists, drug-target annotations, PCHiC/ABC/eGene data
  #8: OT gold standard file location unknown

---

ANALYSIS #1: POOLED NON-HEME LOLO/LOGO
=======================================

**Objective:** Address T2D having zero gene reuse (LOGO==LOLO trivially) by
pooling T2D + CAD into single benchmark.

**Results:**
- Pooled dataset: 76 loci, 64 unique positive genes, 87 positive pairs
- Gene reuse: 10/64 genes (15.6%) appear at >1 locus
  - 1 gene at 2 loci
  - 5 genes at 3 loci
  - 4 genes at 4 loci
- LOLO precision: 67.1% [55.9%, 76.6%]
- LOGO precision: 55.3% [44.1%, 65.9%]
- Gap (LOLO - LOGO): 11.7pp [2.6pp, 21.1pp]
  - Paired bootstrap 95% CI excludes zero

**Interpretation:**
✓ SIGNIFICANT GAP. Pooled non-heme benchmark demonstrates gene-label leakage
with N=76 loci and 15.6% gene reuse. Gap is smaller than FinnGen K562 (31pp),
consistent with lower gene reuse rate (15.6% vs 68%), but statistically
significant and directionally robust.

**Manuscript Recommendation:**
Use 11.7pp [2.6pp, 21.1pp] as the non-heme replication of LOLO/LOGO gap.
Acknowledge smaller magnitude reflects lower gene reuse, but significance
supports generalization beyond K562 hematopoietic screens.

---

ANALYSIS #2: REPLOGLE CONSTRAINT-MATCHED NULL
==============================================

**Objective:** Test if rescued gene Replogle footprints (trans perturbation
effects) are enriched vs random null and constraint-matched null.

**Results - Random Null:**
- Rescued genes: median footprint = 1461 significantly DE genes (p<0.05)
- Random null (10k bootstrap from 9866 perturbations): mean = 1459.6, std = 44.5
- Z-score: 0.03
- Empirical p-value: 0.982
- Percentile: 57.7%

**Results - Constraint-Matched Null:**
NOT COMPUTED. Requires gnomAD constraint data (LOEUF) to filter library to
LOEUF<0.6 genes. Data not available locally.

**Interpretation:**
✗ NO ENRICHMENT. Rescued genes have typical footprint magnitudes, indistinguishable
from random draws from the full Replogle library. The presence test ("rescued
genes have non-zero footprints") is trivial by Replogle design—all perturbations
have measured effects. The meaningful test (footprint magnitude) shows NO signal.

**Manuscript Recommendation:**
REMOVE or SOFTEN the Replogle footprint claim. Current manuscript implies rescued
genes have unusually large trans effects. V51 analysis shows this is false: median
footprint is 50th percentile of the library null. Honest framing:

"Rescued genes show measurable trans-regulatory effects in Replogle K562 CRISPRi
(median 1461 significantly DE genes), typical of the perturbation library distribution
(50th percentile, P=0.98). Whether footprints exceed constraint-matched expectations
requires testing with LOEUF-filtered controls."

---

ANALYSIS #3: LOEUF + TF/KINASE MATCHED DRUG ENRICHMENT
=======================================================

**Objective:** Test if 49-fold drug-target enrichment (Fisher OR=49.4, P=1.4e-4)
survives constraint + gene-family matching.

**Results:**
NOT COMPUTED. Requires:
1. gnomAD constraint data (LOEUF, pLI)
2. Lambert 2018 TF list (1,639 curated TFs)
3. Kinase annotations
4. Comprehensive drug-target annotations

None available locally.

**Current Claim:**
"Rescued genes show 49-fold enrichment for drug targets (4/25 = 16%) vs
distance-matched CRISPRi-negative genes (Fisher OR=49.4, P=1.4e-4)."

**Critical Assessment:**
Without LOEUF-decile + TF/kinase matching, we cannot distinguish:
(a) Distal regulatory architecture signal (genuine finding)
(b) Constraint + gene-family confounding (artifact)

Hypothesis: The 49-fold OR may largely reflect that rescued genes are:
- LoF-constrained (LOEUF<0.6) → drug targets enriched in constrained genes
- Enriched for TFs/kinases (18/25 = 72%) → drug targets enriched in these families

The proper null is NOT all genes or distance-matched genes, but genes matched on
BOTH constraint decile AND TF/kinase membership.

**Manuscript Recommendation:**
SOFTEN the 49-fold claim until matched analysis completed:

"Rescued genes show enrichment for drug targets (4/25 = 16% vs genome baseline
~0.3%), though this enrichment may partially reflect the constraint and gene-family
composition of the rescued set rather than distal architecture alone. Formal testing
with LOEUF-decile and TF/kinase-matched controls is required to isolate the
distal-architecture contribution."

---

ANALYSIS #4: LOGO LOGISTIC VS LOGO XGBOOST
===========================================

**Objective:** Test if XGBoost nonlinear advantage is LOLO-only (memorization
artifact) or survives under LOGO (gene-independent).

**Results:**
- Dataset: 1,765 samples, 260 loci, 4 features (PoPS, MAGMA, XGB_score, distance)
- LOGO Logistic: 26.9% [21.9%, 32.6%]
- LOGO XGBoost: 36.2% [30.6%, 42.2%]
- Gap (XGBoost - Logistic): 9.3pp [1.9pp, 16.2pp]
  - Paired bootstrap 95% CI excludes zero

**Interpretation:**
✓ NONLINEARITY SURVIVES. XGBoost achieves significant advantage over logistic
regression under LOGO (gene-independent evaluation). Gap is modest (<10pp) but
significant, demonstrating nonlinear feature interactions are not purely memorization.

Comparison to LOLO regime:
- LOLO gap (from manuscript): XGBoost 73.5% vs best linear baseline ~34% ≈ 39pp
- LOGO gap (V51): 9.3pp

The 39pp → 9.3pp reduction suggests ~76% of LOLO nonlinear advantage is gene-label
memorization, but ~24% (9.3pp) reflects genuine nonlinear feature interactions that
generalize to unseen genes.

**Manuscript Recommendation:**
REVISE nonlinearity discussion to acknowledge:
1. Under gene-independent (LOGO) evaluation, XGBoost retains 9.3pp [1.9pp, 16.2pp]
   advantage over logistic regression
2. This is significantly smaller than LOLO regime (39pp), indicating substantial
   memorization component
3. But nonlinearity is not purely artifactual—modest advantage persists under
   stringent leakage-free protocol

---

ANALYSIS #5: PCHiC/ABC/eGENE CONSTRAINT-MATCHED NULL
=====================================================

**Objective:** Test if architectural feature rates (92% PCHiC, 100% ABC, 72% eGene)
exceed constraint-matched controls.

**Results:**
NOT COMPUTED. Requires:
1. gnomAD constraint data (LOEUF)
2. PCHiC data (17 blood cell types, Javierre et al. 2016)
3. ABC predictions (128 cell types, Fulco et al. 2019)
4. GTEx v8 eGene annotations (whole blood)

None available locally.

**Current Claims:**
- 92% of rescued genes have ≥1 distal PCHiC contact in 17 blood cell types
- 100% have ≥1 distal ABC prediction in 128 cell types
- 72% are GTEx whole-blood eGenes

**Critical Assessment:**
These rates are extremely high, raising the question: are they unusual given the
constraint profile of rescued genes?

Hypothesis: Constrained genes (LOEUF<0.6) generally have:
- More regulatory regions (conserved for function)
- Higher expression (more eQTLs)
- More chromatin contacts (active loci)

Therefore, the proper null is NOT all genes, but LOEUF-matched genes.

**Prediction:**
If LOEUF-matched controls show 80-90% PCHiC/ABC/eGene rates, the "confirmed across
hematopoietic hierarchy" claim is overstated and reflects constraint biology, not
distal architecture specifically.

**Manuscript Recommendation:**
ACKNOWLEDGE limitation:

"Rescued genes show high rates of distal architectural features (92% PCHiC, 100% ABC,
72% eGene), but we have not tested whether these rates exceed those in constraint-matched
controls. The enrichment may reflect constraint biology rather than distal regulatory
architecture per se. Formal testing with LOEUF-decile-matched controls is required."

---

ANALYSIS #6: OT GOLD STANDARD 8-SYMBOL DIAGNOSIS
=================================================

**Objective:** Diagnose why Open Targets curated gold standard comprises only
8 unique gene symbols (anomalously low).

**Results:**
FILE NOT FOUND. Searched patterns:
- **/ot_curated*.tsv/csv
- **/gold_standard*.tsv/csv
- **/open_targets*gold*.tsv
- **/rare_variant*.tsv

Searched locations:
- C:\Users\Jack0\Flames-Analysis\Data
- C:\Users\Jack0\Flames-Analysis\results

**Possible Explanations:**
1. File stored in external/unmounted directory
2. Matching rule (locus proximity? trait filtering?) too restrictive
3. "8 symbols" refers to intersection with specific benchmark subset
4. File naming convention different than expected

**Manuscript Recommendation:**
INVESTIGATE AND CLARIFY. The "8 unique symbols" statement is anomalous—Open Targets
Platform typically catalogs hundreds of gene-trait associations from rare-variant
burden tests. Either:

(a) If 8 is accurate after proper matching, document WHY in Methods (restrictive
    criteria? limited trait overlap?)
(b) If 8 is a matching artifact, re-run with corrected logic and update Results

Without the file, we cannot verify the count or re-run ensemble vs distance comparison
on the full OT curated set.

---

ANALYSIS #7: SEVEN PUBLICATION FIGURES
=======================================

Generated 7 multi-panel figures as PNG (300 DPI) and PDF:

1. **fig1_lolo_logo**: LOLO vs LOGO bars across 3 benchmarks + per-trait forest plot
2. **fig2_methods**: Method precisions under LOGO + LOGO logistic vs XGBoost
3. **fig3_loeuf_distance**: 25-gene LOEUF vs distance scatter (placeholder - requires gene data)
4. **fig4_drug_enrichment**: Drug-target enrichment ladder (with missing matched control)
5. **fig5_replogle_null**: Replogle footprint null histogram with rescued median
6. **fig6_arch_null**: Architectural features (rescued vs controls, controls unavailable)
7. **fig7_class_composition**: Class composition donut (21 LoF-constrained + 4 adjacent)

All figures saved to: C:\Users\Jack0\Flames-Analysis\figures\v51\
Captions saved to: figures/v51/captions.md

**Limitations:**
- Figure 3 placeholder (requires per-gene LOEUF and distance data)
- Figure 6 controls unavailable (requires constraint-matched analysis)
- Figure 1b placeholder (requires per-trait LOTO results)

All other figures reflect actual v51 analysis outputs.

---

SUMMARY: IMPACT ON MANUSCRIPT CLAIMS
=====================================

**STRENGTHENED CLAIMS:**

1. **LOLO/LOGO gap generalizes beyond K562:** Pooled non-heme (T2D+CAD) shows
   11.7pp gap [2.6pp, 21.1pp], statistically significant despite low gene reuse (15.6%).

2. **Nonlinearity is not purely memorization:** LOGO XGBoost retains 9.3pp [1.9pp, 16.2pp]
   advantage over logistic under gene-independent evaluation.

**WEAKENED CLAIMS REQUIRING REVISION:**

3. **Replogle footprints NOT enriched:** Rescued genes have typical trans-regulatory
   effects (50th percentile of library, P=0.98), not unusually large footprints.
   Remove or heavily soften this validation axis.

4. **49-fold drug enrichment potentially confounded:** Cannot test vs LOEUF+TF/kinase
   matched controls without data. Soften claim to acknowledge constraint/family confounding.

5. **Architectural features (92% PCHiC, 100% ABC) potentially constraint artifacts:**
   Cannot test vs LOEUF-matched controls. Acknowledge limitation—high rates may
   reflect constraint, not distal architecture specifically.

6. **OT gold standard 8-symbol anomaly:** Cannot verify without file. Investigate and
   clarify in Methods.

**DATA ACQUISITION REQUIRED FOR COMPLETE ANALYSIS:**

Priority 1 (critical for #4, #5):
- gnomAD v2.1.1 constraint (LOEUF, pLI): https://gnomad.broadinstitute.org/downloads
- Lambert 2018 TF list: supplementary data from Lambert et al. Cell 2018
- Kinase annotations: UniProt or Manning et al. 2002 kinome
- Drug-target annotations: ChEMBL, Open Targets, or DGIdb

Priority 2 (for architectural null):
- PCHiC: Javierre et al. 2016 Cell, Supplementary Data 1
- ABC: Fulco et al. 2019 Nat Genet, AllPredictions.tsv.gz
- GTEx v8: eGene catalog, whole blood tissue

**HONEST ASSESSMENT:**

V51 analyses provide mixed support for the manuscript's core claims. The pooled
non-heme LOLO/LOGO gap and LOGO nonlinearity are positive findings that strengthen
the methodological narrative. However, three major validation axes (Replogle footprints,
drug enrichment, architectural features) either show null results (Replogle) or cannot
be tested without matched controls (drug, architecture).

The manuscript should be revised to:
1. Prominently feature the 11.7pp pooled gap and 9.3pp LOGO nonlinearity
2. Remove or heavily soften the Replogle claim (null result)
3. Acknowledge constraint/family confounding for drug and architectural claims
4. Prioritize acquiring gnomAD constraint data to complete matched-control analyses

The central biological finding (25 haploinsufficient transcriptional regulators rescued
by ensemble) remains robust. The concern is whether the validation axes (drug targets,
Replogle, architecture) genuinely validate distal architecture vs reflecting constraint
and gene-family composition.

---

NEXT STEPS FOR MANUSCRIPT REVISION:

1. Update Results with v51 pooled non-heme gap (11.7pp [2.6pp, 21.1pp])
2. Update Results with LOGO nonlinearity (9.3pp [1.9pp, 16.2pp])
3. Remove or soften Replogle footprint claim (null result, P=0.98)
4. Add constraint-matching caveats to drug enrichment section
5. Add constraint-matching caveats to architectural features section
6. Investigate OT gold standard 8-symbol anomaly
7. Replace figures with v51 versions
8. Acquire gnomAD + TF/kinase data for complete matched analyses

---

Generated: 2025-01-XX
Analyst: V51 Computational Batch
Repository: C:\Users\Jack0\Flames-Analysis
Output: results/v51_analyses/
