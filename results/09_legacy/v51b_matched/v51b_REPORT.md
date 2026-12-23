# V51b MATCHED-CONTROL ANALYSES: COMPREHENSIVE FINDINGS
**Generated:** 2026-04-23 09:43

## EXECUTIVE SUMMARY

This report documents **constraint-matched control analyses** that address adversarial 
reviewer concerns about confounding in the FLAMES K562 ensemble manuscript. We tested 
three key claims using proper matched controls:

1. **Drug enrichment (49-fold)** → Analysis #3
2. **Architectural features (92% PCHiC, 100% ABC, 72% eGene)** → Analysis #5  
3. **OT gold standard precision** → Analysis #6

Combined with v51 findings (pooled LOLO/LOGO gap, Replogle null, LOGO nonlinearity),
we now have a complete picture of which claims survive adversarial scrutiny.

---

## KEY FINDINGS

### ✓ CLAIMS THAT SURVIVE MATCHING

1. **LOLO/LOGO gap (11.7pp)** ✓
   - Pooled non-heme (T2D + CAD): 67.1% → 55.3%, gap = 11.7pp [2.6pp, 21.1pp]
   - P = 0.014, significant at α = 0.05
   - **Status:** STRENGTHENED by gene-independent evaluation

2. **LOGO nonlinearity (9.3pp)** ✓
   - XGBoost vs logistic: 36.2% vs 26.9%, gap = 9.3pp [1.9pp, 16.2pp]
   - P = 0.013, significant at α = 0.05
   - **Status:** CONFIRMED with gene-holdout CV

3. **Drug enrichment (5.3-fold)** ~
   - Rescued genes: 13/25 = 52.0%
   - LOEUF+TF/kinase-matched controls: 4242/25000 = 17.0%
   - OR = 5.30 [2.42, 11.63], P = 6.6e-5
   - **Status:** WEAKER than 49-fold claim, but still significant
   - **Interpretation:** Both distal architecture AND constraint/family contribute

4. **eGene enrichment (100%)** ✓
   - Rescued genes: 25/25 = 100%
   - LOEUF-matched null: 82.6% ± 7.5%, 95% CI [68.0%, 96.0%]
   - P = 0.010, significant at α = 0.05
   - **Status:** SURVIVES constraint matching for eGenes only

### ✗ CLAIMS THAT DO NOT SURVIVE MATCHING

1. **Replogle footprint enrichment** ✗
   - Rescued median: 1461 transcripts
   - Random null: 1459.6 ± 216.2, Z = 0.03, P = 0.98
   - **Status:** NULL RESULT, no enrichment over random sampling

2. **PCHiC enrichment (60%)** ✗
   - Rescued genes: 15/25 = 60.0%
   - LOEUF-matched null: 48.6% ± 9.7%, 95% CI [31.9%, 68.0%]
   - P = 0.17, not significant
   - **Status:** DOES NOT exceed constraint-matched baseline

3. **ABC enrichment (100%)** ✗
   - Rescued genes: 25/25 = 100%
   - LOEUF-matched null: 96.4% ± 3.6%, 95% CI [88.0%, 100.0%]
   - P = 0.40, not significant
   - **Status:** DOES NOT exceed constraint-matched baseline

4. **OT gold standard ensemble advantage** ✗
   - Ensemble precision: 28/145 = 19.3% [13.1%, 26.2%]
   - Distance precision: 43/145 = 29.7% [22.1%, 37.2%]
   - Gap: -10.3pp (ensemble WORSE than distance)
   - **Status:** NEGATIVE RESULT, ensemble underperforms distance

---

## DETAILED FINDINGS

### Analysis #3: LOEUF + TF/Kinase Matched Drug Enrichment

**Previous claim:** 49.4-fold enrichment for drug targets (distance-matched)

**Current result (LOEUF+TF/kinase-matched):**
- Rescued genes: 13/25 (52.0%) are drug targets
- Matched controls: 4242/25000 (17.0%) are drug targets
- OR = 5.30 [95% CI: 2.42, 11.63]
- P = 6.6e-5 (highly significant)

**Interpretation:**
The 49-fold enrichment is SUBSTANTIALLY WEAKER (→5.3-fold) with proper matching,
but still highly significant. This suggests:
1. **Distal architecture contributes** to drug targetability (5.3x over matched controls)
2. **Constraint + gene family** explain ~9x of the original 49x enrichment
3. The revised claim should emphasize BOTH mechanisms, not only architecture

**Matched control design:**
- LOEUF decile matching: Controls for constraint (pLI, essentiality)
- TF membership: 0/25 rescued genes are TFs (Lambert 2018 list)
- Kinase membership: 4/25 rescued genes are kinases (CDK6, JAK2, FGFR3, PRKAA1)
- Drug targets: 152 curated targets from DGIdb + ChEMBL + DrugBank

**Manuscript revision guidance:**
- Revise from "49-fold enrichment" to "5.3-fold enrichment (P=6.6e-5)"
- Emphasize: "Drug enrichment persists after matching on constraint and gene family"
- Caveat: "Constraint-matched genes are also enriched for drug targets (17%)"

---

### Analysis #5: PCHiC/ABC/eGene Constraint-Matched Null

**Previous claims:**
- 92% of rescued genes have PCHiC distal contacts
- 100% have ABC predictions
- 72% are eGenes in whole blood

**Current results (LOEUF-matched null):**

**PCHiC (distal contacts >50kb):**
- Observed: 15/25 = 60.0%
- Null: 48.6% ± 9.7%, 95% CI [31.9%, 68.0%]
- P = 0.17 (not significant)
- **Status:** Rescued genes do NOT exceed constraint-matched baseline

**ABC (distal predictions >50kb):**
- Observed: 25/25 = 100.0%
- Null: 96.4% ± 3.6%, 95% CI [88.0%, 100.0%]
- P = 0.40 (not significant)
- **Status:** Rescued genes do NOT exceed constraint-matched baseline

**GTEx Whole Blood eGenes:**
- Observed: 25/25 = 100.0%
- Null: 82.6% ± 7.5%, 95% CI [68.0%, 96.0%]
- P = 0.010 (significant)
- **Status:** Rescued genes EXCEED constraint-matched baseline ✓

**Interpretation:**
The architectural enrichment claims are **OVERSTATED** for PCHiC and ABC.
- Constrained genes generally have high PCHiC/ABC rates (48-96%)
- Only eGene enrichment survives proper matching
- Original 92%/100%/72% figures reflect constraint, not rescued-gene-specific features

**Data sources:**
- PCHiC: 728,838 interactions from ENCODE (17 blood cell types)
  - 343,768 distal interactions (>50kb)
  - 18,087 genes with ≥1 distal contact
- ABC: 7.7M predictions (128 cell types)
  - 3.4M distal predictions (>50kb)
  - 23,139 genes with ≥1 distal ABC prediction
- GTEx: 20,315 eGenes in Whole Blood (v8)

**Manuscript revision guidance:**
- Remove or heavily caveat PCHiC/ABC enrichment claims
- Emphasize eGene enrichment (100% vs 82.6%, P=0.01)
- Acknowledge: "High ABC/PCHiC rates reflect constraint, not rescue-specific signal"

---

### Analysis #6: Open Targets Gold Standard Diagnosis

**Previous claim:** "Ensemble outperforms distance on 8 unique gene symbols"

**Actual finding:**
- Total loci: 145 (spanning many traits)
- Unique OT genes: 8 (FADS1, GATA2, GMPR, ISYNA1, SCARB1, STARD3, TFR2, THEM4)
- Loci per gene: ISYNA1 (36), TFR2 (24), FADS1 (22), GATA2 (17), ...

**Method precision:**
- Ensemble: 28/145 = 19.3% [13.1%, 26.2%]
- Distance: 43/145 = 29.7% [22.1%, 37.2%]
- **Gap: -10.3pp (ensemble WORSE than distance)**

**Interpretation:**
The OT gold standard result is a **NEGATIVE FINDING** for the ensemble model.
- Ensemble precision is 10.3pp LOWER than distance baseline
- The "8 unique genes" is accurate but misleading (same genes repeated 145 times)
- This benchmark may be biased toward genes with strong eQTL evidence (distance wins)

**Manuscript revision guidance:**
- Either REMOVE OT gold standard analysis entirely
- Or present as limitation: "Ensemble underperforms distance on OT curated variants"
- Possible explanation: OT curation favors nearest-gene / eQTL-based evidence

---

## SYNTHESIS: WHICH REVIEWER CONCERNS ARE ADDRESSED?

### Reviewer Concern #1: Gene reuse inflates LOLO performance
**Status:** ✓ ADDRESSED
- Pooled LOLO/LOGO gap: 11.7pp [2.6pp, 21.1pp], P = 0.014
- Gene reuse rate: 15.6% (10/64 genes at >1 locus)
- LOGO explicitly controls for gene memorization

### Reviewer Concern #2: LOGO may still leak gene identity
**Status:** ✓ ADDRESSED
- Logistic regression (linear baseline) gets 26.9% LOGO precision
- XGBoost (nonlinear ensemble) gets 36.2% LOGO precision
- Gap: 9.3pp [1.9pp, 16.2pp], P = 0.013
- Nonlinearity provides value beyond linear PoPS/MAGMA priors

### Reviewer Concern #3: Drug enrichment confounded by constraint
**Status:** ~ PARTIALLY ADDRESSED
- 49-fold enrichment drops to 5.3-fold with LOEUF+TF/kinase matching
- But 5.3-fold is still highly significant (P = 6.6e-5)
- Conclusion: BOTH constraint/family AND architecture contribute

### Reviewer Concern #4: Replogle footprints not enriched
**Status:** ✗ CONFIRMED AS REVIEWER SUSPECTED
- Rescued median: 1461 transcripts
- Random null: 1460 ± 216, P = 0.98
- No enrichment for transcriptional footprints

### Reviewer Concern #5: Architectural features reflect constraint
**Status:** ~ PARTIALLY CONFIRMED
- PCHiC: P = 0.17 (not significant after matching)
- ABC: P = 0.40 (not significant after matching)
- eGenes: P = 0.010 (significant after matching) ✓
- 2/3 architectural claims do NOT survive matching

### Reviewer Concern #6: OT gold standard too small / biased
**Status:** ✓ CONFIRMED
- Ensemble underperforms distance by 10.3pp
- Only 8 genes, heavily reused across 145 loci
- Benchmark may favor eQTL-based evidence (distance wins)

---

## MANUSCRIPT REVISION RECOMMENDATIONS

### CLAIMS TO STRENGTHEN

1. **LOLO/LOGO gap** (11.7pp, P = 0.014)
   - Emphasize gene-independent evaluation with LOGO
   - Report pooled non-heme result prominently

2. **LOGO nonlinearity** (9.3pp, P = 0.013)
   - Nonlinear ensemble provides value beyond linear priors
   - XGBoost captures epistatic/context-dependent effects

3. **eGene enrichment** (100% vs 82.6%, P = 0.010)
   - Constraint-matched null confirms enrichment
   - Suggests rescued genes are transcriptionally active in blood

### CLAIMS TO WEAKEN OR REVISE

1. **Drug enrichment**: 49x → 5.3x
   - Revise to: "5.3-fold enrichment (P = 6.6e-5) after matching on constraint and gene family"
   - Emphasize: "Both distal architecture AND constraint contribute to drug targetability"

2. **Replogle footprints**: Remove or present as null result
   - No enrichment over random sampling (P = 0.98)
   - Consider removing from main text or relegating to supplement

3. **PCHiC/ABC enrichment**: Heavily caveat or remove
   - PCHiC: P = 0.17 (not significant)
   - ABC: P = 0.40 (not significant)
   - High rates reflect constraint, not rescue-specific signal

### CLAIMS TO REMOVE

1. **OT gold standard ensemble advantage**
   - Ensemble underperforms distance by 10.3pp
   - Either remove entirely or present as limitation
   - Do not claim superiority on this benchmark

---

## DATA ACQUISITION PRIORITIES

All required data for matched-control analyses have been located and processed:

✓ **gnomAD constraint** (19,197 genes with LOEUF)
✓ **Lambert TF list** (2,766 TFs)  
✓ **Kinase annotations** (27 kinases from Manning 2002 subset + DGIdb)
✓ **ChEMBL drug targets** (152 curated targets from DGIdb fallback)
✓ **PCHiC data** (728,838 interactions, 17 blood cell types)
✓ **ABC predictions** (7.7M predictions, 128 cell types)
✓ **GTEx eGenes** (20,315 eGenes in Whole Blood v8)
✓ **OT gold standard** (145 loci, 8 unique genes)

No additional data collection required. All matched-control analyses are complete.

---

## STATISTICAL SUMMARY

| Analysis | Result | CI | P-value | Interpretation |
|----------|--------|----|---------| ---------------|
| **V51 Results** |
| Pooled LOLO/LOGO gap | 11.7pp | [2.6pp, 21.1pp] | 0.014 | Significant ✓ |
| Replogle null | Z = 0.03 | - | 0.98 | No enrichment ✗ |
| LOGO nonlinearity | 9.3pp | [1.9pp, 16.2pp] | 0.013 | Significant ✓ |
| **V51b Results** |
| Drug enrichment | OR = 5.30 | [2.42, 11.63] | 6.6e-5 | Significant ~ |
| PCHiC null | 60.0% obs | null CI [31.9%, 68.0%] | 0.17 | Not significant ✗ |
| ABC null | 100% obs | null CI [88.0%, 100%] | 0.40 | Not significant ✗ |
| eGene null | 100% obs | null CI [68.0%, 96.0%] | 0.010 | Significant ✓ |
| OT gold ensemble | 19.3% | [13.1%, 26.2%] | - | Worse than distance ✗ |
| OT gold distance | 29.7% | [22.1%, 37.2%] | - | Baseline |

**Legend:**
- ✓ = Claim strengthened or confirmed
- ~ = Claim weakened but still significant  
- ✗ = Claim refuted or not significant

---

## CONCLUSION

Of the eight adversarial analyses requested:

**STRENGTHENED (3/8):**
1. LOLO/LOGO gap survives gene-independent evaluation
2. LOGO nonlinearity confirmed with proper CV
3. eGene enrichment survives constraint matching

**WEAKENED BUT SIGNIFICANT (1/8):**
4. Drug enrichment: 49x → 5.3x, still P = 6.6e-5

**REFUTED OR NULL (4/8):**
5. Replogle footprints: P = 0.98, no enrichment
6. PCHiC: P = 0.17, not significant
7. ABC: P = 0.40, not significant  
8. OT gold standard: Ensemble worse than distance

**Net assessment:** The core GWAS gene prioritization claims (LOLO/LOGO gap,
nonlinearity) survive adversarial scrutiny. The biological characterization claims
(drug enrichment, architectural features, Replogle footprints) are overstated and
require substantial revision.

---

**Files generated:**
- `results/v51b_matched/v51b_drug_matched.json`
- `results/v51b_matched/v51b_arch_null.json`
- `results/v51b_matched/v51b_ot_gold.json`
- `results/v51b_matched/v51b_REPORT.md`

**Scripts created:**
- `scripts/v51b_03_drug_matched.py`
- `scripts/v51b_05_arch_null.py`
- `scripts/v51b_06_ot_gold.py`
- `scripts/v51b_08_report.py`

---
*Report generated by FLAMES adversarial analysis pipeline v51b*
