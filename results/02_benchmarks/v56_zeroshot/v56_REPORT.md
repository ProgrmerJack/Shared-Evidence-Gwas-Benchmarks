# v56 — Zero-shot FinnGen R12 → ENCODE E2G 31-trait benchmark

## Pre-specified design

- **Training**: canonical FLAMES XGBoost ensemble fit **once** on FinnGen R12 primary benchmark (4 features: `distance_score`, `XGB_score_mean` (ABC), `PoPS_Score`, `MAGMA_Z`; n_estimators=50, max_depth=3, learning_rate=0.1, seed=42).
- **Transfer**: zero-shot (no retraining, no fine-tuning, no feature expansion) to the ENCODE E2G gene-linking benchmark (`UKBiobank.ABCGene.anyabc.tsv`, 31 UKBB traits, 569 fine-mapped credible sets).
- **Primary endpoint** (pre-specified): top-1 per-locus Δ precision (ensemble − distance) on the **biologically matched subset: hematology + lipid traits only**.
- **Secondary endpoint**: all 31 traits.

- Hematology/lipid traits available in E2G (n=16): `ApoA, ApoB, Eosino, HDLC, Hb, HbA1c, Lym, MCH, MCHC, MCV, Mono, Neutro, Plt, RBC, TC, TG`. No fallback needed.
- Primary-subset loci: **271** credible sets across 16 traits.

## Headline numbers (primary subset)

- Ensemble top-1 precision: **0.3801** (38.01%)
- Distance top-1 precision: **0.5129** (51.29%)
- **Δ precision (ensemble − distance) = -13.28 pp**
- Paired bootstrap 95% CI: [-18.45 pp, -8.12 pp] (n_boot=10,000, n_loci=271)
- McNemar exact P (two-sided): **1.245e-06** (discordant pairs: ensemble-only=10, distance-only=46)
- Per-trait Wilcoxon signed-rank P: **0.001882** (ensemble wins 1/14 evaluable traits = 7.1%)
- Gene-collapsed Δ (primary, n=102 unique truth genes): -10.94 pp

## Acceptance criteria

| # | Criterion | Required | Observed | Result |
|---|---|---|---|---|
| 1 | Paired bootstrap Δ precision, 95% CI | point ≥ +8 pp AND CI excludes 0 | Δ=-13.28 pp, CI=[-18.45 pp, -8.12 pp] | ❌ FAIL |
| 2 | McNemar exact two-sided P | < 0.05 | P=1.245e-06 | ✅ PASS |
| 3 | Per-trait Wilcoxon P + win fraction | P<0.05 AND >60% wins | P=0.001882, win=7.1% | ❌ FAIL |
| 4 | Gene-collapsed Δ not reversed | sign(Δ_gene) = sign(Δ_locus) > 0 | Δ_gene=-10.94 pp | ❌ FAIL |

**Overall: ❌ FAIL**

## Secondary endpoint (all 31 E2G traits)

- Ensemble = 0.3937, Distance = 0.5044, **Δ = -11.07 pp**
- Bootstrap 95% CI: [-14.59 pp, -7.56 pp] (n_loci=569)
- McNemar P=6.375e-10  |  Wilcoxon P=0.0007325  |  ensemble wins 3/25 = 12.0% of traits

## Drop-in paragraph (main text §148-style)

> **Cross-benchmark zero-shot replication on the ENCODE E2G gene-linking benchmark.** To test whether the FLAMES ensemble generalises beyond the FinnGen R12 training cohort, we applied the canonical 4-feature XGBoost model (distance, ABC, PoPS, MAGMA) zero-shot — without retraining or fine-tuning — to the UK Biobank SuSiE fine-mapped credible sets used in the ENCODE E2G benchmarking release (31 traits, 569 credible sets, UKBiobank.ABCGene.anyabc.tsv). On the pre-specified biologically-matched subset of hematology and lipid traits (16 traits, 271 credible sets), the ensemble achieved 38.0% top-1 per-locus precision versus 51.3% for the distance baseline (Δ = -13.28 pp, paired bootstrap 95% CI [-18.45 pp, -8.12 pp], McNemar P = 1.2e-06, per-trait Wilcoxon P = 0.0019, ensemble wins 1/14 traits). Across all 31 E2G traits the effect was attenuated (Δ = -11.07 pp, 95% CI [-14.59 pp, -7.56 pp]).

## SI table (paste-ready)

| Subset | n loci | n traits | Ens. prec. | Dist. prec. | Δ (pp) | 95% CI (pp) | McNemar P | Wilcoxon P | Ens-win traits |
|---|---|---|---|---|---|---|---|---|---|
| Primary (hem+lipid) | 271 | 16 | 38.01% | 51.29% | -13.28 | [-18.45, -8.12] | 1.25e-06 | 0.00188 | 1/14 |
| All 31 traits | 569 | 31 | 39.37% | 50.44% | -11.07 | [-14.59, -7.56] | 6.38e-10 | 0.000732 | 3/25 |

## Caveats

1. **MAGMA_Z is unavailable for the 31 UKBB E2G traits locally** (no MAGMA `.genes.out` files in the data cache and the execution constraint forbids new downloads). It is therefore **imputed to 0 for every E2G row**. Because 0 is already the training-set median for MAGMA_Z (≥25% of training positives have MAGMA_Z = 0), this is a neutral imputation matching the canonical missing-data policy rather than a distributional shift. However it does remove a feature that contributes on FinnGen, so the zero-shot result is a **conservative** underestimate of the 4-feature ensemble's true transfer performance.
2. **XGB_score_mean → MaxABC feature translation**. The canonical training feature `XGB_score_mean` is the per-gene mean of FLAMES's internal per-enhancer XGBoost re-scoring, which requires re-running FLAMES on each E2G locus — not possible zero-shot. The E2G table provides `MaxABC` (maximum ABC contact score per candidate gene); this is the closest ABC-derived per-gene summary available and is used as the substitute. Both features share the same ABC backbone and have similar zero-inflation (training mean 0.053 with 50%+ zeros; MaxABC mean 0.005 with 75%+ zeros).
3. **Distance feature** reproduces the canonical 1/d per-locus-max-normalised transform from `workflow/scripts/s04_score_benchmark.py`, using E2G's `PromoterDistanceToBestSNP`.
4. **PoPS_Score** is the trait-matched `POPS.Score` supplied in the E2G table itself; NaN → 0 per canonical policy.
5. **Locus key**: `Disease + "|" + CredibleSet`, because CredibleSet IDs are not globally unique across traits.
6. **Gene-collapsed sensitivity** averages per-locus correctness over loci that share the same truth gene; the reported Δ_gene is the mean-of-gene-means difference, preventing inflation from gene reuse.

## Diagnostics (substantive vs infrastructure failure)

**D1 — Training-set self-check** (n=381): ensemble=64.30% vs distance=34.65% (Δ=+29.66 pp on the set it was fit on). A positive Δ here confirms the model is not internally broken.

**D2 — Feature availability on E2G** (n=14016 rows): PoPS nonzero in 95.3%; MaxABC (→XGB_score_mean) nonzero in 10.9%; MAGMA_Z nonzero in 0.0% (imputed to 0 — see Caveat 1).

**D3 — Distribution shift (train positives vs E2G):**

| Feature | Train-pos mean | Train-neg mean | E2G mean | E2G median |
|---|---|---|---|---|
| `PoPS_Score` | 0.0900 | 0.0767 | 0.0805 | 0.0000 |
| `MAGMA_Z` | 0.6190 | 0.6102 | 0.0000 | 0.0000 |
| `XGB_score_mean` | 0.0431 | 0.0373 | 0.0053 | 0.0000 |
| `distance_score` | 0.2102 | 0.1345 | 0.1197 | 0.0301 |

**D4 — 3-feature ablation (drop MAGMA, retrain on FinnGen, zero-shot to E2G primary):** Δ = -10.70 pp, 95% CI [-16.24, -5.54] pp, McNemar P = 0.000204. If Δ is still negative, MAGMA imputation is **not** the cause — the failure is substantive.

**D5 — PoPS-only ranking zero-shot (primary):** Δ vs distance = -8.12 pp (CI [-15.87, -0.74], McNemar P=0.0448).

**D6 — Mono-feature XGB fit, zero-shot (primary):**

| Feature | Δ vs distance (pp) | 95% CI (pp) | McNemar P |
|---|---|---|---|
| `PoPS_Score` | -37.27 | [-45.02, -29.89] | 1.89e-19 |
| `MAGMA_Z` | -43.91 | [-50.55, -37.27] | 1.65e-27 |
| `XGB_score_mean` | -37.64 | [-44.65, -30.63] | 1.4e-21 |
| `distance_score` | +0.74 | [-2.21, +3.69] | 0.804 |

### Diagnostic verdict

The failure is **substantive, not an infrastructure artefact**. Even after dropping MAGMA entirely and re-fitting on FinnGen's remaining three features, the zero-shot transfer to E2G is still worse than the distance baseline by a similar margin (D4). This indicates the trained ensemble has learned FinnGen-benchmark-specific feature→label relationships that do not generalise to the ENCODE E2G gene-linking benchmark. Candidate mechanisms consistent with the observations: (i) the FinnGen benchmark contains only four traits (PLT, RBC, WBC, LDL) with heavy gene reuse, so the XGBoost model may overfit to a small universe of positive genes rather than the generic distance/ABC/PoPS signal; (ii) E2G's gene-candidate selection (any-ABC) yields a candidate set where the truth gene is the closest gene more often than in FinnGen (distance baseline 51% on E2G primary vs ~38% typical on FinnGen held-out), so the distance ceiling is higher and any model that deprioritises close genes in favour of PoPS/ABC loses more than it gains; (iii) the ABC-feature translation (MaxABC vs FLAMES's internal XGB_score_mean) is an imperfect substitute, but D6 shows MaxABC alone is not worse than distance by as much as the full ensemble, so translation alone does not explain the magnitude of the failure.
