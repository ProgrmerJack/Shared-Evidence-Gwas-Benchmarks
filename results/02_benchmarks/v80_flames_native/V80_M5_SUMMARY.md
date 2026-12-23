# M5 — Re-running the published FLAMES pipeline under LOLO / LOCO / LOGO

**Goal (reviewer concern M5):** the field-wide leakage claim must be demonstrated on a
published pipeline, not only on our own XGBoost. FLAMES (Schipper et al., *Nat Genet*
2025) is the flagship integrator and its full code + trained model + training table are
available locally (`Data/flames/`). We re-ran FLAMES's *own* pipeline under three splits.

## Scripts / outputs
- `scripts/v80_flames_native_characterize.py` → `results/v80_flames_native/v80_characterization.json`
- `scripts/v81_flames_native_logo_audit.py`   → `.../v81_flames_native_logo_audit.json`  (top-1 metric)
- `scripts/v82_flames_native_causalcall_audit.py` → `.../v82_flames_native_causalcall_audit.json` (FLAMES causal-call metric + PoPS integration)

## Benchmark structure (v80)
FLAMES training table `all_FLAMES.csv`: **1,181 loci, 1,536 positive gene–locus pairs,
846 unique positive genes.** Reuse: **203/846 = 24%** of positive genes recur at ≥2 loci
(vs **68%** in our FinnGen blood benchmark). **CO-LOCATION: all 203 recurrent positive
genes lie on a single chromosome (0 span multiple chromosomes).** Therefore FLAMES's
native **leave-one-chromosome-out (LOCO)** holds every co-located recurrence out together
— LOCO is a *superset* of LOGO's gene-blocking for same-gene positives.

## Audit result (identical FLAMES model/features across splits; only partition varies)

| Protocol | top-1 precision (v81) | causal-call precision (v82) |
|---|---|---|
| distance baseline | 0.256 | — |
| LOLO (by-locus) | 0.282 | 0.396 |
| LOCO (FLAMES native) | 0.263 | 0.373 |
| LOGO (gene-blocked) | 0.268 | 0.383 |

**Deltas:** LOLO−LOGO = **+1.4 pp (top-1) / +1.3 pp (causal-call)**; LOCO−LOGO =
**−0.4 / −0.9 pp** (LOCO ≈ LOGO).

Fidelity note: shipped-model in-sample causal-call precision on the *training table* is
0.45, below FLAMES's published curated-benchmark headline (~0.73) because (i) this is the
training table, not the held-out curated benchmarks FLAMES calibrates on, and (ii) the
0.134/0.248 thresholds were tuned on those benchmarks. The **deltas across splits are
calibration-invariant** (same scoring, only the partition changes), so the audit
conclusion does not depend on reproducing the absolute headline.

## Interpretation (refines the manuscript's field-wide claim)
1. Gene-label leakage is **real and general** but **dose-dependent on gene-reuse density
   and split type**: 15.7 pp on the 68%-reuse FinnGen benchmark under LOLO; only ~1.3 pp
   on FLAMES's 24%-reuse benchmark under LOLO.
2. **FLAMES is leakage-robust** because (a) low reuse, (b) it uses LOCO (which, given
   single-chromosome co-location, blocks same-gene memorisation), and (c) its XGB uses
   per-locus *relative* features and excludes PoPS from the learner (PoPS is integrated
   post-hoc, equally across splits), minimising gene-identity signal.
3. The corrected field-wide statement: **the risk is concentrated in high-reuse
   benchmarks evaluated with gene-agnostic (random / leave-one-locus-out) splits; LOGO
   and LOCO both control it; pipelines that already use LOCO (e.g. FLAMES) are protected.**
   This is a precise, defensible claim — stronger than "all published numbers are inflated."
