# COMPREHENSIVE DATA INDEX
# Generated for v19 manuscript revision

## CURRENTLY USED DATA
| Dataset | Location | Usage |
|---------|----------|-------|
| K562 CRISPRi training (Gasperini+others) | Data/crispr/ep_benchmark/training_K562 | Primary benchmark (10,356 pairs, 546 sig) |
| K562 CRISPRi heldout | Data/crispr/ep_benchmark/heldout_5_cell_types | Independent validation (1,918 K562 pairs) |
| ABC K562 (Fulco 2019) | Data/crispr/ep_benchmark/ABC_K562 | ABC scores |
| L2G R6 (OLD) | Data/l2g/l2g_processed.parquet | L2G comparison (OUTDATED) |
| FinnGen R12 fine-mapping | Data/gwas/finngen_r12/ | GWAS credible sets |
| Pan-UKBB sumstats | Data/gwas/pan_ukbb/ | GWAS summary stats (RBC, WBC, PLT, LDL) |
| DepMap CRISPR | raw/CRISPRGeneEffect.csv | Biological coherence validation |
| STING-seq (5 genes only) | external/sting_seq/ | Orthogonal validation (UNDERUSED) |

## UNTAPPED DATA — HIGH IMPACT
| Dataset | Location | Size | Potential Impact |
|---------|----------|------|-----------------|
| **GM12878 CRISPRi** | heldout_5_cell_types | 68 pairs, 21 sig, 8 genes | Multi-cell-type benchmark |
| **HCT116 CRISPRi** | heldout_5_cell_types | 396 pairs, 40 sig, 5 genes | Colorectal cell type |
| **WTC11 CRISPRi** | heldout_5_cell_types | 1,921 pairs, 35 sig, 19 genes | iPSC-derived, largest non-K562 |
| **Jurkat CRISPRi** | heldout_5_cell_types | 75 pairs, 7 sig, 5 genes | T-cell type |
| **L2G 2025.12** | external/ot_25_12_l2g_prediction/ | 200 parquet files, 3.6 GB | Latest Open Targets L2G |
| **CS2G** | external/cs2g/ | 267 MB (UKBB + 1000G) | Another gene prioritization method |
| **STING-seq (14 genes)** | external/sting_seq/ | 18 pairs, 14 significant genes | Expanded orthogonal validation |
| **Gold standards** | external/gold_standards/ | 29 files | Open Targets gold standards |
| **E2G framework** | Data/E2G_benchmarking/ | 87 phenotype variant lists | Multi-phenotype benchmarking |

## UNTAPPED DATA — MEDIUM IMPACT
| Dataset | Location | Size | Potential |
|---------|----------|------|-----------|
| MPRA (Abell 2022) | external/mpra_abell_2022/ | 921 MB | Orthogonal functional validation |
| ABC model full | external/abc/ | 325 MB | Comprehensive enhancer-gene predictions |
| ENCODE cCREs | external/encode/ | 61 MB | Regulatory element annotations |
| ChEMBL 36 | external/drug_targets/ | 28.4 GB | Drug target enrichment |
| ClinVar | external/clinvar/ | 394 MB | Clinical variant annotations |
| Rottner CRISPR | external/rottner_crispr/ | 19 MB | Additional CRISPR screen |
| PoPS features | external/pops/ | 276 MB | Gene prioritization features |

## CROSS-CELL-TYPE GENE OVERLAP (Heldout data)
- K562 ∩ WTC11: 1 gene (SH3BGRL3)
- K562 ∩ GM12878: 1 gene (MYC)
- K562 ∩ HCT116: 1 gene (MYC)
- GM12878 ∩ Jurkat: 2 genes (ITGAL, PPIF)
- K562-only: 140/142 genes (98.6%)
- Total union: ~179 unique significant genes across 5 cell types

## KEY INSIGHT
Cell-type specificity of CRISPRi-validated enhancer-gene links is EXTREME:
98.6% of K562 significant genes are NOT shared with any other cell type.
This is NOT a limitation — it IS the central finding.

## LEAKAGE-AUDIT + UNIFIED-ANALYSIS ASSETS (added 2026-06; see scripts/v80–v96)
| Asset | Location | Purpose |
|---|---|---|
| Leakage / LOGO-Bench audit outputs | `results/v80_flames_native/` | FLAMES-native (v80–v82), FinnGen LOLO/LOCO/LOGO (v84), ENCODE-rE2G (v85), cS2G (v86), causal simulation (v87), Track-B model search (v90), E2G genuine-advantage (v91), max-power leakage-clean (v92), TF-enrichment-limb audit (v93), benchmark-ascertainment (v95), constrained-TF method-failure (v96) |
| LOGO-Bench release | `logo_bench/` | one-command runner + leaderboard.tsv/json + README + results |
| New-Bio mechanism assets (vendored) | `newbio/` | see `newbio/NEWBIO_INDEX.md` — verified TF×LOEUF gradient (eQTLGen P=5.9e-6, BrainMeta P=3e-12), T2D convergence (recovery OR=12.08), islet CRISPRi reanalysis (SIN3A, EP300); raw external data referenced by accession, not copied |
| Audit verdicts | `newbio/NEWBIO_INDEX.md` | v93 verified the gradient / refuted the enrichment limb; v95+v96 refuted two Article-grade hypotheses |

**Unified Analysis manuscript:** `manuscript/draft/main_text.tex` — thesis: reported GWAS-to-gene accuracy is governed by the CV protocol; LOTO does not control gene-label leakage (corrects CALDERA, PLoS Genet 2026); mechanism = constrained-TF eQTL-invisibility (refinement of Mostafavi 2023 Nat Genet); LOGO-Bench + reporting checklist. Honest scope: NG **Analysis** (Article would require the prospective β-cell CRISPRi).
