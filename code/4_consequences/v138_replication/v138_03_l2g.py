"""v138_03 — Amendment 46, secondary: L2G 25.12 at the replication signals of EPIC and MESA_ALL whose variants are all in the Open Targets variant table (the features need them; ARIC's cut sets cannot give the averaged features). Feature code of v136_01,
which reproduces the release exactly; confidence = in-sample fine-mapping. No pQTL features in any model; seeds 601-620 of Amendment 44. No truth is read. Writes results/v138_replication/{fm.parquet, picks_l2g.npz}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v138_replication/ (F65); amendments named in its code: Amendment 46, Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v122_second_method, v125_qtl_new_labels, v136_real_errors.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/target, Data/ot_25_12/variant, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v138_replication/v138_03_l2g.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v138/v138_03_l2g.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v138_replication"; sys.path.insert(0, str(REPO / "code/4_consequences/v136_real_errors"))
import v136_00_loci as L0  # noqa: E402
import v136_01_features as F0  # noqa: E402
import v136_02_picks as P  # noqa: E402

S = pd.read_parquet(OUT / "loci.parquet"); S = S[S.study.isin(["EPIC", "MESA_ALL"]) & S.lead.notna() & (S.pip_known >= .999 * S.pip_sum)].reset_index(drop=True); ids = set(S.studyLocusId); V = pd.read_parquet(OUT / "var.parquet").rename(columns={"set": "studyLocusId"}); V = V[V.studyLocusId.isin(ids)]; W = L0.consequences(set(V.variantId) | set(S.lead)); L = pd.DataFrame({"studyLocusId": S.studyLocusId, "studyId": S.study + "|" + S.assay, "variantId": S.lead, "chromosome": S.chromosome, "position": S.position, "confidence": "SuSiE fine-mapped credible set with in-sample LD"})
F0.shared_leads = lambda l, v: v[["studyLocusId", "variantId"]].merge(l[["studyLocusId", "studyId"]], on="studyLocusId").merge(l[["studyId", "variantId"]].drop_duplicates(), on=["studyId", "variantId"])[["studyLocusId", "variantId"]].drop_duplicates()  # leads of the same assay
C = pd.read_parquet(OUT / "coloc.parquet"); C = C[C.studyLocusId.isin(ids) & C.geneId.notna()]; F = F0.full(F0.nonqtl(L, V, W, C[~C.trans]), C); w = OUT / "in_l2g"; w.mkdir(exist_ok=True); F.to_parquet(w / "fm.parquet", index=False); C.to_parquet(w / "coloc.parquet", index=False); L.to_parquet(w / "loci.parquet", index=False); K = pd.read_parquet(OUT / "cand.parquet"); K[K.studyLocusId.isin(ids)].reset_index(drop=True).to_parquet(w / "cand.parquet", index=False); assert np.isfinite(F.select_dtypes("number").to_numpy()).all(); print("signals", len(S), S.study.value_counts().to_dict(), "feature rows", len(F), flush=True)
P.OUT = w; P.ARMS = {k: P.ARMS[k] for k in ("BASE", "noE", "noS")}; 
try:
    P.l2g(P.Cand())
except KeyError as e:  # the closing printout of v136_02 names two arms that are not run here; the picks are stored before it
    if not (w / "picks_l2g.npz").exists():
        raise
    print("stored; printout skipped:", e)
(w / "picks_l2g.npz").rename(OUT / "picks_l2g.npz")
