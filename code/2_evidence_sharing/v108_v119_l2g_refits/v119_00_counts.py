"""v119_00 — feasibility of the 26.12 check: maps panel credible sets to 26.12 and counts rows, clusters and label-feature overlap. No model is
fitted and no accuracy is computed. Writes results/v119_external/{map.parquet, panel_<U>.parquet, fm_<U>.parquet, counts.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v119_external/ (F31, F32); amendments named in its code: Amendment 26.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v119_00_counts.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v119_00_counts.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v119_lib as B  # noqa: E402

T, REPO = B.T, B.REPO


def main():
    B.OUT.mkdir(parents=True, exist_ok=True); B.configure(); T.require_frozen("matrix", None)
    contam = T.M.contam_set(); tr, te = B.splits()
    pos = set(tr.geneId[tr.goldStandardSet == 1]) | set(te.geneId[te.goldStandardSet == 1])
    egl = pd.concat([pd.read_parquet(f) for f in glob.glob(str(B.D26 / "l2g_effector_gene_list/*.parquet"))]); egl = set(egl.targetId)
    res = {"excluded_genes_25_12": len(contam), "labelled_positive_genes_26_12": len(pos), "of_them_new": len(pos - contam), "effector_list_genes": len(egl)}
    P = {}
    for u in ("UKB", "FinnGen"):
        q = pd.read_parquet(REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet").drop(columns="call_pqtl_coloc")
        p = T.make_panel(u, B.LABELS, contam, q)
        old = pd.read_parquet(REPO / f"results/v114_l2g_matrix/picks_{u}.parquet")
        p = p[p.source.isin(old.source.unique())].reset_index(drop=True)
        if len(p) != len(old) or not (p.studyLocusId.to_numpy() == old.studyLocusId.to_numpy()).all() or not (p.called.to_numpy() == old.called.to_numpy()).all():
            raise RuntimeError("panel differs from the 25.12 matrix rows")
        for c in [c for c in old if c.startswith("pick_") and c not in p]:
            p["old25_" + c] = [sorted(x) for x in old[c]]
        P[u] = p
    ids = set().union(*[set(p.studyLocusId) for p in P.values()])
    m = []
    for f in sorted(glob.glob(str(T.M.OT / "credible_set_25.12/*.parquet"))):
        m.append(ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "studyId", "variantId", "finemappingMethod"], filter=pc.field("studyLocusId").isin(sorted(ids))).to_pandas())
    m = pd.concat(m, ignore_index=True); m["mk"] = B.method_key(m.finemappingMethod)
    n = B.credible26(["id", "studyId", "leadVariantId", "fineMappingMethod", "confidence"], pc.field("studyId").isin(sorted(set(m.studyId)))); n["mk"] = B.method_key(n.fineMappingMethod)
    res["studies"] = {"panel": int(m.studyId.nunique()), "in_26_12": int(m.studyId.drop_duplicates().isin(set(n.studyId)).sum())}
    res["methods"] = {"25_12": m.mk.value_counts().to_dict(), "26_12_same_studies": n.mk.value_counts().to_dict()}
    k = n.rename(columns={"leadVariantId": "variantId"}); dup = k.duplicated(["studyId", "variantId", "mk"], keep=False)
    res["ambiguous_keys_26_12"] = int(dup.sum()); k = k[~dup]
    M = m.merge(k[["studyId", "variantId", "mk", "id"]], on=["studyId", "variantId", "mk"], how="left", validate="one_to_one")
    anym = m[M.id.isna().to_numpy()].merge(n[["studyId", "leadVariantId"]].drop_duplicates().rename(columns={"leadVariantId": "variantId"}), on=["studyId", "variantId"])
    res["mapped_sets"] = {"panel": len(M), "exact": int(M.id.notna().sum()), "unmapped_same_lead_other_method": len(anym)}
    M.rename(columns={"id": "cs26"}).to_parquet(B.OUT / "map.parquet", index=False); mp = dict(zip(M.studyLocusId, M.id))
    for u, p in P.items():
        p["cs26"] = p.studyLocusId.map(mp); r = {"rows_25_12": p.source.value_counts().to_dict(), "mapped": p[p.cs26.notna()].source.value_counts().to_dict()}
        p = p[p.cs26.notna()].reset_index(drop=True)
        fm = B.feature_matrix(set(p.cs26)); cand = {s: set(c) for s, c in zip(p.cs26, p.cands)}
        fm = fm[np.fromiter((g in cand[s] for s, g in zip(fm.credibleSetId, fm.geneId)), bool, len(fm))].rename(columns={"credibleSetId": "studyLocusId"}).reset_index(drop=True)
        have = set(fm.studyLocusId); key = set(zip(fm.studyLocusId, fm.geneId)); r["mapped_without_candidates_in_fm"] = int((~p.cs26.isin(have)).sum())
        p = p[p.cs26.isin(have)].reset_index(drop=True)
        r["called_gene_absent_from_fm"] = int(sum((a, b) not in key for a, b in zip(p.cs26, p.called)))
        p["new_positive"] = p.called.isin(pos); p["in_effector_list"] = p.called.isin(egl)
        p["cs_in_training_26"] = p.cs26.isin(set(tr.credibleSetId) | set(te.credibleSetId))
        r["dropped_called_gene_is_26_12_positive"] = p[p.new_positive].source.value_counts().to_dict()
        q = p[~p.new_positive]; r["primary_rows"] = q.source.value_counts().to_dict(); r["primary_credible_sets"] = int(q.cs26.nunique())
        cl = T.clusters(q.reset_index(drop=True), ["TSS", "body", "L2G", "cS2G"]); r["primary_gene_clusters"] = {"all": int(len(set(cl))), **{l: int(len(set(cl[(q.source == l).to_numpy()]))) for l in q.source.unique()}}
        r["primary_rows_called_in_effector_list"] = q[q.in_effector_list].source.value_counts().to_dict()
        r["primary_rows_credible_set_in_training"] = int(q.cs_in_training_26.sum())
        f = fm.set_index(["studyLocusId", "geneId"]); ov = {}
        for l in q.source.unique():
            s = f.reindex(pd.MultiIndex.from_arrays([q.cs26[q.source == l], q.called[q.source == l]]))
            ov[l] = {c: round(float((s[x] >= t).mean()), 4) for c, x, t in (("cis-pQTL H4>=0.8", "pQtlColocH4Maximum", .8), ("trans-pQTL H4>=0.8", "transPQtlColocH4Maximum", .8),
                     ("eQTL H4>=0.8", "eQtlColocH4Maximum", .8), ("sQTL H4>=0.8", "sQtlColocH4Maximum", .8), ("E2G>0", "e2gMean", 1e-9), ("VEP max>=0.66", "vepMaximum", .66))}
        r["evidence_of_called_gene"] = ov; res[u] = r
        p.drop(columns="cands").to_parquet(B.OUT / f"panel_{u}.parquet", index=False); fm.to_parquet(B.OUT / f"fm_{u}.parquet", index=False)
    json.dump(res, open(B.OUT / "counts.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
