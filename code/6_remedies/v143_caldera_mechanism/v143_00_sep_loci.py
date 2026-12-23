"""v143_00 — separated training loci for Amendment 51(e): CALDERA's design applied to labels built from QTL colocalisation
(EQTL, SQTL, PQTL rows of UK Biobank loci, v132) and from coding variants (CODING_OWN, v127), with L2G 25.12 features.
Nothing is fitted or scored; no test label is read.

For a label row (GWAS credible set c of study s, gene g named at c), a SEPARATED locus is a GWAS credible set c' of the same
study, c' != c, fine-mapped by the same method, whose lead variant lies within 300 kb of g's gene body, at which g is a
protein-coding candidate with L2G features, and which is SILENT for the labelling evidence:
  QTL types:   no candidate has eQtl/sQtl/pQtlColocH4Maximum >= 0.8 (the calling threshold of v114);
  CODING_OWN:  no candidate has vepMaximum >= 0.66 (the coding rule that agreed with the coding flag at 0.998, v140).
Among several, the one with the largest log10 Bayes factor (CALDERA keeps the strongest association). At c' g is the
positive and every other protein-coding candidate a negative, as in CALDERA's training table.
Writes results/v143_caldera_mechanism/{sep_loci.parquet, sep_features.npz, own_features.npz, sep_counts.json}. Run with .venv.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v143_caldera_mechanism/ (F68); amendments named in its code: Amendment 51, Amendment 39.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v127_selection_cost, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v143_caldera_mechanism/v143_00_sep_loci.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v143/v143_00_sep_loci.py
End of reproduction notes.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v143_caldera_mechanism"; WIN = 300_000; H4, VEP = 0.8, 0.66
CS = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction/credible_set_25.12"; FM = REPO / "Data/ot_25_12/l2g_feature_matrix"
QH4 = ["eQtlColocH4Maximum", "sQtlColocH4Maximum", "pQtlColocH4Maximum"]


def feats():
    sys.path[:0] = [str(REPO / "code" / d) for d in ("2_evidence_sharing/v108_v119_l2g_refits", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests")]
    import v113_lib as T
    _, f, _ = T.M.published_model(); return list(f)


def credible_sets(studies):
    cols = ["studyLocusId", "studyId", "chromosome", "position", "credibleSetlog10BF", "finemappingMethod", "studyType"]
    t = [ds.dataset(f, format="parquet").to_table(columns=cols, filter=pc.field("studyId").isin(sorted(studies))).to_pandas() for f in sorted(glob.glob(str(CS / "*.parquet")))]
    return pd.concat(t, ignore_index=True).drop_duplicates("studyLocusId")


def fm_rows(ids, cols):
    want = sorted(ids); out = []
    for f in sorted(glob.glob(str(FM / "*.parquet"))):
        out.append(pq.read_table(f, columns=["studyLocusId", "geneId", "isProteinCoding", *cols], filters=pc.field("studyLocusId").isin(want)).to_pandas())
    d = pd.concat(out, ignore_index=True); return d[d.isProteinCoding == 1].drop(columns="isProteinCoding")


def main():
    sys.path[:0] = [str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
    from v100_10_b1_benchmarks import genes_pc
    G = genes_pc().drop_duplicates("gene").set_index("gene"); F = feats()
    R = pd.read_parquet(REPO / "results/v132_training_cost/rows.parquet", columns=["studyLocusId", "gene", "type", "src"]); R = R[R.type.isin(["EQTL", "SQTL", "PQTL"]) & (R.src == "UKB")][["studyLocusId", "gene", "type"]]
    C = pd.read_parquet(REPO / "results/v127_selection_cost/rows.parquet", columns=["studyLocusId", "gene", "type"]); C = C[C.type == "CODING_OWN"]
    L = pd.concat([R, C], ignore_index=True).drop_duplicates(); L = L[L.gene.isin(G.index)]
    own = credible_sets_by_id(set(L.studyLocusId)); L = L.join(own, on="studyLocusId", how="inner")
    T = credible_sets(set(L.studyId)); T = T[T.studyType == "gwas"]
    by = {k: d for k, d in T.groupby(["studyId", "chromosome", "finemappingMethod"])}
    cand = []
    for r in L.itertuples(index=False):
        d = by.get((r.studyId, str(r.chromosome), r.finemappingMethod))
        if d is None:
            continue
        g = G.loc[r.gene]; k = d[(d.position >= int(g.start) - WIN) & (d.position <= int(g.end) + WIN) & (d.studyLocusId != r.studyLocusId)]
        cand += [(r.type, r.studyLocusId, r.gene, x, b) for x, b in zip(k.studyLocusId, k.credibleSetlog10BF)]
    K = pd.DataFrame(cand, columns=["type", "own_locus", "gene", "sep_locus", "log10BF"]); print("candidate pairs", len(K), "distinct separated sets", K.sep_locus.nunique(), flush=True)
    X = fm_rows(set(K.sep_locus), F); mx = X.groupby("studyLocusId").agg(q=(QH4[0], "max"), s=(QH4[1], "max"), p=(QH4[2], "max"), v=("vepMaximum", "max"))
    silent_q = set(mx.index[(mx[["q", "s", "p"]].max(1) < H4)]); silent_c = set(mx.index[mx.v < VEP]); has = set(zip(X.studyLocusId, X.geneId))
    ok = np.array([(sl, g) in has and (sl in (silent_c if t == "CODING_OWN" else silent_q)) for t, sl, g in zip(K.type, K.sep_locus, K.gene)])
    S = K[ok].sort_values(["type", "own_locus", "gene", "log10BF", "sep_locus"], ascending=[True, True, True, False, True]).groupby(["type", "own_locus", "gene"]).head(1).reset_index(drop=True)
    pos = T.set_index("studyLocusId").position; S["sep_pos"] = S.sep_locus.map(pos).astype(int); S["dist_body"] = [0 if G.loc[g].start <= p <= G.loc[g].end else int(min(abs(p - G.loc[g].start), abs(p - G.loc[g].end))) for g, p in zip(S.gene, S.sep_pos)]
    S = S.merge(L[["type", "studyLocusId", "gene", "chromosome"]].rename(columns={"studyLocusId": "own_locus"}), on=["type", "own_locus", "gene"], how="left")
    S.to_parquet(OUT / "sep_loci.parquet", index=False)
    X = X[X.studyLocusId.isin(set(S.sep_locus))].sort_values(["studyLocusId", "geneId"]).reset_index(drop=True); sl, start, n = np.unique(X.studyLocusId.to_numpy(str), return_index=True, return_counts=True)
    np.savez_compressed(OUT / "sep_features.npz", X=X[F].to_numpy(np.float32), gene=X.geneId.to_numpy("U15"), sl=sl, start=start, n=n, feats=np.array(F))
    O = fm_rows(set(S.own_locus), F).sort_values(["studyLocusId", "geneId"]).reset_index(drop=True); so, st2, n2 = np.unique(O.studyLocusId.to_numpy(str), return_index=True, return_counts=True)
    np.savez_compressed(OUT / "own_features.npz", X=O[F].to_numpy(np.float32), gene=O.geneId.to_numpy("U15"), sl=so, start=st2, n=n2, feats=np.array(F))
    print("own loci with features", len(so), "of", S.own_locus.nunique(), "| labelled gene present at own locus", float(np.mean([(a_, g_) in set(zip(O.studyLocusId, O.geneId)) for a_, g_ in zip(S.own_locus, S.gene)])), flush=True)
    cnt = {t: {"label_rows": int((L.type == t).sum()), "label_genes": int(L[L.type == t].gene.nunique()), "rows_with_separated_locus": int((S.type == t).sum()), "genes_with_separated_locus": int(S[S.type == t].gene.nunique()), "labelled_gene_inside_body_at_separated_locus": float((S[S.type == t].dist_body == 0).mean()), "median_distance_to_body": float(S[S.type == t].dist_body.median())} for t in ["EQTL", "SQTL", "PQTL", "CODING_OWN"] if (S.type == t).any()}
    cnt["separated_sets"] = int(len(sl)); cnt["rule"] = {"window_bp": WIN, "qtl_silent_h4_below": H4, "coding_silent_vep_below": VEP}
    json.dump(cnt, open(OUT / "sep_counts.json", "w"), indent=1); print(json.dumps(cnt, indent=1))


def credible_sets_by_id(ids):
    cols = ["studyLocusId", "studyId", "chromosome", "finemappingMethod"]
    t = [ds.dataset(f, format="parquet").to_table(columns=cols, filter=pc.field("studyLocusId").isin(sorted(ids))).to_pandas() for f in sorted(glob.glob(str(CS / "*.parquet")))]
    return pd.concat(t, ignore_index=True).drop_duplicates("studyLocusId").set_index("studyLocusId")


if __name__ == "__main__":
    main()
