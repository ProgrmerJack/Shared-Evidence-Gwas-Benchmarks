"""v132_02 — feature arrays for Amendment 39. Nothing is fitted or scored. Nameable genes = protein-coding candidates that have features. Chromosomes are put into 8 groups of similar size; a group is the held-out part, so no gene and no locus is in both training and test.
Writes results/v132_training_cost/data_{l2g,flames}.npz, units_{l2g,flames}.parquet, published.npz. Usage: v132_02_data.py l2g | flames

Reproduction (see reproduce/manifest.yaml):
  Result: results/v132_training_cost/ (F59, F60); amendments named in its code: Amendment 39, Amendment 38, Amendment 34, Amendment 41.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v128_third_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_02_data.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v132/v132_02_data.py
End of reproduction notes.
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v132_training_cost"; NG = 8
sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "2_evidence_sharing/v128_third_method")]
import v102_lib as V  # noqa: E402

LITTLE = ["BURDEN", "CRISPRI", "METAB", "MENDEL"]; QT = {"l2g": ["EQTL", "SQTL", "PQTL", "XE", "XS", "XP"], "flames": ["EQTL", "SQTL", "PQTL"]}


def groups():
    P = pd.read_parquet(OUT / "rows.parquet", columns=["type", "gene", "chromosome"]); n = P[P.type.isin(LITTLE)].drop_duplicates(["type", "gene"]).chromosome.value_counts(); load = np.zeros(NG); g = {}
    for c, k in sorted(n.items(), key=lambda x: (-x[1], x[0])):
        i = int(load.argmin()); g[c] = i; load[i] += k
    return {**{c: 0 for c in P.chromosome.unique()}, **g}


def save(name, F, feats, P, gmap):
    """F: one row per locus and gene; P: label rows."""
    M = pd.read_parquet(OUT / "master.parquet", columns=["studyLocusId", "gene", "dbody", "dtss"]); M["m"] = np.arange(len(M)); F = F.merge(M.rename(columns={"gene": "geneId"}), on=["studyLocusId", "geneId"], how="inner", validate="one_to_one").sort_values(["studyLocusId", "geneId"]).reset_index(drop=True); sl, start, n = np.unique(F.studyLocusId.to_numpy(str), return_index=True, return_counts=True); ix = pd.Index(F.studyLocusId + "|" + F.geneId); P = P[P.studyLocusId.isin(set(sl))].reset_index(drop=True); at = lambda g: ix.get_indexer(P.studyLocusId + "|" + g.fillna(""))  # noqa: E731
    P["locus"] = pd.Index(sl).get_indexer(P.studyLocusId); P["hit"] = at(P.gene); P["group"] = P.chromosome.map(gmap); P["cl"] = V.gene_clusters([sorted({g, *b}) for g, b in zip(P.gene, P.body)]); P["u"] = P.groupby(["type", "gene"], sort=True).ngroup()
    U = P.groupby("u").agg(type=("type", "first"), gene=("gene", "first"), chrom=("chromosome", "first"), group=("group", "first"), n=("gene", "size"), cl=("cl", "first"), nearest=("rank", lambda x: (x == 0).mean()), inside=("d_called", lambda x: (x == 0).mean()), coding=("coding_in_set", "mean"), n_cl=("cl", "nunique"), n_gr=("group", "nunique"))
    if U.n_cl.max() > 1 or U.n_gr.max() > 1 or P.group.isna().any():
        raise RuntimeError("gene in two clusters or groups")
    np.savez_compressed(OUT / f"data_{name}.npz", X=F[feats].to_numpy(np.float32), gene=F.geneId.to_numpy("U15"), master=F.m.to_numpy(), tb=(F.dbody * 1e8 + F.dtss).to_numpy(float), sl=sl, start=start, n=n, feats=np.array(feats), r_locus=P.locus.to_numpy(), r_hit=P.hit.to_numpy(), r_u=P.u.to_numpy(), r_q=np.column_stack([at(P[k]) for k in ("q_e", "q_s", "q_p")])); U.drop(columns=["n_cl", "n_gr"]).reset_index(drop=True).to_parquet(OUT / f"units_{name}.parquet", index=False)
    print(name, "loci", len(sl), "gene rows", len(F), "features", len(feats)); print(U.groupby("type").agg(genes=("n", "size"), rows=("n", "sum"), clusters=("cl", "nunique"), smallest_training_part=("group", lambda x: int(len(x) - x.value_counts().max()))).to_string(), "\ncalled gene without features", int((P.hit < 0).sum()), "| little-shared rows with a second judge", int(((np.column_stack([at(P[k]) for k in ("q_e", "q_s", "q_p")]) >= 0).any(1)).sum()), flush=True)


def l2g(gmap):
    import v113_lib as T
    P = pd.read_parquet(OUT / "rows.parquet"); P = P[P.type.isin(LITTLE + QT["l2g"])].reset_index(drop=True); _, feats, _ = T.M.published_model(); T.check_families(feats); want = pa.array(sorted(P.studyLocusId.unique())); fm = [pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(want)).to_pandas().astype({x: "float32" for x in feats}) for f in sorted(glob.glob(str(T.M.FM_DIR / "*.parquet")))]; save("l2g", pd.concat(fm, ignore_index=True), feats, P, gmap)
    tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); tr["chrom"] = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str); tr = tr.sort_values(["studyLocusId", "geneId"]).reset_index(drop=True); tr = tr[tr.groupby("studyLocusId").goldStandardSet.transform("sum") == 1].reset_index(drop=True)  # one positive per locus, as in the other arms
    sl, start, n = np.unique(tr.studyLocusId.to_numpy(str), return_index=True, return_counts=True); pos = np.nonzero(tr.goldStandardSet.to_numpy() == 1)[0]; gr = tr.chrom.map(gmap).fillna(-1).to_numpy(int)[pos]; np.savez_compressed(OUT / "published.npz", X=tr[feats].to_numpy(np.float32), start=start, n=n, hit=pos, gene=tr.geneId.to_numpy("U15")[pos], group=gr); k = pd.DataFrame({"g": tr.geneId.to_numpy()[pos], "gr": gr}).drop_duplicates(); print("published training loci with one positive", len(sl), "genes", k.g.nunique(), "smallest training part", len(k) - k.gr.value_counts().max(), flush=True)


def flames(gmap):
    import v128_00_gate as G
    P = pd.read_parquet(OUT / "rows.parquet"); P = P[P.type.isin(LITTLE + QT["flames"])].reset_index(drop=True); A = pd.read_parquet(OUT / "flames/genes.parquet"); names = [x.strip() for x in open(G.F / "model/features.txt") if x.strip()]; base = [c for c in A.columns if c in {x.removeprefix("rel_") for x in names} and c != "MAGMA_Z"]; A = A.rename(columns={"sl": "studyLocusId", "ensg": "geneId"})[["studyLocusId", "geneId", *base]]; gb = A.groupby("studyLocusId")
    for c in base:  # the authors' relative annotation (v128_00 relative), over all genes of the FLAMES window
        v = A[c].astype(float); hi, lo = gb[c].transform("max"), gb[c].transform("min"); d = (hi - lo).where(hi > lo, 1.0); A["rel_" + c] = np.where(hi == lo, 1.0, (hi - v) / d) if "distance" in c else np.where(hi == lo, (hi.abs() > 0).astype(float), np.where(hi == 0, 0.0, (v - lo) / d))
    used = [x for x in names if "MAGMA" not in x and "CADD" not in x]; miss = [x for x in used if x not in A]
    if miss:
        raise RuntimeError(miss)
    save("flames", A, used, P, gmap)


if __name__ == "__main__":
    {"l2g": l2g, "flames": flames}[sys.argv[1]](groups())
