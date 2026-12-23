"""v145_00 — data for Amendment 53 (label-evidence masking; cross-source features). Nothing is fitted or scored.
1. Per-source QTL features (source A = GTEx for eQTL/sQTL, UKB-PPP for pQTL; B = every other QTL source; v117 rule and code) for
   every locus of Amendment 39's data (results/v132_training_cost/data_l2g.npz), from v117's coloc_max where that table covers the
   locus (v102 loci and L2G training loci) and otherwise rebuilt with v117's build() from the 25.12 colocalisation table.
2. R2 training loci: GTEX-labelled rows (eQTL called by GTEx) and EQTL_OTHER rows (called by other cohorts only) of v127, with
   their L2G 25.12 feature rows and per-source QTL features.
3. Known-truth loci: cis-pQTL signals of v136 and v138 (truth = the encoding gene), their rebuilt L2G features, distances for ties,
   and per-source QTL features from their own colocalisation tables (trans rows left out, as in v136).
Writes results/v145_masking_remedy/{data.npz, r2.npz, truth.npz, data_counts.json}. Run with .venv.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v145_masking_remedy/ (F73); amendments named in its code: Amendment 39, Amendment 53.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v127_selection_cost, v132_training_cost, v136_real_errors, v138_replication.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v145_masking_remedy/v145_00_data.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v145/v145_00_data.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v145_masking_remedy"; A39 = REPO / "results/v132_training_cost"
sys.path[:0] = [str(REPO / "code" / d) for d in ("2_evidence_sharing/v117_v118_swap", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests")]
import v113_lib as T  # noqa: E402
from v117_01_features import KINDS, build, features  # noqa: E402

QF = [f"{p}{n}" for p in ("eQtl", "sQtl", "pQtl") for n in ("ColocClppMaximum", "ColocClppMaximumNeighbourhood", "ColocH4Maximum", "ColocH4MaximumNeighbourhood")]


def per_source(fm, C):
    """fm: studyLocusId, geneId rows; C: studyLocusId, geneId, kind, source, clpp, h4. Returns 12 A-only and 12 B-only columns, in QF order."""
    out = {}
    for src in ("A", "B"):
        cols = []
        for pre, kinds in KINDS.items():
            g = features(fm, C, (C.kind.isin(kinds) & (C.source == src)).to_numpy(), pre); cols.append(g)
        g = pd.concat(cols, axis=1); out[src] = g[QF].to_numpy(np.float32)
    return out["A"], out["B"]


def coloc_for(sls):
    C = pd.read_parquet(REPO / "results/v117_swap/coloc_max.parquet"); covered = set(pd.read_parquet(REPO / "results/v102/loci_UKB.parquet", columns=["studyLocusId"]).studyLocusId) | set(pd.read_parquet(REPO / "results/v102/loci_FinnGen.parquet", columns=["studyLocusId"]).studyLocusId) | set(pd.read_parquet(T.M.MODEL_DIR / "train.parquet", columns=["studyLocusId"]).studyLocusId)
    miss = sorted(set(sls) - covered); print("loci", len(set(sls)), "covered by v117", len(set(sls) & covered), "to build", len(miss), flush=True)
    if miss:
        f = OUT / "coloc_extra.parquet"
        if not f.exists():
            import pyarrow.parquet as pq
            pq.write_table(build(set(miss)), f)
        C = pd.concat([C[C.studyLocusId.isin(set(sls))], pd.read_parquet(f)], ignore_index=True)
    else:
        C = C[C.studyLocusId.isin(set(sls))]
    return C.astype({"kind": str, "source": str})


def main():
    OUT.mkdir(parents=True, exist_ok=True); _, feats, _ = T.M.published_model(); qi = [feats.index(x) for x in QF]
    z = np.load(A39 / "data_l2g.npz", allow_pickle=False); sl = z["sl"]; fm = pd.DataFrame({"studyLocusId": np.repeat(sl, z["n"]), "geneId": z["gene"]})
    # 1. per-source features at every Amendment 39 locus; gate: the maximum over A and B must give back the published features
    R = pd.read_parquet(REPO / "results/v127_selection_cost/rows.parquet", columns=["studyLocusId", "gene", "type", "chromosome"]); R = R[R.type.isin(["GTEX", "EQTL_OTHER"])].drop_duplicates(["type", "studyLocusId"])
    C = coloc_for(set(sl) | set(R.studyLocusId)); XA, XB = per_source(fm, C); X = z["X"]
    gate = {}
    for j, f in enumerate(QF):
        if "Neighbourhood" in f:
            continue
        both = np.maximum(XA[:, j], XB[:, j]); gate[f] = float(np.abs(both - X[:, qi[j]]).max())
    print("gate (max |max(A,B) - published|) by feature", json.dumps({k: round(v, 6) for k, v in gate.items()}), flush=True)
    np.savez_compressed(OUT / "data.npz", XA=XA, XB=XB, qcols=np.array(QF))
    # 2. R2 training loci
    F = T.M.load_fm(set(R.studyLocusId), feats).sort_values(["studyLocusId", "geneId"]).reset_index(drop=True); a2, b2 = per_source(F, C); s2, st2, n2 = np.unique(F.studyLocusId.to_numpy(str), return_index=True, return_counts=True)
    R = R[R.studyLocusId.isin(set(s2))]; ix = {s: i for i, s in enumerate(s2)}; R["locus"] = R.studyLocusId.map(ix); R["hit"] = [st2[l] + int(np.flatnonzero(F.geneId.to_numpy()[st2[l]:st2[l] + n2[l]] == g)[0]) if (F.geneId.to_numpy()[st2[l]:st2[l] + n2[l]] == g).any() else -1 for l, g in zip(R.locus, R.gene)]; R = R[R.hit >= 0]
    np.savez_compressed(OUT / "r2.npz", X=F[feats].to_numpy(np.float32), XA=a2, XB=b2, gene=F.geneId.to_numpy("U15"), sl=s2, start=st2, n=n2, r_type=R.type.to_numpy("U12"), r_locus=R.locus.to_numpy(), r_hit=R.hit.to_numpy(), r_gene=R.gene.to_numpy("U15"), r_chrom=R.chromosome.astype(str).to_numpy("U3"))
    # 3. known-truth loci (v136, v138)
    parts = []
    for name, fmf, cdf, cnd, loc in (("v136", "results/v136_real_errors/fm.parquet", "results/v136_real_errors/coloc.parquet", "results/v136_real_errors/cand.parquet", "results/v136_real_errors/loci.parquet"), ("v138", "results/v138_replication/in_l2g/fm.parquet", "results/v138_replication/in_l2g/coloc.parquet", "results/v138_replication/cand.parquet", "results/v138_replication/loci.parquet")):
        f = pd.read_parquet(REPO / fmf); c = pd.read_parquet(REPO / cdf); c = c[~c.trans.astype(bool) & c.geneId.notna()]; a_ = ((c.kind == "pqtl") & (c.project == "UKB_PPP_EUR")) | (c.kind.isin(["eqtl", "sqtl"]) & (c.project == "GTEx")); c = c.assign(source=np.where(a_, "A", "B"))[["studyLocusId", "geneId", "kind", "source", "clpp", "h4"]]
        cd = pd.read_parquet(REPO / cnd)[["studyLocusId", "gene", "dbody", "dtss", "truth"]].rename(columns={"gene": "geneId"}); f = f.merge(cd, on=["studyLocusId", "geneId"], how="inner"); L = pd.read_parquet(REPO / loc).drop_duplicates("studyLocusId").set_index("studyLocusId")
        f = f[f.studyLocusId.isin(set(f.studyLocusId[f.truth == 1]))]; f["chrom"] = f.studyLocusId.map(L.chromosome).astype(str); f["set"] = name; ta, tb_ = per_source(f[["studyLocusId", "geneId"]].reset_index(drop=True), c); f = f.reset_index(drop=True); f[[f"A_{x}" for x in QF]] = ta; f[[f"B_{x}" for x in QF]] = tb_; parts.append(f)
    Q = pd.concat(parts, ignore_index=True).sort_values(["set", "studyLocusId", "geneId"]).reset_index(drop=True); s3, st3, n3 = np.unique((Q.set + "|" + Q.studyLocusId).to_numpy(str), return_index=True, return_counts=True)
    truth_gene = Q[Q.truth == 1].drop_duplicates(["set", "studyLocusId"]).set_index(Q[Q.truth == 1].drop_duplicates(["set", "studyLocusId"]).set + "|" + Q[Q.truth == 1].drop_duplicates(["set", "studyLocusId"]).studyLocusId).geneId
    hit = np.array([st3[i] + int(np.flatnonzero(Q.truth.to_numpy()[st3[i]:st3[i] + n3[i]] == 1)[0]) for i in range(len(s3))])
    np.savez_compressed(OUT / "truth.npz", X=Q[feats].to_numpy(np.float32), XA=Q[[f"A_{x}" for x in QF]].to_numpy(np.float32), XB=Q[[f"B_{x}" for x in QF]].to_numpy(np.float32), gene=Q.geneId.to_numpy("U15"), tb=(Q.dbody * 1e8 + Q.dtss).to_numpy(float), sl=s3, start=st3, n=n3, hit=hit, chrom=Q.chrom.to_numpy("U3")[st3], tgene=truth_gene.loc[s3].to_numpy("U15"))
    cnt = {"gate_max_abs_diff": gate, "r2_rows": R.type.value_counts().to_dict(), "r2_genes": R.groupby("type").gene.nunique().to_dict(), "truth_loci": {k: int(v) for k, v in pd.Series([s.split("|")[0] for s in s3]).value_counts().items()}, "truth_genes": int(len(set(truth_gene)))}
    json.dump(cnt, open(OUT / "data_counts.json", "w"), indent=1); print(json.dumps(cnt, indent=1))


if __name__ == "__main__":
    main()
