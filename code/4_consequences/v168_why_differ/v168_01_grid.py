"""v168_01 — why the GWAS-locus overstatement of L2G differs between the earlier loci (F63/F87: +3.1 top-1, +4.4 rank) and the loci of new studies (v164: -1.7, -0.4). A diagnosis, made after both
results were read: it explains, it does not test the overstatement again.
The two runs differ in (i) the L2G version (25.12 or 26.12), (ii) the release of the colocalisation calls, (iii) the loci: label types, fine-mapping, how often call and label differ, gene clusters.
Grid, fixed before any cell below was computed: {earlier loci, new loci} x {L2G 25.12, L2G 26.12} x {calls of 25.12, calls of 26.12 (new loci: 26.12 only)}, both measures, O, A and B as v139_02.
  Earlier loci are carried to 26.12 by study, lead variant and fine-mapping method (one to one); the cells compare the same loci. L2G 25.12 is also applied to 26.12 features (its 25 features exist
  there under the same names), on the earlier loci as a control of that step and on the new loci as the missing cell of the grid.
Composition, each in both sets with each model: fine-mapped or not; label type without CRISPRi; call and label differ; nearest gene right or wrong; genes present in both sets (same genes, both sets);
  leave-one-block-out range of O (how far one cluster can move each estimate); and O of one set reweighted to the composition of the other (fine-mapping x agreement of call and label).
Steps: map | fit26 (.venv_xgb341) | fit25 (.venv) | analysis (.venv). Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v168_why_differ/.
  Inputs: results/{v139_gwas_same_loci,v129_true_value,v163_gwas_rank,v164_new_loci}; Data/ot_26_12; Data/ot_l2g_model_25_12; Data/ot_l2g_model_26_12; credible sets of 25.12 (external root).
  Run: code/4_consequences/v168_why_differ/run_build.sh (each step below 5 GB, 4 threads).
End of reproduction notes.
"""
import glob
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v168_why_differ"; N164 = REPO / "results/v164_new_loci"; O139 = REPO / "results/v139_gwas_same_loci"; D26 = REPO / "Data/ot_26_12"; SEEDS = list(range(101, 121))
sys.path[:0] = [str(REPO / "code" / d) for d in ("4_consequences/v164_new_loci", "4_consequences/v163_gwas_rank", "4_consequences/v139_gwas_same_loci", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v105_v117_frozen_label_tests", "1_core/v100_v104_corrected_pipeline")]


def map_():
    """Earlier loci with one call: their 26.12 set, and the calls of 26.12 there (rule of v164_01)."""
    import v164_01_build as W
    from v100_10_b1_benchmarks import genes_pc
    from v101_01_coverage import OT, pds
    key = lambda s: s.astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True)  # noqa: E731
    L = pd.read_parquet(O139 / "loci.parquet"); L = L[L.call_any.notna()].reset_index(drop=True); m = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "variantId", "finemappingMethod"], pc.field("studyLocusId").isin(sorted(L.id))); m["mk"] = key(m.finemappingMethod)
    n = ds.dataset(str(D26 / "credible_set/00000000.parquet")).to_table(columns=["id", "studyId", "leadVariantId", "fineMappingMethod"], filter=pc.field("studyId").isin(pa.array(sorted(set(m.studyId)), pa.large_string()))).to_pandas().rename(columns={"id": "id26", "leadVariantId": "variantId"}); n["mk"] = key(n.fineMappingMethod); n = n[~n.duplicated(["studyId", "variantId", "mk"], keep=False)]
    L = L.merge(m.merge(n, on=["studyId", "variantId", "mk"])[["studyLocusId", "id26", "fineMappingMethod"]].rename(columns={"studyLocusId": "id"}), on="id", how="left"); k = L.id26.notna(); C = {"earlier loci with one call": len(L), "carried to 26.12": int(k.sum()), "genes": int(L.gene.nunique()), "genes carried": int(L.gene[k].nunique())}
    ids = pa.array(sorted(L.id26[k])); P = []
    for f in sorted(glob.glob(str(D26 / "colocalisation/*.parquet"))):
        P.append(ds.dataset(f).to_table(columns=["leftLocusId", "rightLocusId", "rightStudyType", "h4"], filter=(pc.field("rightStudyType") != "gwas") & pc.field("leftLocusId").isin(ids) & (pc.field("h4") >= 0.8)))
    c = pa.concat_tables(P); q = W.qtl_sets(pc.field("id").isin(pc.unique(c["rightLocusId"]).cast(pa.large_string()))); g = genes_pc().drop_duplicates("gene").set_index("gene"); q = q[q.geneId.isin(g.index)]; v = q.leadVariantId.str.split("_", n=2, expand=True); q = q[(v[0] == q.geneId.map(g.chrom).astype(str)) & ((v[1].astype(int) - q.geneId.map(g.tss)).abs() <= 1_000_000)]
    c = c.to_pandas().merge(q[["id", "geneId", "projectId"]].rename(columns={"id": "rightLocusId", "geneId": "gene"}), on="rightLocusId").merge(L.loc[k, ["id26", "cand"]].explode("cand").rename(columns={"id26": "leftLocusId", "cand": "gene"}), on=["leftLocusId", "gene"]); c["k"] = c.rightStudyType.map(W.KIND); c = c[(c.k != "pqtl") | (c.projectId == "UKB_PPP_EUR")]
    s = c.groupby("leftLocusId").gene.agg(lambda x: sorted(set(x))); L["n26"] = L.id26.map(s.str.len()).fillna(0).astype(int); L["call26"] = L.id26.map(s[s.str.len() == 1].str[0]); C |= {"one call in 26.12": int(L.call26.notna().sum()), "same call in both": int((L.call26 == L.call_any).sum()), "no call any more": int((k & (L.n26 == 0)).sum()), "several genes now": int((L.n26 > 1).sum())}
    L.to_parquet(OUT / "old_loci.parquet", index=False); json.dump(C, open(OUT / "map_counts.json", "w"), indent=1); print(json.dumps(C, indent=1))


def rows():
    """Candidate rows of both sets, in 26.12 ids, with the order of distance."""
    L = pd.read_parquet(OUT / "old_loci.parquet"); K = pd.read_parquet(O139 / "cand.parquet"); K = K.merge(L.loc[L.id26.notna(), ["id", "id26", "chromosome"]], on="id")[["id", "id26", "gene", "rank", "chromosome"]].assign(set="old"); N = pd.read_parquet(N164 / "calls.parquet"); N = N[N.call_any.notna()]
    Q = pd.read_parquet(N164 / "cand.parquet").merge(N[["id", "chromosome"]], on="id"); Q["id26"] = Q.id; return pd.concat([K, Q[["id", "id26", "gene", "rank", "chromosome"]].assign(set="new")], ignore_index=True)


def feats26():
    import v119_lib as B
    K = rows(); F = K.merge(B.feature_matrix(set(K.id26)).rename(columns={"credibleSetId": "id26", "geneId": "gene"}), on=["id26", "gene"], how="left", validate="many_to_one"); assert len(F) == len(K); F.to_parquet(OUT / "features26.parquet", index=False); return F


def run(F, names, arms, chrom_tr, fit):
    here = F[names[0]].notna().to_numpy(); X = F[names].to_numpy(np.float32); ch = F.chromosome.astype(str).to_numpy(); sc = {a: np.full((len(SEEDS), len(F)), -np.inf, np.float32) for a in arms}

    def job(t):
        a, j = t; fi = [i for i, f in enumerate(names) if f not in arms[a]]
        for c in np.unique(ch):
            u = np.nonzero((ch == c) & here)[0]; sc[a][j, u] = fit(chrom_tr != c, fi, SEEDS[j], X[u][:, fi])
    with ThreadPoolExecutor(4) as p:
        for n, _ in enumerate(p.map(job, [(a, j) for j in range(len(SEEDS)) for a in arms])):
            print(n + 1, end=" ", flush=True)
    return sc


def fit26():
    import v119_lib as B
    B.configure(); F = feats26(); d, _ = B.splits(); c = B.credible26(["id", "chromosome"], pc.field("id").isin(sorted(set(d.credibleSetId)))).set_index("id").chromosome.astype(str); Q = {f for k in ("PQTL", "TRANSPQTL", "EQTL", "SQTL") for f in B.FAMILIES[k]}
    sc = run(F, B.FEATS, {"FULL": set(), "no_Q": Q}, d.credibleSetId.map(c).to_numpy(), lambda k, fi, s, X: B.fit(d[k], [B.FEATS[i] for i in fi], s, 1).predict_proba(X)[:, 1]); np.savez_compressed(OUT / "scores26.npz", **sc)


def fit25():
    import v113_lib as T
    F = pd.read_parquet(OUT / "features26.parquet"); P, feats, _ = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); ch = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str).to_numpy(); X0, y0 = tr[feats].to_numpy(np.float32), None
    lab = "goldStandardSet"; y0 = tr[lab].to_numpy(); y0 = (y0 == "positive").astype(int) if y0.dtype == object or str(y0.dtype).startswith("str") else y0.astype(int); Q = {f for k in ("PQTL", "EQTL", "SQTL") for f in T.FAMILIES[k]}; assert set(feats) <= set(F.columns), set(feats) - set(F.columns)
    sc = run(F, feats, {"FULL": set(), "no_Q": Q}, ch, lambda k, fi, s, X: T.M.xgb.XGBClassifier(**dict(P, random_state=s), n_jobs=1).fit(X0[k][:, fi], y0[k]).predict_proba(X)[:, 1]); np.savez_compressed(OUT / "scores25.npz", **sc); json.dump({"features": feats}, open(OUT / "feats25.json", "w"))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"map": map_, "fit26": fit26, "fit25": fit25}[s]()
