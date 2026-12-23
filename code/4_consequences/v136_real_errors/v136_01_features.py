"""v136_01 — Amendment 44: colocalisation of cis-pQTL sets with eQTL and sQTL credible sets, and the L2G 25.12 features of those loci, rebuilt from raw tables by the published recipes (gentropy 3.0: ColocPIP, eCAVIAR, distance,
VEP, gene counts). Colocalisation of two sets with PIPs p and q: S = sum p q; h4 = 1e-5 S / (1e-5 S + 1e-8 (sum p x sum q - S)); clpp = S; every pair that shares a variant.
GATE, before any locus of the test is used: the same code on 1,500 released GWAS credible sets must give the released colocalisation rows and all released feature values. No pick is made here.
Writes results/v136_real_errors/{coloc,fm}.parquet, gate.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v136_real_errors/ (F61, F62); amendments named in its code: Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/target, Data/ot_25_12/variant, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_01_features.py --gate  (logged runtime 56 s, logs/v136/v136_01_gate.log)
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_01_features.py  (logged runtime 2 min, logs/v136/v136_01_features.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/30_v136/v136_01_features.py
End of reproduction notes.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "2_evidence_sharing/v117_v118_swap")]
from v136_00_loci import CS, OT, OUT, REPO, T, genes_pc  # noqa: E402
from v117_01_features import KINDS, features  # noqa: E402

W = 500_000; QT = ["eqtl", "sceqtl", "sqtl", "tuqtl", "scsqtl", "sctuqtl", "pqtl"]


def coloc(V):
    """All pairs of the loci in V (studyLocusId, variantId, pip) with molecular QTL credible sets that share a variant."""
    vid = pd.Index(V.variantId.unique()); L = V.assign(v=vid.get_indexer(V.variantId)).rename(columns={"studyLocusId": "left", "pip": "p"})[["left", "v", "p"]]; S1 = V.groupby("studyLocusId").pip.sum(); va = pa.array(vid); out = []
    for i, f in enumerate(CS):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "studyId", "isTransQtl", "chromosome", "position", "locus"], filter=pc.field("studyType").isin(QT))
        if not len(t):
            continue
        l = t["locus"].combine_chunks(); par = pc.list_parent_indices(l).to_numpy(); s = pc.list_flatten(l); q = np.nan_to_num(pc.fill_null(pc.struct_field(s, "posteriorProbability"), 0.0).to_numpy(zero_copy_only=False)); S2 = np.bincount(par, q, len(t)); ix = pc.index_in(pc.struct_field(s, "variantId"), va).to_numpy(zero_copy_only=False); k = np.isfinite(ix.astype(float)); del l, s
        if not k.any():
            continue
        R = pd.DataFrame({"r": par[k], "v": ix[k].astype(int), "q": q[k]}).merge(L, on="v"); R["pq"] = R.p * R.q; g = R.groupby(["left", "r"]).pq.agg(["sum", "size"]).reset_index(); m = t.select(["studyLocusId", "studyId", "isTransQtl", "chromosome", "position"]).to_pandas().iloc[g.r].reset_index(drop=True); S, a, b = g["sum"].to_numpy(), g.left.map(S1).to_numpy(), S2[g.r]
        out.append(pd.DataFrame({"studyLocusId": g.left, "right": m.studyLocusId, "study": m.studyId, "trans": m.isTransQtl.eq(True), "qchrom": m.chromosome.astype(str), "qpos": m.position, "n": g["size"], "clpp": S, "h4": np.where(S > 0, 1e-5 * S / np.maximum(1e-5 * S + 1e-8 * np.maximum(a * b - S, 0), 1e-300), 0.0)}))
        if i % 40 == 39:
            print(i + 1, "files", sum(map(len, out)), "pairs", flush=True)
    return pd.concat(out, ignore_index=True)


def annotate(C):
    s = ds.dataset(sorted(glob.glob(str(OT / "study_25.12/*.parquet"))), format="parquet").to_table(columns=["studyId", "studyType", "projectId", "geneId", "biosampleId"], filter=pc.field("studyType") != "gwas").to_pandas().drop_duplicates("studyId").set_index("studyId"); g = genes_pc().drop_duplicates("gene").set_index("gene")
    for a, b in (("kind", "studyType"), ("project", "projectId"), ("geneId", "geneId"), ("tissue", "biosampleId")):
        C[a] = C.study.map(s[b])
    C["cis"] = (C.qchrom == C.geneId.map(g.chrom).astype(str)) & ((C.qpos - C.geneId.map(g.tss)).abs() <= 1_000_000); return C


M64 = (1 << 64) - 1; P1, P2, P3, P4, P5 = 0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63, 0x27D4EB2F165667C5


def xxh64(b, seed=42):
    """xxHash64 of fewer than 32 bytes, as in Spark's HyperLogLog++ (gene ids have 15)."""
    rot = lambda x, r: ((x << r) | (x >> (64 - r))) & M64; h = (seed + P5 + len(b)) & M64; i = 0  # noqa: E731
    while i + 8 <= len(b):
        k = rot(int.from_bytes(b[i:i + 8], "little") * P2 & M64, 31) * P1 & M64; h = (rot(h ^ k, 27) * P1 + P4) & M64; i += 8
    if i + 4 <= len(b):
        h = (rot(h ^ (int.from_bytes(b[i:i + 4], "little") * P1 & M64), 23) * P2 + P3) & M64; i += 4
    for c in b[i:]:
        h = rot(h ^ (c * P5 & M64), 11) * P1 & M64
    h = (h ^ (h >> 33)) * P2 & M64; h = (h ^ (h >> 29)) * P3 & M64; return h ^ (h >> 32)


def approx_count(reg):
    """Spark approx_count_distinct at its default error (p = 9, 512 registers), small counts: linear counting on the empty registers."""
    z = 512 - len(set(reg)); return float(np.floor(512 * np.log(512 / z) + 0.5)) if len(reg) else 0.0


def shared_leads(L, V):
    """The release attaches the confidence on (lead variant, study): set B also receives it for the genes around the lead of set A when A and B are of one study and B holds A's lead.
    Returns studyLocusId, variantId (lead of any set of the study that lies in the set)."""
    st = L[["studyLocusId", "studyId"]]; ids = pa.array(sorted(set(st.studyId))); A = pd.concat([ds.dataset(f, format="parquet").to_table(columns=["studyId", "variantId"], filter=pc.field("studyId").isin(ids)).to_pandas() for f in CS]).drop_duplicates(); return V[["studyLocusId", "variantId"]].merge(st, on="studyLocusId").merge(A, on=["studyId", "variantId"])[["studyLocusId", "variantId"]].drop_duplicates()


def nonqtl(L, V, w, far=None):
    """Distance, VEP, gene counts and credible-set confidence for every gene within 500 kb of any variant of the set."""
    p = V.merge(w, on="variantId"); lead = L[["studyLocusId", "variantId"]].merge(w, on="variantId"); k = ["studyLocusId", "gene"]; tg = pd.concat([ds.dataset(f, format="parquet").to_table(columns=["id", "biotype", "tss", "genomicLocation"]).to_pandas() for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet")))]); tg["chrom"] = [x["chromosome"] if x else None for x in tg.genomicLocation]; bt = dict(zip(tg.id, tg.biotype)); F = p[k].drop_duplicates()
    if far is not None:  # genes reached only through a colocalisation (farther than 500 kb) get a row as well
        F = pd.concat([F, far.rename(columns={"geneId": "gene"})[k]]).drop_duplicates()
    cg = shared_leads(L, V).merge(w[["variantId", "gene"]], on="variantId")[k].drop_duplicates(); F = pd.concat([F, cg]).drop_duplicates(); cg = set(map(tuple, cg.to_numpy())); q_ = {c: x.sort_values("tss") for c, x in tg[(tg.biotype == "protein_coding") & tg.tss.notna()].groupby("chrom")}; near = [(i, g) for i, c, o in zip(L.studyLocusId, L.chromosome.astype(str), L.position) if c in q_ for g in q_[c].id.to_numpy()[np.searchsorted(q_[c].tss.to_numpy(float), o - W / 2):np.searchsorted(q_[c].tss.to_numpy(float), o + W / 2, side="right")]]; F = pd.concat([F, pd.DataFrame(near, columns=k)]).drop_duplicates()  # genes counted in the window without any variant annotation: rows of zeros
    F["biotype"] = F.gene.map(bt); F = F.set_index(k); lg = lambda x: np.log10(x.where(x > 0)) / np.log10(W + 1)  # log of 0 or less is missing in Spark and becomes 0  # noqa: E731
    with np.errstate(all="ignore"):
        for d, n in (("dtss", "Tss"), ("dfoot", "Footprint")):
            m = lg(p.assign(x=(W - p[d].abs() + 1) * p.pip).groupby(k).x.sum()); F["distance" + n + "Mean" if n == "Tss" else "distanceFootprintMean"] = m.clip(lower=0); F["raw" + n] = m; s = lead.assign(x=W - lead[d].abs() + 1).groupby(k).x.first(); F["distanceSentinel" + n] = lg(s)
    F["vepMaximum"] = p.groupby(k).score.max(); F["vepMean"] = p.assign(x=p.score * p.pip).groupby(k).x.mean(); F = F.reset_index(); pcg = (F.biotype == "protein_coding").to_numpy()
    for c, raw in (("distanceTssMean", "rawTss"), ("distanceFootprintMean", "rawFootprint"), ("distanceSentinelTss", None), ("distanceSentinelFootprint", None), ("vepMaximum", None), ("vepMean", None)):
        x = F[raw or c].where(pcg); mx = x.groupby(F.studyLocusId).transform("max"); n = np.where(mx.notna() & (mx != 0), x / mx, 0.0); F[c + "Neighbourhood"] = np.clip(n, 0, 1) if c.startswith("distance") else n
    tg["reg"] = [xxh64(x.encode()) >> 55 for x in tg.id]
    for nm, t in (("geneCount500kb", tg), ("proteinGeneCount500kb", tg[tg.biotype == "protein_coding"])):
        d = {c: (x.tss.to_numpy(float), x.reg.to_numpy()) for c, x in t.dropna(subset=["tss"]).sort_values("tss").groupby("chrom")}; n = {s: approx_count(d[c][1][np.searchsorted(d[c][0], q - W / 2):np.searchsorted(d[c][0], q + W / 2, side="right")]) for s, c, q in zip(L.studyLocusId, L.chromosome.astype(str), L.position)}; F[nm] = F.studyLocusId.map(n)
    cf = {"SuSiE fine-mapped credible set with in-sample LD": 1.0, "SuSiE fine-mapped credible set with out-of-sample LD": .75, "PICS fine-mapped credible set extracted from summary statistics": .5, "PICS fine-mapped credible set based on reported top hit": .25}; F["credibleSetConfidence"] = np.where([x in cg for x in zip(F.studyLocusId, F.gene)], F.studyLocusId.map(dict(zip(L.studyLocusId, L.confidence))).map(cf).fillna(0.0), 0.0);  # genes annotated at the lead variant of this or another set of the study
    return F[F.biotype == "protein_coding"].drop(columns=["rawTss", "rawFootprint", "biotype"]).fillna(0.0).rename(columns={"gene": "geneId"}).reset_index(drop=True)


def full(F, C):
    c = C[~C.trans & C.geneId.notna()]; g = c.groupby(["studyLocusId", "geneId", "kind"], as_index=False, observed=True)[["clpp", "h4"]].max()
    return pd.concat([F, *[features(F, g, g.kind.isin(v), pre) for pre, v in KINDS.items()]], axis=1)


def gate(V, w):
    G = pd.read_parquet(OUT / "gate_loci.parquet"); s = pd.concat([ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "studyId"], filter=pc.field("studyLocusId").isin(pa.array(G.studyLocusId))).to_pandas() for f in CS]); G = G.merge(s, on="studyLocusId"); v = V[V.studyLocusId.isin(set(G.studyLocusId))]; C = annotate(coloc(v)); ids = pa.array(sorted(G.studyLocusId)); rel = pd.concat([ds.dataset(f, format="parquet").to_table(columns=["leftStudyLocusId", "rightStudyLocusId", "h4", "clpp", "numberColocalisingVariants"], filter=(pc.field("rightStudyType") != "gwas") & pc.field("leftStudyLocusId").isin(ids)).to_pandas() for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/colocalisation/*.parquet")))])
    m = rel.merge(C, left_on=["leftStudyLocusId", "rightStudyLocusId"], right_on=["studyLocusId", "right"], how="outer", suffixes=("_r", ""), indicator=True); b = m[m._merge == "both"]; r = {"credible_sets": len(G), "released_pairs": len(rel), "own_pairs": len(C), "in_both": len(b), "h4_max_abs_diff": float((b.h4_r - b.h4).abs().max()), "clpp_max_abs_diff": float((b.clpp_r - b.clpp).abs().max()), "pairs_h4_side_of_0.8_differs": int(((b.h4_r >= .8) != (b.h4 >= .8)).sum())}
    F = full(nonqtl(G, v, w, C[~C.trans & C.geneId.notna()]), C); feats = T.M.published_model()[1]; R = T.M.load_fm(set(G.studyLocusId), feats); x = R.merge(F, on=["studyLocusId", "geneId"], how="outer", suffixes=("_r", ""), indicator=True); r["feature_rows"] = x._merge.value_counts().to_dict(); y = x[x._merge == "both"]; r["features"] = {f: {"differ_gt_1e-5": int(((y[f + "_r"] - y[f]).abs() > 1e-5).sum()), "max": float((y[f + "_r"] - y[f]).abs().max())} for f in feats}; print(json.dumps(r, indent=1), flush=True); return r


def main():
    V = pd.read_parquet(OUT / "var.parquet"); w = pd.read_parquet(OUT / "vtc.parquet"); r = gate(V, w); json.dump(r, open(OUT / "gate.json", "w"), indent=1)
    if "--gate" in sys.argv:
        return
    L = pd.read_parquet(OUT / "loci.parquet"); v = V[V.studyLocusId.isin(set(L.studyLocusId))]; C = annotate(coloc(v)); C = C[C.geneId.notna()]; C.to_parquet(OUT / "coloc.parquet", index=False); F = full(nonqtl(L, v, w, C[~C.trans]), C); F.to_parquet(OUT / "fm.parquet", index=False); print("pairs", len(C), "feature rows", len(F), "loci", F.studyLocusId.nunique())


if __name__ == "__main__":
    main()
