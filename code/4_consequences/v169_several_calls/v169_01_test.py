"""v169_01 — the overstatement of L2G at GWAS loci where QTL calls name SEVERAL genes. No earlier stage scored these loci: F63, F87, v164 and v168 kept only loci with exactly one called gene.
Design, fixed before any pick was compared with a label or a call at these loci:
  loci     E = panel of F63 (v139 loci.parquet) with two or more called genes; N = loci of the studies new since 25.12 (v164 calls.parquet) with two or more called genes.
  label A  the gene with the highest h4 among the called genes (rule of every call of the project: h4 >= 0.8, QTL lead within 1 Mb of the TSS, candidate gene, pQTLs of UKB-PPP only), calls of 25.12
           for E and of 26.12 for N; ties go to the gene with more colocalising QTL credible sets, then to the nearer gene. This is how a benchmark labels such loci with its strongest call.
  label B  the little-shared label already stored for the locus.
  credit, gain, overstatement O = A - B, weights, blocks, intervals: v139_02 and v163_01 (each labelled gene counts once; blocks rebuilt over E and N; 10,000 draws of blocks and of 20 fits).
  PRIMARY  L2G 25.12 (the version the paper evaluates), all QTL features, E and N together. Two measures, both reported whatever they show: top-1 accuracy, reciprocal rank x 100. 'Confirmed' for a
           measure = interval of O above 0. For E the stored fits of F45/F63 are used (25.12 features); for N the 25.12 model reads 26.12 features, as in v168.
  KEY SECONDARY (1) the same with L2G 26.12; (2) O of 25.12 minus O of 26.12 on the same loci, both versions reading the same 26.12 features (paired draws); (3) genes that were in no single-call test;
           (4) O without the 5, 10 and 20 genes that favour it most; genes that raise or lower it; (5) loci without a pQTL call; (6) E and N apart; (7) without CRISPRi labels; (8) coincidental labels.
  SENSITIVITY  label A replaced by the mean credit of all called genes (no choice among them).
  DESCRIPTIVE  L2G 25.12 over every locus with a call (F63, v164 and these), each gene once.
As before the sign is partly built in, because evidence moves picks towards the gene it names; the size and the gain by the little-shared label are not.
Steps: build | fit26 (.venv_xgb341) | fit25 (.venv) | analysis (.venv). Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v169_several_calls/.
  Inputs: results/{v139_gwas_same_loci,v129_true_value,v164_new_loci,v168_why_differ}; Data/ot_25_12/colocalisation; Data/ot_26_12; Data/ot_l2g_model_25_12; Data/ot_l2g_model_26_12; credible sets of 25.12.
  Run: code/4_consequences/v169_several_calls/run_build.sh build fit26 fit25 analysis (each below 5 GB, 4 threads).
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

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v169_several_calls"; sys.path[:0] = [str(REPO / "code/4_consequences/v168_why_differ")]
import v168_01_grid as G  # noqa: E402  (its path list gives the other stages)

O139, N164 = G.O139, G.N164


def strongest(L, new):
    """Called genes of each locus with their highest h4 and number of colocalising sets; the label A."""
    import v164_01_build as W
    from v100_10_b1_benchmarks import genes_pc
    from v101_01_coverage import OT, OTL, pds
    left, right = ("leftLocusId", "rightLocusId") if new else ("leftStudyLocusId", "rightStudyLocusId"); fs = sorted(glob.glob(str((REPO / "Data/ot_26_12" if new else OTL) / "colocalisation/*.parquet"))); ids = pa.array(sorted(L.id)); g = genes_pc().drop_duplicates("gene").set_index("gene")
    m = pa.concat_tables([ds.dataset(f).to_table(columns=[left, right, "rightStudyType", "h4"], filter=(pc.field("rightStudyType") != "gwas") & pc.field(left).isin(ids) & (pc.field("h4") >= 0.8)) for f in fs]).to_pandas().rename(columns={left: "id", right: "q"})
    if new:
        s = W.qtl_sets(pc.field("id").isin(pa.array(sorted(m.q.unique()), pa.large_string()))); v = s.leadVariantId.str.split("_", n=2, expand=True); s = pd.DataFrame({"q": s.id, "gene": s.geneId, "chrom": v[0], "pos": v[1].astype(int), "proj": s.projectId})
    else:
        s = ds.dataset(sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet")))).to_table(columns=["studyLocusId", "studyId", "chromosome", "position"], filter=pc.field("studyLocusId").isin(pa.array(sorted(m.q.unique())))).to_pandas(); st = pds(OT / "study_25.12", ["studyId", "geneId", "projectId", "studyType"]).query("studyType != 'gwas'").drop_duplicates("studyId").set_index("studyId")
        s = pd.DataFrame({"q": s.studyLocusId, "gene": s.studyId.map(st.geneId), "chrom": s.chromosome.astype(str), "pos": s.position, "proj": s.studyId.map(st.projectId)}); m = m[m.rightStudyType.isin(["eqtl", "sceqtl", "sqtl", "tuqtl", "pqtl"])]
    s = s[s.gene.isin(g.index)]; s = s[(s.chrom == s.gene.map(g.chrom).astype(str)) & ((s.pos - s.gene.map(g.tss)).abs() <= 1_000_000)].drop_duplicates(["q", "gene"])
    m = m.merge(s, on="q").merge(L[["id", "cand"]].explode("cand").rename(columns={"cand": "gene"}), on=["id", "gene"]); m = m[(m.rightStudyType != "pqtl") | (m.proj == "UKB_PPP_EUR")]; return m.groupby(["id", "gene"]).agg(h4=("h4", "max"), n=("q", "nunique")).reset_index()


def build():
    from v102_lib import gene_clusters
    from v101_01_coverage import OT, pds
    o = pd.read_parquet(O139 / "loci.parquet"); o = o[o.n_any > 1].assign(set="E", pubmedId="", ukb=False); n = pd.read_parquet(N164 / "calls.parquet"); n = n[n.n_any > 1].assign(set="N"); kn = pd.read_parquet(N164 / "cand.parquet"); ko = pd.read_parquet(O139 / "cand.parquet"); n["cand"] = n.id.map(kn.groupby("id").gene.agg(list)); C = {}
    S = pd.concat([strongest(o, False), strongest(n, True)]); d = pd.concat([ko[["id", "gene", "rank"]], kn[["id", "gene", "rank"]]]).drop_duplicates(["id", "gene"]); S = S.merge(d, on=["id", "gene"]); S["h"] = S.h4.round(6); S = S.sort_values(["id", "h", "n", "rank"], ascending=[True, False, False, True])
    L = pd.concat([o, n], ignore_index=True); cnt = S.groupby("id").size(); C["called genes recounted equal to the stored number, share of loci"] = round(float((L.id.map(cnt) == L.n_any).mean()), 4); t = S.drop_duplicates("id").set_index("id").gene; L["callA"] = L.id.map(t); L["called"] = L.id.map(S.groupby("id").gene.agg(list)); tie = S.groupby("id").h.agg(lambda x: (x == x.max()).sum()); C["loci with a tie for the highest h4"] = int((tie > 1).sum())
    L = L[L.callA.notna()].reset_index(drop=True); s = L.assign(i=range(len(L)), p=L.pos.astype(int)).sort_values(["chromosome", "p"]); b = (s.chromosome != s.chromosome.shift()) | (s.p - s.p.shift() >= 1_000_000); L.loc[s.i.to_numpy(), "bp"] = b.cumsum().to_numpy(); L["block"] = gene_clusters([[f"b{int(x)}", y, z] for x, y, z in zip(L.bp, L.gene, L.callA)])
    key = lambda x: x.astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True)  # noqa: E731
    e = L[L.set == "E"]; m = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "variantId", "finemappingMethod"], pc.field("studyLocusId").isin(sorted(e.id))); m["mk"] = key(m.finemappingMethod); q = ds.dataset(str(REPO / "Data/ot_26_12/credible_set/00000000.parquet")).to_table(columns=["id", "studyId", "leadVariantId", "fineMappingMethod"], filter=pc.field("studyId").isin(pa.array(sorted(set(m.studyId)), pa.large_string()))).to_pandas().rename(columns={"id": "id26", "leadVariantId": "variantId"}); q["mk"] = key(q.fineMappingMethod); q = q[~q.duplicated(["studyId", "variantId", "mk"], keep=False)]
    x = m.merge(q, on=["studyId", "variantId", "mk"]).set_index("studyLocusId").id26; L["id26"] = np.where(L.set == "E", L.id.map(x), L.id); used = set(pd.read_parquet(O139 / "loci.parquet").query("call_any.notna()").gene) | set(pd.read_parquet(N164 / "calls.parquet").query("call_any.notna()").gene); L["new_gene"] = ~L.gene.isin(used)
    L[["id", "id26", "set", "studyId", "chromosome", "pos", "susie", "trait_name", "gene", "type", "share", "n_any", "n_pqtl", "called", "callA", "nearest", "block", "new_gene", "ukb"]].to_parquet(OUT / "loci.parquet", index=False)
    u = lambda k: {"loci": int(k.sum()), "genes": int(L.gene[k].nunique()), "blocks": int(L.block[k].nunique())}  # noqa: E731
    C |= {"all": u(L.gene.notna()), "E": u(L.set == "E"), "N": u(L.set == "N"), "genes in no single-call test": u(L.new_gene), "carried to 26.12": u(L.id26.notna()), "without a pQTL call": u(L.n_pqtl == 0)}
    f = {"top-1 accuracy": ("v139_gwas_same_loci/analysis.json", "registered"), "reciprocal rank x 100": ("v163_gwas_rank/analysis.json", "all")}; C["forecast"] = {}
    for ms, (p, a) in f.items():
        r = json.load(open(REPO / "results" / p))["cells"]["L2G, all QTL"][a]; h = (r["O"]["ci"][1] - r["O"]["ci"][0]) / 2; C["forecast"][ms] = {"earlier estimate (F63/F87)": round(r["O"]["est"], 2), "expected half-width": round(h * (r["genes"] / C["all"]["genes"]) ** .5, 2), "ratio": round(r["O"]["est"] / (h * (r["genes"] / C["all"]["genes"]) ** .5), 2)}
    json.dump(C, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(C, indent=1))


def rows():
    L = pd.read_parquet(OUT / "loci.parquet"); L = L[L.id26.notna()]; K = pd.concat([pd.read_parquet(O139 / "cand.parquet")[["id", "gene", "rank"]], pd.read_parquet(N164 / "cand.parquet")[["id", "gene", "rank"]]]).drop_duplicates(["id", "gene"]); return K.merge(L[["id", "id26", "chromosome", "set"]], on="id").reset_index(drop=True)


if __name__ == "__main__":
    for s in sys.argv[1:]:
        if s == "build":
            build()
        else:
            G.OUT, G.rows = OUT, rows; getattr(G, s)()
