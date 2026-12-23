"""v172_01 — cS2G at every GWAS locus with a GTEx call: does a label built from the call overstate GTEx evidence there?
F63 and F87 scored cS2G only where GTEx names exactly one gene (914 loci, 258 genes): +2.6 [-0.4, 6.0] by accuracy, +2.0 [0.2, 4.2] by rank. L2G was later also scored where calls name several genes (F92);
cS2G was not. This stage completes it: the loci of the F63 panel where GTEx names several genes are added, and all loci are taken together.
Design, fixed before any pick of cS2G was compared with a label at the added loci:
  label A  the gene with the highest h4 among the genes GTEx calls (h4 >= 0.8, QTL lead within 1 Mb of the TSS, candidate gene, union over tissues); ties go to the gene with more colocalising GTEx credible sets, then to
           the nearer gene (rule of v169). Where GTEx names one gene this is the label of F63.
  label B  the little-shared label stored for the locus.
  gain     cS2G with minus without its GTEx strategy (published weights, silence filled by the nearest gene body), top-1 accuracy (v139_02) and reciprocal rank x 100 (v163_01); overstatement O = A - B; each labelled gene
           counts once; blocks of 1 Mb joined over labelled and called genes, rebuilt over all loci (v169_01); 10,000 draws.
  PRIMARY  all loci together, both measures, both reported whatever they show: 'overstatement at GWAS loci' if the interval is above 0 (v139_02.word).
  SECONDARY  the added loci alone; silence earning nothing; without the 5, 10, 20 genes that favour it most; label types; coincidental labels; every called gene credited equally.
  Forecast from F63/F87: half-width about 2.6 by accuracy and 1.6 by rank for 401 genes; ratio of the earlier estimate to it 1.0 and 1.2, so 'undecided' was the likelier word. Run because the sentence on cS2G in the paper
  rests on 58% of the loci it could use.
Steps: labels | analysis. Writes results/v172_cs2g_all_loci/{labels.parquet,counts.json,analysis.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v172_cs2g_all_loci/ (F98).
  Inputs: results/v139_gwas_same_loci/{loci,cand}.parquet, picks.npz; results/v163_gwas_rank/cs2g_scores.npz; Open Targets 25.12 colocalisation and credible sets.
  Run: .venv/bin/python -P code/4_consequences/v172_cs2g_all_loci/v172_01_cs2g.py labels analysis (memory cap 5 GB).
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
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v172_cs2g_all_loci"; sys.path[:0] = [str(REPO / "code/4_consequences/v139_gwas_same_loci"), str(REPO / "code/4_consequences/v163_gwas_rank")]
import v139_00_build as B0  # noqa: E402  (its path list gives the core modules)
import v139_02_analysis as M  # noqa: E402
from v163_01_rank import Ranks  # noqa: E402


def labels():
    from v100_10_b1_benchmarks import genes_pc
    from v101_01_coverage import OT, OTL, pds
    from v102_lib import gene_clusters
    L = pd.read_parquet(M.O / "loci.parquet"); L = L[L.n_gtex >= 1].reset_index(drop=True); K = pd.read_parquet(M.O / "cand.parquet"); g = genes_pc().drop_duplicates("gene").set_index("gene"); ids = pa.array(sorted(L.id))
    m = pa.concat_tables([ds.dataset(f, format="parquet").to_table(columns=["leftStudyLocusId", "rightStudyLocusId", "h4"], filter=(pc.field("h4") >= 0.8) & (pc.field("rightStudyType") == "eqtl") & pc.field("leftStudyLocusId").isin(ids)) for f in sorted(glob.glob(str(OTL / "colocalisation/*.parquet")))])
    q = ds.dataset(sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "studyId", "chromosome", "position"], filter=pc.field("studyLocusId").isin(pc.unique(m["rightStudyLocusId"]))).to_pandas()
    st = pds(OT / "study_25.12", ["studyId", "geneId", "projectId", "studyType"]).query("studyType != 'gwas'").drop_duplicates("studyId").set_index("studyId"); q["gene"], q["proj"] = q.studyId.map(st.geneId), q.studyId.map(st.projectId); q = q[(q.proj == "GTEx") & q.gene.isin(g.index)]
    q = q[(q.chromosome.astype(str) == q.gene.map(g.chrom).astype(str)) & ((q.position - q.gene.map(g.tss)).abs() <= 1_000_000)]; m = m.to_pandas().merge(q[["studyLocusId", "gene"]].rename(columns={"studyLocusId": "rightStudyLocusId"}), on="rightStudyLocusId").merge(K[["id", "gene", "rank"]].rename(columns={"id": "leftStudyLocusId"}), on=["leftStudyLocusId", "gene"])
    S = m.groupby(["leftStudyLocusId", "gene"]).agg(h4=("h4", "max"), n=("rightStudyLocusId", "nunique"), rank=("rank", "first")).reset_index().rename(columns={"leftStudyLocusId": "id"}); S["h"] = S.h4.round(6); S = S.sort_values(["id", "h", "n", "rank"], ascending=[True, False, False, True])
    L["called"] = L.id.map(S.groupby("id").gene.agg(list)); L["callA"] = L.id.map(S.drop_duplicates("id").set_index("id").gene); c = S.groupby("id").size(); C = {"called genes recounted equal to the stored number, share of loci": float((L.id.map(c) == L.n_gtex).mean()), "single calls equal to the stored call": bool((L.callA == L.call_gtex)[L.n_gtex == 1].all())}
    s = L.assign(i=range(len(L)), p=L.pos.astype(int)).sort_values(["chromosome", "p"]); b = (s.chromosome != s.chromosome.shift()) | (s.p - s.p.shift() >= 1_000_000); L.loc[s.i.to_numpy(), "bp"] = b.cumsum().to_numpy(); L["block"] = gene_clusters([[f"b{int(x)}", y, z] for x, y, z in zip(L.bp, L.gene, L.callA)])
    u = lambda k: {"loci": int(k.sum()), "genes": int(L.gene[k].nunique()), "blocks": int(L.block[k].nunique())}  # noqa: E731
    C |= {"all": u(L.n_gtex >= 1), "one called gene (F63)": u(L.n_gtex == 1), "several called genes (added)": u(L.n_gtex > 1)}; t = S.groupby("id").h.agg(lambda x: int((x == x.max()).sum())); C["loci with a tie for the highest h4"] = int((t > 1).sum())
    OUT.mkdir(exist_ok=True); L[["id", "gene", "type", "share", "n_gtex", "called", "callA", "nearest", "block"]].to_parquet(OUT / "labels.parquet", index=False); json.dump(C, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(C, indent=1))


def cells(D, T, fill=True, coin=True):
    """O, A and B for one measure. D: v139 Data or v163 Ranks; T: labels aligned to D.L."""
    y, q, bl = D.L.gene.to_numpy(str), T.callA.fillna("").to_numpy(str), T.block.fillna(-1).to_numpy(); has = T.callA.notna().to_numpy(); n = T.n_gtex.fillna(0).to_numpy(); A_, B_ = D.gains("cS2G", q, fill), D.gains("cS2G", y, fill); o = {}; rng = np.random.default_rng(M.SEED + 1)
    W = A_ - np.mean([D.gains("cS2G", D.other(rng, y), fill) for _ in range(20)], axis=0); V = {"A": A_, "B": B_, "O": A_ - B_, "O_wrong": W}
    for nm, k in (("all", has), ("one called gene", has & (n == 1)), ("several called genes", has & (n > 1))):
        r, dr, c = M.interval(V, k, y, bl); o[nm] = r | c | {"word": M.word(r["O"]["ci"])}
        if coin and nm == "all":
            t = (dr["O"] - .25 * dr["O_wrong"]) / .75; o[nm]["if a quarter of the little-shared labels are coincidental"] = {"est": (r["O"]["est"] - .25 * r["O_wrong"]["est"]) / .75, "ci": [float(v) for v in np.percentile(t, [2.5, 97.5])]}
    x = pd.DataFrame({"g": y[has], "o": (A_ - B_).mean(0)[has]}).groupby("g").o.mean().sort_values(); o["genes"] = {"raise it": int((x > .005).sum()), "lower it": int((x < -.005).sum())}
    for m in (5, 10, 20):
        r, _, c = M.interval({"O": A_ - B_}, has & ~np.isin(y, x.index[::-1][:m]), y, bl); o[f"without the {m} genes that favour it most"] = r["O"] | c
    ty = D.L.type.to_numpy(); o["type"] = {v: (lambda r: r[0]["O"] | r[2])(M.interval({"O": A_ - B_}, has & (ty == v), y, bl)) for v in ("metabolite", "mendelian", "crispri", "burden")}
    E = np.zeros_like(A_)  # every called gene credited equally
    mx = int(T.called.dropna().str.len().max())
    for j in range(mx):
        qj = np.array([c[j] if isinstance(c, (list, np.ndarray)) and len(c) > j else "" for c in T.called]); ln = np.array([len(c) if isinstance(c, (list, np.ndarray)) else 1 for c in T.called]); E += D.gains("cS2G", qj, fill) * (qj != "") / ln
    r, _, c = M.interval({"A": E, "O": E - B_}, has, y, bl); o["every called gene credited equally"] = r | c; return o


def analysis():
    T0 = pd.read_parquet(OUT / "labels.parquet").set_index("id"); R = {}; f = lambda v: f"{v['est']:+.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]"  # noqa: E731
    for ms, D in (("top-1 accuracy", M.Data()), ("reciprocal rank x 100", Ranks())):
        T = T0.reindex(D.L.id).reset_index(); R[ms] = cells(D, T)
        if ms.startswith("top"):
            R["top-1 accuracy, silence earns nothing"] = cells(D, T, fill=False, coin=False)
    g = {"top-1 accuracy": ("v139_gwas_same_loci/analysis.json", "registered"), "reciprocal rank x 100": ("v163_gwas_rank/analysis.json", "all")}; R["gate: single-call loci reproduce F63 and F87"] = {k: abs(R[k]["one called gene"]["O"]["est"] - json.load(open(REPO / "results" / p))["cells"]["cS2G, GTEx"][a]["O"]["est"]) < 1e-9 for k, (p, a) in g.items()}
    json.dump(R, open(OUT / "analysis.json", "w"), indent=1); print("gate", R["gate: single-call loci reproduce F63 and F87"])
    for ms in ("top-1 accuracy", "top-1 accuracy, silence earns nothing", "reciprocal rank x 100"):
        c = R[ms]; print("==", ms)
        for k in ("all", "one called gene", "several called genes"):
            print("  ", k, c[k]["loci"], c[k]["genes"], "A", f(c[k]["A"]), "B", f(c[k]["B"]), "O", f(c[k]["O"]), "|", c[k]["word"])
        print("   genes", c["genes"], *[(m, f(c[f"without the {m} genes that favour it most"])) for m in (5, 10, 20)]); print("   types", {k: f(v) for k, v in c["type"].items()}, "| all called genes", f(c["every called gene credited equally"]["O"]), "| quarter coincidental", f(c["all"]["if a quarter of the little-shared labels are coincidental"]) if "if a quarter of the little-shared labels are coincidental" in c["all"] else "")
    print("finished")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"labels": labels, "analysis": analysis}[s]()
