"""v139_00 — Amendment 47: GWAS loci with a little-shared label (v129 panel, strict rule) and what each QTL source names there; picks of cS2G and L2G 25.12 with and without one evidence family. Prints counts only: no pick is compared with a label or a call.
Loci: design rule of v129_02 (coincidental share of the trait at most 25% by the upper estimate, CRISPRi 0; one gene per set and trait), studies of a protein's own level left out, one row per credible set (sets whose traits name different genes dropped).
Calls: rule of every QTL label of the project (h4 >= 0.8, QTL lead within 1 Mb of the TSS, candidate gene, union over tissues and studies). Sources: gtex, eother (bulk eQTL of other cohorts), eqtl (all eQTL incl. single-cell), sqtl, pqtl (UKB-PPP), any (eqtl, sqtl and pqtl together).
Picks: L2G from the stored v129 fits (20 seeds; FULL, no_E, no_S, no_P, no_Q); cS2G with and without its GTEx strategy, parser of v136_02. Ties go to the gene nearest to the lead. cS2G silent = -1 here.
Writes results/v139_gwas_same_loci/{loci,cand}.parquet, picks.npz, counts.json. Run with python -P. Steps: loci | cs2g | picks | counts.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v139_gwas_same_loci/ (F63); amendments named in its code: Amendment 47.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v114_l2g_matrix, v122_second_method, v124_crispr_labels, v125_qtl_new_labels, v126_headline, v129_true_value, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v139_gwas_same_loci/v139_00_build.py loci  (logged runtime 32 s, logs/v139/v139_00_loci.log)
  Run: .venv/bin/python code/4_consequences/v139_gwas_same_loci/v139_00_build.py cs2g  (logged runtime 30 s, logs/v139/v139_00_cs2g.log)
  Run: .venv/bin/python code/4_consequences/v139_gwas_same_loci/v139_00_build.py picks  (logged runtime 16 s, logs/v139/v139_00_picks.log)
  Run: .venv/bin/python code/4_consequences/v139_gwas_same_loci/v139_00_build.py counts  (logged runtime 1 s, logs/v139/v139_00_counts.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v139/v139_00_build.py
End of reproduction notes.
"""
import glob
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v139_gwas_same_loci"; sys.path[:0] = [str(REPO / "code" / d) for d in ("2_evidence_sharing/v126_headline", "2_evidence_sharing/v122_second_method", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v100_v104_corrected_pipeline")]
ORDER, SRC = ["metabolite", "mendelian", "crispri", "burden"], ["gtex", "eother", "eqtl", "sqtl", "pqtl", "any"]; PROT = re.compile(r"protein level|protein quantitative|^level of .* in blood|\(X\d+\.\d+\)", re.I)
ARM = {"gtex": ("no_E", "cS2G"), "eother": ("no_E",), "eqtl": ("no_E",), "sqtl": ("no_S",), "pqtl": ("no_P",), "any": ("no_Q",)}


def calls(L):
    from v100_10_b1_benchmarks import genes_pc
    from v101_01_coverage import OT, OTL, pds
    ids, want = pa.array(sorted(L.id)), ["eqtl", "sceqtl", "sqtl", "tuqtl", "pqtl"]; parts = []
    for f in sorted(glob.glob(str(OTL / "colocalisation/*.parquet"))):
        parts.append(ds.dataset(f, format="parquet").to_table(columns=["leftStudyLocusId", "rightStudyLocusId", "rightStudyType", "h4"], filter=(pc.field("h4") >= 0.8) & pc.field("rightStudyType").isin(want) & pc.field("leftStudyLocusId").isin(ids)))
    m = pa.concat_tables(parts); q = ds.dataset(sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "studyId", "chromosome", "position"], filter=pc.field("studyLocusId").isin(pc.unique(m["rightStudyLocusId"]))).to_pandas()
    st = pds(OT / "study_25.12", ["studyId", "geneId", "projectId", "studyType"]).query("studyType != 'gwas'").drop_duplicates("studyId").set_index("studyId"); g = genes_pc().drop_duplicates("gene").set_index("gene"); q["gene"], q["proj"] = q.studyId.map(st.geneId), q.studyId.map(st.projectId)
    q = q[q.gene.isin(g.index)]; q = q[(q.chromosome.astype(str) == q.gene.map(g.chrom).astype(str)) & ((q.position - q.gene.map(g.tss)).abs() <= 1_000_000)]; m = m.to_pandas().merge(q[["studyLocusId", "gene", "proj"]].rename(columns={"studyLocusId": "rightStudyLocusId"}), on="rightStudyLocusId")
    c = L[["id", "cand"]].explode("cand").rename(columns={"id": "leftStudyLocusId", "cand": "gene"}); m = m.merge(c, on=["leftStudyLocusId", "gene"]); t = m.rightStudyType; e = t.isin(["eqtl", "sceqtl"]); s = t.isin(["sqtl", "tuqtl"]); p = (t == "pqtl") & (m.proj == "UKB_PPP_EUR")
    K = {"gtex": (t == "eqtl") & (m.proj == "GTEx"), "eother": (t == "eqtl") & (m.proj != "GTEx"), "eqtl": e, "sqtl": s, "pqtl": p, "any": e | s | p}; return {k: m[v].groupby("leftStudyLocusId").gene.agg(lambda x: sorted(set(x))) for k, v in K.items()}


def loci():
    from v100_10_b1_benchmarks import genes_pc
    P = pd.read_parquet(REPO / "results/v129_true_value/panel.parquet"); P["share"] = np.where(P.type == "crispri", 0.0, np.minimum(P.trait_chance.astype(float) / P.trait_labels.astype(float), 1)); n = {"panel": len(P)}; P = P[P.share <= 0.25]; P = P[P.groupby(["id", "trait"]).gene.transform("nunique") == 1]; n["strict rule"] = len(P)
    prot = [bool(PROT.search(str(a)) or PROT.search(str(b))) for a, b in zip(P.traitFromSource, P.trait_name)]; n["protein level studies dropped"] = int(sum(prot)); P = P[~np.array(prot)]; k = P.groupby("id").gene.transform("nunique") == 1; n["sets naming two genes over traits dropped"] = int(P[~k].id.nunique()); P = P[k].copy(); P["o"] = P.type.map(ORDER.index)
    types = P.groupby("id").type.agg(lambda x: "+".join(sorted(set(x)))); L = P.sort_values(["id", "o", "share"]).drop_duplicates("id")[["id", "studyId", "chromosome", "pos", "susie", "trait", "trait_name", "gene", "type", "share", "coding", "cand"]].reset_index(drop=True); L["types"] = L.id.map(types); L["cand"] = L.cand.map(lambda x: sorted(set(x))); L["share_max"] = L.id.map(P.groupby("id").share.max()); n["credible sets"] = len(L)
    C = calls(L)
    for s in SRC:
        L[f"n_{s}"] = L.id.map(C[s].str.len()).fillna(0).astype(int); L[f"call_{s}"] = L.id.map(C[s][C[s].str.len() == 1].str[0])
    g = genes_pc().drop_duplicates("gene").set_index("gene"); K = L[["id", "pos", "cand"]].explode("cand").rename(columns={"cand": "gene"}); a, b, t = (K.gene.map(g[c]).to_numpy(float) for c in ("start", "end", "tss")); x = K.pos.to_numpy(float); K["dbody"] = np.where((a <= x) & (x <= b), 0, np.minimum(abs(a - x), abs(b - x))); K["dtss"] = abs(t - x); K = K.sort_values(["id", "dbody", "dtss", "gene"]); K["rank"] = K.groupby("id").cumcount(); K = K.drop(columns="pos").sort_values(["id", "gene"], ignore_index=True)
    L["nearest"] = L.id.map(K[K["rank"] == 0].set_index("id").gene)
    # blocks: leads closer than 1 Mb (chained), joined when they share a labelled or called gene
    from v102_lib import gene_clusters
    o = L.assign(i=range(len(L))).sort_values(["chromosome", "pos"]); new = (o.chromosome != o.chromosome.shift()) | (o.pos - o.pos.shift() >= 1_000_000); L.loc[o.i.to_numpy(), "bp"] = new.cumsum().to_numpy(); L["block"] = gene_clusters([[f"b{b}", r, *[v for v in c if isinstance(v, str)]] for b, r, c in zip(L.bp.astype(int), L.gene, L[[f"call_{s}" for s in SRC]].to_numpy())]); L = L.drop(columns="bp")
    # loci used before in a comparison of two labels at the same locus
    U = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet", columns=["studyLocusId", "call_burden", "call_crispri", "call_coding_ind"]); q = pd.read_parquet(REPO / "results/v114_l2g_matrix/qtl_calls_UKB.parquet", columns=["studyLocusId", "call_pqtl_coloc"]).drop_duplicates("studyLocusId").set_index("studyLocusId").call_pqtl_coloc; one = lambda s: s.map(lambda v: v is not None and not isinstance(v, float) and len(v) == 1)  # noqa: E731
    f2 = set(U.studyLocusId[(one(U.call_burden) | one(U.call_crispri) | one(U.call_coding_ind)) & one(U.studyLocusId.map(q))]); R = pd.read_parquet(REPO / "results/v126_headline/rows.parquet", columns=["studyLocusId", "label", "use"]); R = R[R.use]; f46 = set(R.studyLocusId[R.label.isin(["pqtl_coloc", "eqtl_coloc", "sqtl_coloc"])]) & set(R.studyLocusId[R.label.isin(["burden", "crispri", "metabolite"])])
    w = pd.read_parquet(REPO / "results/v132_training_cost/rows.parquet", columns=["studyLocusId", "type", "q_e", "q_s", "q_p"]); w = w[w.type.isin(["BURDEN", "CRISPRI", "METAB", "MENDEL"])]; L["used_F2"], L["used_F46"], L["used_F59"] = L.id.isin(f2), L.id.isin(f46), L.id.isin(set(w.studyLocusId[w[["q_e", "q_s", "q_p"]].notna().any(axis=1)]))
    L.to_parquet(OUT / "loci.parquet", index=False); K.to_parquet(OUT / "cand.parquet", index=False); json.dump(n, open(OUT / "selection.json", "w"), indent=1); print(n, flush=True)


class Cand:
    def __init__(self):
        self.K = pd.read_parquet(OUT / "cand.parquet"); self.sl, self.code = np.unique(self.K.id.to_numpy(str), return_inverse=True); self.rank = self.K["rank"].to_numpy(); self.ix = pd.Series(np.arange(len(self.K)), index=pd.MultiIndex.from_arrays([self.K.id, self.K.gene])); self.gene = self.K.gene.to_numpy(str)

    def row(self, s, g):
        return self.ix.reindex(pd.MultiIndex.from_arrays([s, g])).fillna(-1).astype(int).to_numpy()

    def one(self, score):
        """Row with the highest score per locus, ties (relative 1e-12) to the nearest gene; -1 if no finite score."""
        mx = np.full(len(self.sl), -np.inf); np.maximum.at(mx, self.code, score); m = mx[self.code]; h = np.nonzero(np.isfinite(score) & (score >= m - 1e-12 * np.abs(np.where(np.isfinite(m), m, 0))))[0]; h = h[np.lexsort((self.rank[h], self.code[h]))]; c = self.code[h]; f = np.r_[True, c[1:] != c[:-1]]; o = np.full(len(self.sl), -1, np.int32); o[c[f]] = h[f]; return o, np.bincount(c, minlength=len(self.sl)) > 1


def cs2g():
    from pyliftover import LiftOver
    from v100_10_b1_benchmarks import genes_pc
    from v102_01_build import CS2G, cs2g_idpos
    from v122_lib import K, W
    from v126_00_universe import variants
    C = Cand(); V = variants(set(C.sl)).to_pandas(); lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); m = {}
    for v in V.variantId.unique():
        c, p = v.split("_")[:2]; r = lo.convert_coordinate(f"chr{c}", int(p)) if p.isdigit() else None; m[v] = int(r[0][1]) if r else -1
    V = V.assign(pos=V.variantId.map(m), chrom=V.variantId.str.split("_").str[0]); n0 = len(V); V = V[V.pos > 0].reset_index(drop=True); V["vid"] = np.arange(len(V)); need = {c: set(g.pos) for c, g in V.groupby("chrom")}; ids = cs2g_idpos(need); sym = genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); P = []; print("variant rows", n0, "lifted", len(V), flush=True); w = np.array(W, float); g_ = K.index("GTeX_Finemapped")
    for c in map(str, range(1, 23)):
        want = need.get(c, set()); R = []; last = None; g = -1
        with gzip.open(CS2G / f"cS2G.{c}.SGscore.gz", "rt") as fh:
            fh.readline()
            for line in fh:
                s, rest = line.split("\t", 1)
                if s != last:
                    g += 1; last = s; q = s.split(":")[1].split("_")[0] if ":" in s else None; p = (int(q) if q.isdigit() else -1) if q is not None else ids.get(s, -1); use = p in want
                if use:
                    gene, _, info = rest.rstrip("\n").split("\t"); d = dict(a.split("=") for a in info.strip("|").split("|")); x = np.array([float(d.get(k, 0)) for k in K]) * w; R.append((g, p, gene, x.sum() - x[g_], x[g_]))
        x = V[V.chrom == c].merge(pd.DataFrame(R, columns=["snp", "pos", "symbol", "rest", "gtex"]), on="pos"); x["snp"] = c + ":" + x.snp.astype(str); P.append(x)
    X = pd.concat(P, ignore_index=True); key = pd.factorize(X.vid.astype(str) + "|" + X.snp)[0]; r = C.row(X.studyLocusId, X.symbol.map(sym).fillna("?")); o = {}
    for nm, v in (("FULL", (X.rest + X.gtex).to_numpy()), ("noGTEX", X.rest.to_numpy())):
        t = np.bincount(key, v); s = X.pip.to_numpy() * np.round(v / np.maximum(t[key], 1), 3); k = r >= 0; z = np.bincount(r[k], s[k], len(C.K)); o[f"cS2G|{nm}"], _ = C.one(np.where(z > 1e-12, z, -np.inf))
    v = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "cs2g_top", "labelled"]).drop_duplicates("studyLocusId"); v = v[v.labelled & v.studyLocusId.isin(set(C.sl))]; f = dict(zip(C.sl, o["cS2G|FULL"])); same = [(f[s] < 0 and len(t) == 0) or (f[s] >= 0 and C.gene[f[s]] in set(t)) for s, t in zip(v.studyLocusId, v.cs2g_top)]; print("gate, published cS2G pick of v112:", sum(same), "of", len(same)); assert all(same); np.savez_compressed(OUT / "picks_cs2g.npz", sl=C.sl, **o)


def picks():
    C = Cand(); z = np.load(REPO / "results/v129_true_value/scores.npz"); r = C.row(z["sl"][z["code"]], z["gene"]); k = r >= 0; o = {}; tie = {}
    for i, a in enumerate(z["arms"]):
        for j, s in enumerate(z["seeds"]):
            x = np.full(len(C.K), -np.inf); x[r[k]] = z["scores"][i, j][k]; o[f"L2G|{a}|{s}"], t = C.one(x); tie.setdefault(str(a), []).append(float(t.mean()))
    miss = int((o["L2G|FULL|101"] < 0).sum()); print("loci", len(C.sl), "without L2G score", miss, "tied", {a: round(float(np.mean(v)), 4) for a, v in tie.items()}); q = np.load(OUT / "picks_cs2g.npz"); np.savez_compressed(OUT / "picks.npz", **o, **{f: q[f] for f in q.files})


def counts():
    L = pd.read_parquet(OUT / "loci.parquet").sort_values("id", ignore_index=True); z = np.load(OUT / "picks.npz"); assert (z["sl"] == L.id.to_numpy(str)).all(); near = Cand().rank; seeds = range(101, 121); o = {"selection": json.load(open(OUT / "selection.json")), "loci": len(L), "genes": int(L.gene.nunique()), "blocks": int(L.block.nunique()), "by_type": L.type.value_counts().to_dict(), "sources": {}}
    once = lambda d: 1 / d.gene.map(d.gene.value_counts()).to_numpy(float)  # noqa: E731
    for s in SRC:
        k = L[f"call_{s}"].notna().to_numpy(); d = L[k]; w = once(d); w /= w.sum(); diff = (d[f"call_{s}"] != d.gene).to_numpy(); r = {"any call": int((L[f"n_{s}"] > 0).sum()), "single call": len(d), "genes": int(d.gene.nunique()), "blocks": int(d.block.nunique()), "largest block": int(d.block.value_counts().max()), "label differs": int(diff.sum()), "label differs, genes": int(d.gene[diff].nunique()), "label differs, share (rows, gene once)": [round(float(diff.mean()), 3), round(float((w * diff).sum()), 3)], "mean coincidental share, gene once": round(float((w * d.share).sum()), 3), "by type": {t: {"loci": int((d.type == t).sum()), "genes": int(d.gene[d.type == t].nunique()), "blocks": int(d.block[d.type == t].nunique()), "label differs": int(diff[(d.type == t).to_numpy()].sum())} for t in ORDER},
             "not used in F2 or F46": int((~d.used_F2 & ~d.used_F46).sum()), "genes of those": int(d.gene[~d.used_F2 & ~d.used_F46].nunique()), "used_F2": int(d.used_F2.sum()), "used_F46": int(d.used_F46.sum()), "used_F59": int(d.used_F59.sum()), "nearest is the labelled gene": None, "pick changes when the evidence is added (gene once)": {}}; r.pop("nearest is the labelled gene")
        for a in ARM[s]:
            if a == "cS2G":
                f, g = z["cS2G|FULL"][k], z["cS2G|noGTEX"][k]; N = np.full(len(near), -1); nn = np.nonzero(near == 0)[0][k]; F, G = np.where(f < 0, nn, f), np.where(g < 0, nn, g); r["pick changes when the evidence is added (gene once)"]["cS2G, silent filled with the nearest"] = round(float((w * (F != G)).sum()), 4); r["pick changes when the evidence is added (gene once)"]["cS2G, silent without"] = round(float((w * (g < 0)).sum()), 4)
            else:
                r["pick changes when the evidence is added (gene once)"][f"L2G {a}"] = round(float(np.mean([(w * (z[f'L2G|FULL|{x}'][k] != z[f'L2G|{a}|{x}'][k])).sum() for x in seeds])), 4)
        o["sources"][s] = r
    json.dump(o, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    {"loci": loci, "cs2g": cs2g, "picks": picks, "counts": counts}[sys.argv[1]]()
