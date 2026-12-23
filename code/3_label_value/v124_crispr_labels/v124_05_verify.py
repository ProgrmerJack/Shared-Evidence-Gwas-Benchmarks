"""v124_05 - separate recomputation of Amendment 31: links parsed again from the downloaded files, element-to-variant join by base position, nearest gene body, TSS and released L2G gene from the
raw files, native xgboost fits (FULL and without any QTL feature, 20 seeds), own clusters and bootstrap. Takes nothing from v124_00 to v124_04 except their outputs, to compare. Writes verify.json; exit 1 on a mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v124_crispr_labels/ (F40); amendments named in its code: Amendment 31, Amendment 32.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v112, v113_l2g_drug, v114_l2g_matrix.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards, Data/ot_gold_standards/gwas_gold_standards.191108.jsonl, Data/ot_gold_standards/otg_gs_230511.json and 1 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v124_crispr_labels/v124_05_verify.py  (log logs/v124_verify.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/21_v124/v124_05_verify.py
End of reproduction notes.
"""
import glob
import gzip
import json
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code" / d) for d in ("2_evidence_sharing/v108_v119_l2g_refits", "1_core/v105_v117_frozen_label_tests", "1_core/v100_v104_corrected_pipeline")]
import v113_02_verify as Z  # noqa: E402
from v100_10_b1_benchmarks import GTF  # noqa: E402  (path of the GENCODE v38 file)

D, OUT = REPO / "Data", REPO / "results/v124_crispr_labels"
VER = json.load(open(OUT / "analysis.json"))


def genes():
    r = []
    for l in gzip.open(GTF, "rt"):
        f = l.rstrip("\n").split("\t")
        if len(f) > 8 and f[2] == "gene" and "gene_type \"protein_coding\"" in f[8] and re.fullmatch(r"chr(\d+|X)", f[0]):
            r.append((re.search(r'gene_id "(ENSG\d+)', f[8])[1], re.search(r'gene_name "([^"]+)', f[8])[1], f[0][3:], int(f[3]), int(f[4]), int(f[3]) if f[6] == "+" else int(f[4])))
    return pd.DataFrame(r, columns=["g", "s", "c", "a", "b", "t"]).drop_duplicates("g")


def links(G):
    o = []; add = lambda screen, r, g: o.extend((screen, a, b) for a, b in zip(r, g))  # noqa: E731
    d = pd.read_excel(D / "crispr_crc_law2026/72225217", skiprows=10); d = d if "Enhancer" in d else pd.read_excel(D / "crispr_crc_law2026/72225217", header=next(i for i, v in enumerate(pd.read_excel(D / "crispr_crc_law2026/72225217", header=None)[0]) if v == "Enhancer"))
    d = d.dropna(subset=["Gene ID"]); add("CRC_HT29", d.Enhancer, d["Gene ID"])
    for f, n in (("IGVFFI1168JUYR", "CAD_SMC_TAP"), ("IGVFFI3434YAPX", "CAD_SMC_9p21")):
        d = pd.read_csv(D / f"crispr_igvf_2026/{f}.tsv.gz", sep="\t", usecols=["intended_target_name", "gene_id", "sceptre_log2_fc", "significant"]); d = d[d.significant.astype(str).eq("True") | d.significant.astype(str).eq("TRUE")]; d = d[d.sceptre_log2_fc < 0]; add(n, d.intended_target_name, d.gene_id)
    d = pd.read_csv(D / "crispr_igvf_2026/IGVFFI5903QAWP.tsv.gz", sep="\t"); d = d[(d.Significant == True) & (d["EnhancerEffect.noAux"] > 0)]; add("CRC_HCT116_TAP", d.name_hg38, d.TargetGeneID)  # noqa: E712
    d = pd.read_csv(D / "crispr_igvf_2026/IGVFFI6296RCJK.tsv.gz", sep="\t").query("p_val_adj < 0.05 and avg_log2FC < 0"); add("HFF1_stiffness", d.intended_target_name, d.ensembl_id)
    d = pd.read_excel(D / "crispr_astro_2025/41593_2025_2154_MOESM5_ESM.xlsx", sheet_name=1); d = d[(d.Hit == True) & (d.log2FC < 0)]; add("ASTRO_NHA", d.EnhancerCoord, d.GeneID)  # noqa: E712
    f = D / "crispr_tcell_ho2025/41588_2025_2301_MOESM4_ESM.xlsx"
    for i in (19, 20):
        x = pd.ExcelFile(f); a, b = [x.parse(next(s for s in x.sheet_names if s.startswith(f"{j}."))) for j in (i, i + 2)]; m = dict(zip(a.rsid, a.region)); b = b[(b.significant == 1) & (b.log_2_fold_change < 0)]; b = b[b.grna_target.map(lambda t: isinstance(m.get(t), str))]; add("TCELL_emVar", b.grna_target.map(m), b.response_id)
    al = {}
    for r in ds.dataset(str(D / "ot_25_12/target"), format="parquet").to_table(columns=["id", "approvedSymbol", "obsoleteSymbols", "symbolSynonyms"]).to_pylist():
        for k, v in (("3", [r["approvedSymbol"]]), ("2", [q["label"] for q in r["obsoleteSymbols"] or []]), ("1", [q["label"] for q in r["symbolSynonyms"] or []])):
            for q in v:
                al.setdefault(q, {}).setdefault(k, set()).add(r["id"])
    cur = dict(zip(G.s, G.g)); fix = {"QARS": "QARS1", "SARS": "SARS1", "2024-09-04 00:00:00": "SEPTIN4"}

    def sym(q):
        q = fix.get(str(q), str(q))
        if q in cur:
            return cur[q]
        for k in "321":
            if len(al.get(q, {}).get(k, ())) == 1:
                return next(iter(al[q][k]))
            if k == "3" and q in al and "3" in al[q]:
                return max(al[q]["3"])
        return None
    for a in ("MDAMB361", "MDAMB231"):
        d = pd.read_excel(D / "crispr_breast_wang2025/13059_2025_3474_MOESM7_ESM.xlsx", sheet_name=f"{a}-local (filter)"); d = d[(d.Significance_score < -6.5) & (d.fc_by_rand_dist_cpm <= .75) & (d.fc_by_rand_dist_cpm > 0)]; add("BREAST", d.region, d.gene_names.map(sym))
    f = D / "crispr_bmd_conery2025/13059_2025_3802_MOESM1_ESM.xlsx"; s = pd.read_excel(f, sheet_name="Table S3", skiprows=1); h = pd.read_excel(f, sheet_name="Table S4", skiprows=1); h = h[h["log2(Fold Change)"] < 0]; ch = chain()
    for k, g in h.groupby("sgRNA Group"):
        q = s[s["sgRNA Group"].astype(str).str.split(",").map(lambda v: "-".join(v)) == str(k)].dropna(subset=["Target Start"])
        if len(q):
            p = [ch(str(c)[3:], int(x)) for c, x in zip(q["Target Chromosome"], q["Target Start"])]; a, b = min(p), max(p) + 23; e = max(500 - (b - a), 0) // 2; add("BMD_hFOB", [f"{q['Target Chromosome'].iloc[0]}:{a - e}-{b + e}"] * len(g), g.Gene.map(sym))
    t = pd.DataFrame(o, columns=["screen", "r", "g"]).dropna(); z = t.r.astype(str).str.extract(r"chr(\w+?)[:_-](\d+)[-_](\d+)"); t["c"], t["a"], t["b"] = z[0], z[1].astype(int), z[2].astype(int); t["g"] = t.g.str.slice(0, 15); return t[t.g.isin(set(G.g))].drop(columns="r").drop_duplicates()


def chain():
    """hg19 -> hg38 by reading the UCSC chain file (same-strand blocks of the best chain)."""
    B = {}
    for l in gzip.open(D / "ucsc_chain_hg19_hg38/hg19ToHg38.over.chain.gz", "rt"):
        p = l.split()
        if l.startswith("chain"):
            ok = p[2] == p[7] and p[9] == "+"; c, x, y = p[2][3:], int(p[5]), int(p[10]); sc = int(p[1])
        elif p and ok:
            B.setdefault(c, []).append((x, x + int(p[0]), y, sc))
            if len(p) == 3:
                x += int(p[0]) + int(p[1]); y += int(p[0]) + int(p[2])

    def f(c, v):
        h = [(s, y + v - a) for a, b, y, s in B[c] if a <= v < b]; return max(h)[1]
    return f


def main():
    G = genes(); L = links(G); near = []
    for c, g in L.drop_duplicates(["c", "a", "b"]).groupby("c"):
        t = G.t[G.c == c].to_numpy(); near += [(c, a, b, bool(((t >= a - 250) & (t <= b + 250)).any())) for a, b in zip(g.a, g.b)]
    L = L.merge(pd.DataFrame(near, columns=["c", "a", "b", "prom"]), on=["c", "a", "b"]); L = L[~L.prom]; R = {}
    o = pd.read_parquet(OUT / "links.parquet"); o = o[o.coding & ~o.promoter & o.dataset.isin(L.screen.unique())]; own, old = set(zip(L.screen, L.c, L.a, L.b, L.g)), set(zip(o.dataset, o.chrom, o.start, o.end, o.gene)); R["links"] = {"own": len(own), "stored": len(old), "only_own": sorted(map(str, own - old))[:10], "only_stored": sorted(map(str, old - own))[:10]}
    pos = pd.concat([pd.DataFrame({"c": r.c, "p": np.arange(r.a + 1, r.b + 1), "g": r.g}) for r in L.itertuples()]).drop_duplicates()
    K = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "efo", "chromosome", "position", "candidates", "call_crispri", "call_crispri_ho"]); want = sorted(set(K.studyLocusId)); hit = []
    for f in sorted(glob.glob(str(Z.OT / "credible_set_25.12/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "locus"], filter=pc.field("studyLocusId").isin(want)).to_pandas().explode("locus").dropna(); v = t.locus.map(lambda x: x["variantId"]).str.split("_"); t = pd.DataFrame({"studyLocusId": t.studyLocusId, "c": v.str[0], "p": v.str[1].astype(int)}); hit.append(t.merge(pos, on=["c", "p"])[["studyLocusId", "g"]])
    e = K[["studyLocusId", "efo", "candidates"]].explode("candidates").merge(pd.concat(hit).drop_duplicates(), left_on=["studyLocusId", "candidates"], right_on=["studyLocusId", "g"]); n = e.groupby(["studyLocusId", "efo"]).g.agg(list); n = n[n.map(len) == 1].str[0].rename("called").reset_index()
    P = K.merge(n, on=["studyLocusId", "efo"]); P = P[(P.call_crispri.map(len) == 0) & (P.call_crispri_ho.map(len) == 0)].reset_index(drop=True); raw = ds.dataset(str(Z.OT), format="parquet", exclude_invalid_files=False) if False else None  # noqa: F841
    # nearest genes and released L2G from raw files
    b, t = [], []
    for r in P.itertuples():
        g = G[G.g.isin(set(r.candidates))]; x = np.where((g.a <= r.position) & (g.b >= r.position), 0, np.minimum(abs(g.a - r.position), abs(g.b - r.position))); y = abs(g.t - r.position).to_numpy(); b.append(sorted(g.g[x == x.min()])); t.append(sorted(g.g[y == y.min()]))
    P["body"], P["tss"] = b, t; from v101_01_coverage import OT, pds
    l = pds(OT, ["studyLocusId", "geneId", "score"], pc.field("studyLocusId").isin(sorted(set(P.studyLocusId)))); q = P[["studyLocusId", "efo", "candidates"]].explode("candidates").merge(l, left_on=["studyLocusId", "candidates"], right_on=["studyLocusId", "geneId"]); q = q[q.score == q.groupby(["studyLocusId", "efo"]).score.transform("max")].groupby(["studyLocusId", "efo"]).geneId.agg(sorted).rename("l2g").reset_index()
    P = P.merge(q, on=["studyLocusId", "efo"]); z = pd.read_parquet(OUT / "labels.parquet"); a_, b_ = set(zip(P.studyLocusId, P.efo, P.called)), set(zip(z.studyLocusId, z.efo, z.gene)); R["rows"] = {"own": len(a_), "stored": len(b_), "only_own": len(a_ - b_), "only_stored": len(b_ - a_)}
    P = P.assign(sl=P.studyLocusId, chrom=P.chromosome.astype(str), cand=Z.lst(P.candidates)); F = Z.features(P.groupby("sl").agg(chrom=("chrom", "first"), cand=("cand", lambda v: sorted(set().union(*v)))).reset_index()); y = Z.TR.goldStandardSet.to_numpy(); sc = {}

    def fit(a):
        m, s = a; fe = [f for f in Z.FEATS if m == "FULL" or "Qtl" not in f]; v = pd.Series(np.nan, index=F.index)
        for c in F.chrom.unique():
            k = (Z.TR.chrom != c).to_numpy(); h = (F.chrom == c).to_numpy(); M = xgb.train(dict(Z.PAR, seed=s, nthread=1), xgb.DMatrix(Z.TR.loc[k, fe].to_numpy(np.float32), label=y[k], nthread=1), Z.NR); v[h] = M.predict(xgb.DMatrix(F.loc[h, fe].to_numpy(np.float32), nthread=1))
        return a, F[v == v.groupby(F.studyLocusId).transform("max")].groupby("studyLocusId").geneId.agg(sorted)
    with ThreadPoolExecutor(4) as p:
        sc = dict(p.map(fit, [(m, s) for m in ("FULL", "NOQTL") for s in VER["seeds"]]))
    cr = lambda pk: np.array([(c in x) / len(x) for c, x in zip(P.called, pk)])  # noqa: E731
    A = np.stack([cr(P.sl.map(sc[("FULL", s)])) - cr(P.sl.map(sc[("NOQTL", s)])) for s in VER["seeds"]], 1); B = cr(P.l2g) - cr(P.body); known = set(z.gene[z.excluded_gene]); u = ~P.called.isin(known).to_numpy(); g = np.random.default_rng(99); ok = []
    for k, D_, rows, ref, w in (("a_QTL_gain", A, np.ones(len(P), bool), VER["decision"]["a_QTL_gain"], ("QTL features add", "QTL features lower accuracy")), ("b_L2G_minus_body", B[:, None], u, VER["decision"]["b_L2G_minus_body"], ("L2G better", "nearest gene body better"))):
        S = P[rows].reset_index(drop=True); cl = pd.factorize(Z.comps(S, ["body", "tss"]))[0]; m = pd.DataFrame(D_[rows]).groupby(cl).mean().to_numpy(); C = len(m); W = g.multinomial(C, np.full(C, 1 / C), 4000) / C; V_ = g.multinomial(m.shape[1], np.full(m.shape[1], 1 / m.shape[1]), 4000) / m.shape[1]; bt = 100 * np.einsum("bc,cs,bs->b", W, m, V_, optimize=True); ci = [float(x) for x in np.percentile(bt, [2.5, 97.5])]
        word = w[0] if ci[0] > 0 else w[1] if ci[1] < 0 else "no material gain" if ci[1] < 2 else "undecided"; R[k] = {"own": float(100 * m.mean()), "ci95": ci, "word": word, "clusters": C, "stored": ref["est"], "stored_ci95": ref["ci95"], "stored_word": ref["word"]}; ok += [abs(R[k]["own"] - ref["est"]) < .05, word == ref["word"], max(abs(x - y_) for x, y_ in zip(ci, ref["ci95"])) < .6]
    R["all_match"] = bool(all(ok) and own == old and a_ == b_); json.dump(R, open(OUT / "verify.json", "w"), indent=1); print(json.dumps(R, indent=1)); raise SystemExit(0 if R["all_match"] else 1)


if __name__ == "__main__":
    main()
