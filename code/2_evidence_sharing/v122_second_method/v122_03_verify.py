"""v122_03 — independent recomputation of Amendment 29 from raw files: own parsing of the cS2G archives (pandas), own placement and liftover joins, own labels, own
normalisation (groupby), own clusters, bootstrap (other seed), contrasts and rule; own random-link control (other draws). Nothing is imported from v122_*.
Writes results/v122_second_method/verify.json; exit code 1 on mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v122_second_method/ (F41); amendments named in its code: Amendment 29.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v102, v114_l2g_matrix, v117_swap.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v122_second_method/v122_03_verify.py  (logged runtime 104 s, logs/v122/v122_03_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v122/v122_03_verify.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v122_second_method"
OT = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"; CS = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/cs2g/cS2G_UKBB"
S7 = {"Exon": 100, "Promoter": 100, "GTeX_Finemapped": 7.5, "eQTLGen_Finemapped": 25, "EpiMap": 1.9, "ABC": 1, "Cicero": 1}
FAM = {"EXON": ["Exon"], "PROMOTER": ["Promoter"], "EQTL_GTEX": ["GTeX_Finemapped"], "EQTL_EQTLGEN": ["eQTLGen_Finemapped"], "ENHANCER": ["EpiMap", "ABC", "Cicero"]}
LAB = ["eqtl_gtex", "eqtl_other", "sqtl_coloc", "pqtl_coloc", "coding_own", "coding_ind", "burden", "crispri"]
SH = {"EQTL_GTEX": "eqtl_gtex", "EXON": "coding_own"}
PA = {"EQTL_GTEX": {"eqtl_other", "sqtl_coloc", "pqtl_coloc"}, "EQTL_EQTLGEN": {"eqtl_gtex", "eqtl_other", "sqtl_coloc", "pqtl_coloc"}, "EXON": {"coding_ind", "burden"}, "ENHANCER": {"crispri"}}


def labels(u):
    L = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet").reset_index(names="i"); e = L[["i", "studyLocusId", "candidates"]].explode("candidates").rename(columns={"candidates": "g"})
    q = pd.read_parquet(REPO / "results/v117_swap/qtl_calls.parquet").query("ty == 'eqtl'"); q["l"] = np.where(q.proj == "GTEx", "eqtl_gtex", "eqtl_other")
    x = [e.merge(q[["sl", "gene", "l"]].drop_duplicates(), left_on=["studyLocusId", "g"], right_on=["sl", "gene"])[["i", "g", "l"]]]; c = pd.read_parquet(REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet")
    for l in ("sqtl_coloc", "pqtl_coloc"):
        x.append(L[["i", "studyLocusId"]].merge(c[["studyLocusId", f"call_{l}"]], on="studyLocusId").explode(f"call_{l}").dropna().rename(columns={f"call_{l}": "g"}).assign(l=l)[["i", "g", "l"]])
    x += [L[["i", f"call_{l}"]].explode(f"call_{l}").dropna().rename(columns={f"call_{l}": "g"}).assign(l=l) for l in LAB[4:]]
    x = pd.concat(x).drop_duplicates(); n = x.groupby(["l", "i"]).g.transform("size"); x = x[n == 1]; k = L.set_index("i"); x = x[x.l.isin(LAB)].assign(u=u); x["sl"] = k.studyLocusId.loc[x.i].to_numpy()
    for a, b in (("body", "nearest_body"), ("tss", "nearest1"), ("cand", "candidates")):
        x[a] = [list(v) for v in k[b].loc[x.i]]
    return x.reset_index(drop=True)


def links(sls):
    """Long table sl, v (variant row), snp, gene, pip and seven strategy values, from raw files."""
    from pyliftover import LiftOver
    sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline")); from v100_10_b1_benchmarks import genes_pc
    V = []
    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "locus"], filter=pc.field("studyLocusId").isin(sls)).to_pandas().explode("locus").dropna()
        V.append(pd.DataFrame({"sl": t.studyLocusId.to_numpy(), "var": [z["variantId"] for z in t.locus], "pip": [z["posteriorProbability"] or 0.0 for z in t.locus]}))
    V = pd.concat(V, ignore_index=True); lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); m = {}
    for v in V["var"].unique():
        c, p = v.split("_")[:2]; r = lo.convert_coordinate("chr" + c, int(p)) if p.isdigit() else None; m[v] = r[0][1] if r else -1
    V["p"] = V["var"].map(m); V["c"] = V["var"].str.split("_").str[0]; V["v"] = range(len(V)); sym = genes_pc().drop_duplicates("symbol").set_index("symbol").gene
    rs = pd.read_csv(CS / "allsnps.txt.gz", sep=r"\s+", header=None, usecols=[0, 1, 2], names=["SNP", "c", "p"], dtype={"SNP": str, "c": str, "p": "Int64"}, on_bad_lines="error", chunksize=1_500_000); rs = pd.concat([z[~z.SNP.str.contains(":", regex=False)] for z in rs]).dropna().drop_duplicates("SNP", keep="last"); out = []
    for c in map(str, range(1, 23)):
        d = pd.read_csv(CS / f"cS2G.{c}.SGscore.gz", sep="\t", dtype={"SNP": str, "GENE": str}); w = V[(V.c == c) & (V.p > 0)]; po = pd.to_numeric(d.SNP.str.extract(r"^[^:]+:(\d+)(?:_|$)")[0], errors="coerce"); o = d.SNP.where(~d.SNP.str.contains(":", regex=False)).map(rs[rs.c == c].set_index("SNP").p)
        d["p"] = po.fillna(o.astype(float)); d = d[d.p.isin(set(w.p))]
        for s in S7:
            d[s] = pd.to_numeric(d.INFO.str.extract(rf"\|{s}=([0-9.eE+-]+)")[0]).fillna(0.0)
        d["p"] = d.p.astype("int64"); out.append(w[["sl", "v", "p", "pip"]].merge(d[["SNP", "GENE", "p", *S7]], on="p").drop(columns="p"))
    x = pd.concat(out, ignore_index=True); x["g"] = x.GENE.map(sym); return x


def picks(x, w, cand):
    r = sum(x[s] * w[s] for s in S7); t = r.groupby([x.v, x.SNP]).transform("sum"); s = (r / t.where(t > 1, 1.0)).round(3) * x.pip; z = pd.DataFrame({"sl": x.sl, "g": x.g, "s": s}).dropna(subset=["g"]).groupby(["sl", "g"]).s.sum().reset_index(); z = z[z.s > 1e-12].merge(cand, on=["sl", "g"])
    return z[z.s >= z.groupby("sl").s.transform("max") * (1 - 1e-12)].groupby("sl").g.agg(sorted)


def q95(v):
    return [float(a) for a in np.quantile(v, [0.025, 0.975])]


def main():
    M = json.load(open(OUT / "matrix.json")); P = {u: labels(u) for u in ("UKB", "FinnGen")}; A = pd.concat(P.values()); cand = A.drop_duplicates("sl")[["sl", "cand"]].explode("cand").rename(columns={"cand": "g"}); x = links(sorted(set(A.sl))); print("links", len(x), flush=True)
    T = {"FULL": picks(x, S7, cand), **{f: picks(x, {s: 0 if s in FAM[f] else v for s, v in S7.items()}, cand) for f in FAM}}; res = {"links": len(x)}
    for u, p in P.items():
        for a, t in T.items():
            p[a] = [t.get(s, []) if s in t.index else [] for s in p.sl]
        p = p[p.FULL.str.len() > 0].reset_index(drop=True); ls = [l for l in LAB if (p.l == l).sum() >= 10]; p = p[p.l.isin(ls)].reset_index(drop=True); r = M[u]["answered"]; cr = lambda k: np.array([(c in v) / len(v) if v else 0.0 for v, c in zip(p[k], p.g)])  # noqa: E731
        full, body = cr("FULL"), cr("body"); D, nm = [], []
        for f in FAM:
            sil = p[f].str.len().eq(0).to_numpy(); d = full - cr(f); D += [d, d * sil, d * ~sil]; nm += [(f, "total"), (f, "coverage"), (f, "naming")]
        D = np.column_stack([*D, full - body]); gi = {g: i for i, g in enumerate(sorted(set(p.g).union(*[set().union(*p[k]) for k in ("body", "tss", "FULL")])))}; e = [(i, len(p) + gi[g]) for i, z in enumerate(zip(p.g, p.body, p.tss, p.FULL)) for g in {z[0], *z[1], *z[2], *z[3]}]
        e = np.array(e); cl = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(p) + len(gi),) * 2), directed=False)[1][:len(p)]; k = pd.factorize(cl)[0]; C = k.max() + 1; W = np.random.default_rng(7001).multinomial(C, np.full(C, 1 / C), size=4000); pt, rp = {}, {}
        for l in ls:
            m = (p.l == l).to_numpy(); num = np.stack([np.bincount(k[m], D[m, j], C) for j in range(D.shape[1])], 1); pt[l] = 100 * D[m].mean(0); rp[l] = 100 * (W @ num) / (W @ np.bincount(k[m], minlength=C))[:, None]
        v = lambda f, l, part, w: (pt[l] if w == 0 else rp[l])[..., nm.index((f, part))]; dj = {f: [l for l in ls if SH.get(f) != l and l not in PA.get(f, set())] for f in FAM}; con = {}  # noqa: E731
        for part in ("total", "naming"):
            for w in (0, 1):
                o = {"S": sum(v(f, SH[f], part, w) for f in SH) / 2 - sum(v(f, l, part, w) for f in FAM for l in dj[f]) / sum(map(len, dj.values()))}
                for f in SH:
                    o[f"excess_{f}"] = v(f, SH[f], part, w) - sum(v(f, l, part, w) for l in dj[f]) / len(dj[f]); t = [v(g, SH[f], part, w) - np.mean([v(g, l, part, w) for l in dj[f] if l in dj[g]], axis=0) for g in FAM if g != f and SH[f] in dj[g] and any(l in dj[g] for l in dj[f] if l != SH[f])]; o[f"dd_{f}"] = o[f"excess_{f}"] - sum(t) / len(t)
                con[(part, w)] = o
        own = {part: {k_: {"est": float(con[(part, 0)][k_]), "ci95": q95(con[(part, 1)][k_])} for k_ in con[(part, 0)]} for part in ("total", "naming")}
        def word(c, n):
            g = [f for f in SH if all(c[f"{a}_{f}"]["est"] >= 2 and c[f"{a}_{f}"]["ci95"][0] > 0 for a in ("excess", "dd"))]; s = c["S"]["ci95"][0] > 0
            return ({2: "holds", 1: "holds in part"}.get(len(g), "does not hold") if s else "does not hold"), {f: "also changes the gene named" if n[f"excess_{f}"]["ci95"][0] > 0 else "through coverage only" for f in sorted(g)}
        cells = max(abs(v(f, l, part, 0) - r[part]["cells"][f"{f}|{l}"]["est"]) for f in FAM for l in ls for part in ("total", "coverage", "naming")); cons = max(abs(own[a][b]["est"] - r[a]["contrasts"][b]["est"]) for a in own for b in own[a]); ci = max(max(abs(i - j) for i, j in zip(own[a][b]["ci95"], r[a]["contrasts"][b]["ci95"])) for a in own for b in own[a])
        hw = max(max(abs(i - j) for i, j in zip(own[a][b]["ci95"], r[a]["contrasts"][b]["ci95"])) / max((r[a]["contrasts"][b]["ci95"][1] - r[a]["contrasts"][b]["ci95"][0]) / 2, 1e-9) for a in own for b in own[a]); wm = word(r["total"]["contrasts"], r["naming"]["contrasts"])
        res[u] = {"n_match": {l: int((p.l == l).sum()) for l in ls} == r["n"], "cells_max_abs_diff_pp": float(cells), "contrasts_max_abs_diff_pp": float(cons), "vs_body_max_abs_diff_pp": float(max(abs(pt[l][-1] - r["vs_body"][l]["FULL"]["est"]) for l in ls)), "ci_max_abs_diff_pp": float(ci), "ci_max_diff_in_half_widths": float(hw), "word_own_bootstrap": word(own["total"], own["naming"]), "word_from_main_intervals": wm, "word_match": wm[0] == r["decision"]["word"] and wm[1] == r["decision"]["families_that_pass"], "contrasts": own}
        res[u]["all_match"] = bool(res[u]["n_match"] and max(cells, cons, res[u]["vs_body_max_abs_diff_pp"]) < 1e-9 and hw < 0.25 and res[u]["word_match"]); print(u, json.dumps({a: b for a, b in res[u].items() if a != "contrasts"}), flush=True)
        if u == "UKB":
            g = np.random.default_rng(99); res["control_own_draws"] = {}
            for f, l in SH.items():
                m = (p.l == l).to_numpy(); sub = x[x.sl.isin(set(p.sl[m]))].reset_index(drop=True); B = sub[list(S7)].to_numpy(float); fi = np.isin(list(S7), FAM[f]); n = int((B[:, fi] > 0).sum()); a, b = np.nonzero((B > 0) & ~fi); q = p[m]; ds_ = []
                for _ in range(40):
                    y = B.copy(); s = g.choice(len(a), min(n, len(a)), replace=False); y[a[s], b[s]] = 0; t = picks(sub.assign(**{c: y[:, i] for i, c in enumerate(S7)}), S7, cand); ds_.append(100 * (full[m].mean() - np.mean([(c in t[z]) / len(t[z]) if z in t.index else 0.0 for z, c in zip(q.sl, q.g)])))
                res["control_own_draws"][f] = {"links": n, "links_match": n == M["controls"][f]["links_removed"], "mean": float(np.mean(ds_)), "max": float(max(ds_)), "main_mean": M["controls"][f]["mean"], "main_max": M["controls"][f]["max"]}
    res["all_match"] = bool(res["UKB"]["all_match"] and res["FinnGen"]["all_match"] and all(c["links_match"] and abs(c["mean"] - c["main_mean"]) < 1 for c in res["control_own_draws"].values())); json.dump(res, open(OUT / "verify.json", "w"), indent=1); print(json.dumps(res["control_own_draws"])); print("VERIFIED" if res["all_match"] else "VERIFICATION FAILED", flush=True); raise SystemExit(0 if res["all_match"] else 1)


if __name__ == "__main__":
    main()
