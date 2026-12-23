"""v120_01 — Amendment 27: Open Targets 2026 (doi:10.64898/2026.04.28.721048), "L2G outperformed ... nearest-gene assignment".
Metric of the paper: a rule selects credible-set/gene pairs; precision = positive selected pairs / labelled selected pairs, recall =
positive selected pairs / all positive pairs. Pairs that carry no label do not count, as in the paper.
Two label sets. heldout: the paper's own held-out split. indep: the frozen burden + CRISPRi rows of v112 (Amendment 19, 21).
Exact split of the published gap, with S = loci where L2G has a gene at score >= 0.5:
  A (gap as published) = prec(L2G>=0.5) - prec(nearest, all loci) = N (naming: prec(L2G>=0.5) - prec(nearest, loci in S))
                                                                   + C (choice of loci: prec(nearest, S) - prec(nearest, all loci))
F = both rules answer at every locus: L2G's top-scored gene against the nearest gene (recall and precision).
Modes: --selftest (constructed cases, no data), --counts-only (no label is compared with a rule), default (gate, then analysis).
Run with python -I. Writes results/v120_ot2026/{counts,gate,analysis}.json and rows_*.parquet.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v120_ot2026/ (F36); amendments named in its code: Amendment 27, Amendment 19.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/5_published_claims/v120_ot2026/v120_01_analysis.py  (logged runtime 3 min, logs/v120/v120_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/17_v120/v120_01_analysis.py
End of reproduction notes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "1_core/v112_independent_labels")]
import v102_lib as V  # noqa: E402

OUT = REPO / "results/v120_ot2026"
Z = REPO / "Data/hpm_zenodo_23736960/data"
PRED, GOLD, TEST = Z / "25.06/irene_1208_l2g_predictions", Z / "l2g_training_set/20250625_gentropy_paper_v1", Z / "l2g_training_set/test_v3.parquet"
NB, SEED, MARGIN, CUT = 10000, 20261213, 2.0, 0.5
BASE = ("TSS", "body")
CLPP, H4, PAV = 0.01, 0.8, 0.66
PUBLISHED = {  # Supplementary Materials Table 1, test dataset only: recall, specificity, precision, FDR
    "L2G>=0.5": (0.646, 0.995, 0.885, 0.115), "L2G>=0.05": (0.839, 0.932, 0.443, 0.557), "L2G>=0.8": (0.339, 0.998, 0.923, 0.077),
    "eQTL_coloc": (0.218, 0.974, 0.349, 0.651), "pQTL_coloc": (0.184, 0.992, 0.613, 0.387), "PAV": (0.248, 0.996, 0.807, 0.193),
    "Nearest to TSS": (0.702, 0.983, 0.730, 0.270), "Combined": (0.776, 0.986, 0.788, 0.212)}
GATE_ROWS = ("L2G>=0.5", "Nearest to TSS")
ARMS = ("L2G05", "TSS", "body", "L2Gtop", "combined", "inbody")


# ---------- statistics ----------
def metrics(D, w):
    """D: dict arm -> (tp, n) per locus, plus S (bool) and pos (positive pairs per locus). w: locus weights. Returns every reported quantity."""
    S = D["S"]; r = {}
    div = lambda a, b: float(a / b) if b > 0 else np.nan  # noqa: E731
    P = float((w * D["pos"]).sum()); PS = float((w * D["pos"] * S).sum())
    for a in ARMS:
        tp, n = D[a]
        r[f"prec_{a}"], r[f"rec_{a}"] = div((w * tp).sum(), (w * n).sum()), div((w * tp).sum(), P)
        r[f"prec_{a}_S"], r[f"rec_{a}_S"] = div((w * tp * S).sum(), (w * n * S).sum()), div((w * tp * S).sum(), PS)
    for b in BASE:
        r[f"A_{b}"] = r["prec_L2G05"] - r[f"prec_{b}"]
        r[f"N_{b}"] = r["prec_L2G05_S"] - r[f"prec_{b}_S"]
        r[f"C_{b}"] = r[f"prec_{b}_S"] - r[f"prec_{b}"]
        r[f"Nrec_{b}"] = r["rec_L2G05_S"] - r[f"rec_{b}_S"]
        r[f"Arec_{b}"] = r["rec_L2G05"] - r[f"rec_{b}"]
        r[f"Frec_{b}"], r[f"Fprec_{b}"] = r["rec_L2Gtop"] - r[f"rec_{b}"], r["prec_L2Gtop"] - r[f"prec_{b}"]
        r[f"Grec_{b}"], r[f"Gprec_{b}"] = r["rec_combined"] - r[f"rec_{b}"], r["prec_combined"] - r[f"prec_{b}"]
    r["body_minus_TSS_prec"], r["body_minus_TSS_rec"] = r["prec_body"] - r["prec_TSS"], r["rec_body"] - r["rec_TSS"]
    return r


def word(A, N):
    """Decision from the 95% intervals (pp) of A and N. Order fixed in Amendment 27."""
    if np.isnan(A + N).any():
        return "undecided"
    if N[1] < 0:
        return "nearest gene better at equal coverage"
    if A[1] < 0:
        return "published claim does not hold"
    if A[0] > 0 and N[0] > 0:
        return "published claim holds"
    if A[0] > 0:
        return "holds through abstention only" if N[1] < MARGIN else "holds as published, better naming not shown"
    if N[0] > 0:
        return "better naming shown, published gap undecided"
    return "undecided"


def run(D, clusters, w, nb=NB, seed=SEED):
    est = metrics(D, w); k = list(est)
    B = np.array([[x[q] for q in k] for x in (metrics(D, w * m) for m in V.boot_multiplicities(clusters, nb, seed))])
    e = {}
    for j, q in enumerate(k):
        v = B[:, j]; bad = np.isnan(v).mean()
        ci = [round(100 * float(np.nanpercentile(v, p)), 2) for p in (2.5, 97.5)] if bad < 0.01 else [np.nan, np.nan]
        e[q] = {"est": round(100 * est[q], 2), "ci95": ci}
    for b in BASE:
        e[f"word_{b}"] = word(np.array(e[f"A_{b}"]["ci95"]), np.array(e[f"N_{b}"]["ci95"]))
    return e


def size(D, clusters):
    c = np.bincount(np.unique(clusters, return_inverse=True)[1]).astype(float)
    return {"loci": int(len(clusters)), "confident_loci": int(D["S"].sum()), "clusters": int(len(c)), "effective_clusters": round(float(c.sum() ** 2 / (c ** 2).sum()), 1),
            "largest_cluster_share": round(float(c.max() / c.sum()), 3)}


def once(gene):
    """Each labelled gene counts once: locus weight = 1 / number of loci of its gene."""
    g = pd.Series(gene); return 1.0 / g.map(g.value_counts()).to_numpy(float)


# ---------- data ----------
def scores(ids):
    t = ds.dataset(PRED, format="parquet").to_table(columns=["studyLocusId", "geneId", "score"], filter=pc.field("studyLocusId").isin(pa.array(sorted(ids))))
    return t.to_pandas()


def fallback(s):
    """The paper's Combined rule: every gene at >= 0.5; where none, the top gene if its score is >= 0.1."""
    top = s.sort_values(["score", "geneId"], ascending=[False, True]).drop_duplicates("studyLocusId")
    conf = set(s.studyLocusId[s.score >= CUT])
    t = top[~top.studyLocusId.isin(conf) & (top.score >= 0.1)]
    return set(zip(s.studyLocusId[s.score >= CUT], s.geneId[s.score >= CUT])) | set(zip(t.studyLocusId, t.geneId)), conf, set(zip(top.studyLocusId, top.geneId))


def heldout():
    t = pd.read_parquet(TEST); s = scores(set(t.studyLocusId)); comb, conf, top = fallback(s)
    if t.duplicated(["studyLocusId", "geneId"]).any() or s.duplicated(["studyLocusId", "geneId"]).any():
        raise RuntimeError("duplicate pairs")
    t = t.merge(s, on=["studyLocusId", "geneId"], how="left", validate="one_to_one"); t["score"] = t.score.fillna(0.0)
    key = list(zip(t.studyLocusId, t.geneId)); t["y"] = (t.goldStandardSet == 1).astype(int)
    t["L2G05"] = t.score >= CUT; t["TSS"] = t.distanceSentinelTssNeighbourhood == 1; t["body"] = t.distanceSentinelFootprintNeighbourhood == 1
    t["L2Gtop"] = [k in top for k in key]; t["combined"] = [k in comb for k in key]; t["inbody"] = t.distanceSentinelFootprint == 1
    return t, conf


def pack(t, conf, order):
    """Per-locus counts from a long table (studyLocusId, y, one bool column per arm)."""
    D = {}; g = t.groupby("studyLocusId", sort=False)
    for a in ARMS:
        n = g[a].sum().reindex(order).to_numpy(float); tp = (t[a] & (t.y == 1)).groupby(t.studyLocusId).sum().reindex(order).to_numpy(float); D[a] = (tp, n)
    D["S"] = np.array([x in conf for x in order]); D["pos"] = g.y.sum().reindex(order).to_numpy(float)
    return D


def indep(which):
    """v112 independent rows (same filters and training-gene exclusion) scored with the paper's model ('paper': loci with a score under their 25.06
    identifier), or with L2G 25.12 ('25.12': all rows; '25.12_same': the rows of 'paper')."""
    import v112_03_analysis as A
    from v100_10_b1_benchmarks import genes_pc
    from v101_01_coverage import OT, pds
    K = pd.read_parquet(A.OUT / "loci.parquet"); K = K[K.labelled].reset_index(drop=True)
    for c in list(A.R.values()) + [c for c in K if c.startswith("call_")]:
        K[c] = K[c].map(list)
    g, _ = A.gold(); q = ds.dataset(GOLD, format="parquet").to_table(columns=["geneId", "goldStandardSet"]).to_pandas()
    pos26 = set(q.geneId[q.goldStandardSet == "positive"]); P = A.rows(K, ["burden", "crispri"], A.contam_set() | g)
    P["u"] = P.efo + "|" + P.studyLocusId + "|" + P.source  # a credible set can be a locus under two traits
    if P.u.duplicated().any():
        raise RuntimeError("an independent row occurs twice")
    excl = {"rows": len(P), "called_gene_is_positive_in_paper_set": int(P.gene.isin(pos26).sum()), "called_gene_in_paper_set_as_negative": int(P.gene.isin(set(q.geneId)).sum())}
    P = P[~P.gene.isin(pos26)].reset_index(drop=True)
    sp = scores(set(P.studyLocusId)); excl["rows_with_paper_score"] = int(P.studyLocusId.isin(set(sp.studyLocusId)).sum())
    if which != "25.12":
        P = P[P.studyLocusId.isin(set(sp.studyLocusId))].reset_index(drop=True)
    if which == "paper":
        s = sp
    else:
        s = pds(OT, ["studyLocusId", "geneId", "score"], pc.field("studyLocusId").isin(pa.array(sorted(set(P.studyLocusId)))))
    cand = {}
    for k, c in zip(P.studyLocusId, P.candidates):
        if cand.setdefault(k, set(c)) != set(c):
            raise RuntimeError("candidates differ between rows of one credible set")
    s = s[[g_ in cand.get(l, ()) for l, g_ in zip(s.studyLocusId, s.geneId)]]
    keep = set(s.studyLocusId); excl["rows_without_a_scored_candidate"] = int((~P.studyLocusId.isin(keep)).sum()); P = P[P.studyLocusId.isin(keep)].reset_index(drop=True)
    comb, conf, top = fallback(s); co = genes_pc().set_index("gene"); s05 = set(zip(s.studyLocusId[s.score >= CUT], s.geneId[s.score >= CUT]))
    rec = []
    for r in P.itertuples(index=False):
        for x in r.candidates:
            rec.append((r.u, x, int(x == r.gene), (r.studyLocusId, x) in s05, x in r.nearest1, x in r.nearest_body, (r.studyLocusId, x) in top,
                        (r.studyLocusId, x) in comb, bool(co.start[x] <= r.position <= co.end[x])))
    t = pd.DataFrame(rec, columns=["studyLocusId", "geneId", "y", "L2G05", "TSS", "body", "L2Gtop", "combined", "inbody"])
    return t, set(P.u[P.studyLocusId.isin(conf)]), P, excl


def picks_clusters(t, gene, order):
    sel = t[t[["L2G05", "TSS", "body", "L2Gtop", "combined"]].any(axis=1)].groupby("studyLocusId").geneId.agg(set)
    return V.gene_clusters([sorted({g} | sel.get(l, set())) for l, g in zip(order, gene)])


def load(name):
    if name == "heldout":
        t, conf = heldout(); p = t[t.y == 1]
        if not p.studyLocusId.is_unique or p.studyLocusId.nunique() != t.studyLocusId.nunique():
            raise RuntimeError("expected one positive per credible set")
        order = p.studyLocusId.to_numpy(); gene = p.geneId.to_numpy(); cl = np.unique(gene, return_inverse=True)[1]; meta, src = {}, np.repeat("heldout", len(order))
    else:
        t, conf, P, meta = indep(name.split(":")[1]); order = P.u.to_numpy(); gene = P.gene.to_numpy(); src = P.source.to_numpy(); cl = picks_clusters(t, gene, order)
    return {"t": t, "D": pack(t, conf, order), "order": order, "gene": gene, "cl": cl, "cl_picks": picks_clusters(t, gene, order), "src": src, "meta": meta}


def share_ties(D):
    """Tied picks share one answer: a rule with k labelled picks at a locus selects 1 pair and gets 1/k credit if the positive is among them."""
    R = dict(D)
    for a in ARMS:
        tp, n = D[a]; R[a] = (np.where(n > 0, tp / np.maximum(n, 1), 0.0), (n > 0).astype(float))
    return R


def subset(D, m):
    return {k: ((v[0][m], v[1][m]) if isinstance(v, tuple) else v[m]) for k, v in D.items()}


# ---------- gate ----------
def gate(t):
    c = {"L2G>=0.5": t.score >= 0.5, "L2G>=0.05": t.score >= 0.05, "L2G>=0.8": t.score >= 0.8,
         "eQTL_coloc": (t.eQtlColocClppMaximum >= CLPP) | (t.eQtlColocH4Maximum >= H4), "pQTL_coloc": (t.pQtlColocClppMaximum >= CLPP) | (t.pQtlColocH4Maximum >= H4),
         "PAV": t.vepMaximum >= PAV, "Nearest to TSS": t.TSS, "Combined": t.combined}
    y = t.y == 1; out = {}
    for k, m in c.items():
        tp, fp, fn, tn = int((m & y).sum()), int((m & ~y).sum()), int((~m & y).sum()), int((~m & ~y).sum())
        v = [round(x, 3) for x in (tp / (tp + fn), tn / (tn + fp), tp / (tp + fp), fp / (tp + fp))]
        out[k] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "recall_spec_prec_fdr": v, "published": list(PUBLISHED[k]), "equal": v == list(PUBLISHED[k])}
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score
    pr, rc, _ = precision_recall_curve(t.y, t.score)
    out["ranking"] = {"pr_area": round(float(auc(rc, pr)), 3), "average_precision": round(float(average_precision_score(t.y, t.score)), 3), "roc_auc": round(float(roc_auc_score(t.y, t.score)), 3),
                      "published": {"average_precision": 0.81, "roc_auc": 0.95}, "pairs_without_released_score": int((t.score == 0).sum())}
    out["passed"] = all(out[k]["equal"] for k in GATE_ROWS)
    return out


# ---------- modes ----------
def selftest():
    """Constructed cases with a known truth; 400 loci in 200 gene clusters, 60% confident."""
    rng = np.random.default_rng(1); n = 4000; cl = np.arange(n) // 2; conf = rng.random(n) < 0.6; res = {}

    def case(p_l2g_S, p_near_S, p_l2g_o, p_near_o, same=0.8):
        u = rng.random(n); v = np.where(rng.random(n) < same, u, rng.random(n)); pl, pn = np.where(conf, p_l2g_S, p_l2g_o), np.where(conf, p_near_S, p_near_o)
        l, b = (u < pl).astype(float), (v < pn).astype(float); one = np.ones(n)
        D = {"L2G05": (l * conf, one * conf), "L2Gtop": (l, one), "combined": (l, one), "inbody": (b, one), "TSS": (b, one), "body": (b, one), "S": conf, "pos": one}
        return run(D, cl, one, nb=1000)
    res["no difference, no abstention effect"] = case(.6, .6, .6, .6, 1.0); res["abstention only (identical picks)"] = case(.85, .85, .4, .4, 1.0)
    res["abstention only (independent errors)"] = case(.85, .85, .4, .4, 0.0)
    res["better naming and abstention"] = case(.9, .8, .5, .4); res["better naming, no abstention effect"] = case(.8, .7, .8, .7)
    res["nearest better"] = case(.7, .8, .4, .4); res["nearest better at confident loci, large abstention"] = case(.85, .9, .3, .3)
    for k, e in res.items():
        a = e["A_body"]; s = e["N_body"]["est"] + e["C_body"]["est"]; print(f"{k}: A {a['est']} {a['ci95']} N {e['N_body']['est']} {e['N_body']['ci95']} C {e['C_body']['est']} -> {e['word_body']}")
        assert abs(a["est"] - s) < 0.03
    want = {"abstention only (identical picks)": "holds through abstention only", "better naming and abstention": "published claim holds", "better naming, no abstention effect": "published claim holds",
            "nearest better": "nearest gene better at equal coverage", "nearest better at confident loci, large abstention": "nearest gene better at equal coverage",
            "no difference, no abstention effect": "undecided"}
    bad = [k for k, w in want.items() if res[k]["word_body"] != w]; print("selftest", "FAILED " + str(bad) if bad else "passed"); return 1 if bad else 0


SETS = ("heldout", "indep:paper", "indep:25.12", "indep:25.12_same")


def counts():
    out = {}
    for s in SETS:
        L = load(s); D, t = L["D"], L["t"]; e = size(D, L["cl"]); e["labelled_genes"] = int(len(set(L["gene"]))); e["meta"] = L["meta"]
        e["clusters_when_picks_are_linked"] = size(D, L["cl_picks"])["clusters"]; v = pd.Series(L["gene"]).value_counts(normalize=True); e["share_of_largest_gene"], e["share_of_top5_genes"] = round(float(v.iloc[0]), 3), round(float(v.iloc[:5].sum()), 3)
        pk = {a: t[t[a]].groupby("studyLocusId").geneId.agg(set) for a in ARMS}; S = L["order"][D["S"]]; c = size(subset(D, D["S"]), L["cl"][D["S"]]); e["confident"] = c
        e["pairs_selected"] = {a: int(t[a].sum()) for a in ARMS}; e["loci_with_a_labelled_pick"] = {a: int(len(pk[a])) for a in ARMS}
        for b in BASE:
            d = np.mean([not (pk["L2G05"].get(l, set()) & pk[b].get(l, set())) for l in S]); dall = np.mean([not (pk["L2Gtop"].get(l, set()) & pk[b].get(l, set())) for l in L["order"]])
            e[f"different_gene_{b}"] = {"confident": round(float(d), 3), "all": round(float(dall), 3), "worst_case_half_width_N_pp": round(196 * float(np.sqrt(d / c["effective_clusters"])), 1),
                                        "at_nominal_clusters_pp": round(196 * float(np.sqrt(d / c["clusters"])), 1)}
        out[s] = e
    json.dump(out, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(out, indent=1)); return 0


def main():
    if "--selftest" in sys.argv:
        return selftest()
    if "--counts-only" in sys.argv:
        return counts()
    H = load("heldout"); G = gate(H["t"]); json.dump(G, open(OUT / "gate.json", "w"), indent=1); print(json.dumps(G, indent=1))
    if not G["passed"]:
        print("GATE NOT PASSED: stop"); return 2
    res = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "n_boot": NB, "seed": SEED, "sets": {}}
    for s in SETS:
        L = H if s == "heldout" else load(s); D, o, n = L["D"], np.ones(len(L["order"])), len(L["order"])
        e = {"size": size(D, L["cl"]), "genes": int(len(set(L["gene"]))), "meta": L["meta"], "pairs": run(D, L["cl"], o), "gene_once": run(D, L["cl"], once(L["gene"])), "ties_share_one_answer": run(share_ties(D), L["cl"], o)}
        v = pd.Series(L["gene"]).value_counts(); top1, top5 = {v.index[0]}, set(v.index[:5]); e["largest_genes"] = {k: int(x) for k, x in v.iloc[:5].items()}
        for k, drop in (("without_largest_gene", top1), ("without_five_largest_genes", top5)):
            m = ~np.isin(L["gene"], list(drop)); e[k] = {"size": size(subset(D, m), L["cl"][m]), **run(subset(D, m), L["cl"][m], o[m])}
        if s == "heldout":
            e["clusters_linked_by_picks"] = run(D, L["cl_picks"], o)
        else:
            for x in ("burden", "crispri"):
                m = L["src"] == x; e[f"source_{x}"] = {"size": size(subset(D, m), L["cl"][m]), **run(subset(D, m), L["cl"][m], o[m])}
        res["sets"][s] = e
        pd.DataFrame({"studyLocusId": L["order"], "gene": L["gene"], "source": L["src"], "cluster": L["cl"], "confident": D["S"], **{f"tp_{a}": D[a][0] for a in ARMS}, **{f"n_{a}": D[a][1] for a in ARMS}}).to_parquet(OUT / f"rows_{s.replace(':', '_')}.parquet", index=False)
        for w in ("pairs", "gene_once"):
            print(s, w, {b: (e[w][f"A_{b}"], e[w][f"N_{b}"], e[w][f"word_{b}"]) for b in BASE}, flush=True)
    json.dump(res, open(OUT / "analysis.json", "w"), indent=1); return 0


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); sys.exit(main())
