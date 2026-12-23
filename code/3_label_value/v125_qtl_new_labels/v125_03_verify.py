"""v125_03 — separate recomputation for Amendment 32. Native xgboost (xgb.train) instead of the sklearn wrapper, own feature selection, own credit, own clusters
(graph search), own two-way bootstrap (multinomial weights, other seed). It also recomputes three parts of v121 that had not been checked: the metabolite labels (own
parsing of Rhea, UniProt, ChEBI and trait names), the 'which' figures of the primary set, and L2G against geometry + variant effect as a confidence score.
Run with python -I. Writes results/v125_qtl_new_labels/verify.json. --labels-only for the labels.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v125_qtl_new_labels/ (F38, F39, F43); amendments named in its code: Amendment 32, Amendment 37.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v105, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm, v121_where_which.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet, Data/ot_gold_standards and 4 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v125_qtl_new_labels/v125_03_verify.py  (logged runtime 12 min, logs/v125/v125_03.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/19_v125/v125_03_verify.py
End of reproduction notes.
"""
import collections
import glob
import gzip
import json
import multiprocessing as mp
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import xgboost as xgb  # noqa: E402

R = Path(__file__).resolve().parents[3]; O = R / "results/v125_qtl_new_labels"; sys.path[:0] = [str(R / "code" / d) for d in ("3_label_value/v121_where_which", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v105_v117_frozen_label_tests", "1_core/v100_v104_corrected_pipeline", "1_core/v112_independent_labels")]
H = R / "Data/rhea_metabolite_labels"; G = {}
GREEK = str.maketrans({"β": "beta", "α": "alpha", "γ": "gamma", "Δ": "delta"})


def clean(s):
    return " ".join(str(s).lower().translate(GREEK).split()).strip(" .,;")


def metabolite(t):
    """Registered rule of v121_00, written again: which metabolite does a trait name mean?"""
    s = clean(t)
    for p in (r"\((?:ukb data field|x\d|hmdb|c\d+ mass)[^)]*\)", r"\bin (?:chronic kidney disease|elite athletes|[a-z ]*individuals|[a-z ]*patients)\b.*", r"\bto (?:urinary )?creatinine ratio\b"):
        s = re.sub(p, "", s)
    if any(re.search(p, s) for p in (r" ratio\b", "/", r" x \d", "protein level", "percentage", "total ", "free ")):
        return None
    s = re.sub(r"^(?:plasma|serum|urine|urinary|blood|cerebrospinal fluid|csf|circulating|fasting)\s+", "", s); s = re.split(r"\b(?:metabolite )?(?:levels?|concentrations?|measurement)\b", s)[0]
    return clean(s.rstrip("* ")) or None


def label_table():
    n = pd.read_csv(H / "chebi_names.tsv.gz", sep="\t", dtype=str, keep_default_na=False); n = n[n.language_code.isin(["en", "la", ""])]; n["k"] = np.where(n.ascii_name != "", n.ascii_name, n.name); n["k"] = n.k.map(clean); by = n.groupby("k").compound_id.agg(set).to_dict()
    ph = pd.read_csv(H / "chebi_pH7_3_mapping.tsv", sep="\t", dtype=str).set_index("CHEBI").CHEBI_PH7_3.to_dict(); up = collections.defaultdict(set)
    for f in glob.glob(str(R / "Data/ot_25_12/target/*.parquet")):
        for t in pq.read_table(f, columns=["id", "biotype", "proteinIds"], filters=pc.field("biotype") == "protein_coding").to_pylist():
            for p in t["proteinIds"] or ():
                if p["source"] == "uniprot_swissprot":
                    up[p["id"]].add(t["id"])
    d = pd.read_csv(H / "rhea-directions.tsv", sep="\t", dtype=str); mas = {v: r[0] for r in d.to_numpy() for v in r}; u = pd.read_csv(H / "uniprot_human_reviewed.tsv.gz", sep="\t", dtype=str, keep_default_na=False); rx = collections.defaultdict(set)
    for a, x in zip(u["Entry"], u["Rhea ID"]):
        for q in x.replace("RHEA:", " ").split():
            rx[mas.get(q, q)] |= up.get(a, set())
    c = pd.read_csv(H / "rhea_reactions.tsv", sep="\t", dtype=str, keep_default_na=False); chem = collections.defaultdict(set)
    for a, x in zip(c["Reaction identifier"], c["ChEBI identifier"]):
        for q in x.replace("CHEBI:", "").split(";"):
            chem[q.strip()] |= rx.get(a.replace("RHEA:", ""), set())
    def genes(m):  # noqa: E306
        out = set()
        for i in by.get(m, set()) | by.get("l-" + m, set()):
            out |= chem.get(ph.get(i, i), set()) | chem.get(i, set())
        return out
    return genes


def check_labels(res):
    import v121_05_verify as W
    g = label_table(); st = pq.read_table(R / "Data/ot_25_12_study/study.parquet", columns=["studyId", "traitFromSource", "studyType"]).to_pandas().dropna(subset=["traitFromSource"]); L = pd.read_parquet(R / "results/v112/loci.parquet", columns=["studyLocusId", "studyId", "candidates"]).merge(st, on="studyId"); memo = {}
    for t in L.traitFromSource.unique():
        m = metabolite(t); x = g(m) if m else set(); memo[t] = x if 0 < len(x) <= 50 else set()
    own, name = {}, {}
    for s, t, c in zip(L.studyLocusId, L.traitFromSource, L.candidates):
        k = memo[t] & set(c)
        if len(k) == 1:
            own.setdefault(s, next(iter(k))); name.setdefault(s, t)
    M = pd.read_parquet(R / "results/v121_where_which/metabolite_loci.parquet"); a = dict(zip(M.studyLocusId, M.gene)); res["metabolite_labels_v121"] = {"main": len(a), "own": len(own), "same": sum(own.get(k) == v for k, v in a.items()), "only_in_own": [name[k] for k in own if k not in a]}  # an asterisk (tentative identification) before "levels" was not stripped in v121_00
    P = pd.read_parquet(O / "panel.parquet"); X = P[P["set"] == "metabolite_ext"]; gg = W.genes(); bad = 0
    for r in X.itertuples(index=False):
        bad += sorted(g(r.metabolite) & W.geom(gg, r.chromosome, int(r.position))[0]) != [r.gene]
    res["metabolite_ext_labels_wrong"] = int(bad); return len(a) == res["metabolite_labels_v121"]["same"] and all("*" in t for t in res["metabolite_labels_v121"]["only_in_own"]) and bad == 0


def fitjob(a):
    arm, seed = a; fs = G["arms"][arm]; tr, te = G["tr"], G["te"]; s = np.empty(len(te), np.float32); ix = [G["feats"].index(f) for f in fs]
    for c in np.unique(G["ch"]):
        k, t = G["tc"] != c, G["ch"] == c; b = xgb.train(dict(G["par"], seed=seed, nthread=1), xgb.DMatrix(tr[k][:, ix], label=G["y"][k]), G["nr"]); s[t] = b.predict(xgb.DMatrix(te[t][:, ix]))
    return a, s


def two_way(D, cl, n, seed):
    k = pd.factorize(np.asarray(cl, dtype=object).astype(str))[0]; c = k.max() + 1; g = np.random.default_rng(seed); Wc = g.multinomial(c, np.full(c, 1 / c), size=n).astype(float); Ws = g.multinomial(D.shape[1], np.full(D.shape[1], 1 / D.shape[1]), size=n) / D.shape[1]; S = np.zeros((c, D.shape[1])); np.add.at(S, k, D); N = np.bincount(k).astype(float)
    x = np.einsum("bk,ks,bs->b", Wc, S, Ws) / (Wc @ N); return [round(100 * float(np.percentile(x, q)), 2) for q in (2.5, 97.5)]


def main():
    res = {}; ok = check_labels(res); print(json.dumps(res), flush=True)
    if "--labels-only" in sys.argv:
        return 0 if ok else 1
    import v108_01_retrain as M
    import v121_05_verify as W
    p0, feats, _ = M.published_model(); par = {k: v for k, v in p0.items() if k not in ("n_estimators", "random_state", "eval_metric")}; A = json.load(open(O / "analysis.json"))["sets"]; P = pd.read_parquet(O / "panel.parquet"); P = P[P["set"].isin(["protein", "metabolite"])].reset_index(drop=True); gg = W.genes(); gm = {r.studyLocusId: W.geom(gg, r.chromosome, int(r.position)) for r in P.itertuples(index=False)}
    tr = pd.read_parquet(M.MODEL_DIR / "train.parquet"); ids = set(tr.studyLocusId); ch = {}
    for f in glob.glob(str(M.OT / "credible_set_25.12/*.parquet")):
        t = pq.read_table(f, columns=["studyLocusId", "chromosome"], filters=pc.field("studyLocusId").isin(pa.array(sorted(ids)))); ch.update(zip(t["studyLocusId"].to_pylist(), map(str, t["chromosome"].to_pylist())))
    F = pd.concat([pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(pa.array(sorted(gm)))).to_pandas() for f in glob.glob(str(M.FM_DIR / "*.parquet"))]); F = F[[g in gm[s][0] for s, g in zip(F.studyLocusId, F.geneId)]].sort_values(["geneId", "studyLocusId"]).reset_index(drop=True)
    q = lambda *s: [f for f in feats if not f.startswith(s)] if s else list(feats)  # noqa: E731
    # Column order matters: xgboost samples columns by position. Same order as the main code; the first run used the table's order (verify_first_run.json).
    geo = [d + x for d in ("distanceSentinelFootprint", "distanceFootprintMean", "distanceSentinelTss", "distanceTssMean") for x in ("", "Neighbourhood")] + ["geneCount500kb", "proteinGeneCount500kb"]; G.update(feats=feats, tr=tr[feats].to_numpy(np.float32), y=tr.goldStandardSet.to_numpy(), tc=tr.studyLocusId.map(ch).to_numpy(str), te=F[feats].to_numpy(np.float32), ch=F.studyLocusId.map(dict(zip(P.studyLocusId, P.chromosome))).to_numpy(str), par=par, nr=int(p0.get("n_estimators", 100)),
                                                                                               arms={"FULL": q(), "no_P": q("pQtl"), "no_Q": q("pQtl", "eQtl", "sQtl"), "no_E": q("eQtl"), "no_S": q("sQtl"), "no_PE": q("pQtl", "eQtl"), "no_PS": q("pQtl", "sQtl"), "GEOMVEP": geo + [f for f in feats if f.startswith("vep")], "GEOM": geo})
    sd = list(range(101, 121)); v121 = [1, 2, 3, 4, 5]; tasks = [(a, s) for a in ("FULL", "no_P", "no_Q", "no_E", "no_S", "no_PE", "no_PS", "GEOMVEP", "GEOM") for s in sd] + [(a, s) for a in ("FULL", "no_P", "GEOMVEP") for s in v121]
    with mp.get_context("fork").Pool(4) as pool:
        sc = dict(pool.imap_unordered(fitjob, tasks))
    rows = collections.defaultdict(list)
    for j, s in enumerate(F.studyLocusId):
        rows[s].append(j)
    gene = F.geneId.to_numpy(str)
    def cred(x):  # noqa: E306
        y, pk = [], []
        for s, g in zip(P.studyLocusId, P.gene):
            j = rows[s]; m = max(x[i] for i in j); t = [gene[i] for i in j if x[i] == m]; y.append((g in t) / len(t)); pk.append(t)
        return np.array(y), pk
    C = {k: cred(v) for k, v in sc.items()}; Y = {a: np.column_stack([C[(a, s)][0] for s in sd]) for a in G["arms"]}; body = np.array([(g in gm[s][1]) / len(gm[s][1]) for s, g in zip(P.studyLocusId, P.gene)]); pr = (P["set"] == "protein").to_numpy(); base = np.where(pr[:, None], Y["no_P"], Y["FULL"])
    Q = {"ALL": base - Y["no_Q"], "EQTL": base - np.where(pr[:, None], Y["no_PE"], Y["no_E"]), "SQTL": base - np.where(pr[:, None], Y["no_PS"], Y["no_S"]), "PQTL": Y["FULL"] - Y["no_P"], "ALL_with_pQTL": Y["FULL"] - Y["no_Q"], "L2G - body": base - body[:, None], "no QTL - body": Y["no_Q"] - body[:, None], "GEOMVEP - body": Y["GEOMVEP"] - body[:, None], "GEOM - body": Y["GEOM"] - body[:, None], "L2G - GEOMVEP": base - Y["GEOMVEP"]}
    cnt = [collections.Counter(g for a in G["arms"] for s in sd for g in C[(a, s)][1][r]) for r in range(len(P))]; links = []
    for r in range(len(P)):
        maj = {g for a in G["arms"] for g in cnt[r] if sum(g in C[(a, s)][1][r] for s in sd) > 10}; links.append({P.gene[r], *gm[P.studyLocusId[r]][1], *maj})
    for s, m in (("pooled", np.ones(len(P), bool)), ("metabolite", ~pr), ("protein", pr)):
        cl = W.comp([links[i] for i in np.nonzero(m)[0]]); cl = [str(x) for x in cl]; a = A[s]["all loci"]; e = {}
        for c, d in Q.items():
            x, ci = round(100 * float(d[m].mean()), 2), two_way(d[m], cl, 5000, 271828); w = None
            if "word" in a[c]:
                w = ("QTL features add" + (", by less than the margin" if ci[1] < 2 else "")) if ci[0] > 0 else "no material gain" if ci[1] < 2 else "undecided"
            e[c] = {"est": x, "ci95": ci, "diff_est": round(abs(x - a[c]["est"]), 2), "diff_ci": round(max(abs(u - v) for u, v in zip(ci, a[c]["ci95"])), 2), **({"word": w, "same_word": w == a[c]["word"]} if w else {})}
        e["loci_clusters"] = [int(m.sum()), len(set(cl))]; e["same_size"] = e["loci_clusters"] == [a["loci"], a["clusters"]]; res[s] = e; ok &= e["same_size"] and all(v["diff_est"] <= 0.1 for v in e.values() if isinstance(v, dict) and "diff_est" in v) and e["ALL"]["same_word"]
    # v121: ensemble of seeds 1-5, names and confidence
    E = {a: np.mean([sc[(a, s)] for s in v121], axis=0) for a in ("FULL", "no_P", "GEOMVEP")}; mx = {a: np.array([max(v[i] for i in rows[s]) for s in P.studyLocusId]) for a, v in E.items()}; cr = {a: cred(v)[0] for a, v in E.items()}; fair, cf = np.where(pr, cr["no_P"], cr["FULL"]), np.where(pr, mx["no_P"], mx["FULL"]); one = [1.0] * len(P)
    mean = lambda y, c: 100 * sum(W.curve(list(y), list(c), one, k) for k in W.GR) / len(W.GR); m = json.load(open(R / "results/v121_where_which/analysis.json"))["sets"]["PRIMARY new outcomes"]["all"]; ph = json.load(open(R / "results/v121_where_which/posthoc.json"))["PRIMARY new outcomes|all"]  # noqa: E731
    own = {"which_everywhere_L2G": 100 * (fair - body).mean(), "which_everywhere_GEOMVEP": 100 * (cr["GEOMVEP"] - body).mean(), "which_L2G": mean(fair, cf) - mean(body, cf), "which_GEOMVEP": mean(cr["GEOMVEP"], mx["GEOMVEP"]) - mean(body, mx["GEOMVEP"]), "where_L2G_minus_GEOMVEP": mean(body, cf) - mean(body, mx["GEOMVEP"])}
    pub = {"which_everywhere_L2G": m["which_everywhere_fair"]["est"], "which_everywhere_GEOMVEP": m["which_everywhere_GEOMVEP"]["est"], "which_L2G": m["which_fair"]["est"], "which_GEOMVEP": m["which_GEOMVEP"]["est"], "where_L2G_minus_GEOMVEP": ph["L2G_minus_GEOMVEP"]["est"]}
    res["v121_primary"] = {k: {"own": round(float(v), 2), "v121": pub[k], "diff": round(abs(float(v) - pub[k]), 3)} for k, v in own.items()}; ok &= all(v["diff"] < 0.1 for v in res["v121_primary"].values()); res["all_match"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print(json.dumps(res, indent=1)); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
