"""v139_03 — separate code for Amendment 47 (imports nothing of v139_00 or v139_02). Calls rebuilt from the raw colocalisation, study and credible-set tables with plain dictionaries; labels from the panel; L2G: native xgboost refits (Booster interface, other seeds) with and without all 12 QTL features from the raw feature matrix; cS2G: per-strategy links of v127 where they exist; own blocks, bootstrap and words.
Writes results/v139_gwas_same_loci/verify.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v139_gwas_same_loci/ (F63); amendments named in its code: Amendment 47.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v122_second_method, v127_selection_cost, v129_true_value.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v139_gwas_same_loci/v139_03_verify.py  (logged runtime 3 min, logs/v139/v139_03b.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/32_v139/v139_03_verify.py
End of reproduction notes.
"""
import collections
import glob
import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v139_gwas_same_loci"; OT = Path(os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ot_25_12_l2g_prediction"); a = json.load(open(O / "analysis.json")); out = {}; sys.path[:0] = [str(R / "code/1_core/v100_v104_corrected_pipeline"), str(R / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(R / "code/2_evidence_sharing/v122_second_method")]
from v100_10_b1_benchmarks import genes_pc  # noqa: E402  (gene table only)
G = {r.gene: (str(r.chrom), int(r.start), int(r.end), int(r.tss)) for r in genes_pc().drop_duplicates("gene").itertuples()}
# labels
rows = pq.read_table(R / "results/v129_true_value/panel.parquet").to_pylist(); P = [r for r in rows if r["type"] == "crispri" or r["trait_chance"] / r["trait_labels"] <= .25]; it = collections.defaultdict(set); [it[r["id"], r["trait"]].add(r["gene"]) for r in P]; P = [r for r in P if len(it[r["id"], r["trait"]]) == 1 and not re.search(r"protein level|protein quantitative", f"{r['traitFromSource']} {r['trait_name']}", re.I)]
gs = collections.defaultdict(set); [gs[r["id"]].add(r["gene"]) for r in P]; I = {r["id"]: (r["chromosome"], int(r["pos"]), set(r["cand"])) for r in P if len(gs[r["id"]]) == 1}; lab = {i: next(iter(gs[i])) for i in I}
L = pd.read_parquet(O / "loci.parquet").set_index("id"); out["labels_equal"] = lab == L.gene.to_dict()
# calls
right = {}; pairs = []
for f in glob.glob(str(R / "Data/ot_25_12/colocalisation/*.parquet")):
    t = pq.read_table(f, columns=["leftStudyLocusId", "rightStudyLocusId", "rightStudyType", "h4"], filters=pc.field("leftStudyLocusId").isin(pa.array(list(I)))); t = t.filter(pc.greater_equal(t["h4"], .8)); pairs += [(x, y, z) for x, y, z in zip(t[0].to_pylist(), t[1].to_pylist(), t[2].to_pylist()) if z != "gwas"]
need = pa.array(sorted({p[1] for p in pairs})); st = {}
for f in glob.glob(str(OT / "study_25.12/*.parquet")):
    t = pq.read_table(f, columns=["studyId", "geneId", "projectId", "studyType"]).to_pydict(); st.update({s: (g, p) for s, g, p, k in zip(*t.values()) if k != "gwas"})
for f in glob.glob(str(OT / "credible_set_25.12/*.parquet")):
    t = pq.read_table(f, columns=["studyLocusId", "studyId", "chromosome", "position"]); t = t.filter(pc.is_in(t[0], need)).to_pydict(); right.update({s: (*st.get(u, (None, None)), str(c), p) for s, u, c, p in zip(*t.values())})
N = collections.defaultdict(set)
for l, r, k in pairs:
    if r in right:
        g, pr, c, p = right[r]
        if g in G and G[g][0] == c and abs(G[g][3] - p) <= 1_000_000 and g in I[l][2]:
            fam = "e" if k in ("eqtl", "sceqtl") else "s" if k in ("sqtl", "tuqtl") else "p" if k == "pqtl" and pr == "UKB_PPP_EUR" else None
            if fam:
                N[l, fam].add(g); N[l, "any"].add(g)
            if k == "eqtl":
                N[l, "gtex" if pr == "GTEx" else "eother"].add(g)
for mine, col in (("any", "call_any"), ("e", "call_eqtl"), ("s", "call_sqtl"), ("p", "call_pqtl"), ("gtex", "call_gtex"), ("eother", "call_eother")):
    c = {l: next(iter(g)) for (l, f), g in N.items() if f == mine and len(g) == 1}; out[f"calls_equal {mine}"] = [c == L[col].dropna().to_dict(), len(c)]


def near(i):
    c, p, cs = I[i]; return min(cs, key=lambda g: (0 if G[g][1] <= p <= G[g][2] else min(abs(G[g][1] - p), abs(G[g][2] - p)), abs(G[g][3] - p), g))


def blocks(ids):
    """Own union-find over chained leads, shared labels and shared calls."""
    par = {}
    def find(x):
        par.setdefault(x, x)
        while par[x] != x:
            x = par[x]
        return x
    s = sorted(I, key=lambda i: (I[i][0], I[i][1]))
    for u, v in zip(s, s[1:]):
        find(u); find(v)
        if I[u][0] == I[v][0] and I[v][1] - I[u][1] < 1_000_000:
            par[find(u)] = find(v)
    for i in s:
        for g in {lab[i], *[next(iter(N[i, f])) for f in ("any", "e", "s", "p", "gtex", "eother") if len(N[i, f]) == 1]}:
            par[find(i)] = find("g" + g)
    return np.array([find(i) for i in ids])


def estimate(ids, gain_call, gain_lab, seed, n=4000):
    """gain arrays: fits x loci."""
    y = np.array([lab[i] for i in ids]); c = collections.Counter(y); w = np.array([1 / c[g] for g in y]); b = blocks(ids); u = sorted(set(b)); M = np.array([b == x for x in u]); rs = np.random.RandomState(seed); Z = {}
    for nm, v in (("A", gain_call), ("B", gain_lab), ("O", gain_call - gain_lab)):
        num = (v * w) @ M.T; den = M @ w; d = []
        rr = np.random.RandomState(seed)
        for _ in range(n):
            k = rr.randint(len(u), size=len(u)); f = rr.randint(len(v), size=len(v)); d.append(100 * num[f][:, k].sum(1).mean() / den[k].sum())
        Z[nm] = {"est": 100 * float((v * w).sum() / (len(v) * w.sum())), "ci": [float(np.percentile(d, q)) for q in (2.5, 97.5)]}
    return Z


def same(x, r, tol, tci):
    return {"mine": x, "first": {k: {"est": r[k]["est"], "ci": r[k]["ci"]} for k in "ABO"}, "ok": all(abs(x[k]["est"] - r[k]["est"]) <= tol and max(abs(p - q) for p, q in zip(x[k]["ci"], r[k]["ci"])) <= tci for k in "ABO")}


# stored fits, own picks: every L2G cell
z = np.load(R / "results/v129_true_value/scores.npz"); sl, code, ge = z["sl"], z["code"], z["gene"]; arms = list(z["arms"]); at = collections.defaultdict(list)
for j, c in enumerate(code):
    if sl[c] in I and ge[j] in I[sl[c]][2]:
        at[sl[c]].append(j)
key = lambda i, j: (0 if G[ge[j]][1] <= I[i][1] <= G[ge[j]][2] else min(abs(G[ge[j]][1] - I[i][1]), abs(G[ge[j]][2] - I[i][1])), abs(G[ge[j]][3] - I[i][1]), ge[j])  # noqa: E731
order = {i: sorted(v, key=lambda j: key(i, j)) for i, v in at.items()}
def top(S, ids):  # noqa: E302
    return np.array([ge[order[i][int(np.argmax(S[order[i]]))]] for i in ids])


for nm, f, arm in (("L2G, all QTL", "any", "no_Q"), ("L2G, eQTL", "e", "no_E"), ("L2G, sQTL", "s", "no_S"), ("L2G, pQTL", "p", "no_P"), ("L2G, eQTL, GTEx call", "gtex", "no_E"), ("L2G, eQTL, other-cohort call", "eother", "no_E")):
    ids = sorted(i for i in I if len(N[i, f]) == 1); q = np.array([next(iter(N[i, f])) for i in ids]); y = np.array([lab[i] for i in ids]); A, B = [], []
    for s in range(20):
        u, v = top(z["scores"][arms.index("FULL"), s], ids), top(z["scores"][arms.index(arm), s], ids); A.append((u == q) * 1. - (v == q)); B.append((u == y) * 1. - (v == y))
    out[nm] = same(estimate(ids, np.array(A), np.array(B), 7), a["cells"][nm]["registered"], .01, .6)
# native refits for the primary
import xgboost as xgb  # noqa: E402
import v113_lib as T  # noqa: E402  (locations, training table and family lists only)
par, feats, _ = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); chrom = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str).to_numpy(); Q = {x for k in ("PQTL", "EQTL", "SQTL") for x in T.FAMILIES[k]}; ids = sorted(i for i in I if len(N[i, "any"]) == 1)
X = pd.concat([pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(pa.array(ids))).to_pandas() for f in glob.glob(str(R / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))], ignore_index=True); X = X[[g in I[i][2] for i, g in zip(X.studyLocusId, X.geneId)]].reset_index(drop=True); X["ch"] = X.studyLocusId.map(lambda i: I[i][0]); d = [(0 if G[g][1] <= I[i][1] <= G[g][2] else min(abs(G[g][1] - I[i][1]), abs(G[g][2] - I[i][1]))) for i, g in zip(X.studyLocusId, X.geneId)]; X["d"] = d; X["t"] = [abs(G[g][3] - I[i][1]) for i, g in zip(X.studyLocusId, X.geneId)]
p = {k: v for k, v in par.items() if k not in ("n_estimators", "random_state", "n_jobs", "early_stopping_rounds")}; nr = int(par.get("n_estimators", 100)); A, B = [], []; q = np.array([next(iter(N[i, "any"])) for i in ids]); y = np.array([lab[i] for i in ids]); pos = {i: n for n, i in enumerate(ids)}
for s in range(901, 907):
    pk = []
    for use in (feats, [f for f in feats if f not in Q]):
        sc = np.zeros(len(X))
        for c in X.ch.unique():
            m = chrom != c; b = xgb.train({**p, "seed": s, "nthread": 4}, xgb.DMatrix(tr.loc[m, use].to_numpy(np.float32), tr.goldStandardSet.to_numpy()[m]), nr); k = (X.ch == c).to_numpy(); sc[k] = b.predict(xgb.DMatrix(X.loc[k, use].to_numpy(np.float32)))
        o = X.assign(s=-sc).sort_values(["studyLocusId", "s", "d", "t", "geneId"]).drop_duplicates("studyLocusId").set_index("studyLocusId").geneId; pk.append(o.loc[ids].to_numpy(str))
    A.append((pk[0] == q) * 1. - (pk[1] == q)); B.append((pk[0] == y) * 1. - (pk[1] == y))
out["L2G, all QTL, native refits, 6 other seeds"] = same(estimate(ids, np.array(A), np.array(B), 8), a["cells"]["L2G, all QTL"]["registered"], .8, 1.2)
# cS2G from the per-strategy links of v127
from v122_lib import K, W  # noqa: E402  (names and published weights)
l = pd.read_parquet(R / "results/v127_selection_cost/links.parquet"); ids = sorted(set(l.studyLocusId) & {i for i in I if len(N[i, "gtex"]) == 1}); l = l[l.studyLocusId.isin(set(ids))]; pk = {}
for nm, w in (("with", list(W)), ("without", [0 if k == "GTeX_Finemapped" else v for k, v in zip(K, W)])):
    v = (l[list(K)].to_numpy(float) * np.array(w)).sum(1); t = pd.Series(v).groupby([l.vid.to_numpy(), l.snp.to_numpy()]).transform("sum").to_numpy(); sc = l.pip.to_numpy() * np.round(v / np.maximum(t, 1), 3); S = collections.defaultdict(float)
    for i, g, x in zip(l.studyLocusId, l.gene, sc):
        if isinstance(g, str) and g in I[i][2]:
            S[i, g] += x
    best = {}
    for i in ids:
        c = [(round(S[i, g], 12), g) for g in I[i][2] if S[i, g] > 1e-12]; best[i] = (lambda m: min((g for x, g in c if x >= m - 1e-12), key=lambda g: (0 if G[g][1] <= I[i][1] <= G[g][2] else min(abs(G[g][1] - I[i][1]), abs(G[g][2] - I[i][1])), abs(G[g][3] - I[i][1]), g)))(max(x for x, _ in c)) if c else near(i)
    pk[nm] = best
f = np.load(O / "picks.npz"); C = pd.read_parquet(O / "cand.parquet"); gg, nn = C.gene.to_numpy(str), dict(zip(C.id[C["rank"] == 0], C.gene[C["rank"] == 0])); first = {k: {i: (gg[r] if r >= 0 else nn[i]) for i, r in zip(f["sl"], f[v])} for k, v in (("with", "cS2G|FULL"), ("without", "cS2G|noGTEX"))}
out["cS2G picks equal"] = {k: [int(sum(pk[k][i] == first[k][i] for i in ids)), len(ids)] for k in pk}; ids = sorted(i for i in I if len(N[i, "gtex"]) == 1); q, y = np.array([next(iter(N[i, "gtex"])) for i in ids]), np.array([lab[i] for i in ids]); u, v = (np.array([first[k][i] for i in ids]) for k in ("with", "without"))
out["cS2G, GTEx"] = same(estimate(ids, ((u == q) * 1. - (v == q))[None], ((u == y) * 1. - (v == y))[None], 9), a["cells"]["cS2G, GTEx"]["registered"], .01, .6)
out["all_match"] = bool(out["labels_equal"] and all(v[0] for k, v in out.items() if k.startswith("calls_equal")) and all(v["ok"] for v in out.values() if isinstance(v, dict) and "ok" in v) and all(x == n for x, n in out["cS2G picks equal"].values()))
json.dump(out, open(O / "verify.json", "w"), indent=1); print(json.dumps(out, indent=1))
