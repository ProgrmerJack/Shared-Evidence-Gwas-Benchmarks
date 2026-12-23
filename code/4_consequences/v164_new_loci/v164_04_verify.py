"""v164_04 — separate recomputation of v164: no import of v164_01-03, v139, v163, v119_lib or code/lib; only the gene table (genes_pc) is shared.
  1 calls      rebuilt from the raw 26.12 tables with dictionaries; must equal calls.parquet for every kind, as must the nearest gene and the partition into blocks (own union-find).
  2 estimates  from scores.npz with own ranking (pandas), weights and block bootstrap: loci, genes, A, B, O (tolerance 0.01 points), both interval ends (other draws: 0.4 points or 4% of the interval's width, whichever is larger; with a flat 0.4 one end, reciprocal rank, pQTL, new genes, differs by 0.5 on a width of 19) and the word,
               for the four cells and, in the primary, new genes, no pQTL call, without the 5 most favourable genes, no UK Biobank, the post hoc row, training rows of new studies left out; A and B of the swap reference.
  3 refit      L2G 26.12 fitted here from train.parquet, metrics.json and config.json: seed 101 must give the stored scores of FULL, no_Q and MOVED (own swap of the feature block); six other
               seeds (201-206) give the two co-primary O once more.
Writes results/v164_new_loci/verify.json. Run with .venv_xgb341 and python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v164_new_loci/.
  Inputs: results/v164_new_loci/{loci,calls,cand}.parquet, scores.npz, analysis.json; Data/ot_26_12/{colocalisation,credible_set,study,l2g_feature_matrix}; Data/ot_l2g_model_26_12.
  Run: code/4_consequences/v164_new_loci/run_build.sh verify (memory cap 5 GB, four threads).
End of reproduction notes.
"""
import collections
import glob
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xgboost as xgb

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v164_new_loci"; D = R / "Data/ot_26_12"; MD = R / "Data/ot_l2g_model_26_12"; sys.path.insert(0, str(R / "code/1_core/v100_v104_corrected_pipeline"))
from v100_10_b1_benchmarks import genes_pc  # noqa: E402  (gene table only)
G = {r.gene: (str(r.chrom), int(r.start), int(r.end), int(r.tss)) for r in genes_pc().drop_duplicates("gene").itertuples()}; bad, out = [], {}
C = pd.read_parquet(O / "calls.parquet").set_index("id").sort_index(); K = pd.read_parquet(O / "cand.parquet"); z = np.load(O / "scores.npz"); A0 = json.load(open(O / "analysis.json"))["measures"]


def check(name, ok):
    out[name] = bool(ok)
    if not ok:
        bad.append(name)


# 1 calls
I = {r["id"]: (r["chromosome"], int(r["pos"]), set(r["cand"]), r["gene"]) for r in pq.read_table(O / "loci.parquet").to_pylist() if not re.search(r"protein level|protein quantitative|^level of .* in blood|\(X\d+\.\d+\)", f"{r['trait_name']}", re.I) and not re.search(r"protein level|protein quantitative|^level of .* in blood|\(X\d+\.\d+\)", f"{r['traitFromSource']}", re.I)}
check("loci and labels equal", {i: v[3] for i, v in I.items()} == C.gene.to_dict()); pairs = []
for f in glob.glob(str(D / "colocalisation/*.parquet")):
    t = pq.read_table(f, columns=["leftLocusId", "rightLocusId", "rightStudyType", "h4"], filters=pc.field("leftLocusId").isin(pa.array(list(I)))); pairs += [(a, b, k) for a, b, k, h in zip(*(c.to_pylist() for c in t.columns)) if h is not None and h >= 0.8 and k != "gwas"]
need = pa.array(sorted({p[1] for p in pairs}), pa.large_string()); t = pq.read_table(D / "credible_set/00000000.parquet", columns=["id", "studyId", "leadVariantId"], filters=pc.field("id").isin(need)); sets = {a: (b, c) for a, b, c in zip(*(x.to_pylist() for x in t.columns))}
stu = pa.array(sorted({v[0] for v in sets.values()}), pa.large_string()); sg = {}
for f in glob.glob(str(D / "study/*.parquet")):
    t = pq.read_table(f, columns=["studyId", "geneId", "projectId"], filters=pc.field("studyId").isin(stu)); sg.update({a: (b, c) for a, b, c in zip(*(x.to_pylist() for x in t.columns))})
N = collections.defaultdict(set)
for l, r, k in pairs:
    s, v = sets[r]; g, pr = sg.get(s, (None, None)); c, p = v.split("_")[:2]
    if g in G and G[g][0] == c and abs(G[g][3] - int(p)) <= 1_000_000 and g in I[l][2] and not (k == "pqtl" and pr != "UKB_PPP_EUR"):
        N[l, "pqtl" if k == "pqtl" else "sqtl" if k in ("sqtl", "tuqtl", "scsqtl", "sctuqtl") else "eqtl"].add(g); N[l, "any"].add(g)
one = {f: {l: next(iter(g)) for (l, k), g in N.items() if k == f and len(g) == 1} for f in ("eqtl", "sqtl", "pqtl", "any")}
for f, c in one.items():
    check(f"calls equal: {f} ({len(c)} loci)", c == C[f"call_{f}"].dropna().to_dict())
near = {i: min(v[2], key=lambda g: (0 if G[g][1] <= v[1] <= G[g][2] else min(abs(G[g][1] - v[1]), abs(G[g][2] - v[1])), abs(G[g][3] - v[1]), g)) for i, v in I.items()}; check("nearest genes equal", near == C.nearest.to_dict()); par = {}


def find(x):
    par.setdefault(x, x)
    while par[x] != x:
        x = par[x]
    return x


s = sorted(I, key=lambda i: (I[i][0], I[i][1]))
for u, v in zip(s, s[1:]):
    if I[u][0] == I[v][0] and I[v][1] - I[u][1] < 1_000_000:
        par[find(u)] = find(v)
for i in s:
    for g in {I[i][3], *[one[f][i] for f in one if i in one[f]]}:
        par[find(i)] = find("g" + g)
bl = pd.Series({i: find(i) for i in C.index}); x = pd.DataFrame({"a": bl, "b": C.block}); check("blocks equal", x.groupby("a").b.nunique().max() == 1 and x.groupby("b").a.nunique().max() == 1)

# 2 estimates
near_rank = K.sort_values(["id", "dbody", "dtss", "gene"]).groupby("id").cumcount().sort_index().to_numpy(); key = pd.MultiIndex.from_frame(K[["id", "gene"]])


def credit(score, ms):
    d = pd.DataFrame({"id": K.id, "s": np.where(np.isfinite(score), score, -9.0), "n": near_rank}).sort_values(["id", "s", "n"], ascending=[True, False, True], kind="stable"); r = (d.groupby("id").cumcount() + 1).sort_index().to_numpy(); return (r == 1) * 1.0 if ms == "top-1 accuracy" else 1.0 / r


def est(a, b, q, seed=11, nb=6000):
    """a, b: fits x loci of frame q. Each labelled gene once; blocks and fits resampled."""
    w = 1 / q.gene.map(q.gene.value_counts()).to_numpy(); o = 100 * (a - b); rng = np.random.default_rng(seed); u, b_ = np.unique(bl[q.index].to_numpy(str), return_inverse=True); n = len(u); S = np.stack([np.bincount(b_, w * v, minlength=n) for v in o]); W = np.bincount(b_, w, minlength=n); dr = np.empty(nb)
    for i in range(nb):
        j = rng.integers(n, size=n); dr[i] = S[rng.integers(len(S), size=len(S))].mean(0)[j].sum() / W[j].sum()
    m = lambda v: float((100 * v * w).sum() / w.sum() / len(v)); return {"loci": len(q), "genes": int(q.gene.nunique()), "A": m(a), "B": m(b), "O": m(a - b), "ci": [float(v) for v in np.percentile(dr, [2.5, 97.5])]}  # noqa: E731


def compare(name, v, s):
    for f in ("loci", "genes"):
        check(f"{name} | {f}", v[f] == s[f])
    for f in "ABO":
        check(f"{name} | {f}", abs(v[f] - s[f]["est"]) < 0.01)
    check(f"{name} | interval ends", all(abs(v["ci"][i] - s["O"]["ci"][i]) < max(0.4, 0.04 * (v["ci"][1] - v["ci"][0])) for i in (0, 1))); c = v["ci"]; w = "replicates" if c[0] > 0 else "opposite" if c[1] < 0 else "null" if c[1] < 2 else "undecided"
    if "word" in s:
        check(f"{name} | word", w == s["word"])


E = {}; cred = {}; locus = np.arange(len(C)); order = pd.Series(locus, index=C.index); P = z["partner"]
for ms in A0:
    for a in ("FULL", "no_Q", "no_E", "no_S", "no_P", "FULL_x", "no_Q_x", "MOVED"):
        cred[a] = np.stack([credit(v, ms) for v in z[a]])
    at = lambda a, q, col: cred[a][:, key.get_indexer(pd.MultiIndex.from_arrays([q.index, q[col]]))]; gain = lambda q, col, f, n: at(f, q, col) - at(n, q, col)  # noqa: E731
    for nm, k, n in (("all QTL", "any", "no_Q"), ("eQTL", "eqtl", "no_E"), ("sQTL", "sqtl", "no_S"), ("pQTL", "pqtl", "no_P")):
        q = C[C[f"call_{k}"].notna()]; a, b = gain(q, f"call_{k}", "FULL", n), gain(q, "gene", "FULL", n); S = A0[ms]["cells"][nm]; sub = {"all": np.ones(len(q), bool), "labelled gene did not carry F63": q.new_F63.to_numpy(bool)}
        if k == "any":
            top = pd.Series((a - b).mean(0)).groupby(q.gene.to_numpy()).mean().sort_values(ascending=False); sub |= {"without a pQTL call": (q.n_pqtl == 0).to_numpy(), "studies without UK Biobank": ~q.ukb.to_numpy(bool)}; cut = top.iloc[4]; sub["post hoc: without the block that lowers it most"] = (bl[q.index] != pd.Series(((a - b).mean(0)) / q.gene.map(q.gene.value_counts()).to_numpy()).groupby(bl[q.index].to_numpy()).sum().idxmin()).to_numpy()
            if top.iloc[5] < cut - 1e-9:  # only when the five genes are unambiguous
                sub["without the 5 genes that favour it most"] = ~q.gene.isin(top.index[:5]).to_numpy()
            v = est(gain(q, "call_any", "FULL_x", "no_Q_x"), gain(q, "gene", "FULL_x", "no_Q_x"), q); compare(f"{ms} | training rows of new studies left out", v, S["training rows of new studies left out"]); E[f"{ms} | training rows of new studies left out"] = v
            h = q[(P[0] >= 0)[order[q.index]]]; pr = P[:, order[h.index]]; am = np.take_along_axis(cred["MOVED"], pr, 1) - np.take_along_axis(cred["no_Q"], pr, 1); bm = gain(h, "gene", "MOVED", "no_Q"); v = est(am, bm, h); s = S["built-in reference"]["all loci with a swap partner"]; compare(f"{ms} | swap reference", v, {"loci": s["loci"], "genes": s["genes"], "A": s["A moved"], "B": s["B moved"], "O": s["O moved"]}); E[f"{ms} | swap reference"] = v
        for u, m in sub.items():
            v = est(a[:, m], b[:, m], q[m]); compare(f"{ms} | {nm} | {u}", v, S[u]); E[f"{ms} | {nm} | {u}"] = v
cred.clear()

# 3 refit
cfg, hp = json.load(open(MD / "config.json")), json.load(open(MD / "metrics.json"))["hyperparameters"]; F = cfg["features"]; QF = [f for f in F if "Qtl" in f]; check("14 QTL features", len(QF) == 14); ids = pa.array(list(I)); parts = []
for f in glob.glob(str(D / "l2g_feature_matrix/*.parquet")):
    parts.append(pq.read_table(f, columns=["credibleSetId", "geneId", *F], filters=pc.field("credibleSetId").isin(ids) & (pc.field("isProteinCoding") == 1)).to_pandas())  # the release's own protein-coding flag, as the released model
X = pd.concat(parts, ignore_index=True).set_index(["credibleSetId", "geneId"]).reindex(key); have = X[F[0]].notna().to_numpy(); check("same candidates have features", (have == np.isfinite(z["FULL"][0])).all()); X = X[F].to_numpy(np.float32); chrom = K.id.map(C.chromosome).to_numpy(str); tr = pd.read_parquet(MD / "train.parquet")
t = pq.read_table(D / "credible_set/00000000.parquet", columns=["id", "chromosome"], filters=pc.field("id").isin(pa.array(sorted(set(tr.credibleSetId)), pa.large_string()))).to_pandas().set_index("id").chromosome.astype(str); tr["c"] = tr.credibleSetId.map(t)


def fit(seed, cols, moved=None):
    """Leave-one-chromosome-out scores on every candidate row; with moved, also of that second matrix."""
    j = [F.index(f) for f in cols]; s = np.full((2, len(K)), -np.inf, np.float32)
    for c in np.unique(chrom):
        d = tr[tr.c != c]; n = d.groupby("associationUnitId").credibleSetId.nunique(); w = np.minimum(1, np.sqrt(5 / d.associationUnitId.map(n).to_numpy(float))); m = xgb.XGBClassifier(**dict(hp, random_state=seed), n_jobs=1).fit(d[cols].to_numpy(np.float32), d.goldStandardSet.to_numpy(np.int32), sample_weight=w / w.mean()); u = np.nonzero((chrom == c) & have)[0]; s[0, u] = m.predict_proba(X[u][:, j])[:, 1]
        if moved is not None:
            s[1, u] = m.predict_proba(moved[u][:, j])[:, 1]
    return s


Y = X.copy(); qi = [F.index(f) for f in QF]
for i, (l, g) in enumerate(C.call_any.items()):
    if isinstance(g, str) and P[0, i] >= 0:
        a, b = key.get_loc((l, g)), P[0, i]; check("swap partner is another candidate of the locus", K.id[b] == l and b != a) if (K.id[b] != l or b == a) else None; Y[a, qi], Y[b, qi] = X[b, qi], X[a, qi]
noq = [f for f in F if f not in QF]; jobs = [(101, F, Y), (101, noq, None)] + [(s_, c, None) for s_ in range(201, 207) for c in (F, noq)]
with ThreadPoolExecutor(4) as pool:
    fits = list(pool.map(lambda a: fit(*a), jobs))
dev = lambda a, b: float(np.abs(a[have] - b[have]).max()); d_ = {"FULL": dev(fits[0][0], z["FULL"][0]), "MOVED": dev(fits[0][1], z["MOVED"][0]), "no_Q": dev(fits[1][0], z["no_Q"][0])}; out["largest score difference, seed 101"] = d_  # noqa: E731
for a, v in d_.items():
    check(f"seed 101 gives the stored scores: {a}", v < 1e-6)
q = C[C.call_any.notna()]; ic, il = (key.get_indexer(pd.MultiIndex.from_arrays([q.index, q[c]])) for c in ("call_any", "gene")); out["six other seeds"] = {}
for ms in A0:
    f, n = (np.stack([credit(fits[2 + 2 * i + o][0], ms) for i in range(6)]) for o in (0, 1)); v = est((f - n)[:, ic], (f - n)[:, il], q); s = A0[ms]["cells"]["all QTL"]["all"]; out["six other seeds"][ms] = v; check(f"{ms} | O of six other seeds inside the stored interval", s["O"]["ci"][0] <= v["O"] <= s["O"]["ci"][1])
json.dump({"result": "VERIFIED" if not bad else "DIFFERENCES", "differences": bad, "checks": sum(v is True for v in out.values()), "detail": out, "recomputed": E}, open(O / "verify.json", "w"), indent=1); print("VERIFIED" if not bad else "DIFFERENCES", *bad, sep="\n"); print(sum(v is True for v in out.values()), "checks passed", d_, json.dumps(out["six other seeds"]))
for k, v in E.items():
    print(f"{k:75s}", v["loci"], v["genes"], {a: round(v[a], 2) for a in "ABO"}, np.round(v["ci"], 2).tolist())
