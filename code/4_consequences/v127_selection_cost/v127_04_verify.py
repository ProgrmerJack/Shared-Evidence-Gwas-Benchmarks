"""v127_04 — separate recomputation of Amendment 34, and its registered sensitivity with the authors' own optimiser. Shares no code with v127_02 / v127_03; reads rows.parquet, links.parquet, the list of weight vectors and the released L2G files.
 cs2g: own locus scores for every setting, own gene clusters, own tuning draws and bootstrap.   l2g: own features, native xgboost fits (same seeds), own blends, the rest as for cs2g.
 greedy: weights found by the coordinate search described by Gazal 2022 (start: Exon 1, others 0; one weight raised at a time on their 33-value grid, or lowered; keep the best; stop when nothing improves), with top-1 accuracy on the tuning genes as the goal.
Writes results/v127_selection_cost/verify_<part>.json. Usage: v127_04_verify.py <cs2g|l2g|greedy>

Reproduction (see reproduce/manifest.yaml):
  Result: results/v127_selection_cost/ (F49, F51); amendments named in its code: Amendment 34, Amendment 7.
  Raw inputs named in this file or its imports: Data/ot_25_12/l2g_feature_matrix, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_04_verify.py greedy  (log logs/v127_04_greedy.log; runtime not recorded)
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_04_verify.py l2g  (log logs/v127_04_l2g_filtered.log; runtime not recorded)
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_04_verify.py cs2g  (log logs/v127_04_cs2g_filtered.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v127/v127_04_verify.py
End of reproduction notes.
"""
import glob
import itertools
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v127_selection_cost" / os.environ.get("V127_SET", "")
S7 = ["Exon", "Promoter", "GTeX_Finemapped", "eQTLGen_Finemapped", "EpiMap", "ABC", "Cicero"]
TEST = {"BURDEN": ["CRISPRI", "METAB"], "CRISPRI": ["BURDEN", "CODING_IND", "METAB"], "METAB": ["BURDEN", "CODING_IND", "CRISPRI"]}
SH = {"cs2g": ["GTEX"], "l2g": ["EQTL", "SQTL", "PQTL"]}; M, K, B = 250, 200, 1000


def design(D):
    """D: rows with type, gene, chromosome, body, cluster key and one credit column block Y (rows x settings)."""
    e = D.explode("body"); g, ix = pd.factorize(pd.concat([e.gene, e.body])); n = len(ix); a = connected_components(coo_matrix((np.ones(len(e)), (g[:len(e)], g[len(e):])), shape=(n, n)), directed=False)[1]; return D.gene.map(dict(zip(ix, a))).to_numpy()


def cost(D, Y, fam, B=B):
    D = D.reset_index(drop=True); D["cluster"] = design(D); key = D.groupby(["type", "gene"], sort=False).ngroup().to_numpy(); nu = key.max() + 1; agg = csr_matrix((np.ones(len(D)), (key, np.arange(len(D)))), shape=(nu, len(D))); size = np.asarray(agg.sum(1)).ravel(); C = (agg @ Y) / size[:, None]
    u = D.drop_duplicates(["type", "gene"]).reset_index(drop=True); near = D.groupby(key)["rank"].apply(lambda x: (x == 0).mean() >= .5).to_numpy(); ins = D.groupby(key).d_called.apply(lambda x: (x == 0).mean() >= .5).to_numpy(); cod = D.groupby(key).coding_in_set.mean().to_numpy() >= .5; st = np.where(near, np.where(ins, "in", "out"), "far").astype(object) + np.where(cod, "c", "n")
    rng = np.random.default_rng(99); cid, cinv = np.unique(u.cluster, return_inverse=True); ty, ch = u.type.to_numpy(), u.chromosome.to_numpy()

    def tune(samples):
        s = csr_matrix((np.ones(samples.size), (np.repeat(np.arange(len(samples)), samples.shape[1]), samples.ravel())), shape=(len(samples), nu)) @ C; b = np.abs(s - s.max(1)[:, None]) < 1e-6 * samples.shape[1]; return b / b.sum(1)[:, None]

    def draw(pool, w, n, like=None):
        bag = pool[np.repeat(np.arange(len(pool)), w[pool])]
        if like is None:
            return rng.choice(bag, n, replace=len(bag) < n)
        return np.concatenate([rng.choice(bag[st[bag] == s], k, replace=(st[bag] == s).sum() < k) for s, k in zip(*np.unique(st[like], return_counts=True))])
    W = np.vstack([np.ones(nu, int)] * 1 + [rng.multinomial(len(cid), np.full(len(cid), 1 / len(cid)))[cinv] for _ in range(B)]); A = {k: np.zeros(nu) for k in ("L", "S", "X", "P")}; num = {k: np.zeros(B) for k in A}; den = np.zeros(B); by = {}
    for t, lit in TEST.items():
        for c in np.unique(ch[ty == t]):
            te = np.nonzero((ty == t) & (ch == c))[0]; pl, ps = np.nonzero(np.isin(ty, lit) & (ch != c))[0], np.nonzero(np.isin(ty, SH[fam]) & (ch != c))[0]; dr = {"L": [], "S": [], "X": []}; wi = [0] * K + list(range(1, B + 1))
            for r in wi:
                w = W[r]; m = min(M, w[pl].sum(), w[ps].sum()); l = draw(pl, w, m); dr["L"].append(l); dr["S"].append(draw(ps, w, m)); dr["X"].append(draw(ps, w, m, l))
            for a, x in dr.items():
                f = np.vstack([tune(np.array([y])) for y in x]) if len({len(y) for y in x}) > 1 else tune(np.array(x)); acc = f @ C[te].T; A[a][te] = acc[:K].mean(0); num[a] += (acc[K:] * W[1:, te]).sum(1)
            A["P"][te] = C[te, 0]; num["P"] += (C[te, 0] * W[1:, te]).sum(1); den += W[1:, te].sum(1)
    k = np.isin(ty, list(TEST)); o = {"genes": int(k.sum()), "clusters": int(len(np.unique(u.cluster[k]))), "accuracy": {a: 100 * float(v[k].mean()) for a, v in A.items()}}
    for n, (a, b) in {"LITTLE - SHARED": "LS", "LITTLE - MATCHED": "LX", "PUBLISHED - SHARED": "PS", "LITTLE - PUBLISHED": "LP"}.items():
        o[n] = {"est": 100 * float((A[a] - A[b])[k].mean()), "ci95": [100 * float(q) for q in np.percentile((num[a] - num[b]) / den, [2.5, 97.5])], **{t: 100 * float((A[a] - A[b])[ty == t].mean()) for t in TEST}}
    return o


def load_rows(types, nameable):
    D = pd.read_parquet(OUT / "rows.parquet"); D = D[D.type.isin(types)]; return D[D.studyLocusId.isin(nameable)].reset_index(drop=True)


class CS:
    """Score of gene g at a locus: sum over variants of PIP x round(w.v / max(1, sum over genes of w.v), 3)."""

    def __init__(self, types):
        L = pd.read_parquet(OUT / "links.parquet"); R = pd.read_parquet(OUT / "rows.parquet", columns=["studyLocusId", "cands", "type"]); R = R[R.type.isin(types)].drop_duplicates("studyLocusId"); L = L[L.studyLocusId.isin(set(R.studyLocusId))].reset_index(drop=True); c = R.explode("cands"); c["cand"] = True; L = L.merge(c[["studyLocusId", "cands", "cand"]].rename(columns={"cands": "gene"}), on=["studyLocusId", "gene"], how="left"); L["cand"] = L.cand.notna()
        self.v = L[S7].to_numpy(np.float64); self.e = L.groupby(["vid", "snp"], sort=False).ngroup().to_numpy(); self.pip = L.pip.to_numpy(); self.c = L.cand.to_numpy(); q = L[self.c]; self.p = q.groupby(["studyLocusId", "gene"], sort=True).ngroup().to_numpy(); self.t = q[["studyLocusId", "gene"]].drop_duplicates().sort_values(["studyLocusId", "gene"]).reset_index(drop=True); self.l, self.ls = pd.factorize(self.t.studyLocusId)
        tot = np.zeros(len(self.ls)); np.maximum.at(tot, self.l, np.maximum.reduce([self.score(x) for x in np.eye(7)])); self.ok = set(self.ls[tot > 1e-12])

    def score(self, w):
        r = self.v @ w; n = np.bincount(self.e, r); z = self.pip * np.round(r / np.where(n[self.e] > 1, n[self.e], 1), 3); return np.bincount(self.p, z[self.c], len(self.t))

    def index(self, D):
        m = {k: i for i, k in enumerate(zip(self.t.studyLocusId, self.t.gene))}; lo = {s: i for i, s in enumerate(self.ls)}; return np.array([m.get(k, -1) for k in zip(D.studyLocusId, D.gene)]), np.array([lo[s] for s in D.studyLocusId])

    def credit(self, w, ix):
        s = self.score(w); mx = np.zeros(len(self.ls)); np.maximum.at(mx, self.l, s); top = (s > 1e-12) & (s >= mx[self.l] * (1 - 1e-12)); n = np.bincount(self.l, top, len(self.ls)); g, lo = ix; return np.where((g >= 0) & top[g], 1 / np.maximum(n[lo], 1), 0.0)


def part_cs2g():
    S = CS([*TEST, "CODING_IND", "GTEX"]); D = load_rows([*TEST, "CODING_IND", "GTEX"], S.ok); ix = S.index(D); G = np.load(OUT / "grid_cs2g.npz", allow_pickle=False)["G"]; Y = np.empty((len(D), len(G)), np.float32)
    for j, w in enumerate(G):
        Y[:, j] = S.credit(w, ix)
    return cost(D, Y, "cs2g")


def part_l2g():
    import xgboost as xgb
    MD = REPO / "Data/ot_l2g_model_25_12"; feats = json.load(open(MD / "config.json"))["sklearn"]["columns"][3:]; tr = pd.read_parquet(MD / "train.parquet"); D = load_rows([*TEST, "CODING_IND", *SH["l2g"]], set(pd.read_parquet(OUT / "rows.parquet", columns=["studyLocusId"]).studyLocusId)); need = sorted(set(D.studyLocusId)); X = []
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))):
        X.append(ds.dataset(f).to_table(columns=["studyLocusId", "geneId", *feats], filter=ds.field("studyLocusId").isin(need)).to_pandas().astype({x: "float32" for x in feats}))
    X = pd.concat(X, ignore_index=True); c = D.drop_duplicates("studyLocusId"); ex = c[["studyLocusId", "chromosome", "cands"]].explode("cands").rename(columns={"cands": "geneId"}); X = X.merge(ex, on=["studyLocusId", "geneId"], how="inner").sort_values(["studyLocusId", "geneId"]).reset_index(drop=True)
    ids = set(tr.studyLocusId); cs = [ds.dataset(f).to_table(columns=["studyLocusId", "chromosome"], filter=ds.field("studyLocusId").isin(sorted(ids))).to_pandas() for f in sorted(glob.glob(str(cred_dir() / "*.parquet")))]; tc = tr.studyLocusId.map(pd.concat(cs).drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.astype(str)).to_numpy()
    pos = [f for f in feats if f.startswith("distance") or f in ("geneCount500kb", "proteinGeneCount500kb", "credibleSetConfidence")]; vep = [f for f in feats if f.startswith("vep")]; q = [f for f in feats if "Coloc" in f]; keep = lambda *d: [f for f in feats if f in set(sum(d, []))]  # noqa: E731
    sets = [keep(pos, vep, q), pos, vep, q, keep(pos, vep), keep(pos, q), keep(vep, q), *[keep(pos, vep, [f for f in q if not f.startswith(p)]) for p in ("pQtl", "eQtl", "sQtl")]]; sets = [keep(s) for s in sets]
    base = {"objective": "binary:logistic", "subsample": .8, "colsample_bytree": .8, "scale_pos_weight": .8, "eta": .05, "nthread": 1}; regs = [{"max_depth": 5, "min_child_weight": 10, "alpha": 1, "lambda": 1}, {"max_depth": 8, "min_child_weight": 2, "alpha": 0, "lambda": .5}, {"max_depth": 2, "min_child_weight": 50, "alpha": 5, "lambda": 10}]; y = tr.goldStandardSet.to_numpy(); ch = X.chromosome.to_numpy()
    P = np.zeros((3, 10, len(X)))

    def fit(a):
        r, s, seed, k = a; t = tc != k; m = ch == k; b = xgb.train({**base, **regs[r], "seed": seed}, xgb.DMatrix(tr.loc[t, sets[s]].to_numpy(np.float32), y[t]), 100); return r, s, m, b.predict(xgb.DMatrix(X.loc[m, sets[s]].to_numpy(np.float32)))
    with ThreadPoolExecutor(6) as e:
        for r, s, m, p in e.map(fit, itertools.product(range(3), range(10), (101, 102, 103), sorted(set(ch)))):
            P[r, s, m] += p / 3
    Z = np.log(np.clip(P, 1e-6, 1 - 1e-6)) - np.log(1 - np.clip(P, 1e-6, 1 - 1e-6)); cols = [Z[r, s] for r in range(3) for s in range(10)] + [a / 10 * Z[r, 1] + b / 10 * Z[r, 2] + (10 - a - b) / 10 * Z[r, 3] for r in range(3) for a in range(11) for b in range(11 - a)]
    l, ls = pd.factorize(X.studyLocusId); gi = {k: i for i, k in enumerate(zip(X.studyLocusId, X.geneId))}; li = {s: i for i, s in enumerate(ls)}; g = np.array([gi.get(k, -1) for k in zip(D.studyLocusId, D.gene)]); print('called gene without L2G features (credit 0):', (g < 0).sum(), flush=True); lo = np.array([li[s] for s in D.studyLocusId]); Y = np.empty((len(D), len(cols)), np.float32)
    for j, s in enumerate(cols):
        mx = np.full(len(ls), -np.inf); np.maximum.at(mx, l, s); top = s >= mx[l] - np.abs(mx[l]) * 1e-12; Y[:, j] = np.where(g >= 0, top[g], 0) / np.bincount(l, top)[lo]
    return cost(D, Y, "l2g")


def cred_dir():
    return Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction/credible_set_25.12"


H = {}
VALS = np.array([round(i / 10, 1) for i in range(26)] + [5, 7.5, 10, 25, 50, 75, 100.0])


def greedy_one(a):
    t, c, seed = a; S, D, u, rows_of = H["x"]; rng = np.random.default_rng([11, list(TEST).index(t), int(c), seed]); out = []; ty, ch = u.type.to_numpy(), u.chromosome.to_numpy(); te = np.nonzero((ty == t) & (ch == c))[0]
    for types in (TEST[t], SH["cs2g"]):
        pool = np.nonzero(np.isin(ty, types) & (ch != c))[0]; m = min(M, len(pool), (np.isin(ty, TEST[t]) & (ch != c)).sum()); pick = rng.choice(pool, m, replace=False); r = np.concatenate([rows_of[i] for i in pick]); wt = np.concatenate([np.full(len(rows_of[i]), 1 / len(rows_of[i])) for i in pick]) / m; T = sub(S, D, r); f = lambda w: float(T.credit(w, T.ix) @ wt)  # noqa: E731,B023
        w = np.zeros(7); w[0] = 1; best = f(w)
        while True:
            z = [(f(np.where(np.arange(7) == k, v, w)), k, v) for k in range(7) for v in VALS if v != w[k]]; mx = max(z, key=lambda q: q[0])
            if mx[0] <= best + 1e-9:
                break
            best = mx[0]; w[mx[1]] = mx[2]
        r = np.concatenate([rows_of[i] for i in te]); T = sub(S, D, r); cr = pd.Series(T.credit(w, T.ix)).groupby(np.repeat(te, [len(rows_of[i]) for i in te])).mean(); out.append((w.tolist(), cr.to_dict()))
    return t, c, seed, out


def sub(S, D, r):
    """The link table cut to the loci of rows r."""
    d = D.iloc[r]; keep = np.isin(S.link_locus, d.studyLocusId.unique()); T = CS.__new__(CS); T.v, T.pip, T.c = S.v[keep], S.pip[keep], S.c[keep]; T.e = np.unique(S.e[keep], return_inverse=True)[1]; p = S.p_full[keep][T.c]; a, T.p = np.unique(p, return_inverse=True); T.t = S.t.iloc[a].reset_index(drop=True); T.l, T.ls = pd.factorize(T.t.studyLocusId); T.ix = T.index(d); return T


def part_greedy(n=10):
    S = CS([*TEST, "CODING_IND", "GTEX"]); D = load_rows([*TEST, "CODING_IND", "GTEX"], S.ok); L = pd.read_parquet(OUT / "links.parquet", columns=["studyLocusId"]); S.link_locus = L.studyLocusId[L.studyLocusId.isin(set(pd.read_parquet(OUT / "rows.parquet").query("type in @t", local_dict={"t": [*TEST, "CODING_IND", "GTEX"]}).studyLocusId))].to_numpy(); S.p_full = np.full(len(S.c), -1); S.p_full[S.c] = S.p; assert len(S.link_locus) == len(S.c)
    k = D.groupby(["type", "gene"], sort=False).ngroup().to_numpy(); u = D.drop_duplicates(["type", "gene"]).reset_index(drop=True); o = np.argsort(k, kind="stable"); rows_of = np.split(o, np.cumsum(np.bincount(k))[:-1]); H["x"] = (S, D, u, rows_of); D["cluster"] = design(D); u["cluster"] = D.cluster.to_numpy()[[r[0] for r in rows_of]]
    jobs = [(t, c, s) for t in TEST for c in sorted(set(u.chromosome[u.type == t])) for s in range(n)]; A = np.zeros((2, n, len(u))); W = [[], []]
    import multiprocessing as mp
    with ProcessPoolExecutor(6, mp_context=mp.get_context("fork")) as e:
        for t, c, s, out in e.map(greedy_one, jobs, chunksize=4):
            for i, (w, cr) in enumerate(out):
                W[i].append(w); A[i, s, list(cr)] = list(cr.values())
    te = u.type.isin(TEST).to_numpy(); d = (A[0] - A[1]).mean(0)[te]; cl = np.unique(u.cluster[te], return_inverse=True)[1]; rng = np.random.default_rng(5); q = np.bincount(cl, d); z = np.bincount(cl); b = [(lambda w: (w @ q) / (w @ z))(rng.multinomial(len(q), np.full(len(q), 1 / len(q)))) for _ in range(4000)]
    return {"draws": n, "genes": int(te.sum()), "accuracy": {"L": 100 * float(A[0].mean(0)[te].mean()), "S": 100 * float(A[1].mean(0)[te].mean())}, "LITTLE - SHARED": {"est": 100 * float(d.mean()), "ci95_tuning_fixed": [100 * float(v) for v in np.percentile(b, [2.5, 97.5])], **{t: 100 * float((A[0] - A[1]).mean(0)[(u.type == t).to_numpy()].mean()) for t in TEST}}, "median_weights": {n_: dict(zip(S7, np.median(np.array(W[i]), 0).tolist())) for i, n_ in enumerate(("LITTLE", "SHARED"))}, "share_gtex_above_exon": {n_: float(np.mean([w[2] > w[0] for w in W[i]])) for i, n_ in enumerate(("LITTLE", "SHARED"))}}


if __name__ == "__main__":
    p = sys.argv[1]; r = {"cs2g": part_cs2g, "l2g": part_l2g, "greedy": part_greedy}[p](); json.dump(r, open(OUT / f"verify_{p}.json", "w"), indent=1); print(json.dumps(r, indent=1))
