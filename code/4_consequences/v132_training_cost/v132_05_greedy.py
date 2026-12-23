"""v132_05 — cS2G combination weights fitted freely on labels (Amendment 39, sixth model of the family; low power is known from Amendment 34). Weights are found by the coordinate search described by Gazal 2022 (start: Exon 1, all others 0; one weight at a time on their 33 values;
keep the best; stop when nothing improves), with top-1 accuracy on the tuning genes as the goal. LITTLE: little-shared labels of another type; QTL: GTEx eQTL labels (UKB loci), the evidence cS2G uses. Same genes and loci per gene, held-out groups, ties and test labels as v132_03.
Writes results/v132_training_cost/cost_cs2gfit.json. Usage: v132_05_greedy.py [--time]

Reproduction (see reproduce/manifest.yaml):
  Result: results/v132_training_cost/ (F59, F60); amendments named in its code: Amendment 39, Amendment 38, Amendment 34, Amendment 41.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v122_second_method, v127_selection_cost, v128_third_method, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_05_greedy.py  (log logs/v132_05_greedy.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v132/v132_05_greedy.py
End of reproduction notes.
"""
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v132_training_cost"; sys.path[:0] = [str(Path(__file__).resolve().parent), str(REPO / "code/2_evidence_sharing/v122_second_method"), str(REPO / "code/1_core/v105_v117_frozen_label_tests"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v132_03_train as T3  # noqa: E402
import v132_04_choose as T4  # noqa: E402

VALS = [round(i / 10, 1) for i in range(26)] + [5, 7.5, 10, 25, 50, 75, 100.0]; NS, R, G = 20, 400, {}


def setup():
    from v122_lib import K
    M = pd.read_parquet(OUT / "master.parquet", columns=["studyLocusId", "gene", "dbody", "dtss"]); P = pd.read_parquet(OUT / "rows.parquet"); P = P[P.type.isin([*T3.LITTLE, "GTEX"])].reset_index(drop=True); L = pd.read_parquet(OUT / "links.parquet"); L = L[L.studyLocusId.isin(set(P.studyLocusId))]; M = M[M.studyLocusId.isin(set(P.studyLocusId))]; L = L.merge(M.assign(cand=True), on=["studyLocusId", "gene"], how="left"); L["cand"] = L.cand.notna(); L = L.sort_values(["studyLocusId", "vid", "snp"]).reset_index(drop=True); A = L[K].to_numpy(float); ok = set(L.studyLocusId[L.cand & (A > 0).any(1) & (L.pip > 0)]); P = P[P.studyLocusId.isin(ok)].reset_index(drop=True); U, P = T4.units(P)
    D = {}  # one small table per locus
    L["e"] = L.groupby(["vid", "snp"], sort=False).ngroup(); L["tb"] = L.dbody * 1e8 + L.dtss; col = {k: L[k].to_numpy() for k in ("e", "pip", "cand", "gene", "tb")}; s = L.studyLocusId.to_numpy(); c = np.r_[0, np.nonzero(s[1:] != s[:-1])[0] + 1, len(s)]
    for a, b in zip(c[:-1], c[1:]):
        if s[a] in ok:
            k = col["cand"][a:b].astype(bool); g, gi = np.unique(col["gene"][a:b][k].astype(str), return_inverse=True); tb = np.zeros(len(g)); tb[gi] = col["tb"][a:b][k]; D[s[a]] = (A[a:b], np.unique(col["e"][a:b], return_inverse=True)[1], col["pip"][a:b], k, g, gi, tb)
    G.update(D=D, P=P, U=U, ty=U.type.to_numpy(), gr=U.group.to_numpy(), rows=[np.nonzero(P.u.to_numpy() == u)[0] for u in range(len(U))], sl=P.studyLocusId.to_numpy(), gene=P.gene.to_numpy(str)); G["nr"] = np.array([len(x) for x in G["rows"]])


class Set:
    """The links of a list of label rows, stacked, so that one weight vector is scored in one pass."""

    def __init__(self, rows):
        D = [G["D"][G["sl"][r]] for r in rows]; ne = np.cumsum([0] + [d[1].max() + 1 for d in D]); ng = np.cumsum([0] + [len(d[4]) for d in D]); self.A = np.vstack([d[0] for d in D]); self.e = np.concatenate([d[1] + a for d, a in zip(D, ne)]); self.pip = np.concatenate([d[2] for d in D]); self.k = np.concatenate([d[3] for d in D]); self.g = np.concatenate([d[5] + a for d, a in zip(D, ng)]); self.tb = np.concatenate([d[6] for d in D]); self.st = ng[:-1]; self.n = np.diff(ng); self.nl = ng[-1]; self.hit = np.array([a + (np.flatnonzero(d[4] == G["gene"][r])[0] if (d[4] == G["gene"][r]).any() else -10**9) for r, d, a in zip(rows, D, ng)])

    def credit(self, w):
        s = self.A @ w; t = np.bincount(self.e, s); z = np.bincount(self.g, (self.pip * np.round(s / np.maximum(t[self.e], 1.0), 3))[self.k], self.nl); mx = np.repeat(np.maximum.reduceat(z, self.st), self.n); top = (z > 1e-12) & (z >= mx * (1 - 1e-12)); d = np.where(top, self.tb, np.inf); best = np.minimum.reduceat(d, self.st); h = np.maximum(self.hit, 0); return ((self.hit >= 0) & top[h] & (self.tb[h] == best)).astype(float)


def fit(rows, wt):
    S = Set(rows); w = np.zeros(7); w[0] = 1; f = lambda w: float(S.credit(w) @ wt); best = f(w)  # noqa: E731
    while True:
        z = [(f(np.where(np.arange(7) == k, v, w)), -k, v) for k in range(7) for v in VALS if v != w[k]]; b, k, v = max(z, key=lambda q: q[0])
        if b <= best + 1e-9:
            return w
        best = b; w = w.copy(); w[-k] = v


def job(a):
    seed, r = a; rng = np.random.default_rng([seed, r + 1, 55]); w = None if r < 0 else G["wb"][r]; nu = len(G["U"]); C = np.full((2, nu), np.nan); W = [[], []]; ty, gr = G["ty"], G["gr"]; nr = G["nr"]
    for T in T3.PRIM:
        for g in range(8):
            tu = np.nonzero((ty == T) & (gr == g))[0]
            if not len(tu):
                continue
            pool = lambda t: (lambda p: p if w is None else np.repeat(p, w[p]))(np.nonzero(np.isin(ty, t) & (gr != g))[0]); u0 = rng.permutation(pool(T3.LITTLE[T]))[:T3.M]; c0 = np.minimum(nr[u0], T3.CAP); te = np.concatenate([G["rows"][u] for u in tu]); S = Set(te); n = np.repeat(np.arange(len(tu)), nr[tu])  # noqa: E731,B023
            for i, u in enumerate((u0, T3.match(rng, pool(["GTEX"]), nr, c0))):
                x = fit(np.concatenate([rng.permutation(G["rows"][a])[:b] for a, b in zip(u, c0)]), np.repeat(1 / np.minimum(nr[u], c0), np.minimum(nr[u], c0)) / len(u)); C[i, tu] = np.bincount(n, S.credit(x)) / nr[tu]; W[i].append(x)
    return (seed, r), C, np.array(W)


if __name__ == "__main__":
    setup(); U = G["U"]; print(U.groupby("type").size().to_dict(), flush=True)
    if "--time" in sys.argv:
        t = time.time(); job((1, -1)); print("seconds for one seed", round(time.time() - t, 1)); sys.exit()
    rng = np.random.default_rng(20261461); cl, inv = np.unique(U.cl, return_inverse=True); wb = G["wb"] = np.array([np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl))[inv] for _ in range(R)]); k = np.isin(G["ty"], T3.PRIM)
    with mp.get_context("fork").Pool(int(os.environ.get("V132_PROC", 8))) as p:
        z = list(p.imap_unordered(job, [(700 + s, -1) for s in range(NS)] + [(750, r) for r in range(R)], chunksize=1))
    pt = np.mean([x[1] for x in z if x[0][1] < 0], 0)[:, k]; n = U.n.to_numpy(float)[k]; B = {x[0][1]: x[1][:, k] for x in z if x[0][1] >= 0}; res = {"genes": int(k.sum()), "clusters": int(U.cl[k].nunique())}
    for v, wt in (("genes_once", np.ones(k.sum())), ("rows_once", n)):
        d = np.array([100 * ((B[r][0] - B[r][1]) * wt * wb[r][k]).sum() / (wt * wb[r][k]).sum() for r in range(R)]); ci = [float(x) for x in np.percentile(d, [2.5, 97.5])]; res[v] = {"accuracy": {a: float(100 * (pt[i] * wt).sum() / wt.sum()) for i, a in enumerate(("LITTLE", "QTL"))}, "contrasts": {"cost": {"est": float(100 * ((pt[0] - pt[1]) * wt).sum() / wt.sum()), "ci95": ci, "sd": float(d.std(ddof=1)), "word": T3.word(*ci)}}}
    W = np.concatenate([x[2] for x in z if x[0][1] < 0], 1); res["median_weights"] = {a: np.median(W[i], 0).tolist() for i, a in enumerate(("LITTLE", "QTL"))}; res["share_gtex_above_exon"] = {a: float((W[i][:, 2] > W[i][:, 0]).mean()) for i, a in enumerate(("LITTLE", "QTL"))}
    json.dump({"model": "cs2gfit", "seeds": NS, "boot": R, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "results": {"PRIMARY": res}}, open(OUT / "cost_cs2gfit.json", "w"), indent=1); print("finished")
