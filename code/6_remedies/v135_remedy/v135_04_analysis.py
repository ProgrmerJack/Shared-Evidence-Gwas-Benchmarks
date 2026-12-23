"""v135_04 — Amendment 42, outcomes. Modes: --selftest (words on constructed cases), --counts (label-free: rows, genes, pick changes, forecast half-widths), --dry (labels replaced by random candidates; scratch output), default = registered run, which stops if a frozen input has changed. The decoy check of part 0
failed its gate (Note 42a): no decoy pick is read here. Writes results/v135_remedy/{counts,analysis}.json.
A (R1) who may judge when a weight is chosen: evidence source A true or moved; weight chosen on UKB loci where A and B each name one gene, by A's own label (shared) or B's (cross); judged on little-shared labels of other chromosomes.
B (R3) decoy-trained models and evidence blends, chosen on loci with UK Biobank, confirmed on loci without. C (R2) verdict table: what does each benchmark say about each evidence family? Every labelled gene counts once.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_04_analysis.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_04_analysis.py
End of reproduction notes.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v135_lib as B  # noqa: E402

DRY, COUNTS = "--dry" in sys.argv, "--counts" in sys.argv; NB = 300 if DRY else 2000; NS = B.NS; MARGIN = 2.0; NAMES = {"l2g": "L2G 25.12", "flames": "FLAMES framework (37 features, refitted)", "cs2g": "cS2G"}


class Method:
    """Picks of one method and credit of label rows: credit(key, rows) -> rows x seeds (1 if the named gene is the labelled one)."""

    def __init__(self, m, P):
        self.m = m; self.z = np.load(B.OUT / f"picks_{m}.npz"); L = pd.read_parquet(B.OUT / f"loci_{m}.parquet"); self.V = B.master(set(L.studyLocusId)); assert (self.V.sl == L.studyLocusId.to_numpy(str)).all(); self.cache = {}; self.P = P[P.studyLocusId.isin(set(self.V.sl))].reset_index(drop=True); self.P["r"] = self.V.row(self.P.studyLocusId, self.P.gene); self.P = self.P[self.P.r >= 0].reset_index(drop=True); z = np.load(B.OUT / f"swaps_{m}.npz"); self.sw = {k: z[k] for k in z.files}

    def pick(self, key, j):
        k = f"{key}|{j}"; return self.z[k if k in self.z.files else key]

    def credit(self, key, rows):
        c = self.V.code[rows[:, 0]]; return np.stack([self.pick(key, j)[c] == rows[:, j if rows.shape[1] > 1 else 0] for j in range(NS)], 1).astype(np.float32)

    def dest(self, kind, r):
        if kind not in self.cache:
            self.cache[kind] = [self.V.dest("bystander", kind, j) for j in range(NS)]
        d = np.stack([x[r] for x in self.cache[kind]], 1); return d, (d != r[:, None]).all(1)

    def movable(self, kind, r):
        """Loci with at least two carriers, where evidence can move at all (Note 38a)."""
        e = self.V.elig[kind]; return np.bincount(self.V.code[e], minlength=len(self.V.sl))[self.V.code[r]] >= 2


class Boot:
    """Genes count once within a label type group; gene clusters and seeds are resampled together."""

    def __init__(self, P, by_type=False, seed=1):
        self.g = [np.nonzero(P.type.to_numpy() == t)[0] for t in sorted(set(P.type))] if by_type else [np.arange(len(P))]; cl = B.T.V.gene_clusters([sorted({a, *b}) for a, b in zip(P.gene, P.body)]); u, self.c = np.unique(cl, return_inverse=True); self.k = len(u); r = np.random.default_rng([20261504, seed]); self.W = r.multinomial(self.k, np.full(self.k, 1 / self.k), size=NB).astype(np.float32); self.S = r.multinomial(NS, np.full(NS, 1 / NS), size=NB) / NS; self.gene = P.gene.to_numpy(); self.n_genes = len(set(P.gene))

    def mean(self, Y, keep=None):
        o = 0
        for i in self.g:
            i = i if keep is None else i[keep[i]]; w = 1 / pd.Series(self.gene[i]).map(pd.Series(self.gene[i]).value_counts()).to_numpy(); t = np.zeros((self.k, NS)); np.add.at(t, self.c[i], Y[i] * w[:, None]); n = np.bincount(self.c[i], w, self.k); o = o + np.r_[100 * t.sum() / NS / n.sum(), 100 * ((self.W @ t) * self.S).sum(1) / np.maximum(self.W @ n, 1e-9)]
        return o / len(self.g)


def lohi(x, q=.05):
    return np.quantile(x[1:], [q / 2, 1 - q / 2])


# ---------------- A: who may judge when a weight is chosen
def choose(M, types, keyf, grid, judge, false, kind, aud):
    """Accuracy of every weight on the tuning loci -> per held-out group, replicate and move the chosen weight index (ties: the smallest weight)."""
    P = M.P[M.P.type == types].reset_index(drop=True); r = P.r.to_numpy(); rb = M.V.row(P.studyLocusId, P.gene_b); d, ok = M.dest(kind, r); ok &= rb >= 0; P, r, rb, d = P[ok].reset_index(drop=True), r[ok], rb[ok], d[ok]; rows = rb[:, None] if judge == "cross" else d if false else r[:, None]; C = np.stack([M.credit(keyf(g, false), rows) for g in grid], 1); gene = P.gene.to_numpy(); u, gi = np.unique(gene, return_inverse=True); w = 1 / np.bincount(gi)[gi]; T = np.zeros((len(u), len(grid), NS)); np.add.at(T, gi, C * w[:, None, None]); gr = P.groupby(gi).group.first().to_numpy(); W = np.vstack([np.ones(len(u)), np.random.default_rng(20261505).multinomial(len(u), np.full(len(u), 1 / len(u)), size=NB)]); aud[f"{types} {judge} {'false' if false else 'true'}"] = {"loci": len(P), "genes": len(u)}; o = {}
    for g in range(8):
        a = np.einsum("bu,uwj->bwj", W[:, gr != g], T[gr != g], optimize=True); o[g] = (a >= a.max(1, keepdims=True) - 1e-9).argmax(1)
    return o


def little_choice(M, keyf, grid, false, kind, Q):
    """The same choice on little-shared labels of loci with UK Biobank (the baseline of R4)."""
    P = Q[(Q.co == "UKB").to_numpy()].reset_index(drop=True); C = np.stack([M.credit(keyf(g, false), P.r.to_numpy()[:, None]) for g in grid], 1); u, gi = np.unique(P.gene, return_inverse=True); w = 1 / np.bincount(gi)[gi]; T = np.zeros((len(u), len(grid), NS)); np.add.at(T, gi, C * w[:, None, None]); gr = P.groupby(gi).group.first().to_numpy(); W = np.vstack([np.ones(len(u)), np.random.default_rng(20261506).multinomial(len(u), np.full(len(u), 1 / len(u)), size=NB)]); o = {}
    for g in range(8):
        a = np.einsum("bu,uwj->bwj", W[:, gr != g], T[gr != g], optimize=True); o[g] = (a >= a.max(1, keepdims=True) - 1e-9).argmax(1)
    return o


def accuracy(M, Q, keyf, grid, false, ch, bt):
    """Accuracy on little-shared rows with the chosen weight; ch = dict group -> (1+NB) x moves index, or a fixed index. Test genes are resampled independently of tuning genes (other chromosomes)."""
    C = np.stack([M.credit(keyf(g, false), Q.r.to_numpy()[:, None]) for g in grid], 1); w = 1 / Q.gene.map(Q.gene.value_counts()).to_numpy(); T = np.zeros((bt.k, 8, len(grid), NS)); np.add.at(T, (bt.c, Q.group.to_numpy()), C * w[:, None, None]); n = np.bincount(bt.c, w, bt.k); W = np.vstack([np.ones(bt.k), bt.W]); S = np.vstack([np.full(NS, 1 / NS), bt.S]); s = 0
    for g in range(8):
        a = np.einsum("bk,kwj->bwj", W, T[:, g], optimize=True); i = ch[g] if isinstance(ch, dict) else np.full((NB + 1, NS), ch); s = s + (np.take_along_axis(a, i[:, None, :], 1)[:, 0] * S).sum(1)
    return 100 * s / (W @ n)


A_SETS = {"cS2G, weight of GTEx (published 7.5)": ("cs2g", "TWO_GTEX", "gtex", B.GW, lambda g, f: f"g{g}|A" if f and g else f"g{g}|real", 7.5), "L2G, weight of GTEx eQTL features": ("l2g", "TWO_GTEX", "gtex", B.WIDE, lambda g, f: f"eA{g}|{'A' if f else 'real'}", 1.0), "L2G, weight of UKB-PPP pQTL features": ("l2g", "TWO_PPP", "pqtl", B.WIDE, lambda g, f: f"pA{g}|{'A' if f else 'real'}", 1.0)}


def part_a(MS):
    out = {}
    for nm, (m, t, kind, grid, kf, pub) in A_SETS.items():
        M = MS[m]; Q0 = M.P[M.P.type.isin(B.LITTLE)].reset_index(drop=True); tuned = set(M.P[M.P.type == t].studyLocusId); Q0 = Q0[~Q0.studyLocusId.isin(tuned)].reset_index(drop=True); o, aud = {}, {}
        for world, false in (("false evidence", True), ("true evidence", False)):
            mv = M.movable(kind, Q0.r.to_numpy()); Q = Q0[mv].reset_index(drop=True) if false else Q0; bt = Boot(Q, seed=3); ch = {"shared": choose(M, t, kf, grid, "shared", false, kind, aud), "cross": choose(M, t, kf, grid, "cross", false, kind, aud), "little": little_choice(M, kf, grid, false, kind, Q0)}; a = {k: accuracy(M, Q, kf, grid, false, c, bt) for k, c in ch.items()}; a["published"] = accuracy(M, Q, kf, grid, false, list(grid).index(pub), bt); a["no weight"] = accuracy(M, Q, kf, grid, false, 0, bt); x = {"rows": len(Q), "genes": bt.n_genes, "accuracy": {k: B.est(v) for k, v in a.items()}, "median_weight": {k: float(np.median([grid[i] for g in c for i in c[g][0]])) for k, c in ch.items()}, "share_weight_zero_pct": {k: 100 * float(np.mean([i == 0 for g in c for i in c[g][0]])) for k, c in ch.items()}}
            for k, (p, q) in {"cross - shared": ("cross", "shared"), "cross - no weight": ("cross", "no weight"), "cross - little": ("cross", "little"), "shared - published": ("shared", "published"), "cross - published": ("cross", "published")}.items():
                x[k] = B.est(a[p] - a[q]); x[k]["p"] = float(min(1, 2 * min((1 + (a[p] - a[q] <= 0)[1:].sum()), (1 + (a[p] - a[q] >= 0)[1:].sum())) / (NB + 1)))
            f = (Q.co != "UKB").to_numpy(); q = Q[f].reset_index(drop=True); b2 = Boot(q, seed=4); x["loci without UK Biobank"] = {"rows": len(q), "genes": b2.n_genes, "cross - shared": B.est(accuracy(M, q, kf, grid, false, ch["cross"], b2) - accuracy(M, q, kf, grid, false, ch["shared"], b2))}; o[world] = x
        o["tuning"] = aud; o["word"] = word_a(o["false evidence"]["cross - shared"], o["true evidence"]["cross - shared"]); out[nm] = o; print("A", nm, "done", flush=True)
    p = sorted((o["false evidence"]["cross - shared"]["p"], k) for k, o in out.items()); run = 0
    for i, (x, k) in enumerate(p):
        run = max(run, x * (3 - i)); out[k]["holm_p"] = min(1.0, run)
    return out


def word_a(f, t):
    if f["ci95"][0] > 0:
        return "protects, at no cost" if t["ci95"][0] > -1 else "protects; cost with true evidence not excluded"
    return "no material protection" if f["ci95"][1] < MARGIN else "undecided"


# ---------------- B: decoy training and blending
def rewards(M, arms, types, sel):
    """Gain from moved evidence on the labels moved with it, against the model without QTL features; label types weigh the same."""
    P = M.P[M.P.type.isin(types) & sel(M.P)].reset_index(drop=True); d, ok = M.dest("any", P.r.to_numpy()); P, d = P[ok].reset_index(drop=True), d[ok]; bt = Boot(P, by_type=True, seed=5); z = M.credit("noQ|real", d); return {a: bt.mean(M.credit(f"{a}|all", d) - z) for a in arms}, {"rows": len(P), "genes": bt.n_genes, "types": P.type.value_counts().to_dict()}


def part_b(M, conf_types):
    D = ["D25", "D50", "D75", "D100"]; X = [f"mix{x}" for x in B.LAM]; Q = M.P[M.P.type.isin(B.LITTLE)].reset_index(drop=True); u = (Q.co == "UKB").to_numpy(); Qd, Qc = Q[u].reset_index(drop=True), Q[~u].reset_index(drop=True); bd, bc = Boot(Qd, seed=6), Boot(Qc, seed=7); rd, cnt = rewards(M, ["PUB", *D, *X], B.EVU, lambda P: True); acc = lambda b, q, k: b.mean(M.credit(k, q.r.to_numpy()[:, None])); mv = M.movable("any", Qd.r.to_numpy()); o = {"design": {"reward": {k: float(v[0]) for k, v in rd.items()}, "evidence labels": cnt, "little-shared rows": len(Qd), "genes": bd.n_genes, "J": {}}}  # noqa: E731
    for a in D + X:
        o["design"]["J"][a] = float((acc(bd, Qd, f"{a}|real")[0] + bd.mean(M.credit(f"{a}|all", Qd.r.to_numpy()[:, None]), mv)[0]) / 2)
    pick = {}
    for fam, arms in (("decoy training", D), ("blend", X)):
        ok = [a for a in arms if rd[a][0] <= rd["PUB"][0] / 2]; pick[fam] = max(ok, key=lambda a: o["design"]["J"][a]) if ok else None
    o["chosen"] = pick; indep = conf_types != B.EVU; rc, cc = rewards(M, ["PUB", *[a for a in pick.values() if a]], conf_types, (lambda P: ~P.co.isin(["MVP", "UKB"])) if indep else (lambda P: True)); A = {a: acc(bc, Qc, f"{a}|real") for a in ("PUB", "noQ", *(["noES"] if "noES|real|0" in M.z.files else []), *[a for a in pick.values() if a])}; o["confirm"] = {"evidence labels": cc, "evidence labels independent of the design": indep, "little-shared rows": len(Qc), "genes": bc.n_genes, "reward published": B.est(rc["PUB"]), "accuracy": {k: B.est(v) for k, v in A.items()}, "drop all QTL features - published": B.est(A["noQ"] - A["PUB"]), **({"drop eQTL and sQTL features - published": B.est(A["noES"] - A["PUB"])} if "noES" in A else {})}; seen = set(Qd.gene); new = ~Qc.gene.isin(seen).to_numpy()
    for fam, a in pick.items():
        if a is None:
            o[fam] = {"word": "no setting halves the reward on the design loci"}; continue
        h, c, b = rc[a] - rc["PUB"] / 2, A[a] - A["PUB"], A[a] - A["noQ"]; q = lambda v: {"est": float(v[0]), "ci975": [float(x) for x in lohi(v, .025)]}; o[fam] = {"setting": a, "reward": q(rc[a]), "reward - half of published": q(h), "accuracy - published": q(c), "accuracy - dropping": q(b), "genes not in the design, accuracy - dropping": B.est(bc.mean(M.credit(f"{a}|real", Qc.r.to_numpy()[:, None]) - M.credit("noQ|real", Qc.r.to_numpy()[:, None]), new))}; o[fam]["word"] = word_b(*[o[fam][k] for k in ("reward - half of published", "accuracy - published", "accuracy - dropping")])  # noqa: E731
    return o


def word_b(h, c, b):
    half, cost, beats = h["ci975"][1] < 0, c["ci975"][0] > -1, b["ci975"][0] > 0
    if half and cost and beats:
        return "works, and beats dropping the features"
    if half and cost:
        return "works, but is not shown to beat dropping the features"
    if not half and h["ci975"][0] > 0:
        return "fails: reward not halved"
    return "fails: costs more than 1 point" if c["ci975"][1] < -1 else "undecided"


# ---------------- C: verdict table
CELLS = {"L2G, pQTL": ("l2g", "noP", "PUB", "pw", "p", "PQTL", "pA1.0", "pA0.0", "TWO_PPP"), "L2G, eQTL": ("l2g", "noE", "PUB", "ew", "e", "EQTL", "eA1.0", "eA0.0", "TWO_GTEX"), "L2G, sQTL": ("l2g", "noS", "PUB", "sw", "s", "SQTL", None, None, None), "L2G, coding": ("l2g", "noC", "PUB", "cw", "c", "CODING_OWN", None, None, None),
         "FLAMES framework, eQTL": ("flames", "noE", "PUB", "ew", "e", "EQTL", None, None, None), "FLAMES framework, transcript QTL": ("flames", "noS", "PUB", "sw", "s", "SQTL", None, None, None), "cS2G, GTEx": ("cs2g", "g0.0", "g7.5", "Aw", "A", "TWO_GTEX", "g7.5", "g0.0", "TWO_GTEX"), "cS2G, coding": ("cs2g", "noC", "g7.5", "cw", "c", "CODING_OWN", None, None, None)}
TREE = {"L2G": "trees l2g", "FLAMES": "trees flames"}


def verdict(v):
    lo, hi = v["ci95"]; return "helps" if lo > 0 else "no material help" if hi < MARGIN else "undecided"


def part_c(MS):
    out = {}
    for nm, (m, no, full, dec, sw, t, xf, x0, tt) in CELLS.items():
        M = MS[m]; L = [x for x in B.LITTLE if "coding" not in nm or x != "BURDEN"]; Q = M.P[M.P.type.isin(L)].reset_index(drop=True); b = Boot(Q, seed=8); r = Q.r.to_numpy()[:, None]; ref = B.est(b.mean(M.credit(f"{full}|real", r) - M.credit(f"{no}|real", r))); P = M.P[M.P.type == t].drop_duplicates("studyLocusId").reset_index(drop=True); bp = Boot(P, seed=9); r = P.r.to_numpy(); own = B.est(bp.mean(M.credit(f"{full}|real", r[:, None]) - M.credit(f"{no}|real", r[:, None])))
        o = {"little-shared": {"rows": len(Q), "genes": b.n_genes, "gain": ref, "verdict": verdict(ref)}, "shared benchmark": {"rows": len(P), "genes": bp.n_genes, "gain": own, "verdict": verdict(own)}}
        if tt:
            P = M.P[M.P.type == tt].drop_duplicates("studyLocusId").reset_index(drop=True); bx = Boot(P, seed=10); r = M.V.row(P.studyLocusId, P.gene_b); P, r = P, np.where(r < 0, 0, r); g = B.est(bx.mean(M.credit(f"{xf}|real", r[:, None]) - M.credit(f"{x0}|real", r[:, None]))); o["cross-source"] = {"rows": len(P), "gain": g, "verdict": verdict(g)}
        out[nm] = o; print("C", nm, "done", flush=True)
    dec_ = {k: o for k, o in out.items() if o["little-shared"]["verdict"] != "undecided"}; h = lambda o, k: o["little-shared"]["verdict"] == "helps"; rules = {"shared benchmark": lambda o: o["shared benchmark"]["verdict"] == "helps", "cross-source": lambda o: o["cross-source"]["verdict"] == "helps", "always 'helps'": lambda o: True, "never 'helps'": lambda o: False}  # noqa: E731
    ag = {n: {"agree": sum(f(o) == h(o, 0) for o in dec_.values() if n != "cross-source" or "cross-source" in o), "of": sum(1 for o in dec_.values() if n != "cross-source" or "cross-source" in o)} for n, f in rules.items()}; return {"cells": out, "judgeable": list(dec_), "agreement with little-shared labels": ag, "status": "illustration only, fixed before the run"}


def selftest():
    q = lambda a, b, c: {"est": b, "ci95": [a, c], "ci975": [a, c]}  # noqa: E731
    for got, want in ((word_a(q(1, 3, 5), q(-.5, 0, 1)), "protects, at no cost"), (word_a(q(1, 3, 5), q(-3, 0, 1)), "protects; cost with true evidence not excluded"), (word_a(q(-1, 0, 1), q(0, 0, 0)), "no material protection"), (word_a(q(-1, 2, 5), q(0, 0, 0)), "undecided"), (word_b(q(-3, -2, -1), q(-.5, 0, 1), q(.1, 1, 2)), "works, and beats dropping the features"), (word_b(q(-3, -2, -1), q(-.5, 0, 1), q(-1, 0, 1)), "works, but is not shown to beat dropping the features"), (word_b(q(1, 2, 3), q(-.5, 0, 1), q(0, 0, 1)), "fails: reward not halved"), (word_b(q(-3, -2, -1), q(-4, -3, -2), q(0, 0, 1)), "fails: costs more than 1 point"), (word_b(q(-3, -2, 1), q(-.5, 0, 1), q(0, 0, 1)), "undecided"), (verdict(q(.1, 1, 3)), "helps"), (verdict(q(-1, 0, 1)), "no material help"), (verdict(q(-1, 1, 3)), "undecided")):
        assert got == want, (got, want)
    print("words: self-test passed")


def gates(MS):
    """Refits reproduce the stored scores of v129 (same seeds) at the panel loci: full model and model without QTL features."""
    z = np.load(B.RES / "v129_true_value/scores.npz"); an = list(z["arms"]); sc = z["scores"]; M = MS["l2g"]; r = M.V.row(np.repeat(z["sl"], np.bincount(z["code"])), z["gene"]); at = pd.Index(M.V.sl).get_indexer(z["sl"]); o = {}
    for a, b in (("FULL", "PUB"), ("no_Q", "noQ"), ("no_P", "noP"), ("no_E", "noE"), ("no_S", "noS")):
        bad = n = 0
        for j in range(NS):
            s = sc[an.index(a), j]; mx = np.full(len(z["sl"]), -np.inf); np.maximum.at(mx, z["code"], s); h = (s == mx[z["code"]]) & (r >= 0); top = set(zip(z["code"][h], r[h])); p = M.pick(f"{b}|real", j); i = np.nonzero(at >= 0)[0]; n += len(i); bad += sum((c, p[at[c]]) not in top for c in i)
        o[b] = [n, bad]
    print("gate against v129 (loci x seeds, pick not among the stored top genes):", o, flush=True); return o


def main():
    selftest()
    if "--selftest" in sys.argv:
        return
    P = B.labels(); g = pd.read_parquet(B.RES / "v132_training_cost/units_l2g.parquet").drop_duplicates("chrom").set_index("chrom").group.to_dict(); P["group"] = P.chromosome.map(g).fillna(0).astype(int); ids = set(P[P.type.isin(B.LITTLE + B.EVX)].studyLocusId); co = B.cohorts(ids); P["co"] = P.studyLocusId.map(co).fillna("UKB"); out = B.OUT
    if DRY:
        out = Path(os.environ["V135_DRY_OUT"]); rng = np.random.default_rng(11); V = B.master(set(P.studyLocusId)); n = np.bincount(V.code); s = np.r_[0, np.cumsum(n)[:-1]]; c = pd.Index(V.sl).get_indexer(P.studyLocusId); k = c >= 0; P = P[k].reset_index(drop=True); c = c[k]; P.loc[P.type.isin(B.LITTLE), "gene"] = V.gene[s[c] + (rng.random(len(c)) * n[c]).astype(int)][P.type.isin(B.LITTLE).to_numpy()]
    MS = {m: Method(m, P) for m in ("l2g", "flames", "cs2g")}; gt = gates(MS)
    if COUNTS:
        o = {"gate_v129": gt}
        for nm, (m, t, kind, grid, kf, pub) in A_SETS.items():
            M = MS[m]; Q = M.P[M.P.type.isin(B.LITTLE) & ~M.P.studyLocusId.isin(set(M.P[M.P.type == t].studyLocusId))].reset_index(drop=True); Q = Q[M.movable(kind, Q.r.to_numpy())].reset_index(drop=True); b = Boot(Q, seed=3); c = M.V.code[Q.r]; w = (1 / Q.gene.map(Q.gene.value_counts())).to_numpy(); ch = {str(g): 100 * float(np.average(np.mean([M.pick(kf(g, True), j)[c] != M.pick(kf(0.0, True), j)[c] for j in range(NS)], 0), weights=w)) for g in grid}; y = np.stack([(M.pick(kf(grid[-1], True), j)[c] != M.pick(kf(0.0, True), j)[c]) for j in range(NS)], 1) * np.random.default_rng(3).choice([-1, 0, 1], (len(Q), 1), p=[.35, .3, .35]); v = lohi(b.mean(y)); P2 = M.P[M.P.type == t]; o["A | " + nm] = {"test_rows": len(Q), "test_genes": b.n_genes, "tuning_loci": len(P2), "tuning_genes": int(P2.gene.nunique()), "labels_agree_pct": 100 * float((P2.gene == P2.gene_b).mean()), "pick_change_vs_no_weight_pct": ch, "forecast_half_width": float(v[1] - v[0]) / 2}
        for m, ct in (("l2g", B.EVX), ("flames", B.EVU)):
            M = MS[m]; Q = M.P[M.P.type.isin(B.LITTLE) & (M.P.co != "UKB")].reset_index(drop=True); b = Boot(Q, seed=7); c = M.V.code[Q.r]; y = np.stack([(M.pick("PUB|real", j)[c] != M.pick("noQ|real", j)[c]) for j in range(NS)], 1); s = y * np.random.default_rng(3).choice([-1, 0, 1], (len(Q), 1), p=[.35, .3, .35]); v = lohi(b.mean(s), .025); E = M.P[M.P.type.isin(ct) & (~M.P.co.isin(["MVP", "UKB"]) if ct == B.EVX else True)]; o["B | " + m] = {"confirm_rows": len(Q), "genes": b.n_genes, "by_cohort": Q.co.value_counts().to_dict(), "pick_change_pct": float(b.mean(y * 1.0)[0]), "forecast_half_width_975": float(v[1] - v[0]) / 2, "evidence_rows": E.type.value_counts().to_dict()}
        json.dump(o, open(B.OUT / "counts.json", "w"), indent=1); print(json.dumps(o, indent=1)); return
    if not DRY:
        import hashlib
        fz = json.load(open(B.REPO / "docs/frozen_inputs/frozen_inputs_v135.json"))
        for p, h in fz["sha256"].items():
            if hashlib.sha256((B.REPO / p).read_bytes()).hexdigest() != h:
                raise SystemExit(f"HOLD: {p} differs from its registered hash")
    r = {"gate_v129": gt, "A": part_a(MS), "B": {"L2G 25.12": part_b(MS["l2g"], B.EVX), "FLAMES framework (secondary)": part_b(MS["flames"], B.EVU)}, "C": part_c(MS)}; json.dump(r, open(out / "analysis.json", "w"), indent=1); print("finished" + (" (dry)" if DRY else ""))


if __name__ == "__main__":
    main()
