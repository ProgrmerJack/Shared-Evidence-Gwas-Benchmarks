"""v135_08 — Amendment 43: what does a cross-source benchmark do when both sources make the SAME error? UKB loci where source A and source B each name one gene. WORLD 2 (decides): at a share q of the loci the evidence of A, A's label and B's label sit on the same wrong gene (same move), elsewhere all are as published.
WORLD 1: A is wrong everywhere, B makes the same error at a share s of the loci and is right elsewhere. Each locus is scored alone, so every accuracy is the weighted mean of its two ends; the CHOICE of a weight is not linear and is repeated per share, held-out chromosome group, move and bootstrap replicate.
Judge of everything: little-shared labels on other chromosomes, at loci where the evidence can move. Weights up to the published one (decide) and the full range. Modes: --selftest, --dry (EVERY label random), default = registered. Writes results/v135_remedy/shared_error.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_08_shared_error.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_08_shared_error.py
End of reproduction notes.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v135_lib as B  # noqa: E402
import v135_04_analysis as A  # noqa: E402

DRY = "--dry" in sys.argv; NB, NS = A.NB, B.NS; SH = (0.0, .1, .25, .5, .75, 1.0)


def rows():
    P = B.labels(); g = pd.read_parquet(B.RES / "v132_training_cost/units_l2g.parquet").drop_duplicates("chrom").set_index("chrom").group.to_dict(); P["group"] = P.chromosome.map(g).fillna(0).astype(int); P["co"] = P.studyLocusId.map(B.cohorts(set(P[P.type.isin(B.LITTLE)].studyLocusId))).fillna("UKB"); P = P[P.type.isin(B.LITTLE + ["TWO_GTEX", "TWO_PPP"])].reset_index(drop=True)
    if DRY:
        r = np.random.default_rng(12); V = B.master(set(P.studyLocusId)); n = np.bincount(V.code); s = np.r_[0, np.cumsum(n)[:-1]]; c = pd.Index(V.sl).get_indexer(P.studyLocusId); draw = lambda: V.gene[s[c] + (r.random(len(c)) * n[c]).astype(int)]; P["gene"] = draw(); P["gene_b"] = np.where(P.gene_b.notna(), draw(), None)  # noqa: E731
    return P


def per_gene(P, C):
    """Sum over genes (each gene weighs 1): genes x weights x moves, and the held-out group of every gene."""
    u, g = np.unique(P.gene, return_inverse=True); w = 1 / np.bincount(g)[g]; T = np.zeros((len(u), C.shape[1], NS)); np.add.at(T, g, C * w[:, None, None]); return T, pd.Series(P.group.to_numpy()).groupby(g).first().to_numpy()


class Set:
    def __init__(self, M, t, kind, grid, kf):
        self.M, self.grid, self.kf = M, grid, kf; P = M.P[M.P.type == t].reset_index(drop=True); a = P.r.to_numpy(); b = M.V.row(P.studyLocusId, P.gene_b); d, ok = M.dest(kind, a); ok &= b >= 0; b0 = np.maximum(b, 0); e = np.stack([x[b0] for x in M.cache[kind]], 1); ok &= (e != b0[:, None]).all(1); P, a, b, d, e = P[ok].reset_index(drop=True), a[ok][:, None], b[ok][:, None], d[ok], e[ok]; self.n = (len(P), P.gene.nunique(), 100 * float((a == b).mean())); cr = lambda f, r: np.stack([M.credit(kf(g, f), r) for g in grid], 1)  # noqa: E731
        self.raw = {"A true": cr(False, a), "A false": cr(True, d), "B true, A true": cr(False, b), "B same error": cr(True, e), "B true, A false": cr(True, b)}; self.P = P; self.T = {k: per_gene(P, c)[0] for k, c in self.raw.items()}; self.tg = per_gene(P, self.raw["A true"])[1]; tuned = set(M.P[M.P.type == t].studyLocusId); Q = M.P[M.P.type.isin(B.LITTLE) & ~M.P.studyLocusId.isin(tuned)].reset_index(drop=True); Q = Q[M.movable(kind, Q.r.to_numpy())].reset_index(drop=True); self.Q = Q; r = Q.r.to_numpy()[:, None]; self.Lt, self.Lf = cr(False, r), cr(True, r); u = (Q.co == "UKB").to_numpy(); Qu = Q[u].reset_index(drop=True); self.Dt, self.dg = per_gene(Qu, self.Lt[u]); self.Df = per_gene(Qu, self.Lf[u])[0]; self.bt = A.Boot(Q, seed=21); self.w = 1 / Q.gene.map(Q.gene.value_counts()).to_numpy()
        self.U = np.vstack([np.ones(len(self.tg)), np.random.default_rng(20261601).multinomial(len(self.tg), np.full(len(self.tg), 1 / len(self.tg)), size=NB)]); self.UD = np.vstack([np.ones(len(self.dg)), np.random.default_rng(20261602).multinomial(len(self.dg), np.full(len(self.dg), 1 / len(self.dg)), size=NB)])

    def pick(self, T, gr, U, k):
        o = {}
        for g in range(8):
            a = np.einsum("bu,uwj->bwj", U[:, gr != g], T[gr != g][:, :k], optimize=True); o[g] = (a >= a.max(1, keepdims=True) - 1e-9).argmax(1)
        return o

    def acc(self, ch, q):
        """Little-shared accuracy when a share q of the loci has false evidence; ch = choices or a fixed index."""
        C = (1 - q) * self.Lt + q * self.Lf; b = self.bt; T = np.zeros((b.k, 8, C.shape[1], NS)); np.add.at(T, (b.c, self.Q.group.to_numpy()), C * self.w[:, None, None]); W = np.vstack([np.ones(b.k), b.W]); S = np.vstack([np.full(NS, 1 / NS), b.S]); s = 0
        for g in range(8):
            a = np.einsum("bk,kwj->bwj", W, T[:, g], optimize=True); i = ch[g] if isinstance(ch, dict) else np.full((NB + 1, NS), ch); s = s + (np.take_along_axis(a, i[:, None, :], 1)[:, 0] * S).sum(1)
        return 100 * s / (W @ np.bincount(b.c, self.w, b.k))

    def gain(self, t, f, i, q):
        """Gain of weight i over no weight on evidence-built labels: mixture of the two ends."""
        x = (1 - q) * (self.T[t][:, i] - self.T[t][:, 0]) + q * (self.T[f][:, i] - self.T[f][:, 0]); S = np.vstack([np.full(NS, 1 / NS), self.bt.S]); return 100 * ((self.U @ x) * S).sum(1) / self.U.sum(1)


def word(per_share):
    """per_share: share -> harm (no weight - CROSS). Tested from 100% down; stops at the first share whose interval holds 0."""
    last = None
    for q in sorted(per_share, reverse=True):
        if per_share[q]["ci95"][0] > 0:
            last = q
        else:
            break
    return "no harm shown at any share" if last is None else f"misleads from a shared error of {100 * last:.0f}%"


def analyse(s, pub):
    o = {"tuning loci": s.n[0], "tuning genes": s.n[1], "sources agree pct": s.n[2], "test rows": len(s.Q), "test genes": s.bt.n_genes}; grid = list(s.grid); ip = grid.index(pub)
    for nm, k in (("weights up to the published", ip + 1), ("full range", len(grid))):
        w2, w1 = {}, {}
        for q in SH:
            m = lambda a, b: (1 - q) * s.T[a] + q * s.T[b]; c = {"cross": s.pick(m("B true, A true", "B same error"), s.tg, s.U, k), "shared": s.pick(m("A true", "A false"), s.tg, s.U, k), "little": s.pick((1 - q) * s.Dt + q * s.Df, s.dg, s.UD, k)}; a = {x: s.acc(y, q) for x, y in c.items()}; z = s.acc(0, q); md = lambda y: float(np.median([grid[i] for g in y for i in y[g][0]])); w2[q] = {"no weight - cross": B.est(z - a["cross"]), "little - cross": B.est(a["little"] - a["cross"]), "cross - shared": B.est(a["cross"] - a["shared"]), "no weight - little": B.est(z - a["little"]), "median weight": {x: md(y) for x, y in c.items()}}  # noqa: E731
            c = s.pick((1 - q) * s.T["B true, A false"] + q * s.T["B same error"], s.tg, s.U, k); sh = s.pick(s.T["A false"], s.tg, s.U, k); w1[q] = {"cross - shared": B.est(s.acc(c, 1.0) - s.acc(sh, 1.0)), "no weight - cross": B.est(s.acc(0, 1.0) - s.acc(c, 1.0)), "median weight": md(c), "zero weight pct": 100 * float(np.mean([i == 0 for g in c for i in c[g][0]]))}
        o[nm] = {"same error in both (world 2)": w2, "A wrong everywhere (world 1)": w1, "word": word({q: x["no weight - cross"] for q, x in w2.items()}), "word, judge = little": word({q: x["no weight - little"] for q, x in w2.items()})}
    L0 = lambda q: s.acc(ip, q) - s.acc(0, q)  # noqa: E731
    o["verdict at the published weight"] = {q: {"cross-source labels": B.est(v := s.gain("B true, A true", "B same error", ip, q)), "own labels": B.est(s.gain("A true", "A false", ip, q)), "little-shared labels": B.est(l := L0(q)), "cross-source verdict": A.verdict(B.est(v)), "little-shared verdict": "harms" if B.est(l)["ci95"][1] < 0 else A.verdict(B.est(l))} for q in SH}; return o


def real_shared_error():
    """Loci (UKB and FinnGen) where both sources name the SAME gene and a little-shared label exists: how often is the label another gene? An upper bound of the shared error: wrong little-shared labels count too."""
    X = pd.read_parquet(B.RES / "v131_false_evidence/labels.parquet"); P = B.labels(); P = P[P.type.isin(B.LITTLE)]; o = {}
    for nm, a, b in (("GTEx and other eQTL cohorts", "gtex", "eother"), ("UKB-PPP and Sun 2018", "pqtl", "sun")):
        x, y = (X[X.label == l].drop_duplicates("studyLocusId").set_index("studyLocusId").called for l in (a, b)); z = P[P.studyLocusId.isin(x.index.intersection(y.index))].copy(); z["a"], z["b"] = z.studyLocusId.map(x), z.studyLocusId.map(y); z = z[z.a == z.b].reset_index(drop=True); m = z.assign(e=(z.a != z.gene) * 1.0, n=[g not in set(q) for g, q in zip(z.gene, z.body)]).groupby("gene")[["e", "n"]].mean(); W = np.random.default_rng(20261603).multinomial(len(m), np.full(len(m), 1 / len(m)), 4000); f = lambda v: B.est(np.r_[100 * v.mean(), 100 * (W @ v) / len(v)]); o[nm] = {"rows": len(z), "genes": len(m), "label is another gene": f(m.e.to_numpy()), "same for the nearest gene body": f(m.n.to_numpy())} if len(m) >= 10 else {"rows": len(z), "genes": len(m), "note": "fewer than 10 genes"}  # noqa: E731
    return o


def selftest():
    q = lambda lo: {"est": lo + 1, "ci95": [lo, lo + 2]}  # noqa: E731
    assert word({0: q(-1), .5: q(1), 1: q(2)}) == "misleads from a shared error of 50%" and word({0: q(1), .5: q(-1), 1: q(2)}) == "misleads from a shared error of 100%" and word({0: q(1), 1: q(-1)}) == "no harm shown at any share"; print("words: self-test passed")


def main():
    selftest()
    if "--selftest" in sys.argv:
        return
    if not DRY:
        for p, h in json.load(open(B.REPO / "docs/frozen_inputs/frozen_inputs_v135b.json"))["sha256"].items():
            if hashlib.sha256((B.REPO / p).read_bytes()).hexdigest() != h:
                raise SystemExit(f"HOLD: {p} differs from its registered hash")
    P = rows(); MS = {m: A.Method(m, P) for m in ("cs2g", "l2g")}; r = {}
    for nm, (m, t, kind, grid, kf, pub) in A.A_SETS.items():
        r[nm] = analyse(Set(MS[m], t, kind, grid, kf), pub); print(nm, {k: v["word"] for k, v in r[nm].items() if isinstance(v, dict) and "word" in v}, flush=True)
    if not DRY:
        r["real data, upper bound of the shared error"] = real_shared_error()
    json.dump(r, open((Path(os.environ["V135_DRY_OUT"]) if DRY else B.OUT) / "shared_error.json", "w"), indent=1); print("finished" + (" (dry)" if DRY else ""))


if __name__ == "__main__":
    main()
