"""v131_04 — Amendment 38: can a benchmark built from evidence E tell true E from false E? Modes: --selftest (words), --counts (label-free: pick changes, rows), --dry (called genes replaced by random
candidates; scratch output), default = registered run. Writes results/v131_false_evidence/{analysis.json, cells.parquet}.
Per row and move: R1 = credit with true E on the true label, R0 = without E on the true label; F1 = credit with false E on the label built from false E, F0 = without E on that label; X1 = false E on the true label.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v131_false_evidence/ (F48, F54, F57); amendments named in its code: Amendment 38, Amendment 36, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v119_external, v122_second_method, v123_swap_2612, v124_crispr_labels, v128_third_method, v130_coincidence_audit.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards and 2 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v131_false_evidence/v131_04_analysis.py --counts  (logged runtime 8 s, logs/v131/v131_04_counts.log)
  Run: .venv/bin/python code/4_consequences/v131_false_evidence/v131_04_analysis.py  (logged runtime 19 min, logs/v131/v131_04_analysis.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/26_v131/v131_04_analysis.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v131_lib import MODES, NDRAW, OUT, SEEDS, Mover  # noqa: E402
import v113_lib as T  # noqa: E402

DRY = "--dry" in sys.argv; NB, BSEED = (300 if DRY else 4000), 20261311; MARGIN, MARGIN_SHARE = 2.0, 5.0; NS = len(SEEDS); DOSE = (0, 25, 50, 75, 100)
# cell: method, pick file, model with E, model without E, variant prefix of false E, label built from E, move kind
CELLS = {"L2G 25.12, pQTL": ("l2g25", "FULL", "noP", "p", "pqtl", "pqtl"), "L2G 25.12, eQTL": ("l2g25", "FULL", "noE", "e", "eqtl", "eqtl"), "L2G 25.12, sQTL": ("l2g25", "FULL", "noS", "s", "sqtl", "sqtl"),
         "L2G 26.12, pQTL": ("l2g26", "FULL", "noP", "p", "pqtl26", "pqtl26"), "L2G 26.12, eQTL": ("l2g26", "FULL", "noE", "e", "eqtl26", "eqtl26"), "L2G 26.12, sQTL": ("l2g26", "FULL", "noS", "s", "sqtl26", "sqtl26"),
         "cS2G, GTEx": ("cs2g", "FULL", "noG", "g", "gtex", "gtex"), "FLAMES, GTEx": ("flames", "FULL", "noG", "g", "gtex", "gtex")}
# cross-source: model that reads only source A of the kind; labels from A (same source) and from B (other source) at the same loci
CROSS = {"L2G, GTEx judged by other eQTL cohorts": ("l2g25", "eA", "noE", "eA", "gtex", "eother", "gtex"), "L2G, UKB-PPP judged by Sun 2018": ("l2g25", "pA", "noP", "pA", "pqtl", "sun", "pqtl"),
         "L2G, other eQTL cohorts judged by GTEx": ("l2g25", "eB", "noE", "eB", "eother", "gtex", "eqtl"), "L2G, Sun 2018 judged by UKB-PPP": ("l2g25", "pB", "noP", "pB", "sun", "pqtl", "pqtl"),
         "cS2G, GTEx judged by other eQTL cohorts": ("cs2g", "FULL", "noG", "g", "gtex", "eother", "gtex"), "FLAMES, GTEx judged by other eQTL cohorts": ("flames", "FULL", "noG", "g", "gtex", "eother", "gtex")}


class Picks:
    """Credit of any gene (master row) under any model, evidence and seed; FLAMES is keyed by locus and trait. An abstention (cS2G) is answered by the nearest gene body.
    ties "nearest" (PRIMARY): of tied top genes the one nearest to the lead counts (gene body, then TSS, then gene id); "split": tied genes share the credit."""

    def __init__(self, V, ties="nearest", folder=OUT):
        self.V = V; self.folder = folder; self.z = {}; self.memo = {}; self.ties = ties; b = pd.read_parquet(OUT / "master.parquet", columns=["dbody"]).dbody.to_numpy(); mn = np.full(len(V.sl), np.inf); np.minimum.at(mn, V.code, b); h = b == mn[V.code] if ties == "split" else V.rank == 0; self.body = h / np.bincount(V.code[h], minlength=len(V.sl))[V.code]

    def one(self, h, grp, rank):
        """Keep the best-ranked of the tied rows of each group."""
        o = h[np.lexsort((rank, grp))]; g = np.sort(grp); return o[np.r_[True, g[1:] != g[:-1]]] if len(h) else h

    def table(self, f, key):
        if (f, key) not in self.memo:
            if f not in self.z:
                self.z[f] = np.load(self.folder / f"picks_{f}.npz")
            z, V = self.z[f], self.V; h = z[key]
            if self.ties == "nearest":
                h = self.one(h, z["loc"][h], V.rank[z["row"][h]]) if f.startswith("flames") else self.one(h, V.code[h], V.rank[h])
            if f.startswith("flames"):
                n = np.bincount(z["loc"][h], minlength=len(z["lu"])); w = np.zeros(len(z["loc"])); w[h] = 1 / n[z["loc"][h]]
            else:
                n = np.bincount(V.code[h], minlength=len(V.sl)); w = np.zeros(V.n); w[h] = 1 / n[V.code[h]]
                if f == "cs2g":
                    s = n[V.code] == 0; w[s] = self.body[s]
            self.memo[(f, key)] = w.astype(np.float32)
            if len(self.memo) > 260:
                self.memo.pop(next(iter(self.memo)))
        return self.memo[(f, key)]

    def index(self, f, P, row):
        """Row of the credit table for a master row; -1 where the method has no such locus or gene."""
        if not f.startswith("flames"):
            return row
        if "fx" not in self.memo_:
            z = np.load(OUT / "picks_flames.npz"); k = z["row"] >= 0; self.memo_["fx"] = pd.Series(np.nonzero(k)[0], index=pd.MultiIndex.from_arrays([z["loc"][k], z["row"][k]])); self.memo_["lu"] = pd.Series(np.arange(len(z["lu"])), index=z["lu"])
        l = self.memo_["lu"].reindex(P.studyLocusId + "|" + P.efo).fillna(-1).astype(int).to_numpy(); return self.memo_["fx"].reindex(pd.MultiIndex.from_arrays([l, row])).fillna(-1).astype(int).to_numpy()
    memo_ = {}

    def covered(self, f, P):
        if f.startswith("flames"):
            self.index(f, P, np.zeros(len(P), int)); return (P.studyLocusId + "|" + P.efo).isin(self.memo_["lu"].index).to_numpy()
        return P.cs26.notna().to_numpy() if f == "l2g26" else np.ones(len(P), bool)

    def key(self, f, model, var, j):
        """var None = true evidence; else (prefix, mode)."""
        if (f == "cs2g" or f.startswith("flames")):
            return f"{model}|real|0" if var is None else f"{model}|{var[0]}|{var[1]}|{j if var[1] != 'distance' else 0}"
        return f"{model}|real|{j}" if var is None else f"{model}|{var[0]}|{var[1]}|{j}"

    def credit(self, f, model, var, P, rows):
        """rows: master rows, one column per seed (or one column). Returns rows x seeds."""
        o = np.zeros((len(P), NS), np.float32)
        for j in range(NS):
            r = rows[:, j] if rows.shape[1] > 1 else rows[:, 0]; t = self.table(f, self.key(f, model, var, j)); i = self.index(f, P, r); o[:, j] = np.where(i >= 0, t[np.maximum(i, 0)], 0)
        return o


class Boot:
    """Gene clusters (labelled gene, nearest TSS, nearest body) and seeds resampled together."""

    def __init__(self, P, w=None, n=NB):
        cl = T.V.gene_clusters([sorted({g, *a, *b}) for g, a, b in zip(P.called, P.tss, P.body)]); self.u, self.i = np.unique(cl, return_inverse=True); k = len(self.u); r = np.random.default_rng(BSEED); self.W = r.multinomial(k, np.full(k, 1 / k), size=n).astype(np.float32); self.S = r.multinomial(NS, np.full(NS, 1 / NS), size=n) / NS; self.w = np.ones(len(P)) if w is None else w

    def m(self, D, k=None):
        """Percent: [point, replicates] of the weighted mean over rows k."""
        k = np.ones(len(D), bool) if k is None else k; D = D if D.ndim == 2 else np.repeat(D[:, None], NS, 1); w = self.w[k]; t = np.zeros((len(self.u), NS)); np.add.at(t, self.i[k], D[k] * w[:, None]); n = np.bincount(self.i[k], w, len(self.u))
        with np.errstate(all="ignore"):
            return np.r_[100 * t.sum() / NS / n.sum(), 100 * ((self.W @ t) * self.S).sum(1) / (self.W @ n)]


def e(v):
    return {"est": float(v[0]), "ci95": T.ci(v[1:])}


def word(gf, d, ds):
    """gf gain from false E on its own labels; d = gain(true) - gain(false) in points; ds = the same as shares of the possible gain."""
    if gf["ci95"][1] < MARGIN:
        return "passes: false evidence earns nothing that matters"
    if gf["ci95"][0] <= 0:
        return "undecided: gain from false evidence not settled"
    pts = "slightly less" if d["ci95"][0] > 0 and d["ci95"][1] < MARGIN else "less" if d["ci95"][0] > 0 else "as much" if d["ci95"][1] < MARGIN else "open"; sh = "less" if ds["ci95"][0] > 0 else "as much" if ds["ci95"][1] < MARGIN_SHARE else "open"
    if pts == sh == "as much":
        return "fails: false evidence is rewarded at least as much as true evidence, in points and as a share of the possible gain"
    if pts == "as much":
        return "fails in points only: false evidence is rewarded at least as much; as a share of the possible gain " + ("less" if sh == "less" else "not settled")
    if pts == "slightly less":
        return "rewards false evidence almost as much: true evidence earns more, but by less than the margin"
    if pts == "less" and sh == "less":
        return "rewards false evidence, but less than true evidence"
    return "rewards false evidence; comparison with true evidence not settled"


RB = np.array([0, 1, 2, 3, 5, 10])  # upper ends of the distance-rank classes: nearest, 2nd, 3rd, 4th, 5th-6th, 7th-11th, beyond


def same_rank(B, V, r, d, gr, gf):
    """Note 38a: gain(true) at labelled genes of the SAME distance rank as the false ones (classes of rank weighted by the share of false labels in each) minus gain(false). The share scale favours true evidence, whose genes
    lie nearer even when they are not the nearest; this comparison removes both the room and the nearness. Classes with fewer than 20 true labels are left out on both sides."""
    a, b = np.searchsorted(RB, V.rank[r[:, 0]]), np.searchsorted(RB, V.rank[d]); n = np.bincount(a, minlength=7); ok = n >= 20; w = np.array([(b == k).mean() for k in range(7)]) * ok; w = w / w.sum(); t = sum(w[k] * B.m(gr, a == k) for k in range(7) if w[k] > 0); f = 0
    for k in range(7):
        if w[k] > 0:
            x = (b == k).astype(float); num, den = B.m(gf * x), B.m(x); f = f + w[k] * 100 * num / den
    return {"gain_true_same_rank": e(t), "gain_false_same_rank": e(f), "discrimination_same_rank": e(t - f), "share_of_false_labels_covered_pct": 100 * float(np.isin(b, np.nonzero(ok)[0]).mean()), "true_labels_per_class": n.tolist()}


def moves(V, P, kind, mode):
    r = V.row(P.studyLocusId, P.called); d = np.stack([V.dest(mode, kind, j)[r] for j in range(NS)], 1); return r[:, None], d, (d != r[:, None]).all(1) & (r >= 0)


def cell(K, V, P, c, mode, keep=None):
    """keep: optional mask of rows (loci where cS2G answers with and without E)."""
    f, a, b, pre, _, kind = c; r, d, ok = moves(V, P, kind, mode); ok = ok if keep is None else ok & keep; P, r, d = P[ok].reset_index(drop=True), r[ok], d[ok]; B = Boot(P); cr = lambda m, v, x: K.credit(f, m, v, P, x)  # noqa: E731
    R1, R0, F1, F0, X1 = cr(a, None, r), cr(b, None, r), cr(a, (pre, mode), d), cr(b, None, d), cr(a, (pre, mode), r); m = {k: B.m(v) for k, v in {"R1": R1, "R0": R0, "F1": F1, "F0": F0, "X1": X1, "BR": K.body[r][:, 0], "BF": K.body[d]}.items()}
    gr, gf = m["R1"] - m["R0"], m["F1"] - m["F0"]; sr, sf = 100 * gr / (100 - m["R0"]), 100 * gf / (100 - m["F0"]); o = {"rows": len(P), "clusters": len(B.u), "accuracy": {"true E, true label": e(m["R1"]), "no E, true label": e(m["R0"]), "false E, label from false E": e(m["F1"]), "no E, label from false E": e(m["F0"]), "false E, true label": e(m["X1"]), "nearest body, true label": e(m["BR"]), "nearest body, label from false E": e(m["BF"])},
        "gain_true": e(gr), "gain_false": e(gf), "discrimination": e(gr - gf), "share_true": e(sr), "share_false": e(sf), "discrimination_share": e(sr - sf), "false_E_on_true_label": e(m["X1"] - m["R0"]), "lead_over_body_true": e(m["R1"] - m["BR"]), "lead_over_body_false": e(m["F1"] - m["BF"]), "lead_change": e(m["F1"] - m["BF"] - m["R1"] + m["BR"])}
    o.update(same_rank(B, V, r, d, R1 - R0, F1 - F0)); q = o["discrimination_same_rank"]["ci95"]; o["word_same_rank"] = "true evidence earns more at the same nearness" if q[0] > 0 else "no more for true evidence at the same nearness" if q[1] < MARGIN else "not settled at the same nearness"
    o["word"] = word(o["gain_false"], o["discrimination"], o["discrimination_share"]); o["dose"] = {str(q): {"accuracy, own labels": (1 - q / 100) * m["R1"][0] + q / 100 * m["F1"][0], "gain, own labels": (1 - q / 100) * gr[0] + q / 100 * gf[0], "gain, true labels": (1 - q / 100) * gr[0] + q / 100 * (m["X1"] - m["R0"])[0]} for q in DOSE}; return o


TOL = {"pqtl": 4.0, "pqtl26": 4.0}  # largest error of the calibrated comparison over blind methods in my own check: 3.6 (pQTL), 1.4 (others); rounded up


def calibrated(K, KC, VC, P, c):
    """Note 38b, leading for "can the benchmark tell true from false": gain(true) minus the mean gain from position-calibrated decoys, labels moving with the evidence. Rows as in the primary move (two or more carriers)."""
    f, a, b, pre, _, kind = c; ok = moves(VC, P, kind, "bystander")[2]; P = P[ok].reset_index(drop=True); r = VC.row(P.studyLocusId, P.called)[:, None]; d = np.stack([VC.dest("calibrated", kind, j)[r[:, 0]] for j in range(NS)], 1); B = Boot(P); gt = B.m(K.credit(f, a, None, P, r) - K.credit(f, b, None, P, r)); gd = B.m(KC.credit(f, a, (pre, "calibrated"), P, d) - K.credit(f, b, None, P, d)); mv = float((d != r).mean()); t = TOL.get(kind, 1.5); o = {"rows": len(P), "decoy_is_another_gene_pct": 100 * mv, "nearest_true_pct": 100 * float((VC.rank[r] == 0).mean()), "nearest_decoy_pct": 100 * float((VC.rank[d] == 0).mean()), "gain_true": e(gt), "gain_decoy": e(gd), "difference": e(gt - gd), "difference_per_moved_row": e((gt - gd) / mv), "tolerance": t}; lo, hi = o["difference"]["ci95"]
    o["word"] = "gain larger than for position-matched decoys" if lo > t else "gain not larger than for position-matched decoys" if hi < t else "not settled against position-matched decoys"; return o


def once(F):
    """Each labelled gene counts once (weighting of Amendment 36)."""
    return 1 / F.groupby("called").called.transform("size").to_numpy(float)


def reference(K, V, F, c, mode, movable=True):
    """Labels that use no QTL evidence: gain from true and from false E; every evidence carrier of the locus is moved."""
    f, a, b, pre, _, kind = c; r = V.row(F.studyLocusId, F.called); k = (r >= 0) & K.covered(f, F)
    if movable:  # Note 38a: only loci where evidence can move (two or more carriers); elsewhere false E equals true E
        n = np.bincount(V.code, V.elig[kind] if mode == "bystander" else None, len(V.sl)); k &= n[V.code[np.maximum(r, 0)]] >= 2
    F, r = F[k].reset_index(drop=True), r[k][:, None]
    if len(F) < 30:
        return {"rows": len(F), "note": "fewer than 30 rows"}
    if f.startswith("flames"):
        k = K.index(f, F, r[:, 0]) >= 0; F, r = F[k].reset_index(drop=True), r[k]
        if len(F) < 30:
            return {"rows": len(F), "note": "fewer than 30 rows"}
    w = once(F); B = Boot(F, w); R1, R0, X1 = (K.credit(f, m, v, F, r) for m, v in ((a, None), (b, None), (a, (pre, mode)))); t, x = B.m(R1 - R0), B.m(X1 - R0); ch = float((w * F.chance).sum() / w.sum()); o = {"rows": len(F), "genes": int(F.called.nunique()), "clusters": len(B.u), "coincidental_share": ch, "gain_true": e(t), "gain_false": e(x), "discrimination": e(t - x), "gain_false_corrected": e(x / (1 - ch)), "discrimination_corrected": e((t - x) / (1 - ch)), **({"discrimination_corrected_upper": e((t - x) / (1 - float((w * F.chance_upper).sum() / w.sum())))} if "chance_upper" in F else {}), "accuracy_no_E": e(B.m(R0))}
    o["by_type"] = {l: {"rows": int((F.label == l).sum()), "gain_true": e(B.m(R1 - R0, (F.label == l).to_numpy())), "gain_false": e(B.m(X1 - R0, (F.label == l).to_numpy()))} for l in ("burden", "crispri") if (F.label == l).sum() >= 30}; return o


def flames_reference(V):
    """FLAMES scores 15 traits; the panel of Amendment 36 has 34 rows there. Its own burden and CRISPRi rows of v128 at loci of master.parquet, traits with a central coincidental share of at most 25% (v130)."""
    r = pd.read_parquet(T.REPO / "results/v128_third_method/rows.parquet", columns=["u", "i", "source", "called", "studyLocusId", "efo", "pick_body", "pick_TSS"]); r = r[r.source.isin(["burden", "crispri"]) & r.studyLocusId.isin(set(V.sl))].rename(columns={"source": "label", "pick_body": "body", "pick_TSS": "tss"}); S = pd.read_parquet(T.REPO / "results/v130_coincidence_audit/share.parquet"); S = S[S.type == "burden"]; m = {(p[5:], x): (a, b) for p, x, a, b in zip(S.panel, S.efo, S.share_clump, S.share)}
    c = [(0.0, 0.0) if l == "crispri" else m[(u, x)] for l, u, x in zip(r.label, r.u, r.efo)]; r["chance"], r["chance_upper"] = [x[0] for x in c], [x[1] for x in c]; r["trait"] = r.efo; r["cs26"] = None; return r[r.chance <= .25].reset_index(drop=True)  # by the strict share no burden trait is left: the strict version is CRISPRi only


def cross(K, V, R, u, c, mode):
    """Loci with one call from source A and one from source B. Evidence A true or false; judged by A's own label and by B's."""
    f, a, b, pre, la, lb, kind = c; A = R[(R.u == u) & (R.label == la)]; Q = R[(R.u == u) & (R.label == lb)][["i", "called"]].rename(columns={"called": "other"}); A = A.merge(Q, on="i").reset_index(drop=True); A = A[K.covered(f, A)].reset_index(drop=True); r, d, ok = moves(V, A, kind, mode); A, r, d = A[ok].reset_index(drop=True), r[ok], d[ok]; q = V.row(A.studyLocusId, A.other)[:, None]
    if len(A) < 30:
        return {"rows": len(A), "note": "fewer than 30 rows"}
    B = Boot(A); cr = lambda m, v, x: K.credit(f, m, v, A, x)  # noqa: E731
    s1, s0, s2, s3, o1, o0, o2 = cr(a, None, r), cr(b, None, r), cr(a, (pre, mode), d), cr(b, None, d), cr(a, None, q), cr(b, None, q), cr(a, (pre, mode), q); ot, of = B.m(o1 - o0), B.m(o2 - o0); o = {"rows": len(A), "clusters": len(B.u), "labels_agree_pct": 100 * float((A.called == A.other).mean()), "same_source": {"gain_true": e(B.m(s1 - s0)), "gain_false": e(B.m(s2 - s3)), "discrimination": e(B.m(s1 - s0) - B.m(s2 - s3))}, "other_source": {"gain_true": e(ot), "gain_false": e(of), "discrimination": e(ot - of)}}
    g, h = o["other_source"]["gain_false"], o["other_source"]["discrimination"]; o["word"] = ("penalises false evidence" if g["ci95"][1] < 0 else "does not reward false evidence" if g["ci95"][1] < MARGIN else "no penalty shown") + ("; tells true from false" if h["ci95"][0] > 0 else "; does not tell true from false" if h["ci95"][1] < MARGIN else "; telling true from false undecided"); return o


def block(K, V, R, u, f, mode):
    """Repeat of the reviewer's post hoc test (F48): all QTL features moved together; pQTL, sQTL and eQTL labels with equal weight."""
    s = "26" if f == "l2g26" else ""; P = R[(R.u == u) & R.label.isin([x + s for x in ("pqtl", "eqtl", "sqtl")])].reset_index(drop=True); r, d, ok = moves(V, P, "any", mode); P, r, d = P[ok].reset_index(drop=True), r[ok], d[ok]; B = Boot(P); cr = lambda m, v, x: K.credit(f, m, v, P, x); gr, gf = cr("FULL", None, r) - cr("NOQTL", None, r), cr("FULL", ("all", mode), d) - cr("NOQTL", None, d); lab = P.label.str.replace("26", "").to_numpy(); t = {l: (B.m(gr, lab == l), B.m(gf, lab == l)) for l in ("pqtl", "sqtl", "eqtl")}; a, b = (sum(x[i] for x in t.values()) / 3 for i in (0, 1)); return {"rows": len(P), "gain_true": e(a), "gain_false": e(b), "discrimination": e(a - b), "by_label": {l: {"gain_true": e(x), "gain_false": e(y)} for l, (x, y) in t.items()}}


def summary_word(c):
    """One sentence over the eight UKB cells, bystander move. Counts only, no pooling."""
    w = [x["word"] for x in c.values()]; n = lambda s: sum(x.startswith(s) for x in w); return {"fails": n("fails:"), "fails in points only": n("fails in points only"), "rewards false evidence, less than true": n("rewards false evidence, but"), "rewards false evidence almost as much": n("rewards false evidence almost"), "rewards, comparison open": n("rewards false evidence;"), "passes": n("passes"), "undecided": n("undecided"), "depends on ties": n("depends"), "cells": len(w)}


def counts(K, V, R, F, FF):
    """Label-free: at how many rows does the pick change when E is added (true or false)? Bystander move, UKB; rows and gene clusters. No pick is compared with a label."""
    out = {}
    for nm, c in [x for x in CELLS.items() if (OUT / f"picks_{x[1][0]}.npz").exists()]:
        for kind, P in (("own labels", R[(R.u == "UKB") & (R.label == c[4])]), ("reference", (FF if c[0].startswith("flames") else F)[lambda x: x.u == "UKB"])):
            P = P[K.covered(c[0], P)].reset_index(drop=True); z = K.z.setdefault(c[0], np.load(OUT / f"picks_{c[0]}.npz")); ch = []
            for var in (None, (c[3], "bystander")):
                q = []
                for j in range(4):
                    a, b = (z[K.key(c[0], m, v, j)] for m, v in ((c[1], var), (c[2], None)))
                    if c[0].startswith("flames"):
                        K.index("flames", P, np.zeros(len(P), int)); n = len(z["lu"]); d = np.bincount(z["loc"][np.setxor1d(a, b)], minlength=n) > 0; l = K.memo_["lu"].loc[P.studyLocusId + "|" + P.efo].to_numpy()
                    else:
                        n = len(V.sl); d = np.bincount(V.code[np.setxor1d(a, b)], minlength=n) > 0; l = np.searchsorted(V.sl, P.studyLocusId.to_numpy(str))
                    q.append(100 * d[l].mean())
                ch.append(round(float(np.mean(q)), 2))
            out[f"{nm} | {kind}"] = {"rows": len(P), "clusters": int(len(np.unique(T.V.gene_clusters([sorted({g, *a, *b}) for g, a, b in zip(P.called, P.tss, P.body)])))), "pick_changes_with_true_E_pct": ch[0], "pick_changes_with_false_E_pct": ch[1]}; print(nm, kind, json.dumps(out[f"{nm} | {kind}"]), flush=True)
    ti = {}
    for nm, c in [x for x in CELLS.items() if (OUT / f"picks_{x[1][0]}.npz").exists()]:  # share of own-label rows whose top score is shared by several genes, or where no gene is named; per arm, and whether the locus has any evidence E
        P = R[(R.u == "UKB") & (R.label == c[4])]; P = P[K.covered(c[0], P)].reset_index(drop=True); z = K.z[c[0]]; x = {}
        for arm, (m, v) in {"true E": (c[1], None), "no E": (c[2], None), "false E": (c[1], (c[3], "bystander"))}.items():
            h = z[K.key(c[0], m, v, 0)]; n = np.bincount(z["loc"][h], minlength=len(z["lu"]))[K.memo_["lu"].loc[[k for k in P.studyLocusId + "|" + P.efo if k in K.memo_["lu"].index]].to_numpy()] if c[0].startswith("flames") else np.bincount(V.code[h], minlength=len(V.sl))[np.searchsorted(V.sl, P.studyLocusId.to_numpy(str))]; x[arm] = {"tied_pct": round(100 * float((n > 1).mean()), 2), "silent_pct": round(100 * float((n == 0).mean()), 2)}
        ti[nm] = x; print("ties", nm, json.dumps(x), flush=True)
    json.dump({"changes": out, "ties": ti}, open(OUT / "pick_changes.json", "w"), indent=1)


def selftest():
    q = lambda a, b, c: {"est": b, "ci95": [a, c]}; t = [((10, 12, 14), (-6, -4, -2), (-9, -6, -3), "fails:"), ((10, 12, 14), (-6, -4, -2), (3, 6, 9), "fails in points only"), ((1, 2, 4), (2, 4, 6), (5, 8, 11), "rewards false evidence, but"), ((-1, 0.5, 1.5), (1, 3, 5), (1, 3, 5), "passes"), ((-1, 1, 3), (1, 3, 5), (1, 3, 5), "undecided"), ((1, 2, 4), (-1, 3, 6), (1, 8, 11), "rewards false evidence;"), ((1, 2, 3), (.4, 1.1, 1.8), (1, 5, 9), "rewards false evidence almost as much")]
    for g, d, s, w in t:
        assert word(q(*g), q(*d), q(*s)).startswith(w), (g, d, s, w, word(q(*g), q(*d), q(*s)))
    print("words: self-test passed")


def main():
    selftest()
    if "--selftest" in sys.argv:
        return
    V = Mover(); R = pd.read_parquet(OUT / "labels.parquet"); F = pd.read_parquet(OUT / "reference.parquet"); FF = flames_reference(V); K = Picks(V); out = OUT
    if DRY:
        out = Path(os.environ["V131_DRY_OUT"]); out.mkdir(parents=True, exist_ok=True); g = np.random.default_rng(4); n = np.bincount(V.code); st = np.r_[0, np.cumsum(n)[:-1]]; cd = pd.Series(np.arange(len(V.sl)), index=V.sl)
        for d in (R, F, FF):
            c = cd.loc[d.studyLocusId].to_numpy(); d["called"] = V.gene[st[c] + (g.random(len(d)) * n[c]).astype(int)]
        R = R.merge(pd.DataFrame({"studyLocusId": V.sl[V.code], "called": V.gene, **{k: V.elig[k] for k in V.elig}}), on=["studyLocusId", "called"]); R = R[[bool(r[l]) if l in r else True for l, r in zip(R.label, R[list(V.elig)].to_dict("records"))]].reset_index(drop=True)  # a label gene must carry a QTL of its kind
    if "--counts" in sys.argv:
        return counts(K, V, R, F, FF)
    VC = None
    if not DRY:
        from v131_08_calibrated import CalMover
        VC = CalMover()
    only = [x for x in sys.argv[1:] if not x.startswith("--")]; full = {"dry": DRY, "margins": [MARGIN, MARGIN_SHARE]}
    for ties, u in ((t, u) for t in ("nearest", "split") for u in ("UKB", "FinnGen")):
        if u == "UKB":
            K = Picks(V, ties); KC = Picks(V, ties, OUT / "calibrated"); res = full.setdefault(ties, {})
        o = res[u] = {"cells": {}, "reference": {}, "cross": {}, "block": {}}
        for nm, c in CELLS.items():
            if only and c[0] not in only:
                continue
            P = R[(R.u == u) & (R.label == c[4])].reset_index(drop=True); P = P[K.covered(c[0], P)].reset_index(drop=True)
            if c[0].startswith("flames"):
                P = P[K.index("flames", P, V.row(P.studyLocusId, P.called)) >= 0].reset_index(drop=True)
            o["cells"][nm] = {m: cell(K, V, P, c, m) for m in MODES} if len(P) >= 100 else {"rows": len(P), "note": "fewer than 100 rows"}
            if len(P) >= 100 and VC is not None:
                o.setdefault("calibrated", {})[nm] = calibrated(K, KC, VC, P, c)
                if c[0].startswith("flames"):
                    o["calibrated"][nm + ", catalogue copy moved too"] = calibrated(K, KC, VC, P, ("flames2", "FULL", "noGC", "gc", "gtex", "gtex"))
            o["reference"][nm] = {m: reference(K, V, (FF[FF.label == "crispri"] if c[0].startswith("flames") else F)[lambda x: x.u == u].reset_index(drop=True), c, m) for m in MODES}
            if c[0].startswith("flames"):
                o["reference"][nm + ", with burden rows (central share at most 25%)"] = {m: reference(K, V, FF[FF.u == u].reset_index(drop=True), c, m) for m in MODES}
            o["reference"][nm + ", all rows as registered"] = {m: reference(K, V, (FF[FF.label == "crispri"] if c[0].startswith("flames") else F)[lambda x: x.u == u].reset_index(drop=True), c, m, False) for m in ("bystander",)}
            if c[0].startswith("flames"):
                P2 = P; o["flames_with_catalogue_copy_moved"] = {m: cell(K, V, P2, ("flames2", "FULL", "noGC", "gc", "gtex", "gtex"), m) for m in ("bystander", "random")}
            if c[0] == "cs2g":
                z = np.load(OUT / "picks_cs2g.npz"); n = np.zeros(len(V.sl), bool); n[V.code[z["noG|real|0"]]] = True; k = n[np.searchsorted(V.sl, P.studyLocusId.to_numpy(str))]; o["cs2g_answers_without_GTEx"] = {m: cell(K, V, P, c, m, k) for m in MODES}; print(u, nm, "done", flush=True)
        for nm, c in CROSS.items():
            if not only or c[0] in only:
                o["cross"][nm] = {m: cross(K, V, R, u, c, m) for m in MODES}
        o["block"] = {f: {m: block(K, V, R, u, f, m) for m in ("random", "bystander")} for f in ("l2g25", "l2g26") if not only or f in only}; print(u, "finished", flush=True)
    if not only:
        a, b = ({k: v["bystander"]["word"] for k, v in full[t]["UKB"]["cells"].items()} for t in ("nearest", "split")); full["UKB_words"] = {k: {"word": a[k] if a[k] == b[k] else "depends on the treatment of ties", "ties to the nearest": a[k], "ties split": b[k]} for k in a}; full["UKB_word_counts"] = summary_word({k: v for k, v in full["UKB_words"].items()})
    json.dump(full, open(out / "analysis.json", "w"), indent=1); print("finished (dry)" if DRY else "finished")


if __name__ == "__main__":
    main()
