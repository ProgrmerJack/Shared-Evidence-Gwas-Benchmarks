"""v154 shared loader: does a benchmark built from the GTEx calls pick the wrong winner between two methods?
Signals: the single GTEx calls of each known-truth set (first set = v136 new genes, all signals, 1,568, F61; replication = v138 corrected primary, 2,221, F65), read with v152_lib.gtex_single.
Per signal and method: the picked gene. cS2G = published weights with the GTEx strategy (stored picks, ties and silence to the nearest gene body); L2G = the v136/v138 refit without pQTL features, all eQTL and sQTL features
(arm BASE, 20 seeds; replication: only the 890 EPIC / MESA signals that have L2G picks); FLAMES = the v136 FLAMES picks WITHOUT MAGMA (not the published method; first set only); nearest = nearest gene body (rank 0).
Two judges: the label built from the GTEx call (the called gene) and the encoding gene. Silence: PRIMARY filled by the nearest gene body (cS2G picks are stored filled; FLAMES has no pick at 2 signals, filled here);
secondary 'silence earns nothing' (a silent cS2G or FLAMES gets no credit from either judge).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v154_wrong_winner"
sys.path.insert(0, str(REPO / "code/4_consequences/v152_second_source"))
import v152_lib as V  # noqa: E402

A = V.A; NS = A.NS
PAIRS = [("cS2G", "nearest"), ("L2G", "nearest"), ("FLAMES", "nearest"), ("cS2G", "L2G"), ("FLAMES", "L2G"), ("FLAMES", "cS2G")]
SETS = ("first protein set (UKB-PPP, Sun 2018)", "replication (ARIC, MESA, EPIC)")


def load(which):
    """Signals of set `which` with gene-id picks per method: dict method -> (picks n x NS of gene ids or None where silent, answered n x NS bool)."""
    out, K, D = V.gtex_single(which); gene = K.K.gene.to_numpy(); li = D.li.to_numpy(); near = gene[K.nearest[li]]; n = len(D); rep = lambda x: np.repeat(np.asarray(x, object)[:, None], NS, 1)  # noqa: E731
    M = {"nearest": (rep(near), np.ones((n, NS), bool))}
    z = np.load(out / "picks_cs2g.npz"); assert (z["sl"] == K.sl).all(); M["cS2G"] = (rep(gene[z["FULL"][li]]), np.repeat(z["FULL_answers"][li][:, None], NS, 1))
    zl = np.load(out / "picks_l2g.npz"); sl = zl["sl"]
    if which == 0:
        assert (sl == K.sl).all(); p = np.stack([zl[f"BASE|{j}"][li] for j in range(NS)], 1); assert (p >= 0).all(); M["L2G"] = (gene[p], np.ones((n, NS), bool))
        zf = np.load(out / "picks_flames.npz"); assert (zf["sl"] == K.sl).all(); f = zf["FULL"][li]; M["FLAMES"] = (rep(np.where(f >= 0, gene[np.maximum(f, 0)], near)), rep(f >= 0).astype(bool))
    else:
        kl = pd.read_parquet(out / "in_l2g/cand.parquet", columns=["studyLocusId", "gene"]); gl = kl.gene.to_numpy(); assert (np.unique(kl.studyLocusId.to_numpy(str)) == sl).all()
        ix = pd.Series(np.arange(len(sl)), index=sl); has = D.studyLocusId.isin(set(sl)).to_numpy(); P = np.full((n, NS), None, object)
        for j in range(NS):
            P[has, j] = gl[zl[f"BASE|{j}"][ix.loc[D.studyLocusId[has]].to_numpy()]]
        M["L2G"] = (P, np.repeat(has[:, None], NS, 1)); D["has_l2g"] = has
    D["set"] = SETS[which]; return D, M


def credit(M, m, judge, fill=True):
    """rows x NS: 1 where method m picks the judge's gene. fill False: a silent method earns nothing."""
    p, a = M[m]; c = (p == judge[:, None]).astype(np.float32); return c if fill else c * a


def rows_for(D, pair):
    """Signals where both methods of the pair have picks (L2G in the replication set: the 890 signals with L2G picks)."""
    if "L2G" in pair and "has_l2g" in D:
        return D.has_l2g.to_numpy()
    return np.ones(len(D), bool)


def available(M, pair):
    return all(m in M for m in pair)


def word(a, b):
    """a: difference M1 - M2 judged by the call-built label; b: judged by the encoding gene (est, ci95)."""
    (la, ha), (lb, hb) = a["ci95"], b["ci95"]
    if (la > 0 and hb < 0) or (ha < 0 and lb > 0):
        return "winner flips"
    if a["est"] * b["est"] < 0:
        return "ranking changes sign, undecided"
    if (la > 0 and lb > 0) or (ha < 0 and hb < 0):
        return "same winner"
    return "undecided"


def selftest():
    q = lambda e, a, b: {"est": e, "ci95": [a, b]}  # noqa: E731
    assert word(q(2, 1, 3), q(-2, -3, -1)) == "winner flips" and word(q(-2, -3, -1), q(2, 1, 3)) == "winner flips"
    assert word(q(2, 1, 3), q(-1, -3, 1)) == "ranking changes sign, undecided" and word(q(2, 1, 3), q(1, 0.5, 2)) == "same winner" and word(q(-2, -3, -1), q(-1, -2, -0.1)) == "same winner"
    assert word(q(2, 1, 3), q(1, -1, 3)) == "undecided" and word(q(1, -1, 3), q(1, -1, 3)) == "undecided"; print("words: self-test passed")
