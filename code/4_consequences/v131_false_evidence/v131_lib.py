"""v131_lib — moving one evidence source to the wrong gene of the same locus (analysis notes, Amendment 38). Importing it reads no label and no pick.
A move is a map over the candidate genes of a locus: the evidence of gene g is given to dest(g), and a label built from that evidence moves with it. No gene that takes part keeps its own evidence.
  random     every candidate takes part; the target is any other candidate with equal chance (one random cycle)
  distance   every candidate takes part; the target is the neighbour in distance rank from the lead (ranks 1<->2, 3<->4, ...; an odd last gene closes a cycle of three)
  bystander  PRIMARY: only genes that have a QTL of the same kind of their own (any locus, any study of the kind) take part; target as in random. Evidence never lands on a gene that could not carry it.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v131_false_evidence/ (F48, F54, F57); amendments named in its code: Amendment 38, Amendment 36, Amendment 42.
  Imported by other steps; not run on its own.
  Former path: scripts/26_v131/v131_lib.py
End of reproduction notes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v131_false_evidence"
sys.path[:0] = [str(REPO / p) for p in ("code/2_evidence_sharing/v108_v119_l2g_refits", "code/2_evidence_sharing/v117_v118_swap", "code/2_evidence_sharing/v122_second_method", "code/1_core/v100_v104_corrected_pipeline")]
MODES = ("random", "distance", "bystander"); KINDS = ("pqtl", "eqtl", "sqtl", "gtex", "any", "pqtl26", "eqtl26", "sqtl26"); NDRAW = 20; SEEDS = list(range(501, 521)); BASE = 20261310


class Mover:
    """Maps over master.parquet (one row per locus x candidate, sorted by locus and gene)."""

    def __init__(self, M=None):
        M = pd.read_parquet(OUT / "master.parquet") if M is None else M; self.sl, self.code = np.unique(M.studyLocusId.to_numpy(str), return_inverse=True); self.gene = M.gene.to_numpy(str)
        if (np.diff(self.code) < 0).any():
            raise ValueError("master is not sorted by locus")
        self.n = len(M); self.elig = {k: M[f"q_{k}"].to_numpy(bool) for k in KINDS}; self.rank = M["rank"].to_numpy(); self.ix = pd.Series(np.arange(self.n), index=pd.MultiIndex.from_arrays([M.studyLocusId, M.gene]))

    def row(self, sl, gene):
        return self.ix.reindex(pd.MultiIndex.from_arrays([sl, gene])).fillna(-1).astype(int).to_numpy()

    def _cycle(self, rows, key):
        """One cycle per locus over the given rows, in the order of key."""
        o = rows[np.lexsort((key, self.code[rows]))]; c = self.code[o]; d = np.arange(self.n); nx = np.roll(o, -1); last = np.r_[c[1:] != c[:-1], True]; first = np.r_[True, c[1:] != c[:-1]]; st = np.maximum.accumulate(np.where(first, np.arange(len(o)), 0)); nx[last] = o[st[last]]; d[o] = nx; return d

    def dest(self, mode, kind, draw):
        """dest[i] = master row that receives the evidence of row i; dest[i] == i means row i does not take part (or is alone)."""
        if mode == "distance":
            o = np.lexsort((self.rank, self.code)); c = self.code[o]; size = np.bincount(c); k = np.arange(len(o)) - np.searchsorted(c, c); n = size[c]; d = np.arange(self.n); t = np.where(k % 2 == 0, k + 1, k - 1); odd = (n % 2 == 1) & (n >= 3); t = np.where(odd & (k == n - 3), n - 2, np.where(odd & (k == n - 2), n - 1, np.where(odd & (k == n - 1), n - 3, t))); t = np.where(n == 1, 0, t); d[o] = o[np.arange(len(o)) - k + t]; return d
        r = np.random.default_rng([BASE, MODES.index(mode), KINDS.index(kind), draw]).random(self.n)
        rows = np.arange(self.n) if mode == "random" else np.nonzero(self.elig[kind])[0]; return self._cycle(rows, r[rows])


def selftest():
    r = np.random.default_rng(1); n = [1, 2, 3, 4, 5, 8, 9]; M = pd.DataFrame([(f"L{i}", f"G{j:02d}") for i, k in enumerate(n) for j in range(k)], columns=["studyLocusId", "gene"]); M["rank"] = M.groupby("studyLocusId").gene.transform(lambda x: r.permutation(len(x)))
    for k in KINDS:
        M[f"q_{k}"] = r.random(len(M)) < .5
    A = Mover(M)
    for m in MODES:
        for s in range(20):
            d = A.dest(m, "pqtl", s); assert sorted(d) == list(range(A.n)) and (A.code[d] == A.code).all(); part = np.ones(A.n, bool) if m != "bystander" else A.elig["pqtl"]; size = np.bincount(A.code[part], minlength=len(n))[A.code]; assert ((d != np.arange(A.n)) == (part & (size > 1))).all()
            if m == "distance":
                assert (np.abs(A.rank[d] - A.rank) <= 2).all()
    x = np.array([A.dest("random", "pqtl", s)[-9] for s in range(2000)]) if False else None; print("moves: self-test passed")


if __name__ == "__main__":
    selftest()
