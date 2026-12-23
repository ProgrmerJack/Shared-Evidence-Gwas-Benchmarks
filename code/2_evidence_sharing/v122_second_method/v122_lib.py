"""v122_lib — cS2G arithmetic shared by the v122 scripts. Importing it reads no label.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v122_second_method/ (F41); amendments named in its code: Amendment 29.
  Imported by other steps; not run on its own.
  Former path: scripts/18_v122/v122_lib.py
End of reproduction notes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v122_second_method"
K = ["Exon", "Promoter", "GTeX_Finemapped", "eQTLGen_Finemapped", "EpiMap", "ABC", "Cicero"]
W = np.array([100.0, 100.0, 7.5, 25.0, 1.9, 1.0, 1.0])  # recovered from the published scores; Gazal 2022 Supplementary Table 6 order
FAMILIES = {"EXON": ["Exon"], "PROMOTER": ["Promoter"], "EQTL_GTEX": ["GTeX_Finemapped"], "EQTL_EQTLGEN": ["eQTLGen_Finemapped"], "ENHANCER": ["EpiMap", "ABC", "Cicero"]}


def score_rows(V, snp, w):
    r = V @ w; _, i = np.unique(snp, return_inverse=True); t = np.bincount(i, r); return r / np.maximum(t[i], 1.0)


class Locus:
    """Locus-level cS2G; SNP-gene scores are rounded to 3 decimals as in the published files. Links are kept for every gene of a SNP, because the per-SNP normalisation uses all of them; candidates are applied afterwards."""

    def __init__(self, L):
        # key: one per credible-set variant x SNP entry, so two variants at one position are normalised separately
        self.V = L[K].to_numpy(float); self.key = pd.factorize(L.vid.astype(str) + "|" + L.snp)[0]; self.pip = L.pip.to_numpy(float); ok = L.gene.notna().to_numpy(); self.ok = ok
        pr = (L.studyLocusId + "|" + L.gene.fillna(""))[ok]; self.pc, self.pu = pd.factorize(pr); self.sl = np.array([x.split("|")[0] for x in self.pu]); self.ge = np.array([x.split("|")[1] for x in self.pu]); self.n = int(self.key.max()) + 1

    def scores(self, w, V=None):
        V = self.V if V is None else V; r = V @ w; t = np.bincount(self.key, r, self.n); s = self.pip * np.round(r / np.maximum(t[self.key], 1.0), 3); return np.bincount(self.pc, s[self.ok], len(self.pu))

    def picks(self, w, V=None, cand=None):
        """{studyLocusId: sorted top genes}; ties kept; a gene needs a score above 0. cand: set of 'locus|gene' keys allowed (None = all)."""
        s = self.scores(w, V); m = s > 1e-12
        if cand is not None:
            m &= cand
        d = pd.DataFrame({"sl": self.sl[m], "g": self.ge[m], "s": s[m]}); mx = d.groupby("sl").s.transform("max"); d = d[d.s >= mx * (1 - 1e-12)]; return d.groupby("sl").g.agg(sorted).to_dict()

    def mask(self, a):
        """Candidate mask from a table with studyLocusId and candidates."""
        e = a.drop_duplicates("studyLocusId").explode("candidates"); return pd.Index(self.pu).isin(e.studyLocusId + "|" + e.candidates)

    def restrict(self, a, w, V=None):
        p = self.picks(w, V, self.mask(a)); return [p.get(s, []) for s in a.studyLocusId]
