"""v134_lib — Amendment 41: a developer's choice and what it names. Importing it reads nothing.
A draw = one developer: 250 labelled genes of one label kind on the other chromosomes; the setting with the highest mean credit (ties between settings broken at random) is used on the chromosome left out. Arms: SHARED (labels built from eQTL, sQTL, pQTL colocalisation; cS2G: GTEx),
LITTLE (burden, CRISPRi, metabolite, independent coding), PUBLISHED (not tuned), BODY (nearest gene body). Outcomes are computed per draw and then averaged.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v134_downstream/ (F53); amendments named in its code: Amendment 41, Amendment 39.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v104, v105, v116_rs_confirm, v127_selection_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_gold_standards, Data/ot_gold_standards/gwas_gold_standards.191108.jsonl, Data/otg_22_09/l2g.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Imported by other steps; not run on its own.
  Former path: scripts/27_v134/v134_lib.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v134_downstream"; V127 = REPO / "results/v127_selection_cost"; sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests")]
LITTLE, SHARED = ["BURDEN", "CRISPRI", "METAB", "CODING_IND"], {"l2g": ["EQTL", "SQTL", "PQTL"], "cs2g": ["GTEX"]}; M, ND, CH = 250, 200, [str(i) for i in range(1, 23)] + ["X"]
lst = lambda x: list(x) if isinstance(x, (list, np.ndarray)) else []  # noqa: E731


def choose(C, U, fam, rng, n, weights=None, grid=None):
    """{arm: draws x chromosomes -> setting}. weights: multiplicity of every tuning gene (bootstrap). grid: allowed settings."""
    ok = np.arange(C.shape[1]) if grid is None else np.asarray(grid); ty, ch = U.type.to_numpy(), U.chrom.astype(str).to_numpy(); w = np.ones(len(U), int) if weights is None else weights; out = {}
    for a, t in (("SHARED", SHARED[fam]), ("LITTLE", LITTLE)):
        k = np.isin(ty, t); o = np.zeros((n, len(CH)), int)
        for j, c in enumerate(CH):
            p = np.repeat(np.nonzero(k & (ch != c))[0], w[k & (ch != c)])
            for d in range(n):
                s = C[p[rng.choice(len(p), min(M, len(p)), replace=False)]][:, ok].mean(0); b = np.nonzero(s >= s.max() - 1e-7)[0]; o[d, j] = ok[b[rng.integers(len(b))]]
        out[a] = o
    return out


class Drug:
    """Minikel target-indication pairs and, per pair, the OTG loci at which the target is a candidate for a similar indication (MeSH similarity >= 0.8). Support under a setting = the setting names the target at one of them."""

    def __init__(self, outcomes=False):
        import v116_01_rs as R
        pp, ind = R.load_common(); T = R.E.ti_universe(pp, ind); T = T[T.in_clinic].reset_index(drop=True); self.la = T.launched.to_numpy(bool) if outcomes else None; self.T = T.drop(columns=["launched"]); sim = {}
        for a, b in R.sim_lookup():
            sim.setdefault(a, set()).add(b)
        self.sim = sim; self.gene = pd.factorize(self.T.gene)[0]

    def link(self, mesh, start, sym, chrom):
        """mesh: list per locus; start: locus offsets; sym: symbol per candidate row. Returns pair index, locus index, position in locus."""
        n = len(start) - 1; loc = np.repeat(np.arange(n), np.diff(start)); pos = np.arange(len(sym)) - np.repeat(start[:-1], np.diff(start)); want = set(self.T.gene); k = np.isin(sym, list(want)); by = pd.DataFrame({"g": sym[k], "l": loc[k], "p": pos[k]}).groupby("g"); G = {g: (x.l.to_numpy(), x.p.to_numpy()) for g, x in by}; A, B, C = [], [], []
        for i, (g, m) in enumerate(zip(self.T.gene, self.T.indication_mesh_id)):
            if g in G:
                s = self.sim.get(m, set()) | {m}; l, p = G[g]; h = np.array([bool(s.intersection(mesh[x])) for x in l]); A.append(np.full(h.sum(), i)); B.append(l[h]); C.append(p[h])
        self.p, self.l, self.k = np.concatenate(A), np.concatenate(B), np.concatenate(C); self.pc = np.full(len(self.T), -1); self.pc[self.p] = [CH.index(x) for x in chrom[self.l]]; return self

    def support(self, pick):
        """pairs x settings"""
        hit = pick[self.l] == self.k[:, None]; o = np.zeros((len(self.T), pick.shape[1]), bool); np.logical_or.at(o, self.p, hit); return o

    def arm(self, S, choice):
        """draws x pairs: the setting of the draw for the pair's chromosome"""
        r = np.zeros((len(choice), len(self.T)), bool); k = np.nonzero(self.pc >= 0)[0]; r[:, k] = S[k[None, :], choice[:, self.pc[k]]]; return r


def log_rs(s, la, w):
    """s: draws x pairs. Log relative success per draw with pair weights."""
    ws = s @ w; xs = s @ (w * la); wn, xn = w.sum(), (w * la).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log((xs / ws) / ((xn - xs) / (wn - ws)))
