"""v113_lib — shared pieces of the drug-label experiment (v113) and the evidence-sharing matrix (v114), built on v108_01.
Leave-one-chromosome-out (LOCO) scoring: a locus on chromosome c is scored by a model trained without any credible set on c, so
no label (positive or negative) of any gene on c, and no overlapping or LD-linked training locus, reaches its scorer.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Imported by other steps; not run on its own.
  Former path: scripts/12_v108/v113_lib.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

HERE = Path(__file__).resolve()
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
import v108_01_retrain as M  # noqa: E402
import v102_lib as V  # noqa: E402
from v107_01_matched import RATERS, build  # noqa: E402

FAMILIES = {
    "PQTL": [f"pQtlColoc{m}{n}" for m in ("ClppMaximum", "H4Maximum") for n in ("", "Neighbourhood")],
    "EQTL": [f"eQtlColoc{m}{n}" for m in ("ClppMaximum", "H4Maximum") for n in ("", "Neighbourhood")],
    "SQTL": [f"sQtlColoc{m}{n}" for m in ("ClppMaximum", "H4Maximum") for n in ("", "Neighbourhood")],
    "VEP": [f"vep{m}{n}" for m in ("Maximum", "Mean") for n in ("", "Neighbourhood")],
    "DIST": [f"distance{m}{n}" for m in ("SentinelFootprint", "FootprintMean", "SentinelTss", "TssMean") for n in ("", "Neighbourhood")],
    "CONTEXT": ["geneCount500kb", "proteinGeneCount500kb", "credibleSetConfidence"],
}


def check_families(feats):
    flat = [f for v in FAMILIES.values() for f in v]
    if sorted(flat) != sorted(feats) or len(set(flat)) != len(flat):
        raise ValueError("families do not partition the feature list")


def credible_meta(sls, cols=("chromosome",)):
    out = []
    for f in sorted(glob.glob(str(M.OT / "credible_set_25.12" / "*.parquet"))):
        out.append(ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", *cols], filter=pc.field("studyLocusId").isin(sorted(sls))).to_pandas())
    d = pd.concat(out, ignore_index=True)
    if d.studyLocusId.duplicated().any() or set(sls) - set(d.studyLocusId):
        raise RuntimeError("credible sets missing or duplicated")
    return d.set_index("studyLocusId")


def make_panel(u, sources, contam, extra_calls=None):
    """Single-call rows where TSS, body, published L2G and cS2G all have a pick (v107 M1 rule); called gene not in contam (None = keep all)."""
    L = build(u, RATERS)
    if extra_calls is not None:
        n = len(L)
        L = L.merge(extra_calls, on="studyLocusId", how="left", validate="many_to_one")
        if len(L) != n:
            raise RuntimeError("label join changed the rows")
    rows = []
    for s in sources:
        c = [list(x) if x is not None else [] for x in L[f"call_{s}"]]
        for i, x in enumerate(c):
            if len(x) == 1 and (contam is None or x[0] not in contam) and all(len(L[col].iat[i]) for col in RATERS.values()):
                rows.append((u, i, s, x[0]))
    P = pd.DataFrame(rows, columns=["u", "i", "source", "called"])
    P["studyLocusId"] = L.studyLocusId.to_numpy()[P.i]
    P["chrom"] = L.chrom.astype(str).to_numpy()[P.i]
    P["cands"] = [list(x) for x in L.candidates.iloc[P.i]]
    for k, col in RATERS.items():
        P[f"pick_{k}"] = [sorted(x) for x in L[col].iloc[P.i]]
    return P


class Scorer:
    """Scores feature-matrix rows; candidates restricted per credible set. Picks are keyed by (studyLocusId)."""

    def __init__(self, fm, cand, feats, params, tr, tr_chrom):
        keep = np.fromiter((g in cand[s] for s, g in zip(fm.studyLocusId, fm.geneId)), bool, len(fm))
        fm = fm[keep].sort_values(["studyLocusId", "geneId"]).reset_index(drop=True)
        self.sl, self.code = np.unique(fm.studyLocusId.to_numpy(str), return_inverse=True)
        self.gene = fm.geneId.to_numpy(str)
        self.X = fm[feats].to_numpy(np.float32)
        self.chrom = None
        self.feats, self.params = feats, params
        self.Xtr = tr[feats].to_numpy(np.float32); self.ytr = tr.goldStandardSet.to_numpy(); self.ctr = np.asarray(tr_chrom, str)
        missing = set(cand) - set(self.sl)
        if missing:
            raise RuntimeError(f"{len(missing)} credible sets without feature-matrix candidates")

    def set_chrom(self, sl2chrom):
        self.chrom = np.array([sl2chrom[s] for s in self.sl[self.code]], str)

    def score(self, feats, seed, mode, keep=None):
        """mode 'insample' = one model on all kept training rows (as released); 'loco' = leave the locus's chromosome out."""
        fi = np.array([self.feats.index(f) for f in feats]); keep = np.ones(len(self.ytr), bool) if keep is None else keep
        if mode == "insample":
            return M.fit(self.Xtr[keep], self.ytr[keep], self.params, seed, fi).predict_proba(self.X[:, fi])[:, 1]
        out = np.full(len(self.X), np.nan, np.float32)
        for c in np.unique(self.chrom):
            k = keep & (self.ctr != c); t = self.chrom == c
            out[t] = M.fit(self.Xtr[k], self.ytr[k], self.params, seed, fi).predict_proba(self.X[t][:, fi])[:, 1]
        if np.isnan(out).any():
            raise RuntimeError("unscored rows")
        return out

    def tops(self, score):
        mx = np.full(len(self.sl), -np.inf); np.maximum.at(mx, self.code, score)
        hit = score == mx[self.code]
        t = {}
        for c, g in zip(self.code[hit], self.gene[hit]):
            t.setdefault(self.sl[c], []).append(str(g))
        return t


def clusters(P, pick_cols):
    return V.gene_clusters([sorted({c}.union(*map(set, t))) for c, t in zip(P.called, zip(*[P[f"pick_{k}"] for k in pick_cols]))])


def boot_means(Y, cell, n_cell, cl, n_boot, seed):
    """Joint cluster bootstrap. Y rows x arms; cell = integer label per row. Returns reps x cells x arms means."""
    uq, inv = np.unique(cl, return_inverse=True); C = len(uq)
    S = np.zeros((C, n_cell, Y.shape[1])); N = np.zeros((C, n_cell))
    np.add.at(S, (inv, cell), Y); np.add.at(N, (inv, cell), 1)
    rng = np.random.default_rng(seed); out = np.empty((n_boot, n_cell, Y.shape[1]))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, C, C), minlength=C).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[b] = np.tensordot(w, S, 1) / (w @ N)[:, None]
    return out


def ci(x, max_bad=0.05):
    """Percentile CI. A replicate can draw no cluster of a tiny label (NaN); up to max_bad of them are left out, more is an error."""
    x = np.asarray(x, float); bad = ~np.isfinite(x)
    if bad.mean() > max_bad:
        raise ValueError(f"{bad.sum()} of {len(x)} bootstrap replicates are not finite")
    return [float(v) for v in np.percentile(x[~bad], [2.5, 97.5])]


def require_frozen(exp, counts):
    """Scoring guard: label files must have the hashes, and the panels the row counts, written in docs/frozen_inputs/frozen_inputs.json
    (created only after the labels were frozen (Amendment 21) and the count amendment)."""
    import hashlib
    f = REPO / "docs/frozen_inputs/frozen_inputs.json"
    if not f.exists():
        raise SystemExit("HOLD: labels are not frozen (docs/frozen_inputs/frozen_inputs.json missing)")
    z = json.load(open(f))
    for p, h in z["sha256"].items():
        if hashlib.sha256((REPO / p).read_bytes()).hexdigest() != h:
            raise SystemExit(f"HOLD: {p} differs from its frozen hash")
    if counts is not None and counts != z["counts"][exp]:
        raise SystemExit(f"HOLD: row counts differ from the stored counts: {counts} vs {z['counts'][exp]}")
