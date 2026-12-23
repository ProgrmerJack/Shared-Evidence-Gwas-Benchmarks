"""v135_lib — shared pieces of Amendment 42 (remedies against benchmarks that share a method's evidence). Importing it compares no pick with a label.
One locus table (the masters of Amendments 38 and 39, identical where they overlap), the move maps of Amendment 38, one tie rule (distance to the gene body, then to the TSS, then gene id), label rows, bootstrap.

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Imported by other steps; not run on its own.
  Former path: scripts/28_v135/v135_lib.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; RES = REPO / "results"; OUT = RES / "v135_remedy"
sys.path[:0] = [str(REPO / "code" / d) for d in ("4_consequences/v131_false_evidence", "2_evidence_sharing/v117_v118_swap", "2_evidence_sharing/v108_v119_l2g_refits", "2_evidence_sharing/v122_second_method", "1_core/v100_v104_corrected_pipeline")]
from v131_lib import Mover  # noqa: E402
import v113_lib as T  # noqa: E402

SEEDS = list(range(101, 121)); NS = 20; LITTLE = ["BURDEN", "CRISPRI", "METAB", "MENDEL"]; EVU, EVX = ["PQTL", "EQTL", "SQTL"], ["XP", "XE", "XS"]
LAM = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9); WIDE = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0); GW = (0.0, 1.0, 2.5, 5.0, 7.5, 15.0, 30.0, 60.0, 120.0, 1000.0)
UK = re.compile(r"^\s*(UKB|UKBB|UK ?Biobank|UKBiobank)", re.I)


def cohorts(ids):
    """Per credible set: 'UKB' (UK Biobank listed), 'MVP' (Million Veteran Program listed or its paper), 'FinnGen', 'unknown', 'other'."""
    import pyarrow.dataset as ds
    m = T.credible_meta(set(ids), ("studyId",)).studyId; s = ds.dataset(sorted(glob.glob(str(T.M.OT / "study_25.12/*.parquet")))).to_table(columns=["studyId", "pubmedId", "cohorts", "projectId"]).to_pandas().drop_duplicates("studyId").set_index("studyId"); o = {}
    for sl, st in m.items():
        r = s.loc[st]; c = [str(x) for x in r.cohorts] if r.cohorts is not None and not isinstance(r.cohorts, float) else []
        o[sl] = "UKB" if any(UK.match(x) for x in c) else "MVP" if str(r.pubmedId) == "39024449" or any(x.upper() == "MVP" for x in c) else "FinnGen" if "FINNGEN" in f"{st} {r.projectId} {' '.join(c)}".upper() else "unknown" if not c or {x.lower() for x in c} <= {"multiple", "other", "nr", ""} else "other"
    return o


def labels():
    """Rows: studyLocusId, gene, type, chromosome, body, co. Little-shared rows and QTL-built rows (UKB; other cohorts) from the frozen v132 table; CODING_OWN from v127; TWO = UKB loci where source A and source B of a kind each name one gene (v131)."""
    P = pd.read_parquet(RES / "v132_training_cost/rows.parquet", columns=["studyLocusId", "chromosome", "gene", "type", "body"]); P = P[P.type.isin(LITTLE + EVU + EVX)]; C = pd.read_parquet(RES / "v127_selection_cost/rows.parquet", columns=["studyLocusId", "chromosome", "gene", "type", "body"]); P = pd.concat([P, C[C.type == "CODING_OWN"]], ignore_index=True); L = pd.read_parquet(RES / "v131_false_evidence/labels.parquet"); L = L[L.u == "UKB"]; W = []
    for a, b, k in (("gtex", "eother", "GTEX"), ("pqtl", "sun", "PPP")):
        x = L[L.label == a].drop_duplicates("studyLocusId").merge(L[L.label == b].drop_duplicates("studyLocusId")[["studyLocusId", "called"]], on="studyLocusId", suffixes=("", "_b")); W.append(pd.DataFrame({"studyLocusId": x.studyLocusId, "chromosome": x.chrom.astype(str), "gene": x.called, "gene_b": x.called_b, "type": f"TWO_{k}", "body": x.body}))
    P = pd.concat([P, *W], ignore_index=True); P["chromosome"] = P.chromosome.astype(str); return P


def master(ids):
    c = ["studyLocusId", "gene"]; M = pd.concat([pd.read_parquet(RES / f, filters=[("studyLocusId", "in", sorted(ids))]) for f in ("v131_false_evidence/master.parquet", "v132_training_cost/master.parquet")]).drop_duplicates(c).sort_values(c).reset_index(drop=True); return Mover(M)


def one_top(code, n, s, ok, rank):
    """Row index of the single chosen gene per locus (-1 = none) and the share of loci whose top score was tied."""
    s = np.where(ok, s, -np.inf); mx = np.full(n, -np.inf); np.maximum.at(mx, code, s); h = ok & np.isfinite(s) & (s >= mx[code] - 1e-12 * np.abs(np.where(np.isfinite(mx[code]), mx[code], 0))); r = np.full(n, np.inf); np.minimum.at(r, code[h], rank[h]); w = np.nonzero(h & (rank == r[code]))[0]; o = np.full(n, -1, np.int32); o[code[w]] = w; t = np.bincount(code[h], minlength=n); return o, 100 * float((t > 1).sum() / max((t > 0).sum(), 1))


def source(V, mode, kind, j):
    """src[i] = row whose evidence row i receives under move j."""
    d = V.dest(mode, kind, j); s = np.empty(V.n, int); s[d] = np.arange(V.n); return s


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7); return np.log(p / (1 - p))


def decoy_rows(code, dose, seed):
    """Training rows whose evidence comes from another gene of the same training locus, in `dose` percent of the loci; labels are not touched."""
    r = np.random.default_rng([20261501, dose, seed]); n = len(code); o = np.lexsort((r.random(n), code)); c = code[o]; last = np.r_[c[1:] != c[:-1], True]; first = np.r_[True, c[1:] != c[:-1]]; st = np.maximum.accumulate(np.where(first, np.arange(n), 0)); nx = np.roll(o, -1); nx[last] = o[st[last]]; src = np.empty(n, int); src[nx] = o; k = code.max() + 1; hit = np.zeros(k, bool); hit[r.permutation(k)[:round(k * dose / 100)]] = True; return np.where(hit[code], src, np.arange(n))


def est(v):
    return {"est": float(v[0]), "ci95": [float(x) for x in np.quantile(v[1:], [.025, .975])]}


# --- position-weighted decoys (conditional randomisation): the labelled evidence is swapped with that of a carrier drawn with the probability that real evidence of the kind has at that position, the own gene included
def basis(M):
    """Position features of every candidate: log distance to body and TSS, inside the body, rank classes."""
    b, t, k = np.log10(1 + M.dbody.to_numpy(float) / 1000), np.log10(1 + M.dtss.to_numpy(float) / 1000), M["rank"].to_numpy(); return np.column_stack([b, t, b * b, t * t, b * t, M.dbody.to_numpy() == 0, k == 0, k == 1, k == 2, k == 3, k >= 10]).astype(float)


def position_model(Z, code, elig, r):
    """Conditional logit: which carrier of a locus holds the single call, from position alone. r = labelled rows (one per locus). Returns the log weight of every row (-inf for rows that carry nothing)."""
    from scipy.optimize import minimize
    L = np.full(code.max() + 1, -1); L[code[r]] = np.arange(len(r)); e = elig.copy(); e[r] = True; i = np.nonzero(e & (L[code] >= 0))[0]; g = L[code[i]]; m, s = Z[i].mean(0), Z[i].std(0) + 1e-9; A = (Z[i] - m) / s; y = (Z[r] - m) / s

    def f(w):
        u = A @ w; mx = np.full(len(r), -np.inf); np.maximum.at(mx, g, u); p = np.exp(u - mx[g]); t = np.bincount(g, p, len(r)); q = p / t[g]; return -(y @ w).sum() + (np.log(t) + mx).sum() + .5 * w @ w, -(y.sum(0)) + A.T @ q + w
    w = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x; o = np.full(len(code), -np.inf); o[i] = A @ w; return o


def swap(code, lw, r, seed):
    """Map over all rows: in each labelled locus the labelled row and a carrier drawn by exp(lw) exchange their evidence (the draw may be the labelled row itself)."""
    g = np.random.default_rng([20261502, seed]).gumbel(size=len(code)); s = np.where(np.isfinite(lw), lw + g, -np.inf); mx = np.full(code.max() + 1, -np.inf); np.maximum.at(mx, code, s); top = np.full(code.max() + 1, -1); h = np.nonzero(np.isfinite(s) & (s == mx[code]))[0]; top[code[h]] = h; d = np.arange(len(code)); q = top[code[r]]; d[r] = q; d[q] = r; return d


def weighted_swaps(V, r, kind, ids):
    """20 position-weighted swaps for the labelled rows r of one evidence kind. The position model is fitted on odd chromosomes and used on even ones, and the reverse. ids: chromosome per locus."""
    M = pd.concat([pd.read_parquet(RES / f, columns=["studyLocusId", "gene", "dbody", "dtss", "rank"], filters=[("studyLocusId", "in", list(V.sl))]) for f in ("v131_false_evidence/master.parquet", "v132_training_cost/master.parquet")]).drop_duplicates(["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]); Z = basis(M); half = np.isin(ids, [str(c) for c in range(1, 23, 2)]); e = V.elig[kind].copy(); e[r] = True; lw = np.full(V.n, -np.inf)
    for h in (True, False):
        m = position_model(Z, V.code, V.elig[kind], r[half[V.code[r]] == h]); f = np.isfinite(m); c = np.linalg.lstsq(np.column_stack([Z[f], np.ones(f.sum())]), m[f], rcond=None)[0]; i = np.nonzero(e & (half[V.code] != h))[0]; lw[i] = np.column_stack([Z[i], np.ones(len(i))]) @ c
    return [swap(V.code, lw, r, j) for j in range(NS)]


def label_rows(V, P, t):
    """Locus-table rows of the labelled genes of one type, one per locus."""
    Q = P[P.type == t].drop_duplicates("studyLocusId"); r = V.row(Q.studyLocusId, Q.gene); return r[r >= 0]
