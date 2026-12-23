"""v131_03 — cS2G and FLAMES picks with true and with false GTEx evidence (Amendment 38). Published cS2G weights and normalisation; the authors' released FLAMES models. 20 moves per mode, the same maps
as the GTEx-only L2G model. No label is read. Writes results/v131_false_evidence/{picks_cs2g,picks_flames}.npz (top rows of master.parquet; FLAMES per locus|trait).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v131_false_evidence/ (F48, F54, F57); amendments named in its code: Amendment 38, Amendment 36, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v124_crispr_labels, v128_third_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v131_false_evidence/v131_03_cs2g_flames.py  (logged runtime 21 s, logs/v131/v131_03_cs2g_flames.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/26_v131/v131_03_cs2g_flames.py
End of reproduction notes.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "2_evidence_sharing/v128_third_method")]
from v131_lib import MODES, NDRAW, OUT, REPO, Mover  # noqa: E402
from v122_lib import K, W  # noqa: E402

GT = "CLPP_GTEX_tissue_weighted_eQTL_sum"


def cs2g(V):
    L = pd.read_parquet(REPO / "results/v122_second_method/links.parquet"); L = L[L.studyLocusId.isin(set(V.sl))].reset_index(drop=True); g = K.index("GTeX_Finemapped"); A = L[K].to_numpy(float); key = pd.factorize(L.vid.astype(str) + "|" + L.snp)[0]; pip = L.pip.to_numpy(float); row = np.full(len(L), -1); ok = L.gene.notna().to_numpy(); row[ok] = V.row(L.studyLocusId[ok], L.gene[ok]); w0 = np.array(W, float); w0[g] = 0; base, gt = A @ w0, A[:, g] * W[g]; n = key.max() + 1
    outside = -2 - np.arange(len(L)); tgt0 = np.where(row >= 0, row, outside)  # genes that are not candidates keep their links: they count in the per-variant normalisation only
    hb, hg = base > 0, gt > 0; N = V.n + len(L) + 2; res = {}

    def top(k, t, v, p):
        u = k.astype(np.int64) * (2 * N) + (t + N); q, i = np.unique(u, return_inverse=True); s = np.bincount(i, v); kk = (q // (2 * N)).astype(int); tt = (q % (2 * N)) - N; pp = np.zeros(len(q)); pp[i] = p; tot = np.bincount(kk, s, n); x = pp * np.round(s / np.maximum(tot[kk], 1.0), 3); c = tt >= 0; z = np.bincount(tt[c], x[c], V.n); mx = np.zeros(len(V.sl)); np.maximum.at(mx, V.code, z); return np.nonzero((z > 1e-12) & (z >= mx[V.code] * (1 - 1e-12)))[0].astype(np.int32)
    cat = lambda d: (np.r_[key[hb], key[hg]], np.r_[tgt0[hb], d[hg]], np.r_[base[hb], gt[hg]], np.r_[pip[hb], pip[hg]])  # noqa: E731
    res["FULL|real|0"] = top(*cat(tgt0)); res["noG|real|0"] = top(key[hb], tgt0[hb], base[hb], pip[hb])
    for m in MODES:
        for j in range(NDRAW if m != "distance" else 1):
            d = V.dest(m, "gtex", j); res[f"FULL|g|{m}|{j}"] = top(*cat(np.where(row >= 0, d[np.maximum(row, 0)], outside)))
    old = pd.concat([pd.read_parquet(REPO / "results/v102/cs2g_picks_UKB.parquet"), pd.read_parquet(REPO / "results/v102/cs2g_picks_FinnGen.parquet")]); sl = pd.concat([pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId"]) for u in ("UKB", "FinnGen")]).studyLocusId.to_numpy(); old = dict(zip(sl, old.cs2g_top)); t = pd.Series(V.gene[res["FULL|real|0"]]).groupby(V.sl[V.code[res["FULL|real|0"]]]).agg(sorted).to_dict(); same = np.mean([t.get(s, []) == sorted(old[s]) for s in V.sl]); print("cS2G gate: picks equal to the stored ones at", same, "of", len(V.sl), "loci; with a pick", len(t), flush=True)
    if same < 1:
        raise SystemExit("GATE FAILED")
    np.savez_compressed(OUT / "picks_cs2g.npz", **res)


def flames(V):
    import v128_01_inputs as I
    import v128_03_matrix as F
    A = F.flames_table(); A = A[A.sl.isin(set(V.sl))].reset_index(drop=True); r = V.row(A.sl, A.ensg); k = r >= 0; A = A.reset_index(drop=True); loc, lu = pd.factorize(A.locus_); print("FLAMES rows", len(A), "loci x trait", len(lu), "rows that are candidates", int(k.sum()), flush=True)
    by = pd.Series(np.nonzero(k)[0], index=pd.MultiIndex.from_arrays([loc[k], r[k]])); g0 = A[GT].to_numpy(float)

    def top(g):
        x = A.copy(); x[GT] = g; x["rel_" + GT] = I.rel(g, A.locus_); s = np.where(k, I.score(x), -np.inf); mx = np.full(len(lu), -np.inf); np.maximum.at(mx, loc, s); return np.nonzero(k & (s == mx[loc]))[0].astype(np.int32)
    res = {"FULL|real|0": top(g0), "noG|real|0": top(np.zeros(len(A)))}; lost = []
    for m in MODES:
        for j in range(NDRAW if m != "distance" else 1):
            d = V.dest(m, "gtex", j); t = by.reindex(pd.MultiIndex.from_arrays([loc[k], d[r[k]]])).to_numpy(); g = np.where(k, 0.0, g0); ok = ~np.isnan(t); g[t[ok].astype(int)] = g0[k][ok]; lost.append(float(((g0[k] > 0) & ~ok).sum() / max((g0[k] > 0).sum(), 1))); res[f"FULL|g|{m}|{j}"] = top(g)
    old = pd.read_parquet(REPO / "results/v128_third_method/rows.parquet", columns=["locus_", "pick_FULL", "pick_EQTL_GTEX"]).drop_duplicates("locus_").set_index("locus_"); bad = {}
    for a, c in (("FULL|real|0", "pick_FULL"), ("noG|real|0", "pick_EQTL_GTEX")):
        t = pd.Series(A.ensg.to_numpy()[res[a]]).groupby(A.locus_.to_numpy()[res[a]]).agg(sorted); q = t.index.intersection(old.index); bad[c] = int(sum(t[i] != sorted(old[c][i]) for i in q)); print("FLAMES gate", c, "loci compared", len(q), "different", bad[c], flush=True)
    print("share of GTEx evidence lost because the target gene has no FLAMES row: max", max(lost)); np.savez_compressed(OUT / "picks_flames.npz", row=r, loc=loc, lu=np.array(lu, str), **{a: v for a, v in res.items()})
    if any(bad.values()):
        raise SystemExit("GATE FAILED")


if __name__ == "__main__":
    V = Mover(); cs2g(V); flames(V)
