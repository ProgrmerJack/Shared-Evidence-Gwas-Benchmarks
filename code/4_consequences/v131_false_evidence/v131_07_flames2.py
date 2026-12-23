"""v131_07 — Note 38a: FLAMES with both copies of the GTEx evidence moved (its GTEx feature and its eQTL Catalogue eQTL feature, which appears to contain GTEx). Same maps as v131_03; the
model without E has both set to 0. No label is read. Writes picks_flames2.npz.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v131_false_evidence/ (F48, F54, F57); amendments named in its code: Amendment 38, Amendment 36, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v124_crispr_labels, v128_third_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v131_false_evidence/v131_07_flames2.py  (logged runtime 32 s, logs/v131/v131_07_flames2.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/26_v131/v131_07_flames2.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "2_evidence_sharing/v128_third_method")]
from v131_lib import MODES, NDRAW, OUT, Mover  # noqa: E402
import v128_01_inputs as I  # noqa: E402
import v128_03_matrix as F  # noqa: E402

C = ("CLPP_GTEX_tissue_weighted_eQTL_sum", "mean_CLPP_eQTL_eQTLCatalog_max"); V = Mover(); A = F.flames_table(); A = A[A.sl.isin(set(V.sl))].reset_index(drop=True); r = V.row(A.sl, A.ensg); k = r >= 0; loc, lu = pd.factorize(A.locus_); by = pd.Series(np.nonzero(k)[0], index=pd.MultiIndex.from_arrays([loc[k], r[k]])); g0 = {c: A[c].to_numpy(float) for c in C}


def top(g):
    x = A.copy()
    for c in C:
        x[c] = g[c]; x["rel_" + c] = I.rel(g[c], A.locus_)
    s = np.where(k, I.score(x), -np.inf); mx = np.full(len(lu), -np.inf); np.maximum.at(mx, loc, s); return np.nonzero(k & (s == mx[loc]))[0].astype(np.int32)


res = {"FULL|real|0": top(g0), "noGC|real|0": top({c: np.zeros(len(A)) for c in C})}; old = np.load(OUT / "picks_flames.npz"); assert (old["FULL|real|0"] == res["FULL|real|0"]).all() and (old["row"] == r).all() and (old["loc"] == loc).all()
for m in MODES:
    for j in range(NDRAW if m != "distance" else 1):
        d = V.dest(m, "gtex", j); t = by.reindex(pd.MultiIndex.from_arrays([loc[k], d[r[k]]])).to_numpy(); ok = ~np.isnan(t); g = {}
        for c in C:
            v = np.where(k, 0.0, g0[c]); v[t[ok].astype(int)] = g0[c][k][ok]; g[c] = v
        res[f"FULL|gc|{m}|{j}"] = top(g)
np.savez_compressed(OUT / "picks_flames2.npz", row=r, loc=loc, lu=np.array(lu, str), **res); print("stored", len(res), "full picks equal v131_03")
