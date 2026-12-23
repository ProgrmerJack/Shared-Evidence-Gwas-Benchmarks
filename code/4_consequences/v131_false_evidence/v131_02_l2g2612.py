"""v131_02 — L2G 26.12 picks with true and with false QTL evidence (Amendment 38). Model of v119_lib (31 features, association-unit weights, training rows only), LOCO, seeds 501-520; seed j uses
move j. Families pQTL, eQTL, sQTL (four features each); 'all' also moves the two trans-pQTL features. No label is read. Run with .venv_xgb341.
Writes results/v131_false_evidence/picks_l2g26.npz (top rows of master.parquet).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v131_false_evidence/ (F48, F54, F57); amendments named in its code: Amendment 38, Amendment 36, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v119_external.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv_xgb341/bin/python code/4_consequences/v131_false_evidence/v131_02_l2g2612.py  (logged runtime 40 min, logs/v131/v131_02_l2g2612.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/26_v131/v131_02_l2g2612.py
End of reproduction notes.
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v131_lib import MODES, OUT, SEEDS, Mover  # noqa: E402
import v119_lib as B  # noqa: E402

G = {}; FAM = {"p": ("PQTL", "pqtl26"), "e": ("EQTL", "eqtl26"), "s": ("SQTL", "sqtl26")}; QT = ("PQTL", "TRANSPQTL", "EQTL", "SQTL"); DROP = {"FULL": (), "noP": ("PQTL",), "noE": ("EQTL",), "noS": ("SQTL",), "NOQTL": QT}


def job(a):
    model, j = a; d, X, here, chrom, V = (G[k] for k in ("d", "X", "here", "chrom", "V")); no = {x for f in DROP[model] for x in B.FAMILIES[f]}; fe = [f for f in B.FEATS if f not in no]; fi = [B.FEATS.index(f) for f in fe]; col = lambda *q: [B.FEATS.index(x) for f in q for x in B.FAMILIES[f]]  # noqa: E731
    var = {"real": None}
    if model == "FULL":
        var.update({f"{f}|{m}": (FAM[f][1], m, col(FAM[f][0])) for f in FAM for m in MODES}); var.update({f"all|{m}": ("any", m, col(*QT)) for m in ("random", "bystander")})
    src = {}
    for v, q in var.items():
        if q:
            t = V.dest(q[1], q[0], j); s = np.empty(len(t), int); s[t] = np.arange(len(t)); src[v] = s
    sc = {v: np.full(len(X), -np.inf, np.float32) for v in var}
    for c in np.unique(chrom):
        t = np.nonzero((chrom == c) & here)[0]
        if not len(t):
            continue
        m = B.fit(d[d.chrom != c], fe, SEEDS[j], 1)
        for v, q in var.items():
            Y = X[t]
            if q:
                Y[:, q[2]] = X[src[v][t]][:, q[2]]
            sc[v][t] = m.predict_proba(Y[:, fi])[:, 1]
    o = {}
    for v, s in sc.items():
        mx = np.full(len(V.sl), -np.inf); np.maximum.at(mx, V.code, s); o[f"{model}|{v}|{j}"] = np.nonzero(here & (s == mx[V.code]))[0].astype(np.int32)
    return a, o


def main():
    t0 = time.time(); V = Mover(); B.configure(); L = pd.concat([pd.read_parquet(OUT / f, columns=["studyLocusId", "chrom", "cs26"]) for f in ("labels.parquet", "reference.parquet")]).drop_duplicates("studyLocusId").set_index("studyLocusId"); m = L.cs26.dropna(); inv = dict(zip(m, m.index))
    F = B.feature_matrix(set(m)); F["sl"] = F.credibleSetId.map(inv); r = V.row(F.sl, F.geneId); k = r >= 0; X = np.zeros((V.n, len(B.FEATS)), np.float32); X[r[k]] = F.loc[k, B.FEATS].to_numpy(np.float32); here = np.zeros(V.n, bool); here[r[k]] = True; del F; gc.collect(); print("loci", len(V.sl), "mapped to 26.12", len(m), "with features", len(np.unique(V.code[here])), "rows", int(here.sum()), flush=True)
    d, _ = B.splits(); ch = B.credible26(["id", "chromosome"], pc.field("id").isin(sorted(set(d.credibleSetId)))).set_index("id").chromosome.astype(str); d["chrom"] = d.credibleSetId.map(ch)
    if d.chrom.isna().any():
        raise RuntimeError("training set without chromosome")
    G.update(d=d, X=X, here=here, chrom=L.chrom.loc[V.sl].to_numpy(str)[V.code], V=V); tasks = [(a, j) for a in DROP for j in range(len(SEEDS))]; tasks = tasks[:2] if "--time" in sys.argv else tasks; res = {}
    with mp.get_context("fork").Pool(4) as p:
        for n, (a, o) in enumerate(p.imap_unordered(job, tasks)):
            res.update(o)
            if n % 10 == 9 or "--time" in sys.argv:
                print(n + 1, "of", len(tasks), round(time.time() - t0), "s", flush=True)
    if "--time" not in sys.argv:
        np.savez_compressed(OUT / "picks_l2g26.npz", **res); print("stored", len(res))


if __name__ == "__main__":
    main()
