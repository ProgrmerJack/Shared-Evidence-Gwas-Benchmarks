"""v126_01 — L2G 25.12 arms scored on every labelled locus of v126_00 (no label is read): LOCO, published training table and hyperparameters, 20 new seeds (401-420)
shared by all arms. NOISE = all 27 features, but the 12 QTL columns are shuffled across rows as one block (training and scoring rows apart): a negative control.
Writes results/v126_headline/{picks.npz, fm_flags.parquet}: top rows per arm and seed, and the seed-mean score of FULL, NOQTL, noPQTL.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_01_fit.py  (logged runtime 8 min, logs/v126/v126_01_fit.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_01_fit.py
End of reproduction notes.
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v126_headline"
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits")]
import v113_lib as T  # noqa: E402

SEEDS = list(range(401, 421)); G = {}; NPROC = 4
QT = ("PQTL", "EQTL", "SQTL")


def job(a):
    arm, seed = a; S = G["S"]; fi = G["arms"][arm]; s = np.full(len(S.X), np.nan, np.float32); A, B = S.Xtr, S.X
    if arm == "NOISE":
        r = np.random.default_rng([seed, 33]); q = G["q"]; A = A.copy(); A[:, q] = A[r.permutation(len(A))][:, q]; B = B.copy(); B[:, q] = B[r.permutation(len(B))][:, q]
    for c in np.unique(S.chrom):
        k, t = S.ctr != c, S.chrom == c; s[t] = T.M.fit(A[k], S.ytr[k], S.params, seed, fi).predict_proba(B[t][:, fi])[:, 1]
    if np.isnan(s).any():
        raise RuntimeError("unscored rows")
    mx = np.full(len(S.sl), -np.inf); np.maximum.at(mx, S.code, s); return a, np.nonzero(s == mx[S.code])[0].astype(np.int32), s if arm in ("FULL", "NOQTL", "noPQTL") else None


def main():
    T.M.N_JOBS = 1; L = pd.read_parquet(OUT / "labels.parquet").drop_duplicates("studyLocusId"); params, feats, _ = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats)
    trc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy(); cand = dict(zip(L.studyLocusId, map(set, L.candidates))); fm = T.M.load_fm(set(cand), feats); ok = [g in cand[s] for s, g in zip(fm.studyLocusId, fm.geneId)]; have = set(fm.studyLocusId[ok]); print("labelled credible sets", len(cand), "without feature rows", len(cand) - len(have), flush=True)
    fm = fm[fm.studyLocusId.isin(have)]; S = T.Scorer(fm, {s: cand[s] for s in have}, feats, params, tr, trc); S.set_chrom(dict(zip(L.studyLocusId, L.chromosome.astype(str)))); del fm; gc.collect()
    ix = lambda *f: np.array([i for i, x in enumerate(feats) if not any(x in T.FAMILIES[k] for k in f)])  # noqa: E731
    G.update(S=S, q=np.array([i for i, x in enumerate(feats) if "QtlColoc" in x]), arms={"FULL": ix(), "NOQTL": ix(*QT), "noPQTL": ix("PQTL"), "noEQTL": ix("EQTL"), "noSQTL": ix("SQTL"), "noCONTEXT": ix("CONTEXT"), "NOISE": ix()})
    F = pd.DataFrame({"studyLocusId": S.sl[S.code], "gene": S.gene, **{k: S.X[:, feats.index(f"{k[0]}QtlColocH4Maximum")] for k in ("p4", "e4", "s4")}}); F.to_parquet(OUT / "fm_flags.parquet", index=False)
    hit, mean = {}, {}
    with mp.get_context("fork").Pool(NPROC) as pool:
        for n, ((a, s), h, sc) in enumerate(pool.imap_unordered(job, [(a, s) for a in G["arms"] for s in SEEDS])):
            hit[f"{a}|{s}"] = h
            if sc is not None:
                mean[a] = mean.get(a, 0) + sc.astype(np.float64) / len(SEEDS)
            if (n + 1) % 35 == 0:
                print("done", n + 1, flush=True)
    np.savez_compressed(OUT / "picks.npz", sl=S.sl, gene=S.gene, code=S.code, **hit, **{f"mean|{a}": v.astype(np.float32) for a, v in mean.items()})
    full = {s: hit[f"FULL|{s}"] for s in SEEDS}
    for a in G["arms"]:
        print(a, "share of credible sets whose pick differs from FULL, mean over seeds: %.4f" % np.mean([len(np.unique(S.code[np.setxor1d(full[s], hit[f"{a}|{s}"])])) / len(S.sl) for s in SEEDS]))


if __name__ == "__main__":
    main()
