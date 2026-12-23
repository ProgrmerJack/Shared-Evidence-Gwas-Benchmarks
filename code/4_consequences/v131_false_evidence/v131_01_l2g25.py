"""v131_01 — L2G 25.12 picks with true and with false QTL evidence (Amendment 38). LOCO, published training table and hyperparameters, seeds 501-520; seed j uses move j. No label is read.
Models: FULL, noP, noE, noS, NOQTL; eA / eB = the eQTL features computed from GTEx only / from all other bulk cohorts only; pA / pB = the pQTL features from UKB-PPP only / Sun 2018 only;
U_<family>_<dose> = FULL retrained after the family's evidence was moved to a random other gene in 50% or 100% of the training loci (does training unlearn it?).
Writes results/v131_false_evidence/picks_l2g25.npz: per model|evidence|seed the top rows of master.parquet.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v131_false_evidence/ (F48, F54, F57); amendments named in its code: Amendment 38, Amendment 36, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v131_false_evidence/v131_01_l2g25.py  (logged runtime 26 min, logs/v131/v131_01_l2g25.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/26_v131/v131_01_l2g25.py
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v131_lib import BASE, MODES, OUT, SEEDS, Mover  # noqa: E402
import v113_lib as T  # noqa: E402
from v117_01_features import features  # noqa: E402
import v117_lib as X117  # noqa: E402

G = {}; FAM = {"p": ("PQTL", "pqtl"), "e": ("EQTL", "eqtl"), "s": ("SQTL", "sqtl")}; SRC = {"eA": ("eqtl", "A", "eQtl", "gtex"), "eB": ("eqtl", "B", "eQtl", "eqtl"), "pA": ("pqtl", "A", "pQtl", "pqtl"), "pB": ("pqtl", "B", "pQtl", "pqtl")}; DOSES = (50, 100)


def train_move(dose, seed):
    """Training rows whose family evidence is taken from another gene of the same training locus, for a random `dose` percent of the loci."""
    c = G["trcode"]; r = np.random.default_rng([BASE, 99, dose, seed]); n = len(c); o = np.lexsort((r.random(n), c)); co = c[o]; last = np.r_[co[1:] != co[:-1], True]; first = np.r_[True, co[1:] != co[:-1]]; st = np.maximum.accumulate(np.where(first, np.arange(n), 0)); nx = np.roll(o, -1); nx[last] = o[st[last]]; src = np.arange(n); src[nx] = o
    k = c.max() + 1; hit = np.zeros(k, bool); hit[r.permutation(k)[:round(k * dose / 100)]] = True; return np.where(hit[c], src, np.arange(n))


def job(a):
    model, j = a; seed = SEEDS[j]; X, Xtr, y, ctr, chrom, here, V = (G[k] for k in ("X", "Xtr", "y", "ctr", "chrom", "here", "V")); feats = G["feats"]; col = lambda f: [feats.index(x) for x in T.FAMILIES[f]]  # noqa: E731
    var = {"real": None}; extra = None
    if model == "FULL":
        var.update({f"{f}|{m}": (FAM[f][1], m, col(FAM[f][0])) for f in FAM for m in MODES}); var.update({f"all|{m}": ("any", m, [c for f in FAM for c in col(FAM[f][0])]) for m in ("random", "bystander")}); fi = list(range(len(feats)))
    elif model[0] == "U":
        f = model.split("_")[1]; fi = list(range(len(feats))); var.update({f"{f}|{m}": (FAM[f][1], m, col(FAM[f][0])) for m in ("random", "bystander")}); s = train_move(int(model.split("_")[2]), seed); Xtr = Xtr.copy(); Xtr[:, col(FAM[f][0])] = Xtr[s][:, col(FAM[f][0])]
    elif model in SRC:
        mod, _, pre, kind = SRC[model]; base = [i for i, x in enumerate(feats) if not x.startswith(pre)]; t2, te = G["src"][model]; Xtr = np.hstack([Xtr[:, base], t2]); X = np.hstack([X[:, base], te]); fi = list(range(Xtr.shape[1])); new = list(range(len(base), Xtr.shape[1])); var.update({f"{model}|{m}": (kind, m, new) for m in MODES})
    else:
        out = {"noP": ["PQTL"], "noE": ["EQTL"], "noS": ["SQTL"], "NOQTL": ["PQTL", "EQTL", "SQTL"]}[model]; no = {c for f in out for c in col(f)}; fi = [i for i in range(len(feats)) if i not in no]
    src = {}
    for v, q in var.items():
        if q:
            d = V.dest(q[1], q[0], j); s = np.empty(len(d), int); s[d] = np.arange(len(d)); src[v] = s
    sc = {v: np.full(len(X), -np.inf, np.float32) for v in var}
    for c in np.unique(chrom):
        k = ctr != c; t = np.nonzero((chrom == c) & here)[0]; m = T.M.xgb.XGBClassifier(**dict(G["params"], random_state=seed), n_jobs=1).fit(Xtr[k][:, fi], y[k])
        for v, q in var.items():
            B = X[t]
            if q:
                B[:, q[2]] = X[src[v][t]][:, q[2]]
            sc[v][t] = m.predict_proba(B[:, fi])[:, 1]
    o = {}
    for v, s in sc.items():
        mx = np.full(len(V.sl), -np.inf); np.maximum.at(mx, V.code, s); o[f"{model}|{v}|{j}"] = np.nonzero(here & (s == mx[V.code]))[0].astype(np.int32)
    return a, o


def main():
    t0 = time.time(); V = Mover(); L = pd.concat([pd.read_parquet(OUT / f, columns=["studyLocusId", "chrom"]) for f in ("labels.parquet", "reference.parquet")]).drop_duplicates("studyLocusId").set_index("studyLocusId").chrom
    params, feats, _ = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); T.check_families(feats)
    fm = T.M.load_fm(set(V.sl), feats); r = V.row(fm.studyLocusId, fm.geneId); k = r >= 0; X = np.zeros((V.n, len(feats)), np.float32); X[r[k]] = fm.loc[k, feats].to_numpy(np.float32); here = np.zeros(V.n, bool); here[r[k]] = True; print("loci", len(V.sl), "master rows", V.n, "without a feature row", int((~here).sum()), "loci without any", len(V.sl) - len(np.unique(V.code[here])), flush=True); ids = fm[["studyLocusId", "geneId"]].reset_index(drop=True); del fm; gc.collect()
    trf = T.M.load_fm(set(tr.studyLocusId), [feats[0]])[["studyLocusId", "geneId"]]; C = pd.read_parquet(X117.OUT / "coloc_max.parquet"); trk = tr[["studyLocusId", "geneId"]]; S = {}
    have = set(C.studyLocusId) if False else None  # loci absent from coloc_max have no colocalisation at all and get 0, as in the release
    for nm, (mod, ab, pre, _) in SRC.items():
        q = C[(C.kind == mod) & (C.source == ab)]; sel = np.ones(len(q), bool); f = features(ids, q, sel, pre).to_numpy(np.float32); te = np.zeros((V.n, f.shape[1]), np.float32); te[r[k]] = f[k]; t2 = trk.merge(pd.concat([trf, features(trf, q, sel, pre)], axis=1), on=["studyLocusId", "geneId"], how="left", validate="one_to_one").iloc[:, 2:].to_numpy(np.float32)
        if np.isnan(t2).any():
            raise RuntimeError("missing training feature")
        S[nm] = (t2, te)
    for mod, pre in ((["pqtl"], "pQtl"), (["eqtl", "sceqtl"], "eQtl")):  # route check: both sources and all kinds together must give the published columns
        q = C[C.kind.isin(mod)]; f = features(ids, q, np.ones(len(q), bool), pre); d = np.abs(f[k].to_numpy(float) - X[r[k]][:, [feats.index(c) for c in f]].astype(float)).max(); print("route check", pre, "largest difference from the release", d, flush=True)
        if d > 1e-6:
            raise RuntimeError("source route does not reproduce the release")
    del C, ids, trf; gc.collect(); G.update(X=X, Xtr=tr[feats].to_numpy(np.float32), y=tr.goldStandardSet.to_numpy(), ctr=tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy(str), chrom=L.loc[V.sl].to_numpy(str)[V.code], here=here, V=V, feats=feats, params=params, src=S, trcode=pd.factorize(tr.studyLocusId)[0])
    models = ["FULL", "noP", "noE", "noS", "NOQTL", *SRC, *[f"U_{f}_{d}" for f in FAM for d in DOSES]]; tasks = [(m, j) for m in models for j in range(len(SEEDS))]; tasks = tasks[:2] if "--time" in sys.argv else tasks; res = {}
    with mp.get_context("fork").Pool(4) as p:
        for n, (a, o) in enumerate(p.imap_unordered(job, tasks)):
            res.update(o)
            if n % 20 == 19 or "--time" in sys.argv:
                print(n + 1, "of", len(tasks), round(time.time() - t0), "s", flush=True)
    if "--time" not in sys.argv:
        np.savez_compressed(OUT / "picks_l2g25.npz", **res); print("stored", len(res))


if __name__ == "__main__":
    main()
