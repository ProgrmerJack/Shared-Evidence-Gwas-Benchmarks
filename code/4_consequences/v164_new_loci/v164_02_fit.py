"""v164_02 — scores of L2G 26.12 at the new loci (design: v164_01). No label is read and no score is compared with a call.
Arms: FULL; no_Q (without the pQTL, trans-pQTL, eQTL and sQTL features); no_E, no_S, no_P (without the eQTL, sQTL or cis-pQTL features); FULL_x and no_Q_x (as FULL and no_Q, training rows of
studies that are new since 25.12 left out); MOVED = the FULL fits scored with the 14 QTL features of the called gene and of one random other candidate swapped (partner[j, locus], fit j uses swap j).
Training rows, hyperparameters and weights of v119_lib, leave-one-chromosome-out, seeds 101-120. Writes results/v164_new_loci/{scores.npz,features.parquet,training_overlap.json}.
Run with .venv_xgb341 (xgboost 3.4.1; other versions do not reproduce the released model). --time: one seed of two arms, nothing written.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v164_new_loci/.
  Inputs: results/v164_new_loci/{calls,cand}.parquet; Data/ot_l2g_model_26_12; Data/ot_26_12/{l2g_feature_matrix,credible_set,study}; study table of 25.12 (external root).
  Run: code/4_consequences/v164_new_loci/run_build.sh fit (memory cap 5 GB, four threads).
End of reproduction notes.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v164_new_loci"; sys.path[:0] = [str(REPO / "code" / d) for d in ("2_evidence_sharing/v108_v119_l2g_refits", "1_core/v100_v104_corrected_pipeline")]
import v119_lib as B  # noqa: E402
from v101_01_coverage import OT, pds  # noqa: E402

SEEDS, SWAP = list(range(101, 121)), 20261219; QT = ("PQTL", "TRANSPQTL", "EQTL", "SQTL"); ARMS = {"FULL": (), "no_Q": QT, "no_E": ("EQTL",), "no_S": ("SQTL",), "no_P": ("PQTL",), "FULL_x": (), "no_Q_x": QT}


def main():
    t0 = time.time(); B.configure(); L = pd.read_parquet(OUT / "calls.parquet").sort_values("id", ignore_index=True); K = pd.read_parquet(OUT / "cand.parquet"); F = K[["id", "gene"]].merge(B.feature_matrix(set(L.id)).rename(columns={"credibleSetId": "id", "geneId": "gene"}), on=["id", "gene"], how="left", validate="one_to_one"); assert (F.gene.to_numpy() == K.gene.to_numpy()).all()
    here = F[B.FEATS[0]].notna().to_numpy(); X = F[B.FEATS].to_numpy(np.float32); ch = K.id.map(L.set_index("id").chromosome).to_numpy(str); print("loci", len(L), "candidates", len(K), "without features", int((~here).sum()), "loci without any", int(len(L) - K.id[here].nunique()), flush=True)
    d, _ = B.splits(); c = B.credible26(["id", "studyId", "chromosome"], pc.field("id").isin(sorted(set(d.credibleSetId)))).set_index("id"); d["chrom"], d["study"] = d.credibleSetId.map(c.chromosome.astype(str)), d.credibleSetId.map(c.studyId); assert d.chrom.notna().all() and d.study.notna().all()
    old = set(pds(OT / "study_25.12", ["studyId", "studyType"]).query("studyType == 'gwas'").studyId); isnew = ~d.study.isin(old).to_numpy(); nset = lambda m: {"rows": int(m.sum()), "credible sets": int(d.credibleSetId[m].nunique())}  # noqa: E731
    ov = {"training table": nset(np.ones(len(d), bool)), "from studies new since 25.12": nset(isnew), "from the studies of the loci used": nset(d.study.isin(set(L.studyId)).to_numpy()), "the loci themselves": nset(d.credibleSetId.isin(set(L.id)).to_numpy())}; print(json.dumps(ov), flush=True)
    # swap partners: for a locus with one call, a random other candidate that has features and a QTL of its own
    row = pd.Series(np.arange(len(K)), index=pd.MultiIndex.from_frame(K[["id", "gene"]])); called = row.reindex(pd.MultiIndex.from_arrays([L.id, L.call_any.fillna("")])).fillna(-1).astype(int).to_numpy(); ok = here & K.own_qtl.to_numpy(); st = np.searchsorted(K.id.to_numpy(str), L.id.to_numpy(str)); en = np.r_[st[1:], len(K)]; partner = np.full((len(SEEDS), len(L)), -1, np.int32)
    for j in range(len(SEEDS)):
        r = np.random.default_rng([SWAP, j])
        for i, q in enumerate(called):
            if q >= 0 and here[q]:
                o = np.arange(st[i], en[i]); o = o[ok[o] & (o != q)]
                if len(o):
                    partner[j, i] = o[r.integers(len(o))]
    qc = [B.FEATS.index(f) for fam in QT for f in B.FAMILIES[fam]]; assert len(qc) == 14
    sc = {a: np.full((len(SEEDS), len(K)), -np.inf, np.float32) for a in (*ARMS, "MOVED")}; yn = d.chrom.to_numpy(); chroms = np.unique(ch)

    def job(t):
        a, j = t; no = {x for f in ARMS[a] for x in B.FAMILIES[f]}; fe = [f for f in B.FEATS if f not in no]; fi = [B.FEATS.index(f) for f in fe]; keep = ~isnew if a.endswith("_x") else np.ones(len(d), bool)
        if a == "FULL":
            Y = X.copy(); m = partner[j] >= 0; Y[np.ix_(called[m], qc)] = X[np.ix_(partner[j][m], qc)]; Y[np.ix_(partner[j][m], qc)] = X[np.ix_(called[m], qc)]
        for c_ in chroms:
            t_ = np.nonzero((ch == c_) & here)[0]; f = B.fit(d[(yn != c_) & keep], fe, SEEDS[j], 1); sc[a][j, t_] = f.predict_proba(X[t_][:, fi])[:, 1]
            if a == "FULL":
                sc["MOVED"][j, t_] = f.predict_proba(Y[t_])[:, 1]
        return a, j
    tasks = [(a, j) for j in range(len(SEEDS)) for a in ARMS]; tasks = tasks[:2] if "--time" in sys.argv else tasks
    with ThreadPoolExecutor(4) as pool:
        for n, _ in enumerate(pool.map(job, tasks)):
            if n % 7 == 6 or "--time" in sys.argv:
                print(n + 1, "of", len(tasks), round(time.time() - t0), "s", flush=True)
    if "--time" in sys.argv:
        return
    assert all(np.isfinite(v[:, here]).all() for v in sc.values()); json.dump(ov, open(OUT / "training_overlap.json", "w"), indent=1); F.to_parquet(OUT / "features.parquet", index=False)
    np.savez_compressed(OUT / "scores.npz", seeds=np.array(SEEDS), partner=partner, called=called.astype(np.int32), **sc); print("stored", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
