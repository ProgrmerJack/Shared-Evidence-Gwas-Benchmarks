"""v126_05 — Amendment 33 (c): the same contrast in L2G 26.12 (31 features; 14 QTL features incl. trans-pQTL removed together). Credible sets matched on study, lead variant and
method; model of v119_lib trained on train.parquet, LOCO, 10 seeds (401-410). Run with .venv_xgb341. --fit stores picks (no label read); without it the stored picks are
scored. Labels stay the 25.12 ones. Writes results/v126_headline/{picks_2612.npz, l2g2612.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v119_external.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv_xgb341/bin/python code/2_evidence_sharing/v126_headline/v126_05_l2g2612.py --fit  (logged runtime 6 min, logs/v126/v126_05_fit.log)
  Run: .venv_xgb341/bin/python code/2_evidence_sharing/v126_headline/v126_05_l2g2612.py  (logged runtime 16 s, logs/v126/v126_05_score.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_05_l2g2612.py
End of reproduction notes.
"""
from __future__ import annotations

import gc
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v126_headline"
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v126_headline"), str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]
import v119_lib as B  # noqa: E402
from v101_01_coverage import OT, pds  # noqa: E402

SEEDS = list(range(401, 411)); G = {}; ARMS = {"FULL": (), "NOQTL": ("PQTL", "TRANSPQTL", "EQTL", "SQTL")}


def job(a):
    arm, seed = a; d, X, che, code, n = G["t"]; out = {x for f in ARMS[arm] for x in B.FAMILIES[f]}; fe = [f for f in B.FEATS if f not in out]; j = [B.FEATS.index(f) for f in fe]; s = np.empty(len(X), np.float32)
    for c in np.unique(che):
        s[che == c] = B.fit(d[d.chrom != c], fe, seed, 1).predict_proba(X[che == c][:, j])[:, 1]
    mx = np.full(n, -np.inf); np.maximum.at(mx, code, s); return f"{arm}|{seed}", np.nonzero(s == mx[code])[0].astype(np.int32)


def fit():
    L = pd.read_parquet(OUT / "labels.parquet").drop_duplicates("studyLocusId"); m = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "variantId", "finemappingMethod"], pc.field("studyLocusId").isin(sorted(set(L.studyLocusId)))); m["mk"] = B.method_key(m.finemappingMethod)
    n = B.credible26(["id", "studyId", "leadVariantId", "fineMappingMethod"], pc.field("studyId").isin(sorted(set(m.studyId)))); n["mk"] = B.method_key(n.fineMappingMethod); n = n.rename(columns={"leadVariantId": "variantId"}); n = n[~n.duplicated(["studyId", "variantId", "mk"], keep=False)]; m = m.merge(n[["studyId", "variantId", "mk", "id"]], on=["studyId", "variantId", "mk"], how="inner", validate="one_to_one"); print("matched", len(m), "of", L.studyLocusId.nunique(), flush=True)
    L = L.merge(m[["studyLocusId", "id"]], on="studyLocusId"); F = B.feature_matrix(set(L.id)); e = L[["studyLocusId", "id", "chromosome", "candidates"]].explode("candidates").rename(columns={"id": "credibleSetId", "candidates": "geneId"}); F = F.merge(e, on=["credibleSetId", "geneId"], validate="one_to_one"); d, _ = B.splits(); ch = B.credible26(["id", "chromosome"], pc.field("id").isin(sorted(set(d.credibleSetId)))).set_index("id").chromosome.astype(str); d["chrom"] = d.credibleSetId.map(ch)
    if d.chrom.isna().any():
        raise RuntimeError("training set without chromosome")
    code, sl = pd.factorize(F.studyLocusId); G["t"] = (d, F[B.FEATS].to_numpy(np.float32), F.chromosome.astype(str).to_numpy(), code, len(sl)); gene = F.geneId.to_numpy(str); del F; gc.collect(); hit = {}
    with mp.get_context("fork").Pool(4) as p:
        for i, (k, h) in enumerate(p.imap_unordered(job, [(a, s) for a in ARMS for s in SEEDS])):
            hit[k] = h; print("done", i + 1, flush=True)
    np.savez_compressed(OUT / "picks_2612.npz", sl=np.array(sl, str), code=code, gene=gene, **hit)


def score():
    import v126_03_headline as H
    z = np.load(OUT / "picks_2612.npz"); sl, code, gene = z["sl"], z["code"], z["gene"]; R, Y, S = H.load(); k = R.studyLocusId.isin(set(sl)).to_numpy(); pos = pd.Series(np.arange(len(code)), index=pd.MultiIndex.from_arrays([sl[code], gene])); pc_ = pos.reindex(pd.MultiIndex.from_arrays([R.studyLocusId[k], R.gene[k]])).fillna(-1).astype(int).to_numpy(); sc = pd.Series(np.arange(len(sl)), index=sl).loc[R.studyLocusId[k]].to_numpy()
    def cr(h):
        t = np.zeros(len(code), bool); t[h] = True; return np.where(pc_ >= 0, t[np.maximum(pc_, 0)], False) / np.bincount(code[h], minlength=len(sl))[sc]
    D26 = np.stack([cr(z[f"FULL|{s}"]) - cr(z[f"NOQTL|{s}"]) for s in SEEDS], 1); D25 = (Y["FULL"] - Y["NOQTL"])[k]; Q = R[k].reset_index(drop=True); o = {"matched_rows": int(k.sum()), "all_rows": len(R)}
    for n, m in S.items():
        m = m[k]; q = Q[m].reset_index(drop=True); lab = q.label.to_numpy(); al = np.ones(len(q), bool); o[n] = {"n": {l: int((lab == l).sum()) for l in np.unique(lab)}}
        for v, D, ns in (("26.12", D26[m], len(SEEDS)), ("25.12 on the same rows", D25[m], len(H.SEEDS))):
            b = H.Boot(q.cl.to_numpy(), k=ns); e = {"by_label": {l: H.est(*b.mean(D, lab == l)) for l in np.unique(lab) if (lab == l).sum() >= 10}}; s, r = H.combine(b, D, lab, al, H.SH), H.combine(b, D, lab, al, H.REF)
            if s and r:
                e.update(shared=H.est(*s), non_shared=H.est(*r), overstatement=H.est(s[0] - r[0], s[1] - r[1])); e["word"] = H.word(e["overstatement"])
            o[n][v] = e
    json.dump(o, open(OUT / "l2g2612.json", "w"), indent=1); print(json.dumps({n: o[n]["26.12"].get("overstatement") for n in S}))


if __name__ == "__main__":
    fit() if "--fit" in sys.argv else score()
