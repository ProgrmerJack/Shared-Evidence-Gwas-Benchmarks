"""v123_01 — confirmatory evidence swap in L2G 26.12 (analysis notes, Amendment 30). For each modality the four features are computed from source A
only, B only, both (AB) or neither (NONE), in training and scoring rows alike; all other features as released. LOCO scoring, 20 seeds shared by all
models, association-unit weights, xgboost 3.4.1. Primary: each model's advantage on its own source's labels at loci where the two sources name
different single genes. Bootstrap, decision words and strata: v117_02_swap.
Writes results/v123_swap_2612/{swap.json, hits.npz, rows_<modality>.parquet}. --dry: random called genes, 2 seeds, output to $V123_DRY_OUT.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v123_swap_2612/ (F42); amendments named in its code: Amendment 30.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v119_external.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv_xgb341/bin/python code/2_evidence_sharing/v123_swap_2612/v123_01_swap.py  (logged runtime 44 min, logs/v123/swap.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v123/v123_01_swap.py
End of reproduction notes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import xgboost as xgb

DRY = "--dry" in sys.argv
os.environ.setdefault("V117_DRY_OUT", os.environ.get("V123_DRY_OUT", "."))  # read by v117_02 at import in a dry run; nothing is written there
os.environ.setdefault("V119_DRY_OUT", os.environ.get("V123_DRY_OUT", "."))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v123_00_build as K  # noqa: E402
import v117_02_swap as W  # noqa: E402
from v117_01_features import features  # noqa: E402

B, T, REPO = K.B, K.B.T, K.REPO
OUT = Path(os.environ["V123_DRY_OUT"]) if DRY else K.OUT
SEEDS = [201, 202] if DRY else list(range(201, 221))
PRE = {"eqtl": "eQtl", "sqtl": "sQtl"}
SOURCES = {"A": K.INT, "B": K.NEW5}
MODELS = ("A", "B", "AB", "NONE")
N_BOOT, BSEED = (100 if DRY else 4000), 20261301


def primary_word(e):
    """Registered decision on the disagreement loci of the primary modality: both own-source advantages must exclude 0."""
    return {"reciprocal reversal": "confirmed", "one-sided": "not confirmed: one-sided", "one source better on both references": "not confirmed: one source better on both",
            "null": "not confirmed: no effect", "undecided": "not confirmed: undecided"}[e["word"]]


def score_all(X, y, w0, ctr, Z, chrom, seeds):
    """LOCO scores, rows x seeds. Weights are rescaled to mean 1 over the training rows used; the binned matrix is shared by the seeds."""
    p = {k: v for k, v in B.HP.items() if k not in ("n_estimators", "random_state")}; out = np.full((len(Z), len(seeds)), np.nan, np.float32)
    for c in np.unique(chrom):
        k = ctr != c; t = chrom == c; w = w0[k] / w0[k].mean(); d = xgb.QuantileDMatrix(X[k], label=y[k], weight=w); e = xgb.DMatrix(Z[t])
        for j, s in enumerate(seeds):
            out[t, j] = xgb.train({**p, "seed": s, "nthread": B.N_JOBS}, d, B.HP["n_estimators"]).predict(e)
    if np.isnan(out).any():
        raise RuntimeError("unscored rows")
    return out


def disagreement(P, Y, cl):
    """Descriptive quantities at the disagreement loci: what each model names, symmetry, and the third reference at the same loci."""
    d = P.stratum == "different"; a, b = P[d & (P.ref == "A")].set_index("i"), P[d & (P.ref == "B")].set_index("i"); out = {"loci": int(len(a))}
    if len(a) < 10:
        return out
    A, B_ = np.nonzero((d & (P.ref == "A")).to_numpy())[0], np.nonzero((d & (P.ref == "B")).to_numpy())[0]
    if not (P.i.to_numpy()[A] == P.i.to_numpy()[B_]).all():
        raise RuntimeError("disagreement rows not paired")
    out["names_pct"] = {m: {"gene of A": 100 * float(Y[A, j].mean()), "gene of B": 100 * float(Y[B_, j].mean()), "another gene": 100 * float(1 - Y[A, j].mean() - Y[B_, j].mean())} for j, m in enumerate((*MODELS, "body", "tss"))}
    z = np.stack([Y[A, 0] - Y[A, 1], Y[B_, 1] - Y[B_, 0]], 1)  # loci x (own_A, own_B) x seeds
    r = W.two_way(z, np.zeros(len(z), int), 1, cl[A], N_BOOT, BSEED + 1)[:, 0]; p = z.mean((0, 2))
    out["asymmetry_own_A_minus_own_B"] = W.est(p[0] - p[1], r[:, 0] - r[:, 1])
    k = np.nonzero(((P.ref == "R") & P.i.isin(a.index)).to_numpy())[0]; q = P.iloc[k]; ga, gb = q.i.map(a.called), q.i.map(b.called)
    out["third_reference"] = {"rows": len(q), "gene_clusters": int(len(np.unique(cl[k]))) if len(k) else 0, "names_A_gene": int((q.called == ga).sum()), "names_B_gene": int((q.called == gb).sum()), "names_neither": int(((q.called != ga) & (q.called != gb)).sum())}
    if len(k) >= 10:
        v = np.stack([(q.called == ga).to_numpy(float), (q.called == gb).to_numpy(float)], 1)[:, :, None] * np.ones((1, 1, Y.shape[2])); x = np.concatenate([v, Y[k]], 1); r = W.two_way(x, np.zeros(len(k), int), 1, cl[k], N_BOOT, BSEED + 2)[:, 0]; p = x.mean((0, 2))
        out["third_reference"].update({"A right minus B right": W.est(p[0] - p[1], r[:, 0] - r[:, 1]), "accuracy_pct": {m: 100 * float(p[2 + j]) for j, m in enumerate((*MODELS, "body", "tss"))}, "model A minus model B": W.est(p[2] - p[3], r[:, 2] - r[:, 3])})
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True); B.configure(); t0 = time.time()
    if not json.load(open(K.OUT / "gate.json"))["passes"]:
        raise SystemExit("feature gate not passed")
    fz = None if DRY else json.load(open(REPO / "docs/frozen_inputs/frozen_inputs_v123.json"))
    if fz:
        for p, h in fz["sha256"].items():
            if hashlib.sha256((REPO / p).read_bytes()).hexdigest() != h:
                raise SystemExit(f"HOLD: {p} differs from its registered hash")
    tr, _ = B.splits(); cs = B.credible26(["id", "chromosome"], pc.field("id").isin(sorted(set(tr.credibleSetId)))).set_index("id").chromosome.astype(str); ctr = tr.credibleSetId.map(cs).to_numpy(str)
    n = tr.groupby("associationUnitId").credibleSetId.nunique(); w0 = np.minimum(1.0, np.sqrt(5.0 / tr.associationUnitId.map(n).to_numpy(float))); y = tr.goldStandardSet.to_numpy()
    if tr.groupby("associationUnitId").credibleSetId.apply(lambda s: s.map(cs).nunique()).max() != 1:
        raise RuntimeError("an association unit spans chromosomes")
    C = K.coloc(); mp = pd.read_parquet(K.OUT / "map.parquet").set_index("studyLocusId").cs26.to_dict(); PP = {}
    for mod in PRE:
        P = pd.concat([K.panel(u, mod, SOURCES["A"], SOURCES["B"], C, mp) for u in ("UKB", "FinnGen")], ignore_index=True); o = pd.read_parquet(REPO / f"results/v117_swap/rows_{mod}.parquet"); o = o[o.stratum == "different"]
        P["old_disagreement"] = [k in set_ for set_ in [set(zip(o.u, o.i))] for k in zip(P.u, P.i)]
        if fz and (P.u + "|" + P.ref + "|" + P.stratum).value_counts().to_dict() != fz["rows"][mod]:
            raise SystemExit("HOLD: row counts differ from the stored counts")
        if DRY:
            r = np.random.default_rng(1); P["called"] = [c[r.integers(len(c))] for c in P.cands]
        PP[mod] = P
    cand, chrom = {}, {}
    for P in PP.values():
        for s, c, h in zip(P.studyLocusId, P.cands, P.chrom):
            cand.setdefault(s, set(c)); chrom[s] = h
    full = B.feature_matrix(set(cand)).rename(columns={"credibleSetId": "studyLocusId"}); trf = B.feature_matrix(set(tr.credibleSetId)).rename(columns={"credibleSetId": "studyLocusId"})  # every protein-coding gene (Note 24a)
    trk = tr[["credibleSetId", "geneId"]].rename(columns={"credibleSetId": "studyLocusId"}); keep = np.fromiter((g in cand[s] for s, g in zip(full.studyLocusId, full.geneId)), bool, len(full))
    key = ["studyLocusId", "geneId"]; ti = trk.merge(trf[key].assign(r=np.arange(len(trf))), on=key, how="left", validate="one_to_one").r
    if ti.isna().any():
        raise RuntimeError("training gene missing from the feature matrix")
    ti = ti.to_numpy(int); SW = {}
    for pre, kinds in K.KINDS.items():  # self-test of this very route: every cohort and kind must give the released columns on training and scoring rows
        a, b = features(trf, C, C.kind.isin(kinds), pre), features(full, C, C.kind.isin(kinds), pre); cols = list(a)
        if np.abs(a.to_numpy()[ti] - tr[cols].to_numpy(np.float32)).max() != 0 or np.abs(b.to_numpy() - full[cols].to_numpy()).max() != 0:
            raise RuntimeError(f"{pre}: swapped-feature route does not reproduce the released columns")
    print("feature route self-test passed", round(time.time() - t0), flush=True)
    for mod, pre in PRE.items():
        for m in ("A", "B", "AB"):
            sel = (C.kind == mod) & C.cohort.isin(sum((list(SOURCES[k]) for k in m), [])); SW[(mod, m)] = (features(trf, C, sel, pre).to_numpy()[ti], features(full, C, sel, pre).to_numpy()[keep])
    res = {"dry": DRY, "seeds": SEEDS, "sources": SOURCES, "xgboost": xgb.__version__, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "nonzero_share_of_training_rows_pct": {f"{mod}|{m}": 100 * float((a[:, 0] > 0).mean()) for (mod, m), (a, _) in SW.items()}}
    fm = full[keep].reset_index(drop=True); del trf, C, full; S = T.Scorer.__new__(T.Scorer); S.sl, S.code = np.unique(fm.studyLocusId.to_numpy(str), return_inverse=True); S.gene = fm.geneId.to_numpy(str); S.X = np.empty((len(fm), 0)); ch = np.array([chrom[s] for s in S.sl[S.code]], str)
    pos = {k: i for i, k in enumerate(zip(fm.studyLocusId, fm.geneId))}; sc = {s: i for i, s in enumerate(S.sl)}; res["rows_without_feature_matrix"] = {}
    for mod, P in PP.items():
        k = P.studyLocusId.isin(sc); res["rows_without_feature_matrix"][mod] = int((~k).sum()); P = P[k].reset_index(drop=True); P["pos_called"] = [pos.get((s, c), -1) for s, c in zip(P.studyLocusId, P.called)]; P["sl_code"] = [sc[s] for s in P.studyLocusId]; PP[mod] = P.drop(columns="cands")
    del pos; print("credible sets", len(S.sl), "rows", len(fm), "training rows", len(tr), flush=True); hits = {}
    for mod, pre in PRE.items():
        base = [f for f in B.FEATS if not f.startswith(pre)]; Xt, Xe = tr[base].to_numpy(np.float32), fm[base].to_numpy(np.float32)
        for m in MODELS:
            a, b = (Xt, Xe) if m == "NONE" else (np.hstack([Xt, SW[(mod, m)][0]]), np.hstack([Xe, SW[(mod, m)][1]])); s_ = score_all(a, y, w0, ctr, b, ch, SEEDS)
            for j, sd in enumerate(SEEDS):
                mx = np.full(len(S.sl), -np.inf); np.maximum.at(mx, S.code, s_[:, j]); hits[(mod, m, sd)] = np.nonzero(s_[:, j] == mx[S.code])[0].astype(np.int32)
            print(mod, m, round(time.time() - t0), flush=True)
    np.savez_compressed(OUT / "hits.npz", sl=S.sl, gene=S.gene, code=S.code, **{"|".join(map(str, k)): v for k, v in hits.items()}); W.N_BOOT, W.BSEED = N_BOOT, BSEED; res["designs"] = {}
    for mod, P in PP.items():
        Y = np.empty((len(P), 6, len(SEEDS)))
        for j, m in enumerate(MODELS):
            for k, s in enumerate(SEEDS):
                Y[:, j, k] = W.accuracy_of(hits[(mod, m, s)], S, P)
        for j, col in ((4, "body"), (5, "tss")):
            Y[:, j] = np.array([(c in p) / len(p) for p, c in zip(P[col], P.called)])[:, None]
        P.assign(**{f"acc_{m}": Y[:, j].mean(1) for j, m in enumerate(MODELS)}).to_parquet(OUT / f"rows_{mod}.parquet", index=False); res["designs"][mod] = {}
        for u in ("UKB", "FinnGen"):
            z = (P.u == u).to_numpy(); q = P[z].reset_index(drop=True); v = Y[z]; cl = T.V.gene_clusters([sorted({c}.union(b, t)) for c, b, t in zip(q.called, q.body, q.tss)]); r = W.analyse(q, v); r["disagreement"] = disagreement(q, v, cl)
            # descriptive: disagreement loci that were not disagreement loci in v117
            nw = (q.stratum != "different") | ~q.old_disagreement; r["disagreement_new_loci_only"] = W.analyse(q, v, nw.to_numpy())["stratum_different"]; r["n_new_disagreement_loci"] = int(((q.stratum == "different") & (q.ref == "A") & ~q.old_disagreement).sum())
            dd = q.stratum == "different"; r["disagreement_per_seed"] = {k: (sg * 100 * (v[(dd & (q.ref == k)).to_numpy(), 0] - v[(dd & (q.ref == k)).to_numpy(), 1]).mean(0)).tolist() for k, sg in (("A", 1), ("B", -1))}; res["designs"][mod][u] = r
        print("analysed", mod, round(time.time() - t0), flush=True)
    res["primary_modality"] = fz["primary_modality"] if fz else "eqtl"; e = res["designs"][res["primary_modality"]]["UKB"]["stratum_different"]; res["registered_outcome_UKB"] = primary_word(e)
    json.dump(res, open(OUT / "swap.json", "w"), indent=1, default=float); print("finished", "(dry)" if DRY else json.dumps({"outcome": res["registered_outcome_UKB"], **{k: e[k] for k in ("own_A", "own_B", "delta_match")}}), flush=True)


if __name__ == "__main__":
    main()
