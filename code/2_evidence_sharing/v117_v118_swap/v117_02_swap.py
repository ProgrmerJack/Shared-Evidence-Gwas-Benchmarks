"""v117_02 — reciprocal evidence swap (analysis notes, Amendment 24). For each design (modality, gene set) L2G 25.12 is retrained with that modality's four
features computed from source A only, B only, both (AB) or neither (NONE); all other features as published. LOCO scoring, 20 seeds shared by all models.
Writes results/v117_swap/{swap.json, hits.npz}. --dry: called genes replaced by random candidates, 2 seeds, scratch output.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v117_swap/ (F33, F34, F35); amendments named in its code: Amendment 24, Amendment 25, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v117_v118_swap/v117_02_swap.py  (logged runtime 23 min, logs/v117/v117_02_swap.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/16_v117/v117_02_swap.py
End of reproduction notes.
"""
from __future__ import annotations

import gc
import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v117_lib as X  # noqa: E402
from v117_01_features import features  # noqa: E402

T = X.T
DRY = "--dry" in sys.argv
OUT = Path(os.environ["V117_DRY_OUT"]) if DRY else X.OUT
SEEDS = [101, 102] if DRY else list(range(101, 121))
N_BOOT, BSEED, NPROC, NULL_PP = (100 if DRY else 4000), 20261250, 4, 1.0
DESIGNS = {"sqtl": ("sqtl", False), "eqtl": ("eqtl", False), "pqtl": ("pqtl", False), "pqtl_matched": ("pqtl", True)}
MODELS = ("A", "B", "AB", "NONE")
G = {}


def job(a):
    """One LOCO pass: (design, model, seed) -> position (into the sorted unique credible sets) of every top-scoring row."""
    d, m, seed = a; S = G["S"]; base = [f for f in S.feats if not f.startswith(X.MODS[DESIGNS[d][0]])]
    bi = np.array([S.feats.index(f) for f in base]); tr_new, te_new = G["swap"][(d, m)] if m != "NONE" else (None, None)
    score = np.full(len(S.X), np.nan, np.float32)
    for c in np.unique(S.chrom):
        k = S.ctr != c; t = np.nonzero(S.chrom == c)[0]
        A, B = S.Xtr[k][:, bi], S.X[t][:, bi]
        if m != "NONE":
            A, B = np.hstack([A, tr_new[k]]), np.hstack([B, te_new[t]])
        p = dict(S.params, random_state=seed)
        score[t] = T.M.xgb.XGBClassifier(**p, n_jobs=1).fit(A, S.ytr[k]).predict_proba(B)[:, 1]
    if np.isnan(score).any():
        raise RuntimeError("unscored rows")
    mx = np.full(len(S.sl), -np.inf); np.maximum.at(mx, S.code, score); hit = np.nonzero(score == mx[S.code])[0].astype(np.int32)
    return a, hit


def accuracy_of(hit, S, P):
    """Fractional top-1 credit for every row of P (pos_called = feature-matrix row of the called gene, -1 if it has none)."""
    n = np.bincount(S.code[hit], minlength=len(S.sl)); is_hit = np.zeros(len(S.X), bool); is_hit[hit] = True
    ok = P.pos_called.to_numpy() >= 0
    return np.where(ok, is_hit[np.maximum(P.pos_called.to_numpy(), 0)], False) / n[P.sl_code.to_numpy()]


def two_way(Y, cell, n_cell, cl, n_boot, seed):
    """Y rows x models x seeds. Replicates of cell means x models, resampling gene clusters and seeds together (seeds paired across models)."""
    uq, inv = np.unique(cl, return_inverse=True); C, K = len(uq), Y.shape[2]
    S = np.zeros((C, n_cell, Y.shape[1], K)); N = np.zeros((C, n_cell)); np.add.at(S, (inv, cell), Y); np.add.at(N, (inv, cell), 1)
    rng = np.random.default_rng(seed); out = np.empty((n_boot, n_cell, Y.shape[1]))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, C, C), minlength=C).astype(float); s = np.bincount(rng.integers(0, K, K), minlength=K) / K
        with np.errstate(invalid="ignore", divide="ignore"):
            out[b] = np.tensordot(w, S, 1) @ s / (w @ N)[:, None]
    return out


def est(x0, r):
    return {"est": float(100 * x0), "ci95": T.ci(100 * np.asarray(r))}


def word(own_a, own_b):
    (la, ha), (lb, hb) = own_a["ci95"], own_b["ci95"]
    if la > 0 and lb > 0:
        return "reciprocal reversal"
    if (la > 0 and hb < 0) or (lb > 0 and ha < 0):
        return "one source better on both references"
    if all(-NULL_PP < v < NULL_PP for v in (la, ha, lb, hb)):
        return "null"
    if la > 0 or lb > 0:
        return "one-sided"
    return "undecided"


def analyse(P, Y, rule=None):
    """P rows of one universe, Y rows x models(A, B, AB, NONE, body, tss) x seeds."""
    if rule is not None:
        P, Y = P[rule].reset_index(drop=True), Y[rule]
    cl = T.V.gene_clusters([sorted({c}.union(b, t)) for c, b, t in zip(P.called, P.body, P.tss)])
    cells = {"A": P.ref == "A", "B": P.ref == "B", "R": P.ref == "R", "R_burden": P.stratum == "burden", "R_crispri": P.stratum == "crispri"}
    for s in ("own_only", "same", "different", "mixed"):
        for k in "AB":
            cells[f"{k}:{s}"] = (P.ref == k) & (P.stratum == s)
    for k in "AB":
        cells[f"{k}:both"] = (P.ref == k) & (P.stratum != "own_only")
    out = {"n": {}, "clusters": {}, "acc": {}}; pt, rp = {}, {}
    for j, (nm, m) in enumerate(cells.items()):
        m = m.to_numpy(); out["n"][nm] = int(m.sum())
        if m.sum() < 10:
            continue
        pt[nm] = Y[m].mean(0).mean(1)
    names = list(pt)
    # one joint resampling: rows enter every cell they belong to
    idx = np.concatenate([np.nonzero(cells[k].to_numpy())[0] for k in names]); cell = np.concatenate([np.full(int(cells[k].sum()), i) for i, k in enumerate(names)])
    R = two_way(Y[idx], cell, len(names), cl[idx], N_BOOT, BSEED)
    for i, k in enumerate(names):
        rp[k] = R[:, i]; out["acc"][k] = {m: float(100 * v) for m, v in zip((*MODELS, "body", "tss"), pt[k])}; out["clusters"][k] = int(len(np.unique(cl[cells[k].to_numpy()])))
    out["clusters"]["all"] = int(len(np.unique(cl)))

    def pair(a, b):
        if a not in pt or b not in pt:
            return None
        oa, ob = pt[a][0] - pt[a][1], pt[b][1] - pt[b][0]; ra, rb = rp[a][:, 0] - rp[a][:, 1], rp[b][:, 1] - rp[b][:, 0]
        e = {"own_A": est(oa, ra), "own_B": est(ob, rb), "delta_match": est((oa + ob) / 2, (ra + rb) / 2)}
        e["word"] = word(e["own_A"], e["own_B"]); return e
    out["main"] = pair("A", "B")
    for s in ("own_only", "both", "same", "different", "mixed"):
        out[f"stratum_{s}"] = pair(f"A:{s}", f"B:{s}")
    n = out["n"]; tot = 0.0; out["share_of_delta"] = {}
    for s in ("own_only", "same", "different", "mixed"):  # exact decomposition of delta_match by stratum (row-weighted within each reference)
        v = sum((n[f"{k}:{s}"] / n[k]) * sg * float((Y[cells[f"{k}:{s}"].to_numpy(), 0] - Y[cells[f"{k}:{s}"].to_numpy(), 1]).mean()) if n[f"{k}:{s}"] else 0.0 for k, sg in (("A", 1), ("B", -1))) / 2
        out["share_of_delta"][s] = 100 * v; tot += 100 * v
    if abs(tot - out["main"]["delta_match"]["est"]) > 1e-9:
        raise RuntimeError("strata do not add up to delta_match")
    ix = {m: i for i, m in enumerate((*MODELS, "body", "tss"))}
    out["contrasts"] = {f"{k}:{a}-{b}": est(pt[k][ix[a]] - pt[k][ix[b]], rp[k][:, ix[a]] - rp[k][:, ix[b]]) for k in names if k in ("A", "B", "R", "R_burden", "R_crispri")
                        for a, b in (("A", "B"), ("A", "NONE"), ("B", "NONE"), ("AB", "NONE"), ("AB", "A"), ("AB", "B"), ("A", "body"), ("B", "body"), ("AB", "body"))}
    d = {k: 100 * (Y[cells[k].to_numpy()][:, 0] - Y[cells[k].to_numpy()][:, 1]).mean(0) for k in ("A", "B")}
    out["per_seed"] = {"own_A": d["A"].tolist(), "own_B": (-d["B"]).tolist(), "delta_sd": float(np.std((d["A"] - d["B"]) / 2, ddof=1))}
    return out


def overall(w):
    ok = [m for m in ("sqtl", "eqtl", "pqtl") if w[m] == "reciprocal reversal"]
    if "sqtl" in ok and len(ok) >= 2:
        return "matching evidence picks the winner in at least two modalities"
    if "sqtl" in ok:
        return "shown for the primary modality only"
    if w["sqtl"] == "null":
        return "no match effect in the primary modality"
    return "not shown in the primary modality"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not json.load(open(X.OUT / "gate.json"))["passes"]:
        raise SystemExit("feature gate not passed")
    T.require_frozen("drug", None)
    params, feats, _ = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats)
    trc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy()
    BP, contam = X.both_platforms(), T.M.contam_set(); panels = {}
    for d, (mod, matched) in DESIGNS.items():
        panels[d] = pd.concat([X.panel(u, mod, BP if matched else None) for u in ("UKB", "FinnGen")], ignore_index=True)
        L = {u: pd.read_parquet(X.REPO / f"results/v102/loci_{u}.parquet", columns=["l2g_top"]).l2g_top for u in ("UKB", "FinnGen")}
        cs = {u: pd.read_parquet(X.REPO / f"results/v102/cs2g_picks_{u}.parquet").cs2g_top for u in L}
        n = lambda x: x is not None and len(x) > 0  # noqa: E731
        P = panels[d]; P["v107"] = [n(L[u].iat[i]) and n(cs[u].iat[i]) and c not in contam for u, i, c in zip(P.u, P.i, P.called)]
        if DRY:
            r = np.random.default_rng(1); P["called"] = [c[r.integers(len(c))] for c in P.cands]
    cand, chrom = {}, {}
    for P in panels.values():
        for s, c, h in zip(P.studyLocusId, P.cands, P.chrom):
            cand.setdefault(s, set(c)); chrom[s] = h
    fm = T.M.load_fm(set(cand), feats)
    have = set(fm.studyLocusId); miss = set(cand) - have
    S = T.Scorer(fm, {s: c for s, c in cand.items() if s in have}, feats, params, tr, trc); S.set_chrom(chrom); del fm; gc.collect()
    ids = pd.DataFrame({"studyLocusId": S.sl[S.code], "geneId": S.gene})
    # Neighbourhood needs every protein-coding gene of the credible set, not only the candidates: take the locus maximum over all genes
    C = pd.read_parquet(X.OUT / "coloc_max.parquet").astype({"kind": "category", "source": "category"}); full = T.M.load_fm(have, [feats[0]])[["studyLocusId", "geneId"]]
    trk = tr[["studyLocusId", "geneId"]]; trf = T.M.load_fm(set(tr.studyLocusId), feats)  # every protein-coding gene of the training loci; train.parquet lacks 2,761 of them
    # self-test of the route used below: all kinds and both sources must give the published columns on training AND scoring rows
    for pre, kinds in (("pQtl", ["pqtl"]), ("eQtl", ["eqtl", "sceqtl"]), ("sQtl", ["sqtl", "tuqtl"])):
        z = features(trf, C, C.kind.isin(kinds), pre); a = trk.merge(pd.concat([trf[["studyLocusId", "geneId"]], z], axis=1), on=["studyLocusId", "geneId"], how="left", validate="one_to_one")
        b = ids.merge(pd.concat([full, features(full, C, C.kind.isin(kinds), pre)], axis=1), on=["studyLocusId", "geneId"], how="left", validate="one_to_one")
        if np.abs(a[z.columns].to_numpy(float) - tr[z.columns].to_numpy(float)).max() != 0 or np.abs(b[z.columns].to_numpy(float) - S.X[:, [feats.index(c) for c in z.columns]].astype(float)).max() != 0:
            raise RuntimeError(f"{pre}: swapped-feature route does not reproduce the published columns")
    print("feature route self-test passed (training and scoring rows)", flush=True); trf = trf[["studyLocusId", "geneId"]]
    G["S"], G["swap"] = S, {}
    for d, (mod, matched) in DESIGNS.items():
        for m in ("A", "B", "AB"):
            sel = (C.kind == mod) & (C.source.isin(list(m)) if m != "AB" else True) & (C.geneId.isin(BP) if matched else True); pre = X.MODS[mod]
            f = pd.concat([full, features(full, C, sel, pre)], axis=1).rename(columns=str); te = ids.merge(f, on=["studyLocusId", "geneId"], how="left", validate="one_to_one").iloc[:, 2:].to_numpy(np.float32)
            t2 = trk.merge(pd.concat([trf, features(trf, C, sel, pre)], axis=1), on=["studyLocusId", "geneId"], how="left", validate="one_to_one").iloc[:, 2:].to_numpy(np.float32)
            if np.isnan(te).any() or np.isnan(t2).any():
                raise RuntimeError("missing swapped feature")
            G["swap"][(d, m)] = (t2, te)
    key = {k: i for i, k in enumerate(zip(ids.studyLocusId, ids.geneId))}; sc = {s: i for i, s in enumerate(S.sl)}; drop = {}
    for d in panels:
        P = panels[d]; k = P.studyLocusId.isin(have); drop[d] = int((~k).sum()); P = P[k].reset_index(drop=True)
        P["pos_called"] = [key.get((s, c), -1) for s, c in zip(P.studyLocusId, P.called)]; P["sl_code"] = [sc[s] for s in P.studyLocusId]; panels[d] = P.drop(columns="cands")
    del C, full, ids, key, cand, trf; gc.collect()
    tasks = [(d, m, s) for d in DESIGNS for m in MODELS for s in SEEDS if not (m == "NONE" and d == "pqtl_matched")]
    print("credible sets", len(S.sl), "rows", len(S.X), "tasks", len(tasks), "rows without feature matrix", drop, flush=True)
    hits = {}
    with mp.get_context("fork").Pool(NPROC) as pool:
        for i, (a, h) in enumerate(pool.imap_unordered(job, tasks)):
            hits[a] = h
            if (i + 1) % 40 == 0:
                print("done", i + 1, flush=True)
    res = {"dry": DRY, "seeds": SEEDS, "both_platform_proteins": len(BP), "rows_without_feature_matrix": drop, "credible_sets_missing": len(miss), "designs": {}, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    np.savez_compressed(OUT / "hits.npz", sl=S.sl, gene=S.gene, code=S.code, **{"|".join(map(str, k)): v for k, v in hits.items()})
    for d, P in panels.items():
        Y = np.empty((len(P), 6, len(SEEDS)))
        for j, m in enumerate(MODELS):
            for k, s in enumerate(SEEDS):
                Y[:, j, k] = accuracy_of(hits[("pqtl" if (m == "NONE" and d == "pqtl_matched") else d, m, s)], S, P)
        for j, col in ((4, "body"), (5, "tss")):
            Y[:, j] = np.array([(c in p) / len(p) for p, c in zip(P[col], P.called)])[:, None]
        P.assign(**{f"acc_{m}": Y[:, j].mean(1) for j, m in enumerate(MODELS)}).to_parquet(OUT / f"rows_{d}.parquet", index=False)
        res["designs"][d] = {u: {"all_rows": analyse(P[(P.u == u).to_numpy()].reset_index(drop=True), Y[(P.u == u).to_numpy()]), "v107_rule": analyse(P[(P.u == u).to_numpy()].reset_index(drop=True), Y[(P.u == u).to_numpy()], P.v107[P.u == u].to_numpy())} for u in ("UKB", "FinnGen")}
        print("analysed", d, flush=True)
    res["words_UKB"] = {d: res["designs"][d]["UKB"]["all_rows"]["main"]["word"] for d in DESIGNS}; res["overall_UKB"] = overall(res["words_UKB"])
    json.dump(res, open(OUT / "swap.json", "w"), indent=1)
    print("finished (dry)" if DRY else json.dumps({"words": res["words_UKB"], "overall": res["overall_UKB"]}), flush=True)


if __name__ == "__main__":
    main()
