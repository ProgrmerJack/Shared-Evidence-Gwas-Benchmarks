"""v118_01 — inference for the evidence-sharing matrix (analysis notes, Amendment 25). Same panels, arms, LOCO scoring and contrasts as v114; 20 new seeds
paired across arms; two-way (gene cluster x seed) bootstrap; leave-one-family-out shared minus disjoint; matched and size-matched removal controls.
Writes results/v118_matrix_inference/{inference.json, hits.npz}. --dry: random called genes, few tasks, scratch output.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v118_matrix_inference/ (F1); amendments named in its code: Amendment 25.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/eqtl_catalogue_somalogic/SomaLogic_Ensembl_96_phenotype_metadata.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v117_v118_swap/v118_01_inference.py  (logged runtime 45 min, logs/v118/v118_01_inference.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/16_v117/v118_01_inference.py
End of reproduction notes.
"""
from __future__ import annotations

import gc
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v117_lib as X  # noqa: E402
from v117_02_swap import accuracy_of, two_way  # noqa: E402
import v114_01_matrix as V4  # noqa: E402

T = X.T
DRY = "--dry" in sys.argv
OUT = Path(os.environ["V118_DRY_OUT"]) if DRY else X.REPO / "results/v118_matrix_inference"
SEEDS = [101, 102] if DRY else list(range(101, 121))
N_BOOT, BSEED, NPROC, DRAW_SEED, N_SIZE = (100 if DRY else 4000), 20261251, 4, 20261252, (3 if DRY else 199)
FAM, LABELS = V4.FAM, V4.LABELS
TARGET = {"PQTL": "pqtl_coloc", "EQTL": "eqtl_coloc", "SQTL": "sqtl_coloc", "VEP": "coding_own"}
TIGHT, WIDE = (0.1, 2.0, 0.15), (0.2, 3.0, 0.25)  # missingness +-, gain ratio, mean |Spearman| +-
G = {}


def job(a):
    arm, seed = a; S = G["S"]; score = S.score(G["arms"][arm], seed, "loco")
    mx = np.full(len(S.sl), -np.inf); np.maximum.at(mx, S.code, score); return a, np.nonzero(score == mx[S.code])[0].astype(np.int32)


def matched_sets(tr, feats, params):
    """All 4-feature sets outside a family that match it on missingness, total gain and mean |rho| (training rows), at both tolerances."""
    Xf = tr[feats]; miss = (Xf == 0).mean(); rho = Xf.corr("spearman").abs(); b = T.M.fit(Xf.to_numpy(np.float32), tr.goldStandardSet.to_numpy(), params, 777, np.arange(len(feats))).get_booster()
    g0 = b.get_score(importance_type="total_gain"); gain = pd.Series({f: g0.get(f"f{i}", 0.0) for i, f in enumerate(feats)}); gain /= gain.sum()
    pr = lambda s: (miss[s].mean(), gain[s].sum(), rho.loc[s, s].to_numpy()[np.triu_indices(len(s), 1)].mean())  # noqa: E731
    out = {}
    for f in TARGET:
        p = pr(T.FAMILIES[f]); pool = [x for x in feats if x not in T.FAMILIES[f]]; z = {"properties": p, "tight": [], "wide": []}
        for s in itertools.combinations(pool, 4):
            q = pr(list(s))
            for nm, (a, r, c) in (("tight", TIGHT), ("wide", WIDE)):
                if abs(q[0] - p[0]) <= a and 1 / r <= q[1] / p[1] <= r and abs(q[2] - p[2]) <= c:
                    z[nm].append(list(s))
        out[f] = z
    return out


def loo(drop, labels):
    """Shared minus disjoint, leaving out each shared family (its row goes from both sides); also without the two families that share with no label."""
    cells = [(f, l) for f in FAM for l in labels]; m = lambda c: np.mean([drop[k] for k in c], axis=0)  # noqa: E731
    f_ = lambda keep: m([c for c in cells if c in V4.SHARED and c[0] in keep]) - m([c for c in cells if V4.cls(*c) == "DISJOINT" and c[0] in keep])  # noqa: E731
    out = {"S_all": f_(FAM)} | {f"S_without_{g}": f_([f for f in FAM if f != g]) for g in TARGET}
    q = list(TARGET); out["S_sharing_families_only"] = f_(q); out["S_sharing_families_only_without_PQTL"] = f_([f for f in q if f != "PQTL"])
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True); T.require_frozen("matrix", None); T.M.N_JOBS = 1  # single-thread fits: the parent fits before forking
    params, feats, _ = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats)
    trc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy(); contam = T.M.contam_set()
    P = {u: T.make_panel(u, LABELS, contam, pd.read_parquet(X.REPO / f"results/v114_l2g_matrix/qtl_calls_{u}.parquet").drop(columns="call_pqtl_coloc")) for u in ("UKB", "FinnGen")}
    if not DRY:
        T.require_frozen("matrix", {u: {l: int((p.source == l).sum()) for l in LABELS} for u, p in P.items()})
    for u in P:
        n = P[u].source.value_counts(); P[u] = P[u][P[u].source.isin([l for l in LABELS if n.get(l, 0) >= 10])].reset_index(drop=True)
        if DRY:
            r = np.random.default_rng(2); P[u]["called"] = [c[r.integers(len(c))] for c in P[u].cands]
    cand, chrom = {}, {}
    for p in P.values():
        cand.update(zip(p.studyLocusId, map(set, p.cands))); chrom.update(zip(p.studyLocusId, p.chrom))
    S = T.Scorer(T.M.load_fm(set(cand), feats), cand, feats, params, tr, trc); S.set_chrom(chrom); S.params = dict(params); gc.collect()
    key = {k: i for i, k in enumerate(zip(S.sl[S.code], S.gene))}; sc = {s: i for i, s in enumerate(S.sl)}
    for p in P.values():
        p["pos_called"] = [key.get((s, c), -1) for s, c in zip(p.studyLocusId, p.called)]; p["sl_code"] = [sc[s] for s in p.studyLocusId]
    del key, cand; gc.collect()
    MS = matched_sets(tr, feats, params); rng = np.random.default_rng(DRAW_SEED)
    arms = {"FULL": feats, **{f"no_{f}": [x for x in feats if x not in T.FAMILIES[f]] for f in FAM}}; main_arms = list(arms); ctl = {f: {"wide": [], "size": []} for f in TARGET}
    for f in TARGET:
        for i, s in enumerate(MS[f]["wide"][:2] if DRY else MS[f]["wide"]):
            arms[f"wide_{f}_{i}"] = [x for x in feats if x not in s]; ctl[f]["wide"].append((f"wide_{f}_{i}", s))
    seen, i = set(), 0
    while min(len(ctl[f]["size"]) for f in TARGET) < N_SIZE:
        s = tuple(sorted(rng.choice(feats, 4, replace=False).tolist()))
        if s in seen:
            continue
        seen.add(s); use = [f for f in TARGET if not set(s) & set(T.FAMILIES[f]) and len(ctl[f]["size"]) < N_SIZE]
        if use:
            arms[f"size_{i}"] = [x for x in feats if x not in s]
            for f in use:
                ctl[f]["size"].append((f"size_{i}", list(s)))
            i += 1
    G["S"], G["arms"] = S, arms
    tasks = [(a, s) for a in main_arms for s in SEEDS] + [(a, 777) for a in arms]
    print("rows", len(S.X), "tasks", len(tasks), {f: {"tight": len(MS[f]["tight"]), "wide": len(MS[f]["wide"])} for f in TARGET}, flush=True); hits = {}
    with mp.get_context("fork").Pool(NPROC) as pool:
        for i, (a, h) in enumerate(pool.imap_unordered(job, tasks)):
            hits[a] = h
            if (i + 1) % 100 == 0:
                print("done", i + 1, flush=True)
    res = {"dry": DRY, "seeds": SEEDS, "tolerances": {"tight": TIGHT, "wide": WIDE}, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "original_registered_verdict": json.load(open(X.REPO / "results/v114_l2g_matrix/matrix.json"))["registered_decision_UKB"]}
    for u, p in P.items():
        labels = [l for l in LABELS if (p.source == l).any()]; cell = p.source.map({l: i for i, l in enumerate(labels)}).to_numpy()
        Y = np.stack([np.stack([accuracy_of(hits[(a, s)], S, p) for s in SEEDS], 1) for a in main_arms], 1)
        cl = T.clusters(p, ["TSS", "body", "L2G", "cS2G"]); pt = np.stack([Y[cell == i].mean(0) for i in range(len(labels))]); R = two_way(Y, cell, len(labels), cl, N_BOOT, BSEED)
        rg = T.boot_means(Y.mean(2), cell, len(labels), cl, N_BOOT, BSEED)  # genes only, for the variance split
        D = lambda A: {(f, l): 100 * (A[..., i, 0] - A[..., i, 1 + j]) for j, f in enumerate(FAM) for i, l in enumerate(labels)}  # noqa: E731
        d0, dr, dg = D(pt.mean(2)), D(R), D(rg); r = {"n_clusters": int(len(np.unique(cl)))}
        c0, cr, cg = ({**V4.contrasts(z, labels), **loo(z, labels)} for z in (d0, dr, dg))
        r["cells"] = {f"{f}|{l}": {"class": V4.cls(f, l), "drop_pp": float(d0[(f, l)]), "ci95": T.ci(dr[(f, l)])} for f in FAM for l in labels}
        r["contrasts"] = {k: {"est": float(c0[k]), "ci95": T.ci(cr[k]), "ci95_genes_only": T.ci(cg[k])} for k in c0}
        sd = {}
        for s in range(len(SEEDS)):
            z = D(pt[:, :, s]); z = {**V4.contrasts(z, labels), **loo(z, labels)}
            for k, v in z.items():
                sd.setdefault(k, []).append(float(v))
        for k, v in sd.items():
            r["contrasts"][k]["seed_sd"] = float(np.std(v, ddof=1)); r["contrasts"][k]["seed_min_max"] = [min(v), max(v)]
        r["ensemble_verdict"] = V4.decide(r["contrasts"])
        w = r["contrasts"]["S_without_PQTL"]; r["without_pQTL"] = "holds without pQTL" if w["ci95"][0] > 0 and w["est"] >= 2 else "detectable but below 2 pp without pQTL" if w["ci95"][0] > 0 else "not shown without pQTL"
        if u == "UKB":
            r["controls"] = {}
            acc = lambda a, l: 100 * float(accuracy_of(hits[(a, 777)], S, p)[(p.source == l).to_numpy()].mean())  # noqa: E731
            for f, l in TARGET.items():
                full = acc("FULL", l); real = full - acc(f"no_{f}", l); z = {"label": l, "real_drop_seed777": real, "properties": MS[f]["properties"], "n_tight": len(MS[f]["tight"]), "n_wide": len(MS[f]["wide"])}
                for nm in ("wide", "size"):
                    v = [full - acc(a, l) for a, _ in ctl[f][nm]]
                    z[nm] = {"n": len(v), "n_ge_real": int(sum(x >= real - 1e-9 for x in v)), "p": (1 + sum(x >= real - 1e-9 for x in v)) / (1 + len(v)), "smallest_possible_p": 1 / (1 + len(v)),
                             "max": max(v) if v else None, "mean": float(np.mean(v)) if v else None, "worst_set": ctl[f][nm][int(np.argmax(v))][1] if v else None}
                r["controls"][f] = z
            ps = sorted((r["controls"][f]["size"]["p"], f) for f in TARGET); h = 0.0
            for k, (q, f) in enumerate(ps):
                h = max(h, min(1.0, (4 - k) * q)); r["controls"][f]["size"]["p_holm"] = h
        res[u] = r
    np.savez_compressed(OUT / "hits.npz", sl=S.sl, gene=S.gene, code=S.code, **{f"{a}|{s}": h for (a, s), h in hits.items()})
    json.dump({"matched": MS, "controls": ctl}, open(OUT / "control_sets.json", "w")); json.dump(res, open(OUT / "inference.json", "w"), indent=1)
    print("finished (dry)" if DRY else json.dumps({"ensemble": res["UKB"]["ensemble_verdict"], "without_pQTL": res["UKB"]["without_pQTL"]}), flush=True)


if __name__ == "__main__":
    main()
