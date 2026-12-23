"""v135_07 — Amendment 42, POST HOC (written after the outcomes; decides nothing). (1) Part 1 with realistic weights: the same choices when no weight above the published one is allowed, and when at most twice the published one is. (2) Is the gain of the FLAMES blend an effect of averaging two models? The same blend with
models that cannot have learned from QTL evidence: trained with the QTL block moved in all training loci (D100), and trained without QTL features on 22 resampled sets of training loci. (3) Nearest gene body on the same rows. (4) Part 1, true world: the chosen weight against no weight and the published weight, by label type. Writes results/v135_remedy/posthoc.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_07_posthoc.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_07_posthoc.py
End of reproduction notes.
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v135_lib as B  # noqa: E402
import v135_01_fit as FIT  # noqa: E402
import v135_04_analysis as A  # noqa: E402

G = FIT.G; OUTS = {}


def rows():
    P = B.labels(); g = pd.read_parquet(B.RES / "v132_training_cost/units_l2g.parquet").drop_duplicates("chrom").set_index("chrom").group.to_dict(); P["group"] = P.chromosome.map(g).fillna(0).astype(int); P["co"] = P.studyLocusId.map(B.cohorts(set(P[P.type.isin(B.LITTLE + B.EVX)].studyLocusId))).fillna("UKB"); return P


def job(j):
    """Per seed: scores of PUB, noQ, D100 and a resampled noQ on real evidence -> top genes of the blends."""
    V, X, here, Xtr, y, tc, ctr, Q, chrom = (G[k] for k in ("V", "X", "here", "Xtr", "y", "tc", "ctr", "Q", "chrom")); no = [i for i in range(X.shape[1]) if i not in Q]; allf = list(range(X.shape[1])); src = B.decoy_rows(tc, 100, B.SEEDS[j]); S = {k: np.full(V.n, -np.inf) for k in ("PUB", "noQ", "D100", "boot")}; r = np.random.default_rng([20261507, j]); k = tc.max() + 1; cnt = np.bincount(r.integers(0, k, k), minlength=k)[tc]; fit = lambda Z, t, w=None: B.T.M.xgb.XGBClassifier(**dict(G["par"], random_state=B.SEEDS[j]), n_jobs=1).fit(Z[t], y[t], sample_weight=None if w is None else w[t])  # noqa: E731
    Zd = Xtr.copy(); Zd[:, Q] = Xtr[src][:, Q]
    for c in np.unique(chrom[here]):
        t, e = ctr != c, np.nonzero(here & (chrom == c))[0]
        for nm, Z, f, w in (("PUB", Xtr, allf, None), ("noQ", Xtr, no, None), ("D100", Zd, allf, None), ("boot", Xtr, no, cnt.astype(float))):
            S[nm][e] = fit(Z[:, f], t, w).predict_proba(X[e][:, f])[:, 1]
    L = {a: np.where(here, B.logit(np.where(here, s, .5)), 0) for a, s in S.items()}; n = len(V.sl); top = lambda s: B.one_top(V.code, n, np.where(here, s, -np.inf), here, V.rank)[0]; return j, {"noQ": top(L["noQ"]), **{f"{a} {l}": top(L["noQ"] + l * (L[a] - L["noQ"])) for a in ("PUB", "D100", "boot") for l in (.2, .5)}}  # noqa: E731


def main():
    P = rows(); out = {}; MS = {m: A.Method(m, P) for m in ("l2g", "cs2g", "flames")}; f = lambda x: f"{x['est']:+.1f} [{x['ci95'][0]:.1f}, {x['ci95'][1]:.1f}]"  # noqa: E731
    full = dict(A.A_SETS)
    for cap, mult in (("at most published", 1), ("at most twice published", 2)):
        A.A_SETS = {k: (m, t, kd, tuple(g for g in grid if g <= pub * mult), kf, pub) for k, (m, t, kd, grid, kf, pub) in full.items()}; r = A.part_a(MS); out[f"weights {cap}"] = r
        for k, o in r.items():
            print(cap, "|", k, "|", o["word"], {w: {c: f(o[w][c]) for c in ("cross - shared", "cross - no weight", "cross - little", "cross - published")} | {"weights": o[w]["median_weight"]} for w in ("false evidence", "true evidence")}, flush=True)
    A.A_SETS = full
    for m, M in MS.items():
        Q = M.P[M.P.type.isin(B.LITTLE) & (M.P.co != "UKB")].reset_index(drop=True); b = A.Boot(Q, seed=7); near = np.repeat((M.V.rank[Q.r] == 0)[:, None], B.NS, 1).astype(np.float32); pub = M.credit("g7.5|real" if m == "cs2g" else "PUB|real", Q.r.to_numpy()[:, None]); out[f"nearest gene body, {m}"] = {"rows": len(Q), "nearest": B.est(b.mean(near)), "published - nearest": B.est(b.mean(pub - near))}; print("nearest", m, f(out[f"nearest gene body, {m}"]["nearest"]), "method - nearest", f(out[f"nearest gene body, {m}"]["published - nearest"]))
    M = MS["flames"]; G.clear(); P2 = FIT.flames(); V = G["V"]; assert (V.sl == M.V.sl).all(); G["chrom"] = P2.drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.loc[V.sl].to_numpy(str)[V.code]; R = {}
    with mp.get_context("fork").Pool(6) as p:
        for j, o in p.imap_unordered(job, range(B.NS)):
            R[j] = o
    Q = M.P[M.P.type.isin(B.LITTLE) & (M.P.co != "UKB")].reset_index(drop=True); b = A.Boot(Q, seed=7); c = M.V.code[Q.r]; cr = lambda k: np.stack([R[j][k][c] == Q.r.to_numpy() for j in range(B.NS)], 1).astype(np.float32); z = cr("noQ"); o = {"gate: blend 0.2 equals the registered picks": bool(all((R[j]["PUB 0.2"] == M.pick("mix0.2|real", j)).all() for j in range(B.NS))), "noQ": B.est(b.mean(z))}  # noqa: E731
    for k in R[0]:
        if k != "noQ":
            o[f"{k} - noQ"] = B.est(b.mean(cr(k) - z))
    for l in (.2, .5):
        o[f"PUB {l} - D100 {l}"] = B.est(b.mean(cr(f"PUB {l}") - cr(f"D100 {l}"))); o[f"PUB {l} - boot {l}"] = B.est(b.mean(cr(f"PUB {l}") - cr(f"boot {l}")))
    out["FLAMES blend, averaging control"] = o; print({k: (f(v) if isinstance(v, dict) else v) for k, v in o.items()}); json.dump(out, open(B.OUT / "posthoc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
