"""v135_03 — Amendment 42, GATE: are the position-weighted decoys calibrated for BLIND methods of the kinds tested? A blind method sees position and one evidence family and nothing else, so true evidence must gain no more than decoys: D = gain(true evidence, real label) - gain(decoy, label moved with it) = 0.
Kinds. additive: cS2G-like, score = position + b x the gene's own GTEx or Exon score of cS2G (4 position terms x 4 weights x 2 families) and, for L2G's evidence, position + b x highest H4 or VEP (4 x 4 x 4 families). trees L2G: the published training table, labels and settings, but only the distance features and one
family (p, e, s, c), published settings and depth 3; the model without evidence sees distance only. trees FLAMES: the authors' table, distance features and one family (e, s), released settings and depth 3. Trees: leave-one-chromosome-out, 5 seeds.
Decoys (v135_lib.weighted_swaps): position model fitted on the other half of the chromosomes; 20 swaps; trees use swaps 0-19 with seed j mod 5. No published method is scored and no remedy is read. Writes results/v135_remedy/calibration.json. Usage: v135_03_calibrate.py [--time]

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v122_second_method, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_03_calibrate.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_03_calibrate.py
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

G = FIT.G; ALLOWED = 2.0; NSEED = 5


def stat(y, gene):
    """D in points and its interval, every labelled gene counting once, genes resampled."""
    u, g = np.unique(gene, return_inverse=True); m = np.bincount(g, y) / np.bincount(g); W = np.random.default_rng(20261503).multinomial(len(u), np.full(len(u), 1 / len(u)), 2000); return B.est(np.r_[100 * m.mean(), 100 * (W @ m) / len(u)])


def additive(V, pos, Es, r, D, gene):
    out = {}; n = len(V.sl); ok = np.ones(V.n, bool); top = lambda s: B.one_top(V.code, n, s, ok, V.rank)[0][V.code[r]]  # noqa: E731
    for pn, ps in pos.items():
        t0 = top(ps)
        for b in (.5, 1.0, 3.0, 10.0):
            t1 = top(ps + b * Es); gt = (t1 == r) * 1.0 - (t0 == r); gf = np.mean([(top(ps + b * Es[d]) == d[r]) * 1.0 - (t0 == d[r]) for d in D], 0); out[f"{pn}, b={b}"] = {"gain_true_evidence": 100 * float(gt.mean()), "gain_decoy": 100 * float(gf.mean()), "D": stat(gt - gf, gene), "pick_changes_pct": 100 * float((t1 != t0).mean())}
    return out


def tree(a):
    f, depth, j = a; V, X, here, Xtr, y, ctr, chrom, r = (G[k] for k in ("V", "X", "here", "Xtr", "y", "ctr", "chrom", "lab")) if False else (G["V"], G["X"], G["here"], G["Xtr"], G["y"], G["ctr"], G["chrom"], G["lab"][f]); fam, dist = G["fam"][f][1], G["dist"]; par = dict(G["par"], random_state=701 + j); par.update({"max_depth": depth} if depth else {}); sw = [G["swaps"][f][k] for k in range(B.NS) if k % NSEED == j]; use = np.isin(V.code, V.code[r]) & here; n = len(V.sl); S = [np.full(V.n, -np.inf) for _ in range(2 + len(sw))]
    for c in np.unique(chrom[use]):
        k = ctr != c; t = np.nonzero(use & (chrom == c))[0]; fi = dist + fam; m = B.T.M.xgb.XGBClassifier(**par, n_jobs=1).fit(Xtr[k][:, fi], y[k]); m0 = B.T.M.xgb.XGBClassifier(**par, n_jobs=1).fit(Xtr[k][:, dist], y[k]); S[0][t] = m0.predict_proba(X[t][:, dist])[:, 1]; S[1][t] = m.predict_proba(X[t][:, fi])[:, 1]
        for i, d in enumerate(sw):
            A = X[t].copy(); A[:, fam] = X[d[t]][:, fam]; S[2 + i][t] = m.predict_proba(A[:, fi])[:, 1]
    T = [B.one_top(V.code, n, s, use, V.rank)[0][V.code[r]] for s in S]; return a, (T[1] == r) * 1.0 - (T[0] == r), np.mean([(T[2 + i] == d[r]) * 1.0 - (T[0] == d[r]) for i, d in enumerate(sw)], 0), (T[1] != T[0]).mean()


def trees(name, out):
    P = {"l2g": FIT.l2g, "flames": FIT.flames}[name](); V = G["V"]; ch = P.drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.loc[V.sl].to_numpy(str); G["chrom"] = ch[V.code]; own = {"p": "PQTL", "e": "EQTL", "s": "SQTL", "c": "CODING_OWN"}; z = np.load(B.OUT / f"swaps_{name}.npz"); G["swaps"] = {f: z[f] for f in z.files}; G["lab"] = {f: B.label_rows(V, P, own[f]) for f in G["fam"]}
    if name == "l2g":
        feats = B.T.M.published_model()[1]; G["dist"] = [feats.index(x) for x in B.T.FAMILIES["DIST"]]; i = {"p": "pQtlColocH4Maximum", "e": "eQtlColocH4Maximum", "s": "sQtlColocH4Maximum", "c": "vepMaximum"}; M = G["M"] = pos_terms(V)
        for f, x in i.items():
            r = G["lab"][f]; out[f"additive | L2G evidence {f}"] = additive(V, M, G["X"][:, feats.index(x)].astype(float), r, G["swaps"][f], V.gene[r]); print("additive", f, flush=True)
    else:
        feats = [str(x) for x in np.load(B.RES / "v132_training_cost/data_flames.npz")["feats"]]; G["dist"] = [i for i, x in enumerate(feats) if "distance" in x]
    assert len(G["dist"]) == {"l2g": 8, "flames": 3}[name]; tasks = [(f, d, j) for f in G["fam"] for d in (0, 3) for j in range(NSEED)]; R = {}
    if "--time" in sys.argv:
        print(name, "one task"); tree(tasks[0]); return
    with mp.get_context("fork").Pool(5) as p:
        for a, gt, gf, c in p.imap_unordered(tree, tasks):
            R.setdefault(a[:2], []).append((gt, gf, c))
    for (f, d), q in R.items():
        gt, gf = np.mean([x[0] for x in q], 0), np.mean([x[1] for x in q], 0); out.setdefault(f"trees {name} | {f}", {})["depth 3" if d else "published settings"] = {"gain_true_evidence": 100 * float(gt.mean()), "gain_decoy": 100 * float(gf.mean()), "D": stat(gt - gf, V.gene[G["lab"][f]]), "pick_changes_pct": 100 * float(np.mean([x[2] for x in q]))}
    print("trees", name, flush=True)


def pos_terms(V):
    M = pd.concat([pd.read_parquet(B.RES / f, columns=["studyLocusId", "gene", "dbody", "dtss"], filters=[("studyLocusId", "in", list(V.sl))]) for f in ("v131_false_evidence/master.parquet", "v132_training_cost/master.parquet")]).drop_duplicates(["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]); b, t = (-np.log10(1 + M[c].to_numpy(float) / 1000) for c in ("dbody", "dtss")); return {"body": b, "TSS": t, "3 x body": 3 * b, "nearest body": np.where(V.rank == 0, 0.0, -1.0) - 1e-3 * V.rank}


def cs2g(out):
    from v122_lib import K as CK, W as CW
    P = B.labels(); V = B.master(set(P.studyLocusId)); C = ["studyLocusId", "pip", "vid", "snp", *CK, "gene"]; L = pd.concat([pd.read_parquet(B.RES / f, columns=C, filters=[("studyLocusId", "in", list(V.sl))]) for f in ("v122_second_method/links.parquet", "v132_training_cost/links.parquet")]).drop_duplicates(["studyLocusId", "vid", "snp", "gene"]).reset_index(drop=True); L = L[L.gene.notna()]; row = V.row(L.studyLocusId, L.gene); k = row >= 0; L, row = L[k], row[k]; z = np.load(B.OUT / "swaps_cs2g.npz"); M = pos_terms(V)
    for nm, col, t, s in (("GTEx", "GTeX_Finemapped", "TWO_GTEX", "A"), ("Exon", "Exon", "CODING_OWN", "c")):
        e = L[col].to_numpy(float) * L.pip.to_numpy(float); E = np.bincount(row, e, V.n); E = E / np.quantile(E[E > 0], .9); r = B.label_rows(V, P, t); out[f"additive | cS2G {nm}"] = additive(V, M, E, r, z[s], V.gene[r]); print("additive cS2G", nm, flush=True)


def main():
    out = {}; cs2g(out) if "--time" not in sys.argv else None
    for n in ("flames", "l2g"):
        G.clear(); trees(n, out)
    if "--time" in sys.argv:
        return
    D = {f"{a} | {b}": x for a, q in out.items() for b, x in q.items()}; act = {k: v for k, v in D.items() if v["pick_changes_pct"] >= 1}; w = {k: abs(v["D"]["est"]) for k, v in act.items()}; kinds = sorted({k.split(" | ")[0] + " | " + k.split(" | ")[1] for k in act}); worst = {k: max(x for n, x in w.items() if n.startswith(k + " |")) for k in kinds}
    res = {"methods": D, "n_blind": len(D), "n_active": len(act), "allowed": ALLOWED, "largest_bias": max(w.values()), "largest_bias_by_kind": worst, "signed_by_kind": {k: [min(v["D"]["est"] for n, v in act.items() if n.startswith(k + " |")), max(v["D"]["est"] for n, v in act.items() if n.startswith(k + " |"))] for k in kinds}, "kinds_calibrated": {k: bool(v <= ALLOWED) for k, v in worst.items()}}; json.dump(res, open(B.OUT / "calibration.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "methods"}, indent=1))


if __name__ == "__main__":
    main()
