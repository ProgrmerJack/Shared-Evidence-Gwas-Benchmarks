"""v135_00: which comparison of true with false evidence is zero for a method that cannot tell them apart? Simulated BLIND methods on the real UKB loci: score = position + b x evidence, nothing else; position = -log10(1 + distance to the gene body in kb) or
only 'nearest body'; evidence = the real highest eQTL (sQTL, pQTL) H4 of L2G. The label is the real single call, and moves with the evidence. No real method is scored here.
Statistics: points; share of the possible gain; same distance rank (Note 38a); same rank and same strength of the labelled evidence; same rank, strength and strongest competing evidence; 'own move' = moves whose labelled gene lands on a gene of the rank class it came from. Writes results/v135_remedy/blind.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_00_blind.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_00_blind.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v135_lib as B  # noqa: E402

z = np.load(B.RES / "v132_training_cost/data_l2g.npz"); F = [str(x) for x in z["feats"]]; P = B.labels(); P = P[P.type.isin(B.EVU)].reset_index(drop=True); V = B.master(set(P.studyLocusId)); sl = np.repeat(z["sl"], z["n"]); u = np.isin(sl, V.sl); r = V.row(sl[u], z["gene"][u]); X = np.zeros((V.n, 3), np.float32); X[r] = z["X"][u][:, [F.index(f"{m}ColocH4Maximum") for m in ("eQtl", "sQtl", "pQtl")]]; M = pd.concat([pd.read_parquet(B.RES / f, columns=["studyLocusId", "gene", "dbody"], filters=[("studyLocusId", "in", list(V.sl))]) for f in ("v131_false_evidence/master.parquet", "v132_training_cost/master.parquet")]).drop_duplicates(["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]); pos = -np.log10(1 + M.dbody.to_numpy(float) / 1000); n = len(V.sl); RB = np.array([0, 1, 2, 3, 5, 10]); ok = np.ones(V.n, bool); res = {}
top = lambda s: B.one_top(V.code, n, s, ok, V.rank)[0]  # noqa: E731


def strongest_other(e, row):
    """Highest evidence among the other genes of the locus of each row."""
    o = np.lexsort((-e, V.code)); c = V.code[o]; f = np.nonzero(np.r_[True, c[1:] != c[:-1]])[0]; a = np.full(n, -1); a[c[f]] = o[f]; s = np.zeros(n); g = np.where(f + 1 < len(o), f + 1, f); q = c[g] == c[f]; s[c[f]] = np.where(q & (g != f), e[o[g]], 0); return np.where(a[V.code[row]] == row, s[V.code[row]], e[a[V.code[row]]])


for t, col, kind in (("EQTL", 0, "eqtl"), ("SQTL", 1, "sqtl"), ("PQTL", 2, "pqtl")):
    Q = P[P.type == t]; r = V.row(Q.studyLocusId, Q.gene); D = [V.dest("bystander", kind, j) for j in range(B.NS)]; r = r[(r >= 0)]; r = r[np.all([d[r] != r for d in D], 0)]; E = X[:, col].astype(float); br = lambda x: np.searchsorted(RB, V.rank[x])  # noqa: E731
    for pn, ps in (("distance", pos), ("nearest body only", np.where(V.rank == 0, 0.0, -1.0) - 1e-3 * V.rank)):
        t0 = top(ps); R0 = t0[V.code[r]] == r
        for b in (.5, 1.0, 3.0):
            t1 = top(ps + b * E); R1 = t1[V.code[r]] == r; T = pd.DataFrame({"g": 1, "w": 1, "y": R1 * 1.0 - R0, "a0": R0 * 1.0, "rk": br(r), "st": np.digitize(E[r], [.8, .9, .97, .995]), "co": np.digitize(strongest_other(E, r), [.05, .5, .8, .95])}); W = []
            for d in D:
                s = np.empty(V.n, int); s[d] = np.arange(V.n); e = E[s]; f1 = top(ps + b * e); q = d[r]; F1, F0 = f1[V.code[r]] == q, t0[V.code[r]] == q; W.append(pd.DataFrame({"y": F1 * 1.0 - F0, "a0": F0 * 1.0, "rk": br(q), "from": br(r), "st": np.digitize(e[q], [.8, .9, .97, .995]), "co": np.digitize(strongest_other(e, q), [.05, .5, .8, .95])}))
            W = pd.concat(W); o = {"true": 100 * T.y.mean(), "false": 100 * W.y.mean()}; o["points"] = o["true"] - o["false"]; o["share"] = 100 * (T.y.mean() / (1 - T.a0.mean()) - W.y.mean() / (1 - W.a0.mean()))

            def matched(keys, base):
                a, f = T.groupby(keys).y.agg(["mean", "size"]), W.groupby(keys).y.agg(["mean", "size"]); m = a.join(f, lsuffix="_t", rsuffix="_f", how="inner"); m = m[(m.size_t >= 20) & (m.size_f >= 20)]; w = m[f"size_{base}"] / m[f"size_{base}"].sum(); return 100 * float((w * (m.mean_t - m.mean_f)).sum()), 100 * float(m[f"size_{base}"].sum() / (a if base == "t" else f)["size"].sum())
            o["same rank"], _ = matched(["rk"], "f"); o["same rank, true weights"], _ = matched(["rk"], "t"); o["rank+strength"], _ = matched(["rk", "st"], "f"); o["rank+strength+competitor"], o["covered %"] = matched(["rk", "st", "co"], "f"); o["rank+strength+competitor, true weights"], o["covered %, true weights"] = matched(["rk", "st", "co"], "t"); S = W[W.rk == W["from"]]; o["own move"], _ = (lambda a, f: (100 * float(sum(a.get(k, 0) * 0 + (T.y[T.rk == k].mean() - S.y[S.rk == k].mean()) * (T.rk == k).mean() for k in sorted(set(S.rk)) if (S.rk == k).sum() >= 20)), 0))({}, {})
            res[f"{t} | {pn} | b={b}"] = {k: round(v, 2) for k, v in o.items()}; print(t, pn, b, res[f"{t} | {pn} | b={b}"], flush=True)
json.dump(res, open(B.OUT / "blind.json", "w"), indent=1); d = pd.DataFrame(res).T; print("\nlargest absolute value over the", len(d), "blind methods:\n", d.drop(columns=["true", "false"]).abs().max().round(1).to_string())
