"""v135_00b — are position-weighted decoys calibrated? Same blind methods as v135_00; D = gain from true evidence - mean gain over 20 swaps (label moves with its evidence). The position model is fitted on half of the chromosomes and used on the other half. Intervals: genes resampled.
Power side: an INFORMED method, whose score also holds a second, independent clue about the true gene (right at 40% of loci, otherwise a random candidate), must give D above 0. Writes results/v135_remedy/blind_swap.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_00b_blind_swap.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_00b_blind_swap.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v135_lib as B  # noqa: E402

z = np.load(B.RES / "v132_training_cost/data_l2g.npz"); F = [str(x) for x in z["feats"]]; P = B.labels(); P = P[P.type.isin(B.EVU)].reset_index(drop=True); V = B.master(set(P.studyLocusId)); sl = np.repeat(z["sl"], z["n"]); u = np.isin(sl, V.sl); r = V.row(sl[u], z["gene"][u]); X = np.zeros((V.n, 3), np.float32); X[r] = z["X"][u][:, [F.index(f"{m}ColocH4Maximum") for m in ("eQtl", "sQtl", "pQtl")]]; M = pd.concat([pd.read_parquet(B.RES / f, columns=["studyLocusId", "gene", "dbody", "dtss", "rank"], filters=[("studyLocusId", "in", list(V.sl))]) for f in ("v131_false_evidence/master.parquet", "v132_training_cost/master.parquet")]).drop_duplicates(["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]); Zp = B.basis(M); pos = -np.log10(1 + M.dbody.to_numpy(float) / 1000); tss = -np.log10(1 + M.dtss.to_numpy(float) / 1000); n = len(V.sl); ok = np.ones(V.n, bool); ch = P.drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.loc[V.sl].to_numpy(str); half = np.isin(ch, [str(c) for c in range(1, 23, 2)]); res = {}
top = lambda s: B.one_top(V.code, n, s, ok, V.rank)[0]  # noqa: E731
rng = np.random.default_rng(7)
for t, col, kind in (("EQTL", 0, "eqtl"), ("SQTL", 1, "sqtl"), ("PQTL", 2, "pqtl")):
    Q = P[P.type == t]; r = V.row(Q.studyLocusId, Q.gene); Q, r = Q[r >= 0], r[r >= 0]; E = X[:, col].astype(float); el = V.elig[kind]; lw = np.full(V.n, -np.inf)
    for h in (True, False):
        a, b = half[V.code[r]] == h, half[V.code] != h; m = B.position_model(Zp, V.code, el, r[a]); e = el.copy(); e[r] = True; i = np.nonzero(e & b)[0]
        # weights for the other half: same coefficients, recovered by least squares from the fitted half (exact, the model is linear)
        f = np.isfinite(m); c = np.linalg.lstsq(np.column_stack([Zp[f], np.ones(f.sum())]), m[f], rcond=None)[0]; lw[i] = np.column_stack([Zp[i], np.ones(len(i))]) @ c
    D = [B.swap(V.code, lw, r, j) for j in range(20)]; stay = np.mean([(d[r] == r).mean() for d in D]); near = (V.rank[r] == 0).mean(), np.mean([(V.rank[d[r]] == 0).mean() for d in D]); print(t, "rows", len(r), "label stays %.1f%%" % (100 * stay), "nearest: real %.1f%%, decoy %.1f%%" % (100 * near[0], 100 * near[1]), flush=True); start = np.r_[np.nonzero(np.diff(V.code, prepend=-1))[0]]; size = np.bincount(V.code); clue = np.zeros(V.n); pick = start[V.code[r]] + (rng.random(len(r)) * size[V.code[r]]).astype(int); hit = rng.random(len(r)) < .4; clue[np.where(hit, r, pick)] = 1
    gene = pd.factorize(Q.gene)[0]; W = rng.multinomial(gene.max() + 1, np.full(gene.max() + 1, 1 / (gene.max() + 1)), 400)
    for pn, ps in (("body", pos), ("TSS", tss), ("body, weight 3", 3 * pos), ("nearest only", np.where(V.rank == 0, 0.0, -1.0) - 1e-3 * V.rank)):
        for b in (.5, 1.0, 1.5, 3.0):
            for inf in (0, 1):
                s0 = ps + inf * clue; t0 = top(s0)[V.code[r]]; gt = (top(s0 + b * E)[V.code[r]] == r) * 1.0 - (t0 == r); gf = 0
                for d in D:
                    e = np.empty(V.n); e[d] = E; gf = gf + ((top(s0 + b * e)[V.code[r]] == d[r]) * 1.0 - (t0 == d[r])) / 20
                y = np.bincount(gene, gt - gf); k = np.bincount(gene); bs = 100 * (W @ y) / (W @ k); res[f"{t} | {pn} | b={b} | {'informed' if inf else 'blind'}"] = {"true": 100 * gt.mean(), "decoy": 100 * float(np.mean(gf)), "D": 100 * float((gt - gf).mean()), "ci95": np.quantile(bs, [.025, .975]).tolist()}
    print({k.split(" | ", 1)[1]: [round(v["true"], 1), round(v["decoy"], 1), round(v["D"], 2), [round(x, 1) for x in v["ci95"]]] for k, v in res.items() if k.startswith(t)}, flush=True)
json.dump(res, open(B.OUT / "blind_swap.json", "w"), indent=1); d = pd.DataFrame(res).T; bl = d[[k.endswith("blind") for k in d.index]]; inf = d[[k.endswith("informed") for k in d.index]]; print("BLIND: largest |D|", round(float(bl.D.astype(float).abs().max()), 2), "intervals without 0:", sum(not (c[0] <= 0 <= c[1]) for c in bl.ci95), "of", len(bl), "| INFORMED: smallest D", round(float(inf.D.astype(float).min()), 2), "lower bound above 0:", sum(c[0] > 0 for c in inf.ci95), "of", len(inf))
