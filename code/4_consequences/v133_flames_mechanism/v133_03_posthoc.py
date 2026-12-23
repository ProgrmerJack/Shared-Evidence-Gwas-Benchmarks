"""v133_03 — Amendment 40, stage 1, POST HOC (written after the result was seen; decides nothing). Why does FLAMES gain nothing from true evidence and several points from moved evidence?
Splits each gain into rows won and rows lost, and by whether the labelled gene has the evidence in FLAMES's own input. Also: how often all four QTL inputs are absent together in the authors' training loci.
Writes results/v133_flames_mechanism/posthoc.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v133_flames_mechanism/ (F52); amendments named in its code: Amendment 40, Amendment 38.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v124_crispr_labels, v128_third_method, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v133_flames_mechanism/v133_03_posthoc.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v133/v133_03_posthoc.py
End of reproduction notes.
"""
import json
import sys

import numpy as np
import pandas as pd

import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E401,E702
import v133_01_stage1 as S
import v128_01_inputs as I

D = S.Data(); V, A = D.V, D.A; z = np.load(S.OUT / "stage1_picks_tiebroken.npz"); Z = {k: z[k] for k in z.files if k.startswith("FLAMES")}; out = {}
for e, cols in S.FQ.items():
    P = D.P[D.P.label.isin(S.LAB[e])].reset_index(drop=True); r = V.row(P.studyLocusId, P.called); d = np.stack([V.dest("bystander", S.KIND[e], j)[r] for j in range(S.NS)], 1); i = D.flames_index(P, r); ok = (d != r[:, None]).all(1) & (r >= 0) & (i >= 0); P, r, d, i = P[ok].reset_index(drop=True), r[ok][:, None], d[ok], i[ok]
    ev = (A[cols].to_numpy(float) > 0).any(1); has = ev[i]; B = S.Boot(P); c = lambda st, rows: S.credit(D, Z, "FLAMES", e, st, P, rows).astype(float)  # noqa: E731
    t1, t0, f1, f0 = c("real", r), c("none", r), c("bystander", d), c("none", d); o = {"rows": len(P), "labelled_gene_has_evidence_in_FLAMES_pct": 100 * float(has.mean())}
    for nm, a, b in (("true", t1, t0), ("moved", f1, f0)):
        o[nm] = {"won": S.est(B.m((a > b) * 1.0, S.LAB[e])), "lost": S.est(B.m((a < b) * 1.0, S.LAB[e])), "net": S.est(B.m(a - b, S.LAB[e]))}
        for g, k in (("labelled gene has evidence", has), ("labelled gene has none", ~has)):
            q = P[k].reset_index(drop=True); b2 = S.Boot(q); o[nm][g] = {"rows": int(k.sum()), "won": S.est(b2.m((a > b)[k] * 1.0, S.LAB[e])), "lost": S.est(b2.m((a < b)[k] * 1.0, S.LAB[e])), "net": S.est(b2.m((a - b)[k], S.LAB[e]))}
    out[e] = o
T = pd.read_csv(I.G.A / "annotated_loci/all_FLAMES.csv", low_memory=False); T = T[T.type == "protein_coding"]; a = (T[S.FQ["BLOCK"]].fillna(0).groupby(T.filename).max() == 0); out["training_loci_all_four_absent_pct"] = 100 * float(a.all(axis=1).mean()); out["training_loci_each_absent_pct"] = (100 * a.mean()).round(1).to_dict(); out["training_loci"] = int(len(a))
json.dump(out, open(S.OUT / "posthoc.json", "w"), indent=1); f = lambda x: f"{x['est']:+.1f} [{x['ci95'][0]:.1f}, {x['ci95'][1]:.1f}]"  # noqa: E731
for e in S.FQ:
    print(e, out[e]["rows"], "has evidence %.1f%%" % out[e]["labelled_gene_has_evidence_in_FLAMES_pct"])
    for n in ("true", "moved"):
        x = out[e][n]; print("  ", n, {k: f(x[k]) for k in ("won", "lost", "net")}); [print("      ", g, x[g]["rows"], {k: f(x[g][k]) for k in ("won", "lost", "net")}) for g in ("labelled gene has evidence", "labelled gene has none")]
print({k: v for k, v in out.items() if k.startswith("training")})
