"""v133_04 — Note 40c (post hoc, after Note 38a): FLAMES seems to read the GTEx evidence twice (its GTEx feature and its eQTL Catalogue feature). Does the GTEx result of Amendment 40 change when both copies are moved, and both are absent in the model without the evidence?
Picks: results/v131_false_evidence/picks_flames2.npz (v131_07, same 'gtex' bystander maps). Rows, ties, clusters and intervals as in v133_01. Also the comparison at equal distance rank of Note 38a, for this cell and for the registered cells. Writes results/v133_flames_mechanism/both_copies.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v133_flames_mechanism/ (F52); amendments named in its code: Amendment 40, Amendment 38.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v122_second_method, v123_swap_2612, v124_crispr_labels, v128_third_method, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v133_flames_mechanism/v133_04_both_copies.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v133/v133_04_both_copies.py
End of reproduction notes.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v133_01_stage1 as S  # noqa: E402

D = S.Data(); V, A = D.V, D.A; z = np.load(S.OUT / "stage1_picks_tiebroken.npz"); Z = {k: z[k] for k in z.files}; w = np.load(S.V131 / "picks_flames2.npz"); assert (w["row"] == A.row.to_numpy()).all(); loc = w["loc"]; nl = loc.max() + 1; rk = np.where(A.row >= 0, V.rank[np.maximum(A.row.to_numpy(), 0)], 1e9)


def one(k):
    h = np.zeros(len(A)); h[w[k]] = 1; return S.one_top(loc, nl, np.where(h > 0, 1.0, -np.inf), h > 0, rk)


assert (one("FULL|real|0") == Z["FLAMES|real"]).all(); Z["FLAMES|BOTH|none"] = one("noGC|real|0")
for j in range(S.NS):
    Z[f"FLAMES|BOTH|bystander|{j}"] = one(f"FULL|gc|bystander|{j}")
RB = np.array([0, 1, 2, 3, 5, 10]); out = {}
for nm, e, m, kind, lab in (("GTEx labels, GTEx feature moved (registered)", "GTEX", "FLAMES", "gtex", ["gtex"]), ("GTEx labels, both copies moved", "BOTH", "FLAMES", "gtex", ["gtex"]), ("GTEx labels, cS2G", "GTEX", "cS2G", "gtex", ["gtex"]), ("eQTL and sQTL labels, all QTL features moved (registered)", "BLOCK", "FLAMES", "any", ["eqtl", "sqtl"]), ("eQTL and sQTL labels, L2G", "BLOCK", "L2G", "any", ["eqtl", "sqtl"]), ("eQTL and sQTL labels, cS2G", "BLOCK", "cS2G", "any", ["eqtl", "sqtl"])):
    P = D.P[D.P.label.isin(lab)].reset_index(drop=True); r = V.row(P.studyLocusId, P.called); d = np.stack([V.dest("bystander", kind, j)[r] for j in range(S.NS)], 1); ok = (d != r[:, None]).all(1) & (r >= 0) & (D.flames_index(P, r) >= 0); P, r, d = P[ok].reset_index(drop=True), r[ok][:, None], d[ok]; B = S.Boot(P); c = lambda ev, rows: S.credit(D, Z, m, e, ev, P, rows).astype(float); gt, gf = c("real", r) - c("none", r), c("bystander", d) - c("none", d)  # noqa: E731
    a, b = np.searchsorted(RB, V.rank[r[:, 0]]), np.searchsorted(RB, V.rank[d]); n = np.bincount(a, minlength=7); wt = np.array([(b == k).mean() for k in range(7)]) * (n >= 20); wt = wt / wt.sum(); one_ = np.ones_like(gt); L = [l for l in lab]; num = lambda y, x: B.m(y * x, L) / B.m(x, L) * 100  # noqa: E731
    t = sum(wt[k] * num(gt, one_ * (a == k)[:, None]) for k in range(7) if wt[k] > 0); f = sum(wt[k] * num(gf, (b == k) * 1.0) for k in range(7) if wt[k] > 0); out[nm] = {"rows": len(P), "gain_true": S.est(B.m(gt, L)), "gain_false": S.est(B.m(gf, L)), "same_rank": {"gain_true": S.est(t), "gain_false": S.est(f), "true_minus_false": S.est(t - f), "true_labels_per_class": n.tolist()}}
    g = lambda x: f"{x['est']:+.1f} [{x['ci95'][0]:.1f}, {x['ci95'][1]:.1f}]"; o = out[nm]; print(nm, len(P), "| true", g(o["gain_true"]), "| false", g(o["gain_false"]), "| same rank: true", g(o["same_rank"]["gain_true"]), "false", g(o["same_rank"]["gain_false"]), "difference", g(o["same_rank"]["true_minus_false"]), flush=True)  # noqa: E731
json.dump(out, open(S.OUT / "both_copies.json", "w"), indent=1)
