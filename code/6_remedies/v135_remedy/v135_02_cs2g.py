"""v135_02 — Amendment 42: cS2G picks for every weight on GTEx evidence in B.GW (published 7.5; all other strategies at their published weights), with the GTEx evidence true or moved to a wrong gene (kind 'gtex', bystander, 20 moves),
and without / with moved coding (Exon) evidence. Published per-variant normalisation and rounding. No gene named = nearest gene body. No label is compared with a pick. Writes results/v135_remedy/{picks_cs2g.npz, loci_cs2g.parquet, ties_cs2g.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v122_second_method, v131_false_evidence.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_02_cs2g.py  (log logs/v135/cs2g.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_02_cs2g.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v135_lib as B  # noqa: E402
from v122_lib import K as CK, W as CW  # noqa: E402

P = B.labels(); V = B.master(set(P.studyLocusId)); C = ["studyLocusId", "pip", "vid", "snp", *CK, "gene"]
L = pd.concat([pd.read_parquet(B.RES / f, columns=C, filters=[("studyLocusId", "in", list(V.sl))]) for f in ("v122_second_method/links.parquet", "v132_training_cost/links.parquet")]).drop_duplicates(["studyLocusId", "vid", "snp", "gene"]).reset_index(drop=True); A, w = L[CK].to_numpy(float), np.array(CW, float)
key = pd.factorize(L.studyLocusId + "|" + L.vid.astype(str) + "|" + L.snp.astype(str))[0]; n = key.max() + 1; pip = L.pip.to_numpy(float); row = np.full(len(L), -1); ok = L.gene.notna().to_numpy(); row[ok] = V.row(L.studyLocusId[ok], L.gene[ok]); out = -2 - np.arange(len(L)); N = V.n + len(L) + 2; near = B.one_top(V.code, len(V.sl), np.zeros(V.n), np.ones(V.n, bool), V.rank)[0]
V2 = B.Mover(); gt, ex = CK.index("GTeX_Finemapped"), CK.index("Exon"); V.elig["exon"] = np.isin(V.gene, list(set(V.gene[row[(row >= 0) & (A[:, ex] > 0)]]))); import v131_lib as Z; Z.KINDS = (*Z.KINDS, "exon")  # noqa: E401,E702


def pick(col, weight, d):
    """Family `col` with the given weight; d = move map or None."""
    z = np.arange(len(CK)) != col; b, g = A[:, z] @ w[z], A[:, col] * weight; t0 = np.where(row >= 0, row, out); t1 = t0 if d is None else np.where(row >= 0, d[np.maximum(row, 0)], out); hb, hg = b > 0, g > 0; k, t, v, p = (np.concatenate(x) for x in (((key[hb], key[hg])), (t0[hb], t1[hg]), (b[hb], g[hg]), (pip[hb], pip[hg])))
    q, i = np.unique(k.astype(np.int64) * (2 * N) + (t + N), return_inverse=True); s = np.bincount(i, v); kk, tt = (q // (2 * N)).astype(int), (q % (2 * N)) - N; pp = np.zeros(len(q)); pp[i] = p; tot = np.bincount(kk, s, n); x = pp * np.round(s / np.maximum(tot[kk], 1.0), 3); c = tt >= 0; y = np.bincount(tt[c], x[c], V.n); o, tie = B.one_top(V.code, len(V.sl), y, y > 1e-12, V.rank); return np.where(o < 0, near, o).astype(np.int32), tie, 100 * float((o < 0).mean())


res, info = {}, {}
for x in B.GW:
    res[f"g{x}|real"], *info[f"g{x}|real"] = pick(gt, x, None)
res["noC|real"], *info["noC|real"] = pick(ex, 0.0, None)
old = np.load(B.RES / "v133_flames_mechanism/stage1_picks_tiebroken.npz")["cS2G|real"]; i = np.nonzero(old > 0)[0]; a = dict(zip(V2.sl[V2.code[i]], V2.gene[i])); b = dict(zip(V.sl, V.gene[res["g7.5|real"]])); s = set(pd.read_parquet(B.RES / "v122_second_method/links.parquet", columns=["studyLocusId"]).studyLocusId) & set(a) & set(b) & set(pd.read_parquet(B.RES / "v128_third_method/genes.parquet", columns=["sl"]).sl); bad = sum(a[x] != b[x] for x in s); print("gate: published weights against v133 picks, loci", len(s), "different", bad)
if bad:
    raise SystemExit("GATE FAILED")
ch = P.drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome.loc[V.sl].to_numpy(str); SW = {"A": B.weighted_swaps(V, B.label_rows(V, P, "TWO_GTEX"), "gtex", ch), "c": B.weighted_swaps(V, B.label_rows(V, P, "CODING_OWN"), "exon", ch)}; np.savez_compressed(B.OUT / "swaps_cs2g.npz", **{k: np.array(x, np.int32) for k, x in SW.items()})
for j in range(B.NS):
    res[f"g7.5|Aw|{j}"], *info[f"g7.5|Aw|{j}"] = pick(gt, 7.5, SW["A"][j]); res[f"PUB|cw|{j}"], *info[f"PUB|cw|{j}"] = pick(ex, w[ex], SW["c"][j])
    d, e = V.dest("bystander", "gtex", j), V.dest("bystander", "exon", j)
    for x in B.GW[1:]:
        res[f"g{x}|A|{j}"], *info[f"g{x}|A|{j}"] = pick(gt, x, d)
    res[f"PUB|c|{j}"], *info[f"PUB|c|{j}"] = pick(ex, w[ex], e); print("move", j, flush=True)
B.OUT.mkdir(exist_ok=True); np.savez_compressed(B.OUT / "picks_cs2g.npz", **res); c = P.drop_duplicates("studyLocusId").set_index("studyLocusId").chromosome; pd.DataFrame({"studyLocusId": V.sl, "chromosome": c.loc[V.sl].to_numpy(str), "has_links": np.isin(V.sl, L.studyLocusId.unique())}).to_parquet(B.OUT / "loci_cs2g.parquet", index=False); json.dump(info, open(B.OUT / "ties_cs2g.json", "w")); print("largest tied share %", max(v[0] for v in info.values()), "silent % at published weights", info["g7.5|real"][1])
