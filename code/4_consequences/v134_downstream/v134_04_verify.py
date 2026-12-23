"""v134_04 — separate recomputation for Amendment 41. Own choice function, credit, weights, clusters (graph), bootstrap (multinomial, other seed) and reach, from the stored names (picks_l2g25.npz) and, for the tie-broken tuning credit, the second implementation's refit of the 228 settings (v127 review, t1_credit.npz).
cS2G is not recomputed here (its scores passed the v127 gate and the review).
Writes results/v134_downstream/verify.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v134_downstream/ (F53); amendments named in its code: Amendment 41, Amendment 39.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v105, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm, v121_where_which, v127_selection_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet, Data/ot_gold_standards and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v134_downstream/v134_04_verify.py  (logged runtime 76 s, logs/v134/v134_04.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v134/v134_04_verify.py
End of reproduction notes.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v134_downstream"; V = R / "results/v127_selection_cost"; sys.path[:0] = [str(R / "code" / d) for d in ("3_label_value/v121_where_which", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
import v121_05_verify as W  # noqa: E402

CH = [*map(str, range(1, 23)), "X"]


def choice(C, kind, chrom, shared, little, n, rng, mult=None):
    """n developers -> {arm: n x chromosomes}; mean credit by matrix product instead of slicing"""
    out = {}
    for a, t in (("SHARED", shared), ("LITTLE", little)):
        o = np.zeros((n, len(CH)), int)
        for j, c in enumerate(CH):
            k = np.nonzero(np.isin(kind, t) & (chrom != c))[0]; k = np.repeat(k, (mult[k] if mult is not None else np.ones(len(k), int))); X = np.zeros((n, len(C)), np.float32)
            for d in range(n):
                np.add.at(X[d], rng.permutation(k)[:250], 1)
            s = X @ C / min(250, len(k)); o[d if False else slice(None), j] = [int(rng.choice(np.nonzero(r >= r.max() - 1e-6)[0])) for r in s]
        out[a] = o
    return out


def main():
    res = {}; z = np.load(O / "picks_l2g25.npz"); sl, st, ge, pk, lc = (z[k] for k in ("sl", "start", "gene", "pick", "chrom")); at = {s: i for i, s in enumerate(sl)}; U = pd.read_parquet(O / "units_l2g25_main.parquet"); C = np.load(O / "credit_l2g25_main.npz")["C"]; A = json.load(open(O / "analysis.json"))["families"]; kind, chrom = U.type.to_numpy(), U.chrom.astype(str).to_numpy(); rng = np.random.default_rng(8128); SH = ["EQTL", "SQTL", "PQTL"]; L4 = ["BURDEN", "CRISPRI", "METAB", "CODING_IND"]; ok = True
    # tie-broken tuning credit against the reviewer's refit
    t = pd.read_parquet(V / "review/t1_rows.parquet"); tc = np.load(V / "review/t1_credit.npz")["tie"]; g1 = pd.read_csv(V / "review/t1_grid.csv"); g0 = pd.read_parquet(V / "grid_l2g.parquet"); key = lambda k, f, r, a, b, c: (k, "" if k == "blend" else str(f).replace("Qtl", "QTL"), r, *(0.0 if k != "blend" else round(float(x), 1) for x in (a, b, c)))  # noqa: E731
    m1 = {key(*x): i for i, x in enumerate(g1[["kind", "features", "reg", "w_pos", "w_vep", "w_qtl"]].fillna(0).itertuples(index=False))}; col = np.array([m1.get(key(*x), -1) for x in g0.fillna(0).itertuples(index=False)]); t["u"] = t.type.map(lambda x: {"CODING_IND": "CODING_IND"}.get(x, x)) + "|" + t.gene; mine = {u: i for i, u in enumerate(U.unit)}; q = [(mine[u], g.index.to_numpy()) for u, g in t.groupby("u") if u in mine and len(g) == U.n[mine[u]]]; d = np.array([np.abs(C[i, col >= 0] - tc[r][:, col[col >= 0]].mean(0)).mean() for i, r in q]); res["tuning_credit_against_reviewer"] = {"settings_matched": int((col >= 0).sum()), "units": len(q), "mean_abs_difference": round(float(d.mean()), 4)}
    # one test: disease genes and CRISPRi, L2G free weights and jointly fitted
    D = pd.read_parquet(O / "disease_labels.parquet").sort_values("type").drop_duplicates(["studyLocusId", "gene"]); X = pd.read_parquet(V / "rows.parquet"); X = X[X.type == "CRISPRI"].rename(columns={"chromosome": "chrom", "body": "nearest_body"}); G = (g0.kind == "joint") & g0.features.isin(["ALL", "POS", "POS+VEP", "POS+QTL", "ALL-pQTL", "ALL-eQTL", "ALL-sQTL"]); gi = np.nonzero(G.to_numpy())[0]
    for fam, cols in (("L2G 25.12, free weights", np.arange(228)), ("L2G 25.12, jointly fitted, position kept", gi)):
        for nm, T, li in (("disease genes (approved targets + monogenic)", D, L4), ("CRISPRi", X, ["BURDEN", "CODING_IND", "METAB"])):
            T = T[T.studyLocusId.isin(at)].reset_index(drop=True); i = T.studyLocusId.map(at).to_numpy(); c = np.array([CH.index(str(x)) for x in T.chrom]); n = collections.Counter(T.gene); w = np.array([1 / n[g] for g in T.gene]); cl = pd.factorize(np.array([str(x) for x in W.comp([{g, *b} for g, b in zip(T.gene, T.nearest_body)])]))[0]; K = cl.max() + 1; hit = lambda ch: (ge[st[i][None] + pk[i[None], cols[ch[:, c]]]] == T.gene.to_numpy()[None]).astype(float)  # noqa: E731
            ch = choice(C[:, cols], kind, chrom, SH, li, 200, rng); e = {a: 100 * float((hit(v).mean(0) * w).sum() / w.sum()) for a, v in ch.items()}; ucl = pd.factorize(U.cl)[0]; B = []
            for _ in range(400):
                m = np.bincount(rng.integers(0, ucl.max() + 1, ucl.max() + 1), minlength=ucl.max() + 1)[ucl]; h = choice(C[:, cols], kind, chrom, SH, li, 1, rng, m); v = rng.multinomial(K, np.full(K, 1 / K))[cl] * w; B.append([100 * float((hit(h[a])[0] * v).sum() / v.sum()) for a in ("LITTLE", "SHARED")])
            B = np.array(B); s = A[fam][nm]; k = s["contrasts"]["LITTLE - SHARED"]; own = {"accuracy": {a: round(x, 1) for a, x in e.items()}, "LITTLE - SHARED": round(e["LITTLE"] - e["SHARED"], 2), "ci95": np.percentile(B[:, 0] - B[:, 1], [2.5, 97.5]).round(2).tolist(), "experiments_shared": round(100 / e["SHARED"], 2)}; own["difference_from_main"] = round(abs(own["LITTLE - SHARED"] - k["est"]), 2); own["main"] = [k["est"], k["ci95"]]; res[f"{fam} | {nm}"] = own; ok &= own["difference_from_main"] <= 1.0 and abs(e["SHARED"] - s["accuracy"]["SHARED"]) <= 1.0
    # reach
    K = pd.read_parquet(R / "results/v112/loci.parquet", columns=["studyLocusId", "chromosome"]); K = K[K.studyLocusId.isin(at)]; i = K.studyLocusId.map(at).to_numpy(); c = np.array([CH.index(str(x)) for x in K.chromosome])
    for fam, cols in (("L2G 25.12, free weights", np.arange(228)), ("L2G 25.12, jointly fitted, position kept", gi)):
        ch = choice(C[:, cols], kind, chrom, SH, L4, 60, rng); P = {a: v for a, v in ch.items()}; f = lambda a, b: float(np.mean([100 * (pk[i, cols[P[a][d][c]]] != pk[i, cols[P[b][(d + (30 if a == b else 0)) % 60][c]]]).mean() for d in range(30)]))  # noqa: E731
        r = {"SHARED - LITTLE": f("SHARED", "LITTLE"), "two SHARED developers": f("SHARED", "SHARED"), "two LITTLE developers": f("LITTLE", "LITTLE"), "SHARED - PUBLISHED": float(np.mean([100 * (pk[i, cols[P["SHARED"][d][c]]] != pk[i, 0]).mean() for d in range(30)]))}; s = A[fam]["reach"]["share_pct"]; res[f"{fam} | reach"] = {k: {"own": round(v, 1), "main": s[k]["mean"]} for k, v in r.items()}; ok &= all(abs(v["own"] - v["main"]) <= 1.5 for v in res[f"{fam} | reach"].values())
    res["all_match"] = bool(ok); json.dump(res, open(O / "verify.json", "w"), indent=1); print(json.dumps(res, indent=1)); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
