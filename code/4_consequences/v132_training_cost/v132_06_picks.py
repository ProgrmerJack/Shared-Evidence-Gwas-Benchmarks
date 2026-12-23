"""v132_06 — the genes that the trained models of Amendment 39 name at ALL GWAS loci of v112 (for Amendment 41). No label of a scored locus is compared with anything here.
Same training code, sizes and ties as v132_03; every locus is scored by models that never saw its chromosome group. LITTLE_<type> = trained on the little-shared labels allowed for that test type; LITTLE_ALL = on all three (burden, CRISPRi, metabolite). 20 seeds (xgb, logit), 5 (forest, mlp); the score is the mean over seeds of the log odds.
Writes results/v132_training_cost/picks_all_loci_<model>.parquet (studyLocusId; per arm: gene, score margin over the second gene, share of seeds that name the same gene) picks_all_loci_<model>_seeds.npz (per seed and arm the position of the named gene within the locus) and picks_all_loci.json (description)."""
# Reproduction (see reproduce/manifest.yaml):
#   Result: results/v132_training_cost/ (F59, F60); amendments named in its code: Amendment 39, Amendment 38, Amendment 34, Amendment 41.
#   Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v128_third_method, v131_false_evidence.
#   Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
#   Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
#   Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_06_picks.py  (log logs/v132_06_picks.log; runtime not recorded)
#   Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
#   the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
#   Former path: scripts/27_v132/v132_06_picks.py
# End of reproduction notes.
# 
# 
# 
import glob
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v132_training_cost"; sys.path[:0] = [str(Path(__file__).resolve().parent), *[str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits")]]
import v132_03_train as T3  # noqa: E402

T3.LITTLE["ALL"] = ["BURDEN", "CRISPRI", "METAB"]; G = T3.G
ARMS = [("LITTLE_ALL", "LITTLE", "ALL"), *[(f"LITTLE_{t}", "LITTLE", t) for t in ("BURDEN", "CRISPRI", "METAB", "MENDEL")], ("QTL", "QTL", "ALL"), ("LITTLE_ALL_noQ", "LITTLE_noQ", "ALL"), ("QTL_noQ", "QTL_noQ", "ALL"), ("PUBLISHED", "PUBLISHED", "ALL"), ("FALSEb", "FALSEb", "ALL")]


def table():
    from v132_02_data import groups
    from v100_10_b1_benchmarks import genes_pc
    import v113_lib as T
    feats = [str(f) for f in G["D"]["feats"]]; L = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "chromosome", "position", "candidates"]).drop_duplicates("studyLocusId").sort_values("studyLocusId").reset_index(drop=True); gm = groups(); L["group"] = L.chromosome.astype(str).map(gm).fillna(0).astype(int); g = genes_pc().drop_duplicates("gene").reset_index(drop=True); gi = pd.Index(g.gene); li = pd.Index(L.studyLocusId); c = L.candidates.str.len().to_numpy(); want = np.unique(np.repeat(np.arange(len(L)), c).astype(np.int64) * len(g) + gi.get_indexer(np.concatenate(L.candidates.to_numpy()))); K, X = [], []
    for f in sorted(glob.glob(str(T.M.FM_DIR / "*.parquet"))):
        t = pq.read_table(f, columns=["studyLocusId", "geneId", *feats]); a, b = li.get_indexer(t.column(0).to_pandas()), gi.get_indexer(t.column(1).to_pandas()); k = a.astype(np.int64) * len(g) + b; ok = (a >= 0) & (b >= 0); ok[ok] = np.isin(k[ok], want); K.append(k[ok]); X.append(np.column_stack([t.column(i + 2).to_numpy()[ok].astype(np.float32) for i in range(len(feats))])); del t
    K, X = np.concatenate(K), np.concatenate(X); o = np.argsort(K, kind="stable"); K, X = K[o], X[o]; l, h = (K // len(g)).astype(int), (K % len(g)).astype(int); p = L.position.to_numpy()[l]; a, b = g.start.to_numpy()[h], g.end.to_numpy()[h]; d = np.where((a <= p) & (p <= b), 0, np.minimum(abs(a - p), abs(b - p))).astype(float) * 1e8 + abs(g.tss.to_numpy()[h] - p); return L, g.gene.to_numpy(str), l, h, X, d


def job(a):
    kind, seed, gr = a; D = G["D"]; rng = np.random.default_rng([seed, gr, 77]); X = G["XA"]; te = np.nonzero(G["ga"] == gr)[0]; out = []; W = {"b": T3.false_world(D, "bystander", (seed - 901) % 20)}
    for _, arm, T in ARMS:
        pool = np.nonzero(np.isin(D["ty"], T3.LITTLE[T]) & (D["gr"] != gr) & (D["nr"] > 0))[0]; u0 = rng.permutation(pool)[:T3.M]; base = (u0, np.minimum(D["nr"][u0], T3.CAP)); f = D["noQ"] if arm.endswith("noQ") else D["all"]; rr, hit = T3.training(D, arm, T, gr, None, rng, base); x, y = T3.matrix(D, arm, rr, hit, rng, W); s = T3.fit_predict(kind, x[:, f], y, [X[te][:, f]], seed)[0].astype(float)
        out.append((s if kind == "logit" else np.log(np.clip(s, 1e-6, 1 - 1e-6) / (1 - np.clip(s, 1e-6, 1 - 1e-6)))).astype(np.float32))
    return a, te, np.array(out)


if __name__ == "__main__":
    kinds = sys.argv[1:] or ["xgb", "logit", "forest", "mlp"]; G["D"] = T3.load("l2g"); L, gene, l, h, X, d = table(); G["XA"], G["ga"] = X, L.group.to_numpy()[l]; st = np.r_[0, np.nonzero(np.diff(l))[0] + 1]; n = np.diff(np.r_[st, len(l)]); print("loci with features", len(st), "of", len(L), "rows", len(l), flush=True)

    def top(s):
        mx = np.repeat(np.maximum.reduceat(s, st), n); t = np.where(s >= mx, d, np.inf); b = np.repeat(np.minimum.reduceat(t, st), n); w = np.flatnonzero(t == b); i = np.searchsorted(st, w, side="right") - 1; return w[np.r_[True, i[1:] != i[:-1]]]
    for kind in kinds:
        ns = 20 if kind in ("xgb", "logit") else 5; S = np.zeros((len(ARMS), len(l)), np.float32); V = np.zeros((len(ARMS), len(l)), np.uint8); buf = {}; PS = np.full((ns, len(ARMS), len(st)), -1, np.int16)
        with mp.get_context("fork").Pool(int(os.environ.get("V132_PROC", 6))) as p:
            for (k, s, g), te, y in p.imap_unordered(job, [(kind, 901 + s, g) for s in range(ns) for g in range(8)], chunksize=1):
                b = buf.setdefault(s, [np.full((len(ARMS), len(l)), np.nan, np.float32), 0]); b[0][:, te] = y; b[1] += 1
                if b[1] == 8:
                    for i in range(len(ARMS)):
                        w = top(b[0][i]); S[i] += b[0][i] / ns; V[i, w] += 1; PS[s - 901, i] = w - st
                    del buf[s]
        o = {"studyLocusId": L.studyLocusId.to_numpy()[l[st]]}
        for i, (nm, _, _) in enumerate(ARMS):
            w = top(S[i]); z = S[i].copy(); m = z[w]; z[w] = -np.inf; o[f"gene_{nm}"] = gene[h[w]]; o[f"margin_{nm}"] = (m - np.maximum.reduceat(z, st)).astype(np.float32); o[f"votes_{nm}"] = (V[i, w] / ns).astype(np.float32)
        pd.DataFrame(o).to_parquet(OUT / f"picks_all_loci_{kind}.parquet", index=False); np.savez_compressed(OUT / f"picks_all_loci_{kind}_seeds.npz", pick=PS, start=st, gene=gene[h], studyLocusId=L.studyLocusId.to_numpy("U40")[l[st]], arms=np.array([a for a, _, _ in ARMS])); print(kind, "done", flush=True)
    json.dump({"what": __doc__, "loci": "results/v112/loci.parquet, one row per studyLocusId", "columns": {"gene_<arm>": "named gene (Ensembl)", "margin_<arm>": "mean log odds of the named gene minus that of the next gene; inf if it is the only candidate", "votes_<arm>": "share of seeds that name the same gene"}, "arms": {a: f"trained as {b} with the little-shared pool of {c}" for a, b, c in ARMS}, "use": "for outcomes based on burden, use LITTLE_BURDEN or LITTLE_CRISPRI as fits: LITTLE_<type> never trained on labels of that type", "seeds": {"xgb": 20, "logit": 20, "forest": 5, "mlp": 5}}, open(OUT / "picks_all_loci.json", "w"), indent=1)
