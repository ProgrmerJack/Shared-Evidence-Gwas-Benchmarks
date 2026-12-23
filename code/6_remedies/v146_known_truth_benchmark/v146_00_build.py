"""v146_00 — Amendment 54: one candidate table for four locus sets, L2G 25.12 refits without one feature family, and cS2G per-strategy links. No pick is compared with a truth or a label here.
Sets: A1 UKB-PPP cis-pQTL signals of new genes (v136), A2 ARIC/MESA/EPIC signals (v138), B QTL-built labels at UKB GWAS loci (v127 EQTL/SQTL/PQTL rows; at most 6 loci per gene and type, seeded; credible sets and genes of C removed), C little-shared panel (v139 loci, strict rule).
L2G arms (pQTL features absent everywhere): BASE, noE, noS, noES, noPOS (distance + context), noVEP, POS, VEP, QTL (eQTL + sQTL only). Seeds 901-903, leave-one-chromosome-out, published table and hyperparameters.
Steps: cand | l2g | cs2g. Writes results/v146_known_truth_benchmark/{cand.parquet, l2g.npz, links.parquet}. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v146_known_truth_benchmark/ (F70); amendments named in its code: Amendment 54.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v122_second_method, v124_crispr_labels, v125_qtl_new_labels, v126_headline, v127_selection_cost, v136_real_errors, v138_replication, v139_gwas_same_loci.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v146_known_truth_benchmark/v146_00_build.py cand  (logged runtime 9 s, logs/v146/v146_00_cand.log)
  Run: .venv/bin/python code/6_remedies/v146_known_truth_benchmark/v146_00_build.py cs2g  (logged runtime 36 s, logs/v146/v146_00_cs2g.log)
  Run: .venv/bin/python code/6_remedies/v146_known_truth_benchmark/v146_00_build.py l2g  (logged runtime 3 min, logs/v146/v146_00_l2g.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v146/v146_00_build.py
End of reproduction notes.
"""
import glob
import gzip
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v146_known_truth_benchmark"; sys.path[:0] = [str(R / "code" / d) for d in ("2_evidence_sharing/v126_headline", "2_evidence_sharing/v122_second_method", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v100_v104_corrected_pipeline")]
SEEDS = (901, 902, 903); ARMS = {"BASE": ("PQTL",), "noE": ("PQTL", "EQTL"), "noS": ("PQTL", "SQTL"), "noES": ("PQTL", "EQTL", "SQTL"), "noPOS": ("PQTL", "DIST", "CONTEXT"), "noVEP": ("PQTL", "VEP"), "POS": ("PQTL", "EQTL", "SQTL", "VEP"), "VEP": ("PQTL", "EQTL", "SQTL", "DIST", "CONTEXT"), "QTL": ("PQTL", "VEP", "DIST", "CONTEXT")}


def cand():
    from v100_10_b1_benchmarks import genes_pc
    g = genes_pc().drop_duplicates("gene").set_index("gene"); P = []
    L = pd.read_parquet(R / "results/v136_real_errors/loci.parquet"); L = L[~L.seen & (L.source == "UKB_PPP_EUR")].drop_duplicates("studyLocusId"); K = pd.read_parquet(R / "results/v136_real_errors/cand.parquet"); K = K[K.studyLocusId.isin(set(L.studyLocusId))]
    P.append(K.assign(set="A1", label=K.studyLocusId.map(L.set_index("studyLocusId").gene), chrom=K.studyLocusId.map(L.set_index("studyLocusId").chromosome.astype(str)), pos=K.studyLocusId.map(L.set_index("studyLocusId").position))[["set", "studyLocusId", "gene", "rank", "dbody", "label", "chrom", "pos"]])
    L2 = pd.read_parquet(R / "results/v138_replication/loci.parquet"); L2 = L2[L2.study != "UKB_INSAMPLE"].drop_duplicates("studyLocusId"); K2 = pd.read_parquet(R / "results/v138_replication/cand.parquet"); K2 = K2[K2.studyLocusId.isin(set(L2.studyLocusId))]; m2 = L2.set_index("studyLocusId")
    P.append(K2.assign(set="A2", label=K2.studyLocusId.map(m2.gene), chrom=K2.studyLocusId.map(m2.chromosome.astype(str)), pos=K2.studyLocusId.map(m2.position))[["set", "studyLocusId", "gene", "rank", "dbody", "label", "chrom", "pos"]])
    C = pd.read_parquet(R / "results/v139_gwas_same_loci/loci.parquet"); KC = pd.read_parquet(R / "results/v139_gwas_same_loci/cand.parquet").rename(columns={"id": "studyLocusId"}); mc = C.set_index("id")
    P.append(KC.assign(set="C", label=KC.studyLocusId.map(mc.gene), chrom=KC.studyLocusId.map(mc.chromosome.astype(str)), pos=KC.studyLocusId.map(mc.pos))[["set", "studyLocusId", "gene", "rank", "dbody", "label", "chrom", "pos"]])
    B = pd.read_parquet(R / "results/v127_selection_cost/rows.parquet"); B = B[B.type.isin(["EQTL", "SQTL", "PQTL"]) & ~B.studyLocusId.isin(set(C.id)) & ~B.gene.isin(set(C.gene))]; B = B.sample(frac=1, random_state=54).groupby(["type", "gene"]).head(6)
    rows = []
    for r in B.itertuples(index=False):
        p = int(r.position); cs = [x for x in r.cands if x in g.index]; a, b = g.start.reindex(cs).to_numpy(), g.end.reindex(cs).to_numpy(); d = np.where((a <= p) & (p <= b), 0, np.minimum(abs(a - p), abs(b - p))); t = abs(g.tss.reindex(cs).to_numpy() - p); o = np.lexsort((cs, t, d))
        rows += [("B_" + r.type, r.studyLocusId, cs[i], k, int(d[i]), r.gene, str(r.chromosome), p) for k, i in enumerate(o)]
    P.append(pd.DataFrame(rows, columns=["set", "studyLocusId", "gene", "rank", "dbody", "label", "chrom", "pos"])); X = pd.concat(P, ignore_index=True); X["key"] = X.set + "|" + X.studyLocusId; X = X.sort_values(["key", "gene"], ignore_index=True); X.to_parquet(O / "cand.parquet", index=False)
    print(X.groupby("set").agg(loci=("key", "nunique"), rows=("gene", "size"), labels=("label", "nunique")).to_string(), flush=True)


def l2g():
    import xgboost as xgb
    import v113_lib as T
    X = pd.read_parquet(O / "cand.parquet"); params, feats, _ = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); tch = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str).to_numpy()
    U = X[["studyLocusId", "gene"]].drop_duplicates().reset_index(drop=True); F = np.full((len(U), len(feats)), np.nan, np.float32); ix = pd.Series(np.arange(len(U)), index=pd.MultiIndex.from_frame(U))
    def put(fm):  # noqa: E306
        fm = fm.drop_duplicates(["studyLocusId", "geneId"]); r = ix.reindex(pd.MultiIndex.from_arrays([fm.studyLocusId, fm.geneId])).to_numpy(); k = ~np.isnan(r); F[r[k].astype(int)] = fm.loc[k, feats].to_numpy(np.float32)
    put(pd.read_parquet(R / "results/v136_real_errors/fm.parquet")); put(pd.read_parquet(R / "results/v138_replication/in_l2g/fm.parquet")); want = pa.array(sorted(set(X.studyLocusId[X.set.isin(["C", "B_EQTL", "B_SQTL", "B_PQTL"])])))
    for f in sorted(glob.glob(str(R / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))):
        put(pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(want)).to_pandas())
    F = F[ix.reindex(pd.MultiIndex.from_arrays([X.studyLocusId, X.gene])).to_numpy()]; has = ~np.isnan(F).all(1); print("rows with features", int(has.sum()), "of", len(F), pd.Series(has).groupby(X.set.to_numpy()).mean().round(3).to_dict(), flush=True); F = np.nan_to_num(F); ch = X.chrom.to_numpy(str); fam = T.FAMILIES; S = np.full((len(ARMS), len(SEEDS), len(X)), np.nan, np.float32); t0 = time.time()
    p = {k: v for k, v in params.items() if k not in ("random_state",)}
    for a_, (a, drop) in enumerate(ARMS.items()):
        fi = [i for i, f in enumerate(feats) if not any(f in fam[d] for d in drop)]
        for s_, s in enumerate(SEEDS):
            for c in np.unique(ch):
                m = tch != c; t = np.nonzero((ch == c) & has)[0]
                if len(t):
                    S[a_, s_, t] = xgb.XGBClassifier(**dict(p, random_state=s), n_jobs=4).fit(tr[feats].to_numpy(np.float32)[m][:, fi], tr.goldStandardSet.to_numpy()[m]).predict_proba(F[t][:, fi])[:, 1]
            print(a, s, round(time.time() - t0), "s", flush=True)
    np.savez_compressed(O / "l2g.npz", scores=S, arms=np.array(list(ARMS)), seeds=np.array(SEEDS), has=has)


def cs2g():
    from pyliftover import LiftOver
    from v100_10_b1_benchmarks import genes_pc
    from v102_01_build import CS2G, cs2g_idpos
    from v122_lib import K
    from v126_00_universe import variants
    X = pd.read_parquet(O / "cand.parquet", columns=["set", "studyLocusId"]).drop_duplicates("studyLocusId"); V = [pd.read_parquet(R / "results/v136_real_errors/var.parquet"), pd.read_parquet(R / "results/v138_replication/in_cs2g/var.parquet")]
    V.append(variants(set(X.studyLocusId[X.set.isin(["C", "B_EQTL", "B_SQTL", "B_PQTL"])])).to_pandas()); V = pd.concat(V, ignore_index=True)[["studyLocusId", "variantId", "pip"]].drop_duplicates(["studyLocusId", "variantId"]); V = V[V.studyLocusId.isin(set(X.studyLocusId))]
    lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); m = {}
    for v in V.variantId.unique():
        c, p = v.split("_")[:2]; r = lo.convert_coordinate(f"chr{c}", int(p)) if p.isdigit() else None; m[v] = int(r[0][1]) if r else -1
    V = V.assign(pos=V.variantId.map(m), chrom=V.variantId.str.split("_").str[0]); V = V[V.pos > 0].reset_index(drop=True); V["vid"] = np.arange(len(V)); need = {c: set(g.pos) for c, g in V.groupby("chrom")}; ids = cs2g_idpos(need); sym = genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); out = []
    for c in map(str, range(1, 23)):
        want = need.get(c, set()); Rr = []; last = None; gi = -1
        with gzip.open(CS2G / f"cS2G.{c}.SGscore.gz", "rt") as fh:
            fh.readline()
            for line in fh:
                s, rest = line.split("\t", 1)
                if s != last:
                    gi += 1; last = s; q = s.split(":")[1].split("_")[0] if ":" in s else None; p = (int(q) if q.isdigit() else -1) if q is not None else ids.get(s, -1); use = p in want
                if use:
                    gene, _, info = rest.rstrip("\n").split("\t"); d = dict(a.split("=") for a in info.strip("|").split("|")); Rr.append((gi, p, gene, *[float(d.get(k, 0)) for k in K]))
        x = V[V.chrom == c].merge(pd.DataFrame(Rr, columns=["snp", "pos", "symbol", *K]), on="pos"); x["snp"] = c + ":" + x.snp.astype(str); x["gene"] = x.symbol.map(sym); out.append(x[["studyLocusId", "vid", "pip", "snp", "gene", *K]]); print("chrom", c, len(x), flush=True)
    pd.concat(out, ignore_index=True).to_parquet(O / "links.parquet", index=False)


if __name__ == "__main__":
    {"cand": cand, "l2g": l2g, "cs2g": cs2g}[sys.argv[1]]()
