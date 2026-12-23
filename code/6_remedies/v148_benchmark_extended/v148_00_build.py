"""v148_00 — Amendment 56: extends the v146 benchmark. No pick is compared with a truth or a label here.
cand: v146 sets plus E = CRISPR enhancer perturbations (ENCODE-rE2G benchmark: K562 training set and 5 held-out cell types); an element is a locus if exactly one tested gene is Regulated (expression fell) and at least two genes were tested; candidates = tested genes, nearest = smallest distance to TSS.
l2g: 25.12 refits (seeds 901-903, leave-one-chromosome-out) for finer families and with pQTL features (FULLP). cs2g: cS2G links of every SNP inside each element (hg19 by liftover; pip spread evenly). Writes results/v148_benchmark_extended/. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v148_benchmark_extended/ (F72); amendments named in its code: Amendment 56, Amendment 54.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v122_second_method, v136_real_errors, v138_replication, v146_known_truth_benchmark.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v148_benchmark_extended/v148_00_build.py cand  (logged runtime 6 s, logs/v148/v148_00_cand.log)
  Run: .venv/bin/python code/6_remedies/v148_benchmark_extended/v148_00_build.py cs2g  (logged runtime 9 s, logs/v148/v148_00_cs2g.log)
  Run: .venv/bin/python code/6_remedies/v148_benchmark_extended/v148_00_build.py l2g  (logged runtime 8 min, logs/v148/v148_00_l2g.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/36_v148/v148_00_build.py
End of reproduction notes.
"""
import bisect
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
R = Path(__file__).resolve().parents[3]; O = R / "results/v148_benchmark_extended"; V146 = R / "results/v146_known_truth_benchmark"; sys.path[:0] = [str(R / "code" / d) for d in ("2_evidence_sharing/v122_second_method", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v100_v104_corrected_pipeline")]; SEEDS = (901, 902, 903)


def arms(feats, fam):
    P = set(fam["PQTL"]); has = lambda *s: [f for f in feats if all(x in f for x in s)]  # noqa: E731
    sub = {"noDSENT": [f for f in fam["DIST"] if "Sentinel" in f], "noDMEAN": [f for f in fam["DIST"] if "Mean" in f], "noDTSS": [f for f in fam["DIST"] if "Tss" in f], "noDFOOT": [f for f in fam["DIST"] if "Footprint" in f], "noDNEIGH": [f for f in fam["DIST"] if "Neighbourhood" in f],
           "noDENS": ["geneCount500kb", "proteinGeneCount500kb"], "noCONF": ["credibleSetConfidence"], "noVEPMAX": [f for f in fam["VEP"] if "Maximum" in f], "noVEPMEAN": [f for f in fam["VEP"] if "Mean" in f],
           "noEH4": [f for f in fam["EQTL"] if "H4" in f], "noECLPP": [f for f in fam["EQTL"] if "Clpp" in f], "noSH4": [f for f in fam["SQTL"] if "H4" in f], "noSCLPP": [f for f in fam["SQTL"] if "Clpp" in f]}
    sub.update({"noE": fam["EQTL"], "noS": fam["SQTL"], "noES": fam["EQTL"] + fam["SQTL"], "noPOS": fam["DIST"] + fam["CONTEXT"], "noVEP": fam["VEP"]})
    a = {k: sorted(P | set(v)) for k, v in sub.items()}; a["FULLP"] = []; a["BASE"] = sorted(P); return a


def cand():
    from v100_10_b1_benchmarks import genes_pc
    X = pd.read_parquet(V146 / "cand.parquet"); e = []
    for f, tag in (("EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz", "K562"), ("EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz", "heldout")):
        d = pd.read_csv(R / "Data/encode_re2g_crispr" / f, sep="\t", usecols=["chrom", "chromStart", "chromEnd", "measuredGeneEnsemblId", "Regulated", "ValidConnection", "CellType", "distanceToTSS"]); d["src"] = tag; e.append(d)
    E = pd.concat(e, ignore_index=True); E = E[E.ValidConnection.astype(str).str.upper() == "TRUE"]; E["Regulated"] = E.Regulated.astype(str).str.upper() == "TRUE"; E["studyLocusId"] = "E|" + E.CellType + "|" + E.chrom + ":" + E.chromStart.astype(str) + "-" + E.chromEnd.astype(str)
    pcg = set(genes_pc().gene); E = E[E.measuredGeneEnsemblId.isin(pcg)].drop_duplicates(["studyLocusId", "measuredGeneEnsemblId"]); g = E.groupby("studyLocusId"); E = E[g.Regulated.transform("sum").eq(1) & g.measuredGeneEnsemblId.transform("size").ge(2)]
    E = E.sort_values(["studyLocusId", "distanceToTSS", "measuredGeneEnsemblId"]); E["rank"] = E.groupby("studyLocusId").cumcount(); lab = E[E.Regulated].set_index("studyLocusId").measuredGeneEnsemblId
    Y = pd.DataFrame({"set": "E", "studyLocusId": E.studyLocusId, "gene": E.measuredGeneEnsemblId, "rank": E["rank"], "dbody": E.distanceToTSS.abs(), "label": E.studyLocusId.map(lab), "chrom": E.chrom.str.replace("chr", ""), "pos": ((E.chromStart + E.chromEnd) // 2).astype(int)}); Y["key"] = "E|" + Y.studyLocusId
    meta = E.drop_duplicates("studyLocusId")[["studyLocusId", "chrom", "chromStart", "chromEnd", "src", "CellType"]]; meta.to_parquet(O / "elements.parquet", index=False)
    X = pd.concat([X, Y], ignore_index=True).sort_values(["key", "gene"], ignore_index=True); X.to_parquet(O / "cand.parquet", index=False); print(X.groupby("set").key.nunique().to_dict(), meta.src.value_counts().to_dict(), meta.CellType.value_counts().to_dict(), flush=True)


def l2g():
    import xgboost as xgb
    import v113_lib as T
    X = pd.read_parquet(O / "cand.parquet"); params, feats, _ = T.M.published_model(); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); tch = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str).to_numpy(); A = arms(feats, T.FAMILIES)
    U = X[["studyLocusId", "gene"]].drop_duplicates().reset_index(drop=True); F = np.full((len(U), len(feats)), np.nan, np.float32); ix = pd.Series(np.arange(len(U)), index=pd.MultiIndex.from_frame(U))
    def put(fm):  # noqa: E306
        fm = fm.drop_duplicates(["studyLocusId", "geneId"]); r = ix.reindex(pd.MultiIndex.from_arrays([fm.studyLocusId, fm.geneId])).to_numpy(); k = ~np.isnan(r); F[r[k].astype(int)] = fm.loc[k, feats].to_numpy(np.float32)
    put(pd.read_parquet(R / "results/v136_real_errors/fm.parquet")); put(pd.read_parquet(R / "results/v138_replication/in_l2g/fm.parquet")); want = pa.array(sorted(set(X.studyLocusId[X.set.isin(["C", "B_EQTL", "B_SQTL", "B_PQTL"])])))
    for f in sorted(glob.glob(str(R / "Data/ot_25_12/l2g_feature_matrix/*.parquet"))):
        put(pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(want)).to_pandas())
    F = F[ix.reindex(pd.MultiIndex.from_arrays([X.studyLocusId, X.gene])).to_numpy()]; has = ~np.isnan(F).all(1); F = np.nan_to_num(F); ch = X.chrom.to_numpy(str); p = {k: v for k, v in params.items() if k != "random_state"}; S = np.full((len(A), len(SEEDS), len(X)), np.nan, np.float32); t0 = time.time(); Xt = tr[feats].to_numpy(np.float32); yt = tr.goldStandardSet.to_numpy()
    for a_, (a, drop) in enumerate(A.items()):
        fi = [i for i, f in enumerate(feats) if f not in set(drop)]
        for s_, s in enumerate(SEEDS):
            for c in np.unique(ch):
                m = tch != c; t = np.nonzero((ch == c) & has)[0]
                if len(t):
                    S[a_, s_, t] = xgb.XGBClassifier(**dict(p, random_state=s), n_jobs=4).fit(Xt[m][:, fi], yt[m]).predict_proba(F[t][:, fi])[:, 1]
        print(a, len(fi), "features", round(time.time() - t0), "s", flush=True)
    np.savez_compressed(O / "l2g.npz", scores=S, arms=np.array(list(A)), seeds=np.array(SEEDS), has=has, dropped=np.array([";".join(v) for v in A.values()]))


def cs2g():
    from pyliftover import LiftOver
    from v100_10_b1_benchmarks import genes_pc
    from v102_01_build import CS2G
    from v122_lib import K
    M = pd.read_parquet(O / "elements.parquet"); lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); iv = {}
    for r in M.itertuples(index=False):
        a, b = lo.convert_coordinate(r.chrom, int(r.chromStart)), lo.convert_coordinate(r.chrom, int(r.chromEnd))
        if a and b and a[0][0] == b[0][0] and 0 < b[0][1] - a[0][1] < 20000:
            iv.setdefault(r.chrom.replace("chr", ""), []).append((int(a[0][1]), int(b[0][1]), r.studyLocusId))
    sym = genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); out = []
    for c in map(str, range(1, 23)):
        I = sorted(iv.get(c, [])); st = [x[0] for x in I]; mx = max([x[1] - x[0] for x in I], default=0); Rr = []; last = None
        with gzip.open(CS2G / f"cS2G.{c}.SGscore.gz", "rt") as fh:
            fh.readline()
            for line in fh:
                s, rest = line.split("\t", 1)
                if s != last:
                    last = s; q = s.split(":")[1].split("_")[0] if ":" in s else None; p = int(q) if q is not None and q.isdigit() else -1; hit = [I[j][2] for j in range(max(0, bisect.bisect_left(st, p - mx)), bisect.bisect_right(st, p)) if I[j][0] <= p <= I[j][1]] if p > 0 else []
                if hit:
                    gene, _, info = rest.rstrip("\n").split("\t"); d = dict(a.split("=") for a in info.strip("|").split("|")); v = [float(d.get(k, 0)) for k in K]
                    Rr += [(h, c + ":" + s, gene, *v) for h in hit]
        x = pd.DataFrame(Rr, columns=["studyLocusId", "snp", "symbol", *K]); out.append(x); print("chrom", c, len(x), flush=True)
    x = pd.concat(out, ignore_index=True); x["gene"] = x.symbol.map(sym); n = x.groupby("studyLocusId").snp.transform("nunique"); x["pip"] = 1.0 / n; x["vid"] = pd.factorize(x.studyLocusId)[0] + 10_000_000
    L = pd.read_parquet(V146 / "links.parquet"); pd.concat([L, x[L.columns]], ignore_index=True).to_parquet(O / "links.parquet", index=False); print("elements with SNPs", x.studyLocusId.nunique(), "of", len(M))


if __name__ == "__main__":
    {"cand": cand, "l2g": l2g, "cs2g": cs2g}[sys.argv[1]]()
