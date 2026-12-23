"""v125_01 — Amendment 32, models and panel. No pick is compared with a label.
Panel: the protein (569) and metabolite (180) loci of v121, plus metabolite_ext = metabolite loci including GWAS top hits fine-mapped with PICS, clumped per metabolite
(same label rule as v121_00). Models: L2G 25.12 refitted leave-one-chromosome-out (published training table, hyperparameters), each with 20 seeds (101-120, as v117) shared by all models:
  FULL 27 features; no_P, no_E, no_S without pQTL, eQTL, sQTL features (4 each); no_PE, no_PS; no_Q without all 12; GEOMVEP = distances, 2 gene counts, variant effect; GEOM without variant effect.
Writes results/v125_qtl_new_labels/{panel.parquet,picks.npz,fit_meta.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v125_qtl_new_labels/ (F38, F39, F43); amendments named in its code: Amendment 32, Amendment 37.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v121_where_which.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v125_qtl_new_labels/v125_01_fit.py  (logged runtime 11 min, logs/v125/v125_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/19_v125/v125_01_fit.py
End of reproduction notes.
"""
import glob
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v125_qtl_new_labels"
sys.path[:0] = [str(REPO / "code" / d) for d in ("3_label_value/v121_where_which", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
import v121_00_metabolite_labels as ML  # noqa: E402
import v121_01_build as B  # noqa: E402

T, SEEDS, NPROC = B.T, list(range(101, 121)), 4
P_, E_, S_ = (T.FAMILIES[k] for k in ("PQTL", "EQTL", "SQTL")); G = {}


def arms(feats):
    w = lambda *d: [f for f in feats if f not in set().union(*d)]  # noqa: E731
    return {"FULL": w(), "no_P": w(P_), "no_E": w(E_), "no_S": w(S_), "no_PE": w(P_, E_), "no_PS": w(P_, S_), "no_Q": w(P_, E_, S_), "GEOMVEP": B.GEOM + T.FAMILIES["VEP"], "GEOM": B.GEOM}


def extended(by):
    names, ph, chem = ML.metabolite_genes(); st = pq.read_table(REPO / "Data/ot_25_12_study/study.parquet", columns=["studyId", "studyType", "traitFromSource"]).to_pandas(); st = st[st.studyType == "gwas"].dropna(subset=["traitFromSource"])
    st["metabolite"] = st.traitFromSource.map({t: ML.trait_name(t) for t in st.traitFromSource.unique()}); st = st.dropna(subset=["metabolite"]); g = {}
    for n in st.metabolite.unique():
        ids = names.get(n, set()) | names.get("l-" + n, set()); s = set().union(*[chem.get(ph.get(i, i), set()) | chem.get(i, set()) for i in ids]) if ids else set()
        if 0 < len(s) <= ML.CAP:
            g[n] = s
    st = st[st.metabolite.isin(g)]; c = B.pds(B.OT / "credible_set_25.12", ["studyLocusId", "studyId", "chromosome", "position", "confidence", "pValueMantissa", "pValueExponent"], pc.field("studyId").isin(pa.array(st.studyId)))
    c["lp"] = np.log10(c.pValueMantissa.astype(float).clip(lower=1e-300)) + c.pValueExponent; c = c[c.lp <= np.log10(5e-8)].copy(); c["metabolite"] = c.studyId.map(st.set_index("studyId").metabolite); c["chromosome"] = c.chromosome.astype(str); c = c.sort_values(["lp", "studyLocusId"]).reset_index(drop=True); keep = []
    for _, x in c.groupby(["metabolite", "chromosome"], sort=False):
        pos = []
        for i, q in zip(x.index, x.position):
            if all(abs(q - r) > B.W for r in pos):
                pos.append(q); keep.append(i)
    c = c.loc[keep]; rec = []
    for r in c.itertuples(index=False):
        m = B.geometry(by, r.chromosome, int(r.position)); k = sorted(g[r.metabolite] & set(m["cand"])) if m else []
        if len(k) == 1:
            rec.append({"set": "metabolite_ext", "studyLocusId": r.studyLocusId, "chromosome": r.chromosome, "position": int(r.position), "gene": k[0], "pick_body": m["pick_body"], "metabolite": r.metabolite, "susie": r.confidence.startswith("SuSiE")})
    return pd.DataFrame(rec).drop_duplicates("studyLocusId"), len(c)


def job(a):
    arm, seed = a; S = G["S"]; fi = np.array([S.feats.index(f) for f in G["arms"][arm]]); s = np.full(len(S.X), np.nan, np.float32)
    for c in np.unique(S.chrom):
        k, t = S.ctr != c, S.chrom == c; s[t] = T.M.xgb.XGBClassifier(**dict(S.params, random_state=seed), n_jobs=1).fit(S.Xtr[k][:, fi], S.ytr[k]).predict_proba(S.X[t][:, fi])[:, 1]
    if np.isnan(s).any():
        raise RuntimeError("unscored rows")
    return a, s


def main():
    by = {c: g.sort_values("tss").reset_index(drop=True) for c, g in B.genes_pc().groupby("chrom")}; D = pd.read_parquet(REPO / "results/v121_where_which/loci.parquet", columns=["set", "studyLocusId", "chromosome", "position", "gene", "pick_body", "coding_in_set", "l2g_training_positive"]); D = D[D["set"].isin(["protein", "metabolite"])]
    X, n = extended(by); from v101_01_coverage import coding_variant_genes
    V = B.read_sets(set(X.studyLocusId)); cod = coding_variant_genes(set(V.variantId)); X["coding_in_set"] = X.studyLocusId.map(V.assign(c=V.variantId.isin(cod)).groupby("studyLocusId").c.any()); ex = B.A.contam_set() | B.A.gold()[0]; X["l2g_training_positive"] = X.gene.isin(ex)
    P = pd.concat([D, X], ignore_index=True); P["chromosome"] = P.chromosome.astype(str); cand = {r.studyLocusId: set(B.geometry(by, r.chromosome, int(r.position))["cand"]) for r in P.drop_duplicates("studyLocusId").itertuples(index=False)}
    params, feats, _ = T.M.published_model(); T.check_families(feats); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); tc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str)
    fm = pd.concat([pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(pa.array(sorted(cand)))).to_pandas() for f in sorted(glob.glob(str(T.M.FM_DIR / "*.parquet")))], ignore_index=True); have = set(fm.studyLocusId); miss = [s for s in cand if s not in have]
    S = T.Scorer(fm, {k: v for k, v in cand.items() if k in have}, feats, params, tr, tc); S.set_chrom(dict(zip(P.studyLocusId, P.chromosome))); G.update(S=S, arms=arms(feats)); P = P[P.studyLocusId.isin(have)].reset_index(drop=True)
    # how many loci carry any evidence of each family (label-free)
    ev = {k: pd.Series((S.X[:, [feats.index(f) for f in F if not f.endswith("Neighbourhood")]] > 0).any(1)).groupby(S.code).any() for k, F in (("P", P_), ("E", E_), ("S", S_))}; ix = {s: i for i, s in enumerate(S.sl)}
    for k, v in ev.items():
        P[f"has_{k}"] = [bool(v[ix[s]]) for s in P.studyLocusId]
    tasks = [(a, s) for a in G["arms"] for s in SEEDS]; sc = np.empty((len(G["arms"]), len(SEEDS), len(S.X)), np.float32); an = list(G["arms"])
    with mp.get_context("fork").Pool(NPROC) as pool:
        for j, ((a, s), v) in enumerate(pool.imap_unordered(job, tasks)):
            sc[an.index(a), SEEDS.index(s)] = v
            if j % 20 == 19:
                print(j + 1, "of", len(tasks), flush=True)
    np.savez_compressed(OUT / "picks.npz", scores=sc, code=S.code, gene=S.gene.astype("U15"), sl=S.sl.astype("U40"), arms=np.array(an, "U10"), seeds=np.array(SEEDS)); P.to_parquet(OUT / "panel.parquet", index=False)
    meta = {"panel": P.groupby("set").agg(loci=("gene", "size"), genes=("gene", "nunique"), has_P=("has_P", "mean"), has_E=("has_E", "mean"), has_S=("has_S", "mean"), coding=("coding_in_set", "mean"), training_positive=("l2g_training_positive", "mean")).round(3).to_dict("index"), "metabolite_ext_loci_before_label": n, "metabolite_ext_susie": float(X.susie.mean()), "credible_sets_without_features": len(miss), "features": {k: len(v) for k, v in G["arms"].items()}, "seeds": SEEDS}
    json.dump(meta, open(OUT / "fit_meta.json", "w"), indent=1); print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    sys.exit(main())
