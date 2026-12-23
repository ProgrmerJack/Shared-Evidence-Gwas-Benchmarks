"""v129_01 — Amendment 36: assembles the candidate panel (labels of v129_00 plus the frozen CRISPRi panels) and fits L2G 25.12 with and without QTL features. No pick is compared with a label.
Models (published training table and hyperparameters, leave-one-chromosome-out, seeds 101-120 shared by all): FULL (27 features), no_Q (without the 12 QTL features), no_P (without pQTL), no_E, no_S.
Also stored per credible set and candidate: highest colocalisation probability (H4) with an eQTL, sQTL and pQTL. Writes results/v129_true_value/{panel.parquet,scores.npz}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v129_true_value/ (F45); amendments named in its code: Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v121_where_which, v124_crispr_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/hpo_2026/genes_to_phenotype.txt, Data/hpo_2026/hp.obo, Data/human_gem/Human-GEM.txt, Data/metabolite_exome_supp, Data/ot_25_12 and 9 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v129_true_value/v129_01_fit.py  (logged runtime 6 min, logs/v129/v129_01.log)
  Run: .venv/bin/python code/3_label_value/v129_true_value/v129_01_fit.py --coding  (logged runtime 76 s, logs/v129/v129_01b.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/24_v129/v129_01_fit.py
End of reproduction notes.
"""
import glob
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v129_true_value"; sys.path[:0] = [str(REPO / "code" / d) for d in ("3_label_value/v129_true_value", "3_label_value/v121_where_which", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
import v129_00_labels as LB  # noqa: E402
import v121_01_build as B  # noqa: E402

T, SEEDS, NTHREAD = B.T, list(range(101, 121)), 5
P_, E_, S_ = (T.FAMILIES[k] for k in ("PQTL", "EQTL", "SQTL")); ARMS = {"FULL": [], "no_Q": P_ + E_ + S_, "no_P": P_, "no_E": E_, "no_S": S_}


def crispri():
    """K562 training set and held-out benchmark of v112, seven further cell systems of v124; a locus counts if all screens together name one gene. One row per credible set and trait."""
    K = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "studyId", "efo", "chromosome", "position", "candidates", "nearest_body", "call_crispri", "call_crispri_ho", "confidence"]); N = pd.read_parquet(REPO / "results/v124_crispr_labels/labels.parquet", columns=["studyLocusId", "efo", "gene"]); new = N.groupby(["studyLocusId", "efo"]).gene.agg(set).to_dict(); rows = []
    for r in K.itertuples(index=False):
        a, h, n = set(r.call_crispri), set(r.call_crispri_ho), new.get((r.studyLocusId, r.efo), set()); g = a | h | n
        if len(g) == 1:
            rows.append({"id": r.studyLocusId, "studyId": r.studyId, "chromosome": str(r.chromosome), "pos": int(r.position), "susie": True, "trait": r.efo, "cand": list(r.candidates), "pick_body": list(r.nearest_body), "gene": next(iter(g)), "type": "crispri", "screen": "K562" if a else "held-out" if h else "new"})
    return pd.DataFrame(rows)


def assemble():
    LB.SY = LB.symbols(); sy, nm = LB.SY; R = pd.read_parquet(OUT / "labels.parquet"); R = R[R.type.isin(["burden", "metabolite", "mendelian"])]; C = crispri(); dn = LB.tab(LB.EV / "disease", ["id", "name"]).set_index("id").name.to_dict(); C["trait_name"] = C.trait.map(dn).fillna(C.trait)
    own = [(LB.re.compile(k), {sy[x] for x in v.split() if x in sy}) for k, v in LB.OWN.items()]; norm = lambda x: " " + " ".join(LB.re.findall(r"[a-z0-9]+", str(x).lower())) + " "  # noqa: E731
    bad = [any(p.search(str(t).lower()) and g in gs for p, gs in own) or (g in nm.index and ((len(str(nm.approvedSymbol[g])) > 2 and norm(nm.approvedSymbol[g]) in norm(t)) or (len(norm(nm.approvedName[g]).strip()) > 6 and norm(nm.approvedName[g]) in norm(t)))) for t, g in zip(C.trait_name, C.gene)]; C = C[~np.array(bad)]
    return pd.concat([R, C], ignore_index=True)


def main():
    P = assemble(); cand = {i: set(x) for i, x in P.drop_duplicates("id")[["id", "cand"]].itertuples(index=False)}
    params, feats, _ = T.M.published_model(); T.check_families(feats); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); tc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str)
    fm = pd.concat([pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(pa.array(sorted(cand)))).to_pandas() for f in sorted(glob.glob(str(T.M.FM_DIR / "*.parquet")))], ignore_index=True); have = set(fm.studyLocusId); print("credible sets", len(cand), "without features", len(cand) - len(have), flush=True)
    S = T.Scorer(fm, {k: v for k, v in cand.items() if k in have}, feats, params, tr, tc); S.set_chrom(dict(zip(P.id, P.chromosome.astype(str)))); P = P[P.id.isin(have)].reset_index(drop=True); trained = {c: S.ctr != c for c in np.unique(S.chrom)}; test = {c: S.chrom == c for c in trained}
    fi = {a: np.array([feats.index(f) for f in feats if f not in set(d)]) for a, d in ARMS.items()}; sc = np.full((len(ARMS), len(SEEDS), len(S.X)), np.nan, np.float32)

    def job(t):
        i, a, j, s = t
        for c in trained:
            k, u = trained[c], test[c]; sc[i, j, u] = T.M.xgb.XGBClassifier(**dict(S.params, random_state=s), n_jobs=1).fit(S.Xtr[k][:, fi[a]], S.ytr[k]).predict_proba(S.X[u][:, fi[a]])[:, 1]
        return a, s
    tasks = [(i, a, j, s) for i, a in enumerate(ARMS) for j, s in enumerate(SEEDS)]
    with ThreadPoolExecutor(NTHREAD) as pool:
        for n, _ in enumerate(pool.map(job, tasks)):
            if n % 10 == 9:
                print(n + 1, "of", len(tasks), flush=True)
    if np.isnan(sc).any():
        raise RuntimeError("unscored rows")
    h4 = np.column_stack([S.X[:, feats.index(f)] for f in ("eQtlColocH4Maximum", "sQtlColocH4Maximum", "pQtlColocH4Maximum")])
    np.savez_compressed(OUT / "scores.npz", scores=sc, code=S.code, gene=S.gene.astype("U15"), sl=S.sl.astype("U40"), arms=np.array(list(ARMS), "U8"), seeds=np.array(SEEDS), h4=h4); P.drop(columns=["met", "nSamples"], errors="ignore").to_parquet(OUT / "panel.parquet", index=False)
    print(P.groupby("type").agg(rows=("id", "size"), genes=("gene", "nunique"))); return 0


def coding():
    """Writes the panel again from the label files, with the flag: the credible set holds a coding variant (rule of v121). Uses variants only."""
    from v101_01_coverage import coding_variant_genes
    P = assemble().drop(columns=["met", "nSamples"], errors="ignore"); z = np.load(OUT / "scores.npz")["sl"]
    if not set(P.id) <= set(z):
        raise RuntimeError("panel holds credible sets that were not fitted")
    V = B.read_sets(set(P.id)); cod = coding_variant_genes(set(V.variantId)); m = V.assign(c=V.variantId.isin(cod)).groupby("studyLocusId").c.any(); P["coding"] = P.id.map(m)
    if P.coding.isna().any():
        raise RuntimeError("credible set without variants")
    P["coding"] = P.coding.astype(bool); P.to_parquet(OUT / "panel.parquet", index=False); print(P.groupby("type").coding.mean().round(3).to_dict()); return 0


if __name__ == "__main__":
    sys.exit(coding() if "--coding" in sys.argv else main())
