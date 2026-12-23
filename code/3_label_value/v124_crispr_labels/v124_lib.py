"""v124_lib - labels, panels and models of the additional CRISPRi panel (analysis notes, Amendment 31). Importing scores nothing.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v124_crispr_labels/ (F40); amendments named in its code: Amendment 31, Amendment 32.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Imported by other steps; not run on its own.
  Former path: scripts/21_v124/v124_lib.py
End of reproduction notes.
"""
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "1_core/v112_independent_labels", "2_evidence_sharing/v108_v119_l2g_refits", "3_label_value/v124_crispr_labels")]
import v113_lib as T  # noqa: E402
from v101_01_coverage import OTL, pds  # noqa: E402

OUT = REPO / "results/v124_crispr_labels"
SEEDS = list(range(101, 121))
FAM = {"NOQTL": ("PQTL", "EQTL", "SQTL"), "NO_PQTL": ("PQTL",), "NO_EQTL": ("EQTL",), "NO_SQTL": ("SQTL",)}
MODELS = ("FULL", *FAM)
# screens kept out of the primary panel, with the reason (fixed on design and counts, before scoring)
OUT_OF_PRIMARY = {"EC_TAP": "13 elements at 5 loci in differentiating cells; up- and down-changes of most genes measured, so indirect effects dominate", "K562_essential_DHS": "K562 again", "K562_random_TAP": "K562 again, and partly in the held-out set already used",
                  "MHC": "no locus of the panel lies in the MHC", "TCELL_crisprQTL": "28 of 45 elements were chosen because K562 CRISPRi had already linked them to a gene", "WTC11_random_TAP": "part of the held-out set already used (P1b)"}
RELEVANT = {"CRC_HT29": r"colo(n|rectal)|rectum|bowel|crohn|ulcerative|diverticul|intestin", "CRC_HCT116_TAP": r"colo(n|rectal)|rectum|bowel|crohn|ulcerative|diverticul|intestin",
            "ASTRO_NHA": r"alzheimer|parkinson|schizo|bipolar|depress|neuro|brain|cortical|cogniti|intelligence|educational|insomnia|sleep|epilep|glioma|autis|migraine|smok|mental|psychiat|white matter|dementia",
            "BMD_hFOB": r"bone|osteo|fracture|height|skelet", "BREAST": r"breast|mammogra", "CAD_SMC_TAP": r"coronary|myocard|atheroscl|blood pressure|pulse pressure|hypertens|aneurysm|stroke|arter|cardiovasc|angina|heart disease|ischem", "CAD_SMC_9p21": r"coronary|myocard|atheroscl|blood pressure|pulse pressure|hypertens|aneurysm|stroke|arter|cardiovasc|angina|heart disease|ischem",
            "TCELL_emVar": r"lymphocyte|autoimm|sclerosis|arthritis|type 1 diab|psoria|bowel|crohn|ulcerative|asthma|allerg|eczema|dermatitis|lupus|thyroid|celiac|leukocyte|white blood|vitiligo|hay fever|alopecia", "HFF1_stiffness": r"$^"}


def loci():
    K = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "studyId", "chromosome", "position", "universe", "efo", "candidates", "nearest1", "nearest_body", "l2g_top", "call_burden", "call_crispri", "call_crispri_ho"])
    for c in ("candidates", "nearest1", "nearest_body", "l2g_top", "call_burden", "call_crispri", "call_crispri_ho"):
        K[c] = K[c].map(list)
    K["trait"] = K.efo.map(pds(OTL / "disease", ["id", "name"]).set_index("id").name).astype(str); return K


def calls(K, L):
    """Sorted candidate genes named at each locus by the links L; a link counts where its element contains a credible-set variant."""
    M = pd.read_parquet(OUT / "map.parquet").merge(L[["chrom", "start", "end", "gene", "dataset"]].drop_duplicates(), on=["chrom", "start", "end"])
    g = M.groupby("studyLocusId").gene.agg(set).to_dict(); d = {(s, x): sorted(set(v)) for (s, x), v in M.groupby(["studyLocusId", "gene"]).dataset}
    c = [sorted(g.get(s, set()) & set(x)) for s, x in zip(K.studyLocusId, K.candidates)]
    return c, [sorted({n for x in v for n in d[(s, x)]}) for s, v in zip(K.studyLocusId, c)]


def new_rows(K, L, keep_known=False):
    """Single-call loci of the new links, without loci that the K562 training or the held-out CRISPR set already labels."""
    c, d = calls(K, L); k = np.array([len(x) == 1 for x in c])
    if not keep_known:
        k &= ((K.call_crispri.str.len() == 0) & (K.call_crispri_ho.str.len() == 0)).to_numpy()
    R = K[k].copy(); R["gene"] = [x[0] for x, q in zip(c, k) if q]; R["screens"] = [x for x, q in zip(d, k) if q]
    R = R[(R.l2g_top.str.len() > 0) & (R.nearest_body.str.len() > 0) & (R.nearest1.str.len() > 0)].reset_index(drop=True)
    R["relevant"] = [any(re.search(RELEVANT.get(s, r"$^"), t.lower()) for s in v) for v, t in zip(R.screens, R.trait)]; return R


def clusters(R, picks):
    import v102_lib as V
    return pd.factorize(V.gene_clusters([sorted({g}.union(*p)) for g, p in zip(R.gene, zip(*[R[c] for c in picks]))]))[0]


S_ = None


def _job(a):
    m, s = a; gone = {f for x in FAM.get(m, ()) for f in T.FAMILIES[x]}; return a, S_.score([f for f in S_.feats if f not in gone], s, "loco")


def model_picks(R, models=MODELS, seeds=SEEDS, procs=4):
    """Top genes of every credible set in R by each model and seed (table studyLocusId, model, seed, gene). L2G 25.12 refitted leave-one-chromosome-out, feature families removed. No label is read."""
    global S_
    T.M.N_JOBS = 1; params, feats, _ = T.M.published_model(); T.check_families(feats)
    tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); cand = {}
    for s, c in zip(R.studyLocusId, R.candidates):
        cand.setdefault(s, set()).update(c)
    S = T.Scorer(T.M.load_fm(set(cand), feats), cand, feats, params, tr, T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str).loc[tr.studyLocusId].to_numpy())
    S.set_chrom(dict(zip(R.studyLocusId, R.chromosome.astype(str)))); S_ = S; out = []
    with ThreadPoolExecutor(procs) as p:  # threads, one xgboost thread each (a forked pool hung here)
        for (m, s), score in p.map(_job, [(m, s) for m in models for s in seeds]):
            out += [(sl, m, s, g) for sl, t in S.tops(score).items() for g in t]
    return pd.DataFrame(out, columns=["studyLocusId", "model", "seed", "gene"])


def model_credit(R, P, models=MODELS, seeds=SEEDS):
    """rows x models x seeds: 1 / number of tied top genes if the labelled gene is one of them, else 0."""
    n = P.groupby(["model", "seed", "studyLocusId"]).gene.agg(set).to_dict(); Y = np.zeros((len(R), len(models), len(seeds)))
    for j, m in enumerate(models):
        for k, s in enumerate(seeds):
            Y[:, j, k] = [(g in n[(m, s, x)]) / len(n[(m, s, x)]) for g, x in zip(R.gene, R.studyLocusId)]
    return Y


def credit(R, col):
    return np.array([(g in p) / len(p) for g, p in zip(R.gene, R[col])])


def boot(D, cl, n=4000, seed=20261240):
    """D rows x contrasts x seeds -> estimate and 95% interval (pp) for (i) every gene cluster weighted equally, (ii) every row weighted equally. Clusters and seeds resampled together."""
    k = pd.factorize(cl)[0]; C = k.max() + 1; N = np.bincount(k, minlength=C); S = np.zeros((C, *D.shape[1:])); np.add.at(S, k, D); m = S / N[:, None, None]
    g = np.random.default_rng(seed); a, b = np.empty((n, D.shape[1])), np.empty((n, D.shape[1]))
    for i in range(n):
        w = np.bincount(g.integers(0, C, C), minlength=C).astype(float); v = np.bincount(g.integers(0, D.shape[2], D.shape[2]), minlength=D.shape[2]) / D.shape[2]
        a[i] = np.tensordot(w, m, 1) @ v / C; b[i] = np.tensordot(w, S, 1) @ v / (w @ N)
    f = lambda e, r: [{"est": float(100 * x), "ci95": [float(100 * q) for q in np.percentile(r[:, j], [2.5, 97.5])]} for j, x in enumerate(e)]  # noqa: E731
    return f(m.mean((0, 2)), a), f(D.mean((0, 2)), b)


def size(R, cl):
    s = pd.Series(cl).value_counts().to_numpy(float)
    return {"rows": int(len(R)), "loci": int(R.studyLocusId.nunique()), "genes": int(R.gene.nunique()), "traits": int(R.efo.nunique()), "clusters": int(len(s)), "effective_clusters_row_weighted": round(float(s.sum() ** 2 / (s ** 2).sum()), 1), "largest_cluster_rows": int(s.max())}
