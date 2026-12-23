"""v119_lib — L2G 26.12 pieces of the external check (analysis notes, Amendment 26). Panel, scoring table, bootstrap, contrasts and decision
rule are those of v113_lib / v114_01 (25.12); this file adds the 26.12 model (31 features, association-unit weights, 300 trees), the mapping
of 25.12 credible sets to 26.12, the feature families and the seed ensemble. Needs xgboost 3.4.1 (.venv_xgb341): other versions do not
reproduce the released booster.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v119_external/ (F31, F32); amendments named in its code: Amendment 26.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Imported by other steps; not run on its own.
  Former path: scripts/12_v108/v119_lib.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("V114_DRY_OUT", os.environ.get("V119_DRY_OUT", "."))  # v114_01 reads it at import in a dry run; nothing is written there
import v113_lib as T  # noqa: E402
import v114_01_matrix as X  # noqa: E402

REPO = T.REPO
MD = REPO / "Data/ot_l2g_model_26_12"
D26 = REPO / "Data/ot_26_12"
OUT = REPO / "results/v119_external"
N_JOBS = 8
CFG = json.load(open(MD / "config.json"))
FEATS = CFG["features"]
HP = json.load(open(MD / "metrics.json"))["hyperparameters"]
LABELS = X.LABELS
FAMILIES = {**{k: T.FAMILIES[k] for k in ("PQTL", "EQTL", "SQTL", "VEP", "DIST", "CONTEXT")},
            "TRANSPQTL": ["transPQtlColocH4Maximum", "transPQtlColocH4MaximumNeighbourhood"],
            "E2G": ["e2gMean", "e2gMeanNeighbourhood"]}
FAM = list(FAMILIES)
SHARED = {("PQTL", "pqtl_coloc"), ("EQTL", "eqtl_coloc"), ("SQTL", "sqtl_coloc"), ("VEP", "coding_own")}
_Q = ("pqtl_coloc", "eqtl_coloc", "sqtl_coloc")
PARTLY = {(f, l) for f in ("PQTL", "EQTL", "SQTL", "TRANSPQTL") for l in _Q if (f, l) not in SHARED} | {
    ("VEP", "coding_ind"), ("VEP", "burden"), ("DIST", "coding_own"), ("E2G", "crispri")}
ARMS = {"FULL": (), **{f"no_{f}": (f,) for f in FAM}, "no_PQTLALL": ("PQTL", "TRANSPQTL"),
        "no_QTL": ("PQTL", "TRANSPQTL", "EQTL", "SQTL"), "no_VEPDIST": ("VEP", "DIST")}


def arm_feats(a):
    out = {x for f in ARMS[a] for x in FAMILIES[f]}
    return [f for f in FEATS if f not in out]


def configure():
    """Point the v114 contrast and decision functions at the 26.12 families and classes."""
    flat = [f for v in FAMILIES.values() for f in v]
    if sorted(flat) != sorted(FEATS) or len(set(flat)) != 31:
        raise ValueError("families do not partition the 31 features")
    if xgb.__version__ != CFG["requirements"]["xgboost"]:
        raise RuntimeError(f"xgboost {xgb.__version__}, the released model needs {CFG['requirements']['xgboost']}")
    X.FAM, X.SHARED, X.PARTLY = FAM, SHARED, PARTLY


def booster():
    """Released booster from the skops zip, read without unpickling; the class list is checked first."""
    z = zipfile.ZipFile(MD / "classifier.skops"); s = json.loads(z.read("schema.json")); seen = set()

    def walk(o):
        if isinstance(o, dict):
            if "__class__" in o:
                seen.add(f"{o.get('__module__')}.{o['__class__']}")
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(s)
    ok = {"builtins.list", "builtins.str", "builtins.bytearray", "builtins.dict", "xgboost.sklearn.XGBClassifier", "xgboost.core.Booster"}
    if seen - ok:
        raise RuntimeError(f"unexpected types in skops file: {seen - ok}")
    b = xgb.Booster(); b.__setstate__({"handle": bytearray(z.read([n for n in z.namelist() if n.endswith('.bin')][0]))})
    return b


def unit_weights(d):
    """min(1, sqrt(5/n)), n = credible sets of the association unit, rescaled to mean 1 over the rows used."""
    n = d.groupby("associationUnitId").credibleSetId.nunique()
    w = np.minimum(1.0, np.sqrt(5.0 / d.associationUnitId.map(n).to_numpy(float)))
    return w / w.mean()


def fit(d, feats, seed, n_jobs=N_JOBS):
    m = xgb.XGBClassifier(**{**HP, "random_state": int(seed)}, n_jobs=n_jobs)
    m.fit(d[feats].to_numpy(np.float32), d.goldStandardSet.to_numpy(np.int32), sample_weight=unit_weights(d))
    return m


def splits():
    tr, te = (pd.read_parquet(MD / f"{k}.parquet") for k in ("train", "test"))
    for d in (tr, te):
        if set(d.goldStandardSet.unique()) != {0, 1} or not np.isfinite(d[FEATS].to_numpy(float)).all() or (d.groupby("credibleSetId").goldStandardSet.max() < 1).any():
            raise ValueError("training table fails the input checks")
    return tr, te


def credible26(columns, flt):
    f = sorted(glob.glob(str(D26 / "credible_set/*.parquet")))
    return ds.dataset(f, format="parquet").to_table(columns=columns, filter=flt).to_pandas()


def method_key(s):
    return s.astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True)


def feature_matrix(ids):
    files = [D26 / "l2g_feature_matrix" / f for f in (D26 / "l2g_feature_matrix/.files").read_text().split()]
    if len(files) != 200 or not all(f.exists() for f in files):
        raise RuntimeError("feature matrix incomplete")
    out = []
    for f in files:  # one part at a time (memory)
        out.append(ds.dataset(f, format="parquet").to_table(columns=["credibleSetId", "geneId", *FEATS],
                   filter=pc.field("credibleSetId").isin(sorted(ids)) & (pc.field("isProteinCoding") == 1)).to_pandas())
    t = pd.concat(out, ignore_index=True); t[FEATS] = t[FEATS].astype(np.float32)
    if t.duplicated(["credibleSetId", "geneId"]).any() or not np.isfinite(t[FEATS].to_numpy()).all():
        raise RuntimeError("feature matrix has duplicate keys or missing values")
    return t
