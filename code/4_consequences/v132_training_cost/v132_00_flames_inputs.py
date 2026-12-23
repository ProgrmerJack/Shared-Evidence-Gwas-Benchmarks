"""v132_00 — FLAMES' SNP-to-gene features for the training-cost test (Amendment 39). Runs the vectorised annotation of v128_02 (checked there against the authors' functions) on other loci; no label is compared with anything.
Loci: every filtered BURDEN, CRISPRI and METAB row of v127, and up to 4 loci of 2,500 random gene-type units of the EQTL, SQTL and PQTL rows. These loci belong to many traits without MAGMA output, so MAGMA and CADD are left out and GTEx tissues get equal weight.
Writes results/v132_training_cost/flames/{variants,impact,genes}.parquet and params.json (settings of the released FLAMES booster, read without unpickling).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v132_training_cost/ (F59, F60); amendments named in its code: Amendment 39, Amendment 38, Amendment 34, Amendment 41.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v122_second_method, v124_crispr_labels, v127_selection_cost, v128_third_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v132_training_cost/v132_00_flames_inputs.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v132/v132_00_flames_inputs.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO / "code/2_evidence_sharing/v128_third_method")); SRC = REPO / "results/v127_selection_cost/filtered/rows.parquet"; OUT = REPO / "results/v132_training_cost/flames"
import v128_02_annotate as A  # noqa: E402


def loci():
    P = pd.read_parquet(SRC, columns=["studyLocusId", "gene", "type"]); L = P[P.type.isin(["BURDEN", "CRISPRI", "METAB"])]; Q = P[P.type.isin(["EQTL", "SQTL", "PQTL"])]; r = np.random.default_rng(20261401); Q = Q.assign(u=Q.type + "|" + Q.gene, z=r.random(len(Q))); u = r.choice(np.sort(Q.u.unique()), 2500, replace=False); Q = Q[Q.u.isin(u)].sort_values("z").groupby("u").head(4)
    return pd.DataFrame({"studyLocusId": sorted(set(L.studyLocusId) | set(Q.studyLocusId)), "efo": A.TRAITS[0]})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); A.OUT = OUT; A.TRAITS = A.TRAITS[:1]; A.labelled = loci; t = json.load(open(A.REPO / "results/v128_third_method/tissue.json")); json.dump({A.TRAITS[0]: {k: 1.0 for k in t[A.TRAITS[0]]}}, open(OUT / "tissue.json", "w"))
    c = json.loads(A.G.booster(A.G.F / "model/FLAMES_XGB_model.sav").save_config())["learner"]; b = A.G.booster(A.G.F / "model/FLAMES_XGB_model.sav"); json.dump({"trees": b.num_boosted_rounds(), "train": c["gradient_booster"].get("tree_train_param") or c["gradient_booster"].get("updater"), "objective": c["objective"]["name"]}, open(OUT / "params.json", "w"), indent=1)
    A.step_variants(); A.step_annotate()
