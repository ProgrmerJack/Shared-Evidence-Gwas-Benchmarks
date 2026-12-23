"""v147_00 — Amendment 55, label-free: the RELEASED L2G model's scores on REBUILT features at cis-pQTL signals (not released scores: L2G does not score
pQTL credible sets). Loci and features: v136 (UKB-PPP 10,123 and Sun 2018 1,543 signals; 27 features of 25.12 rebuilt and gated against the release) and
v138 (EPIC 784, MESA 2,065; same recipe). Models as Amendment 49 (v141_00.setup): FULL refit (gate: equals the released booster on these features),
noQ (no QTL colocalisation features), noP (no pQTL features).
--release 2512 (.venv, exact).  --release 2612approx (.venv_xgb341): the 26.12 model on the SAME 25.12-based features, its 4 features absent from the
rebuild (transPQtlColocH4Maximum[Neighbourhood], e2gMean[Neighbourhood]) set to 0, the release's value when there is no evidence: an APPROXIMATION.
Top gene per locus: highest score, then larger distanceSentinelFootprint, then gene id. Writes results/v147_calibration/pqtl_tops_<release>.parquet, gate_<release>.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v147_calibration/ (F71); amendments named in its code: Amendment 55, Amendment 49.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v119_external, v136_real_errors, v138_replication, v141_released_l2g.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_26_12/l2g_feature_matrix, Data/ot_26_12/l2g_prediction, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v147_calibration/v147_00_scores.py --release 2512  (logged runtime 8 s, logs/v147/v147_00_2512.log)
  Run: .venv_xgb341/bin/python code/6_remedies/v147_calibration/v147_00_scores.py --release 2612approx  (logged runtime 18 s, logs/v147/v147_00_2612approx.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/35_v147/v147_00_scores.py
End of reproduction notes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v147_calibration"; sys.path.insert(0, str(REPO / "code/4_consequences/v141_released_l2g"))
import v141_00_models as M  # noqa: E402

TIE = "distanceSentinelFootprint"


def loci():
    a = pd.read_parquet(REPO / "results/v136_real_errors/loci.parquet", columns=["studyLocusId", "gene", "source", "cod_true", "cod_other", "para", "block"]).rename(columns={"source": "cohort"})
    b = pd.read_parquet(REPO / "results/v138_replication/loci.parquet", columns=["studyLocusId", "gene", "study", "block"]).rename(columns={"study": "cohort"})
    b = b[b.studyLocusId.isin(set(pd.read_parquet(REPO / "results/v138_replication/in_l2g/loci.parquet").studyLocusId))]; b["block"] = b.block.astype(str) + "_v138"; a["block"] = a.block.astype(str) + "_v136"
    fm = pd.concat([pd.read_parquet(REPO / "results/v136_real_errors/fm.parquet").assign(src="v136"), pd.read_parquet(REPO / "results/v138_replication/in_l2g/fm.parquet").assign(src="v138")], ignore_index=True)
    return pd.concat([a, b], ignore_index=True), fm


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--release", choices=["2512", "2612approx"], required=True); rel = ap.parse_args().release; OUT.mkdir(exist_ok=True)
    d, w, feats, params, key, _, _, released = M.setup("2512" if rel == "2512" else "2612"); L, fm = loci(); miss = [f for f in feats if f not in fm.columns]
    if rel == "2512" and miss:
        raise RuntimeError(f"rebuild lacks features {miss}")
    for f in miss:
        fm[f] = 0.0
    drop = {"noQ": [f for k in M.FAM for f in M.FAM[k]], "noP": M.FAM["PQTL"] + M.FAM["TRANSPQTL"]}; arms = {"FULL": feats, **{k: [f for f in feats if f not in v] for k, v in drop.items()}}; y = d.goldStandardSet.to_numpy(np.int32)
    X = fm[feats].to_numpy(np.float32); fm = fm[["studyLocusId", "geneId", TIE, "src"]].copy(); fm["released"] = released.predict(xgb.DMatrix(X))
    for k, f_ in arms.items():
        m = xgb.XGBClassifier(**params, n_jobs=8); m.fit(d[f_].to_numpy(np.float32), y, sample_weight=w); fm[k] = m.get_booster().predict(xgb.DMatrix(X[:, [feats.index(c) for c in f_]]))
    gate = {"release": rel, "features absent from the rebuild, set to 0": miss, "loci": int(fm.studyLocusId.nunique()), "rows": len(fm), "max |refit FULL - released booster|": float(np.abs(fm.FULL - fm.released).max())}
    T = L.set_index("studyLocusId")
    for k in ("released", "noQ", "noP"):
        s = fm.sort_values(["studyLocusId", k, TIE, "geneId"], ascending=[True, False, False, True]).drop_duplicates("studyLocusId").set_index("studyLocusId"); T[f"gene_{k}"] = s.geneId; T[f"score_{k}"] = s[k]
    T = T.rename(columns={"gene_released": "gene_rel", "score_released": "score_rel"}).dropna(subset=["gene_rel"]).reset_index(); T.to_parquet(OUT / f"pqtl_tops_{rel}.parquet", index=False)
    dq = T.gene_noQ != T.gene_rel; dp = dq & (T.gene_noP != T.gene_rel); hi = T.score_rel >= .5
    gate.update({"loci scored": len(T), "top >= 0.5": int(hi.sum()), "QTL-dependent at >= 0.5": int((dq & hi).sum()), "of these pQTL-driven": int((dp & hi).sum()), "eQTL/sQTL-dependent at >= 0.5": int((dq & ~dp & hi).sum()),
                 "genes with eQTL/sQTL-dependent picks at >= 0.5": int(T.gene[dq & ~dp & hi].nunique()), "by cohort, eQTL/sQTL-dependent at >= 0.5": T[dq & ~dp & hi].cohort.value_counts().to_dict()})
    json.dump(gate, open(OUT / f"gate_{rel}.json", "w"), indent=1); print(json.dumps(gate, indent=1))


if __name__ == "__main__":
    main()
