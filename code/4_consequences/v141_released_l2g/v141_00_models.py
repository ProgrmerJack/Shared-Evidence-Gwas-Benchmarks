"""v141_00 — Amendment 49, label-free: the released L2G model and the same model without QTL features, at every credible set of a release.
--release 2612 (run with .venv_xgb341): refit on train + test with association-unit weights and the released hyperparameters (v119_lib; the released
  booster is this refit, largest score difference 0 in v119). --release 2512 (run with .venv, xgboost 3.1.2): refit on train.parquet with the
  published hyperparameters (v108: largest difference 0).
Models: FULL (gate: equals the released scores), noQ (without every QTL colocalisation feature: pQTL, eQTL, sQTL and, in 26.12, trans-pQTL),
  noP (without the pQTL features only; 26.12 also without trans-pQTL).
For each credible set with released predictions: top gene of each model over protein-coding candidates. Ties: higher score, then larger
  distanceSentinelFootprint (the release's own feature of distance to the gene body; larger = nearer: Spearman -0.986 with the distance to the gene body on 300 sets, review of Note 49a), then gene id.
Writes results/v141_released_l2g/tops_<release>.parquet and gate_models_<release>.json. No pick is compared with a label.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v141_released_l2g/ (F69); amendments named in its code: Amendment 49, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v119_external.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_26_12/l2g_feature_matrix, Data/ot_26_12/l2g_prediction, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv_xgb341/bin/python code/4_consequences/v141_released_l2g/v141_00_models.py --release 2612  (logged runtime 10 min, logs/v141/v141_00_models_2612.log)
  Run: .venv/bin/python code/4_consequences/v141_released_l2g/v141_00_models.py --release 2512  (logged runtime 7 min, logs/v141/v141_00_models_2512.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v141/v141_00_models.py
End of reproduction notes.
"""
import argparse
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

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v141_released_l2g"
FAM = {"PQTL": [f"pQtlColoc{m}{n}" for m in ("ClppMaximum", "H4Maximum") for n in ("", "Neighbourhood")],
       "EQTL": [f"eQtlColoc{m}{n}" for m in ("ClppMaximum", "H4Maximum") for n in ("", "Neighbourhood")],
       "SQTL": [f"sQtlColoc{m}{n}" for m in ("ClppMaximum", "H4Maximum") for n in ("", "Neighbourhood")],
       "TRANSPQTL": ["transPQtlColocH4Maximum", "transPQtlColocH4MaximumNeighbourhood"]}
TIE = "distanceSentinelFootprint"


def skops_booster(path):
    z = zipfile.ZipFile(path); s = json.loads(z.read("schema.json")); seen = set()

    def walk(o):
        if isinstance(o, dict):
            if "__class__" in o:
                seen.add(f"{o.get('__module__')}.{o['__class__']}")
            [walk(v) for v in o.values()]
        elif isinstance(o, list):
            [walk(v) for v in o]
    walk(s)
    if seen - {"builtins.list", "builtins.str", "builtins.bytearray", "builtins.dict", "xgboost.sklearn.XGBClassifier", "xgboost.core.Booster"}:
        raise RuntimeError(f"unexpected types in skops file: {seen}")
    b = xgb.Booster(); b.__setstate__({"handle": bytearray(z.read([n for n in z.namelist() if n.endswith(".bin")][0]))}); return b, s


def setup(rel):
    if rel == "2612":
        sys.path.insert(0, str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits")); import v119_lib as B  # noqa: E402
        if xgb.__version__ != "3.4.1":
            raise RuntimeError("26.12 needs xgboost 3.4.1")
        tr, te = B.splits(); d = pd.concat([tr, te], ignore_index=True); feats = list(B.FEATS); w = B.unit_weights(d)
        params = {**B.HP}; key = "credibleSetId"; fm = REPO / "Data/ot_26_12/l2g_feature_matrix"
        pred = sorted(glob.glob(str(REPO / "Data/ot_26_12/l2g_prediction/*.parquet"))); booster = B.booster()
    else:
        if xgb.__version__ != "3.1.2":
            raise RuntimeError("25.12 needs xgboost 3.1.2")
        md = REPO / "Data/ot_l2g_model_25_12"; cols = json.load(open(md / "config.json"))["sklearn"]["columns"]; feats = cols[3:]
        booster, s = skops_booster(md / "classifier.skops"); c = s["content"]["content"]
        params = {k: json.loads(v["content"]) for k, v in c.items() if isinstance(v, dict) and v.get("is_json") and k in
                  ("objective", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda", "scale_pos_weight", "random_state", "eval_metric", "n_estimators", "learning_rate", "tree_method")}
        params.update({k: json.loads(v["content"]) for k, v in c["kwargs"]["content"].items() if isinstance(v, dict) and v.get("is_json")}); params = {k: v for k, v in params.items() if v is not None}
        d = pd.read_parquet(md / "train.parquet"); w = None; key = "studyLocusId"; fm = REPO / "Data/ot_25_12/l2g_feature_matrix"
        pred = sorted(glob.glob(os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ot_25_12_l2g_prediction/*.parquet"))
    return d, w, feats, params, key, fm, pred, booster


def main():
    a = argparse.ArgumentParser(); a.add_argument("--release", choices=["2512", "2612"], required=True); rel = a.parse_args().release
    OUT.mkdir(exist_ok=True); d, w, feats, params, key, fm, pred, released = setup(rel)
    drop = {"noQ": [f for k in FAM for f in FAM[k]], "noP": FAM["PQTL"] + FAM["TRANSPQTL"]}
    arms = {"FULL": feats, **{k: [f for f in feats if f not in v] for k, v in drop.items()}}; y = d.goldStandardSet.to_numpy(np.int32); M = {}
    for k, f in arms.items():
        m = xgb.XGBClassifier(**params, n_jobs=8); m.fit(d[f].to_numpy(np.float32), y, sample_weight=w); M[k] = m.get_booster()
    X = xgb.DMatrix(d[feats].to_numpy(np.float32)); gate = {"release": rel, "xgboost": xgb.__version__, "features": len(feats), "removed": {k: [x for x in v if x in feats] for k, v in drop.items()},
                                                             "training rows": len(d), "refit FULL minus released booster on training rows, max |diff|": float(np.abs(M["FULL"].predict(X) - released.predict(X)).max())}
    P = ds.dataset(pred, format="parquet").to_table(columns=[key, "geneId", "score"]).to_pandas(); P = P.sort_values([key, "score", "geneId"], ascending=[True, False, True])
    rtop = P.drop_duplicates(key).set_index(key); best = {k: [] for k in arms}; rel_rows = []; ng = []; diffs = []; gmap = {}
    files = sorted(glob.glob(str(fm / "*.parquet")))  # a credible set can be spread over several parts: keep the two best rows per part, choose at the end
    for i, f in enumerate(files):
        t = ds.dataset(f, format="parquet").to_table(columns=[key, "geneId", *feats], filter=pc.field("isProteinCoding") == 1).to_pandas(); t = t[t[key].isin(rtop.index)]
        if not len(t):
            continue
        Xf = t[feats].to_numpy(np.float32); t = t[[key, "geneId", TIE]].copy()
        for g in set(t.geneId) - set(gmap):
            gmap[g] = len(gmap)
        for k, f_ in arms.items():
            t[k] = M[k].predict(xgb.DMatrix(Xf[:, [feats.index(c) for c in f_]]))
        r = t.merge(P, on=[key, "geneId"], how="left"); m_ = r.score.notna(); diffs.append(float(np.abs(r.FULL[m_] - r.score[m_]).max()) if m_.any() else 0.0)
        rel_rows.append(r[r.geneId.to_numpy() == rtop.geneId.reindex(r[key]).to_numpy()][[key, "noQ", "noP"]])
        t["c"] = rtop.index.get_indexer(t[key]).astype(np.int32); t["g"] = t.geneId.map(gmap).astype(np.int32); ng.append(t.groupby("c").size())
        for k in arms:
            best[k].append(t.sort_values(["c", k, TIE, "g"], ascending=[True, False, False, True]).groupby("c", sort=False).head(2)[["c", "g", TIE, k]])
        if i % 20 == 19:
            print(i + 1, "parts", flush=True)
    # Note 49a: last tie-break by gene id (gid)
    T = pd.DataFrame(index=pd.RangeIndex(len(rtop))); tie = 0; inv = np.array(sorted(gmap, key=gmap.get))
    for k in arms:
        b = pd.concat(best[k], ignore_index=True); b["gid"] = inv[b.g.to_numpy()]; b = b.sort_values(["c", k, TIE, "gid"], ascending=[True, False, False, True]); best[k] = None; first = b.drop_duplicates("c").set_index("c"); sec = b[b.duplicated("c")].drop_duplicates("c").set_index("c")[k]
        tie += int((first[k].reindex(sec.index) == sec).sum()); T[f"gene_{k}"] = pd.Series(inv[first.g.to_numpy()], index=first.index).reindex(T.index); T[f"score_{k}"] = first[k].reindex(T.index)
    T.index = pd.Index(rtop.index, name=key)
    rr = pd.concat(rel_rows, ignore_index=True).drop_duplicates(key).set_index(key); T["gene_rel"] = rtop.geneId; T["score_rel"] = rtop.score
    T["score_noQ_of_rel"] = rr.noQ.reindex(T.index); T["score_noP_of_rel"] = rr.noP.reindex(T.index); T["n_genes"] = pd.concat(ng).groupby(level=0).sum().reindex(range(len(T))).to_numpy()
    T = T.dropna(subset=["gene_FULL"]).reset_index(); T.to_parquet(OUT / f"tops_{rel}.parquet", index=False)
    gate.update({"credible sets with released predictions": int(len(rtop)), "credible sets scored": int(len(T)), "max |refit FULL - released score|, released genes": max(diffs),
                 "released top = refit FULL top, %": round(100 * float((T.gene_rel == T.gene_FULL).mean()), 4), "ties at the top (any model)": tie,
                 "released top >= 0.5": int((T.score_rel >= .5).sum()), "noQ top differs from released top, % of all": round(100 * float((T.gene_noQ != T.gene_rel).mean()), 2),
                 "noQ top differs, % at released >= 0.5": round(100 * float((T.gene_noQ != T.gene_rel)[T.score_rel >= .5].mean()), 2), "noP top differs, % at released >= 0.5": round(100 * float((T.gene_noP != T.gene_rel)[T.score_rel >= .5].mean()), 2)})
    json.dump(gate, open(OUT / f"gate_models_{rel}.json", "w"), indent=1); print(json.dumps(gate, indent=1))


if __name__ == "__main__":
    main()
