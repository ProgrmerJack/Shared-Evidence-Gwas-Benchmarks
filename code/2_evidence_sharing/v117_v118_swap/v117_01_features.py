"""v117_01 — per-source colocalisation maxima and the feature gate (analysis notes, Amendment 24). No label or rater is read.
gentropy rule: right side = QTL credible set that is not flagged trans (isTransQtl false or null) whose study has a gene; per (GWAS credible set, gene): maximum
clpp and maximum h4; Neighbourhood = value / maximum over the protein-coding genes of the credible set (0 if that maximum is 0); missing = 0.
Output results/v117_swap/coloc_max.parquet: studyLocusId, geneId, kind (pqtl | eqtl | sceqtl | sqtl | tuqtl), source (A | B), clpp, h4, for every v102 locus and every
L2G training locus. Gate: maxima over all kinds and sources must reproduce the 12 published features.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v117_swap/ (F33, F34, F35); amendments named in its code: Amendment 24, Amendment 25, Amendment 42.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v117_v118_swap/v117_01_features.py  (logged runtime 3 min, logs/v117/v117_01_features.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/16_v117/v117_01_features.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code/2_evidence_sharing/v108_v119_l2g_refits")]
import v113_lib as T  # noqa: E402

OUT = REPO / "results/v117_swap"
KINDS = {"pQtl": ["pqtl"], "eQtl": ["eqtl", "sceqtl"], "sQtl": ["sqtl", "tuqtl", "scsqtl", "sctuqtl"]}
A_PROJECT = {"pqtl": "UKB_PPP_EUR", "eqtl": "GTEx", "sqtl": "GTEx"}


def build(sls):
    st = ds.dataset(sorted(glob.glob(str(T.M.OT / "study_25.12/*.parquet"))), format="parquet").to_table(
        columns=["studyId", "studyType", "projectId", "geneId"], filter=(pc.field("studyType") != "gwas") & pc.field("geneId").is_valid()).combine_chunks()
    cs = ds.dataset(sorted(glob.glob(str(T.M.OT / "credible_set_25.12/*.parquet"))), format="parquet").to_table(
        columns=["studyLocusId", "studyId"], filter=(pc.field("studyType") != "gwas") & (~pc.field("isTransQtl") | pc.field("isTransQtl").is_null()))
    q = cs.join(st, "studyId", join_type="inner").drop_columns(["studyId"]).rename_columns(["rightStudyLocusId", "kind", "projectId", "geneId"]); del cs
    is_a = pc.or_kleene(pc.or_kleene(pc.and_kleene(pc.equal(q["kind"], "pqtl"), pc.equal(q["projectId"], "UKB_PPP_EUR")),
                                     pc.and_kleene(pc.equal(q["kind"], "eqtl"), pc.equal(q["projectId"], "GTEx"))), pc.and_kleene(pc.equal(q["kind"], "sqtl"), pc.equal(q["projectId"], "GTEx")))
    q = q.drop_columns(["projectId"]).append_column("source", pc.if_else(is_a, "A", "B"))
    print("QTL credible sets (not trans)", q.num_rows, flush=True)
    left = pa.array(sorted(sls)); parts = []
    for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/colocalisation/*.parquet"))):
        for rg in ds.dataset(f, format="parquet").get_fragments():
            t = rg.to_table(columns=["leftStudyLocusId", "rightStudyLocusId", "clpp", "h4"], filter=(pc.field("rightStudyType") != "gwas") & pc.field("leftStudyLocusId").isin(left))
            j = t.join(q, "rightStudyLocusId", join_type="inner")
            parts.append(j.group_by(["leftStudyLocusId", "geneId", "kind", "source"]).aggregate([("clpp", "max"), ("h4", "max")]))
    t = pa.concat_tables(parts).group_by(["leftStudyLocusId", "geneId", "kind", "source"]).aggregate([("clpp_max", "max"), ("h4_max", "max")])
    return t.rename_columns(["studyLocusId", "geneId", "kind", "source", "clpp", "h4"])


def features(fm, C, sel, pre):
    """Four features of modality `pre` for the rows of fm (studyLocusId, geneId; protein-coding genes only) from the rows of C selected by `sel`."""
    c = C[sel].groupby(["studyLocusId", "geneId"], as_index=False, observed=True)[["clpp", "h4"]].max()
    m = fm[["studyLocusId", "geneId"]].merge(c, on=["studyLocusId", "geneId"], how="left", validate="one_to_one")
    out = {}
    for col, nm in (("clpp", "ColocClppMaximum"), ("h4", "ColocH4Maximum")):
        v = m[col].fillna(0.0).to_numpy(float); mx = pd.Series(v).groupby(fm.studyLocusId.to_numpy()).transform("max").to_numpy()
        out[pre + nm] = v.astype(np.float32); out[pre + nm + "Neighbourhood"] = np.where(mx > 0, v / np.where(mx > 0, mx, 1), 0.0).astype(np.float32)
    return pd.DataFrame(out, index=fm.index)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); _, feats, _ = T.M.published_model()
    L = {u: set(pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId"]).studyLocusId) for u in ("UKB", "FinnGen")}
    f = OUT / "coloc_max.parquet"
    if not f.exists():
        t = build(L["UKB"] | L["FinnGen"] | set(tr.studyLocusId)); import pyarrow.parquet as pq; pq.write_table(t, f); print("rows", t.num_rows, flush=True); del t
    C = pd.read_parquet(f).astype({"kind": "category", "source": "category"})
    print(C.groupby(["kind", "source"], observed=True).size().to_dict(), flush=True)
    coloc = [x for x in feats if "Coloc" in x]; res = {}
    for nm, sls in (("training", set(tr.studyLocusId)), ("UKB", L["UKB"]), ("FinnGen", L["FinnGen"])):
        acc = {x: [0, 0.0, 0] for x in coloc}; n = 0
        s = sorted(sls)
        for k in range(0, len(s), 12_000):  # blocks keep memory low
            fm = T.M.load_fm(set(s[k:k + 12_000]), feats); n += len(fm); c = C[C.studyLocusId.isin(set(s[k:k + 12_000]))]
            for pre, kinds in KINDS.items():
                g = features(fm, c, c.kind.isin(kinds), pre)
                for x in g:
                    d = np.abs(g[x].to_numpy(float) - fm[x].to_numpy(float)); acc[x][0] += int((d > 1e-6).sum()); acc[x][1] = max(acc[x][1], float(d.max())); acc[x][2] += int((fm[x] > 0).sum())
        res[nm] = {"rows": n, "features": {x: {"n_diff_gt_1e-6": a, "max_abs_diff": b, "published_nonzero": z} for x, (a, b, z) in acc.items()}}
        print(nm, n, json.dumps({x: (a, round(b, 6)) for x, (a, b, z) in acc.items()}), flush=True)
    res["passes"] = all(v["n_diff_gt_1e-6"] == 0 for r in res.values() if isinstance(r, dict) for v in r["features"].values())
    json.dump(res, open(OUT / "gate.json", "w"), indent=1); print("GATE", "PASS" if res["passes"] else "NOT EXACT: find the cause before going on", flush=True)


if __name__ == "__main__":
    main()
