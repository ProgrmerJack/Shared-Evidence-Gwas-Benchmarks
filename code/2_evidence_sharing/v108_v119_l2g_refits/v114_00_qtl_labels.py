"""v114_00 — eQTL and sQTL colocalisation labels for the evidence-sharing matrix (labels only; no method is scored).
Same rule as v102_02 (pQTL): OT 25.12 colocalisation, h4 >= 0.8, QTL gene is a v102 candidate of the locus, QTL lead within
1 Mb of the gene's TSS (cis). Study types as in the L2G features: eQTL = eqtl + sceqtl; sQTL = sqtl + tuqtl. Tissues and
studies: union (a gene is called if ANY tissue / study colocalises), because the L2G features take the maximum over them.
Self-test: the same code restricted to UKB_PPP_EUR pQTL must reproduce results/v102/coloc_calls_<U>.parquet exactly.
Writes results/v114_l2g_matrix/{qtl_calls_<U>.parquet, qtl_meta.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v114_l2g_matrix/ (F1, F4, F28).
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v114_00_qtl_labels.py  (logged runtime 118 s, logs/v114/v114_00_qtl_labels.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v114_00_qtl_labels.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import OT, OTL, pds  # noqa: E402

OUT = REPO / "results/v114_l2g_matrix"
TYPES = {"eqtl": ["eqtl", "sceqtl"], "sqtl": ["sqtl", "tuqtl"], "pqtl": ["pqtl"]}
H4 = 0.8


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    loci = {u: pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId", "candidates"]).drop_duplicates("studyLocusId") for u in ("UKB", "FinnGen")}
    sls = sorted(set().union(*[set(L.studyLocusId) for L in loci.values()]))
    files = sorted(glob.glob(str(OTL / "colocalisation/*.parquet")))
    if len(files) != len(open(OTL / "colocalisation/.files").read().split()):
        raise RuntimeError("colocalisation incomplete")
    parts = []
    for f in files:
        t = ds.dataset(f, format="parquet").to_table(columns=["leftStudyLocusId", "rightStudyLocusId", "rightStudyType"],
                                                     filter=(pc.field("h4") >= H4) & pc.field("rightStudyType").isin(sum(TYPES.values(), [])) & pc.field("leftStudyLocusId").isin(sls))
        parts.append(t.to_pandas().astype({"rightStudyType": "category"}))
    m = pd.concat(parts, ignore_index=True); del parts
    m.columns = ["sl", "qtl", "type"]; m["type"] = m["type"].astype(str)
    print("pairs", len(m), m.type.value_counts().to_dict(), flush=True)
    ids = m.qtl.drop_duplicates().tolist(); cs = []
    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))):
        cs.append(ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "studyId", "chromosome", "position"], filter=pc.field("studyLocusId").isin(ids)).to_pandas())
    cs = pd.concat(cs, ignore_index=True)
    if cs.studyLocusId.duplicated().any() or set(ids) - set(cs.studyLocusId):
        raise RuntimeError("QTL credible sets missing or duplicated")
    st = pds(OT / "study_25.12", ["studyId", "projectId", "geneId"], pc.field("studyId").isin(cs.studyId.drop_duplicates().tolist())).drop_duplicates("studyId")
    q = cs.merge(st, on="studyId", how="left", validate="many_to_one")
    g = genes_pc().drop_duplicates("gene").set_index("gene")
    n_gene_missing = int(q.geneId.isna().sum())
    q = q[q.geneId.isin(g.index)]
    q = q[(q.chromosome.astype(str) == q.geneId.map(g.chrom).astype(str)) & ((q.position - q.geneId.map(g.tss)).abs() <= 1_000_000)]
    m = m.merge(q[["studyLocusId", "projectId", "geneId"]].rename(columns={"studyLocusId": "qtl"}), on="qtl", how="inner")
    meta = {"rule": "h4 >= 0.8, cis (<= 1 Mb), union over tissues and studies", "types": TYPES, "qtl_sets_without_gene": n_gene_missing}
    for u, L in loci.items():
        ex = L.explode("candidates").rename(columns={"studyLocusId": "sl", "candidates": "geneId"})
        k = m.merge(ex, on=["sl", "geneId"], how="inner")
        out = L[["studyLocusId"]].copy()
        for name, ty in TYPES.items():
            s = k[k.type.isin(ty) & ((k.projectId == "UKB_PPP_EUR") if name == "pqtl" else True)]
            c = s.groupby("sl").geneId.agg(lambda x: sorted(set(x)))
            out[f"call_{name}_coloc"] = [list(c.get(i, [])) for i in out.studyLocusId]
        ref = pd.read_parquet(REPO / f"results/v102/coloc_calls_{u}.parquet").set_index("studyLocusId").call_pqtl_coloc
        same = all(list(a) == sorted(ref.get(i, [])) for i, a in zip(out.studyLocusId, out.call_pqtl_coloc))
        if not same:
            raise RuntimeError(f"{u}: pQTL self-test failed")
        meta[u] = {"credible_sets": len(L), "pqtl_selftest": True, **{n: {"any": int((out[f"call_{n}_coloc"].str.len() > 0).sum()),
                   "single": int((out[f"call_{n}_coloc"].str.len() == 1).sum())} for n in TYPES}}
        out.to_parquet(OUT / f"qtl_calls_{u}.parquet", index=False)
        print(u, json.dumps(meta[u]), flush=True)
    json.dump(meta, open(OUT / "qtl_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
