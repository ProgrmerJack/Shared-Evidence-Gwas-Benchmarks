"""v102_02 — pQTL colocalisation label source for B/A (Amendment 6), replacing the v101 overlap proxy.
OT 25.12 colocalisation (Data/ot_25_12/colocalisation): a locus (its lead credible set, studyLocusId) gets a call for
protein gene g if its credible set colocalises (method COLOC_PIP_ECAVIAR, h4 >= 0.8; Amendment 6a) with a UKB-PPP (UKB_PPP_EUR) pQTL credible set
whose study gene g is a candidate of the locus and whose pQTL lead lies within 1 Mb of g's TSS (cis). Either side of the
coloc pair may be the GWAS set. Writes results/v102/coloc_calls_<universe>.parquet (studyLocusId, call_pqtl_coloc).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_02_coloc.py  (logged runtime 46 s, logs/v100/v102_02_coloc.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_02_coloc.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import OT, OTL, pds  # noqa: E402

OUT = D.REPO / "results" / "v102"
H4 = 0.8
METHOD = "COLOC_PIP_ECAVIAR"  # the only method label in OT 25.12 (Amendment 6a)


def main():
    files = sorted(glob.glob(str(OTL / "colocalisation/*.parquet")))
    expected = open(OTL / "colocalisation/.files").read().split()
    done = [f for f in files if Path(f + ".done").exists()]
    if len(done) != len(expected):
        raise RuntimeError(f"colocalisation download incomplete: {len(done)}/{len(expected)}")
    st = pds(OT / "study_25.12", ["studyId", "studyType", "projectId", "geneId"])
    ppp = st[(st.studyType == "pqtl") & (st.projectId == "UKB_PPP_EUR")].set_index("studyId")["geneId"].to_dict()
    pcs = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "chromosome", "position"], pc.field("studyId").isin(list(ppp)))
    genes = genes_pc().set_index("gene")
    pcs["gene"] = pcs.studyId.map(ppp)
    pcs = pcs[pcs.gene.isin(genes.index)]
    pcs = pcs[(pcs.chromosome.astype(str) == pcs.gene.map(genes.chrom).astype(str)) & ((pcs.position - pcs.gene.map(genes.tss)).abs() <= 1_000_000)]
    pq_gene = dict(zip(pcs.studyLocusId, pcs.gene))
    meta = {"ukbppp_cis_credible_sets": len(pq_gene), "h4_threshold": H4}
    # memory-light: stream one parquet file at a time, push the id filters into the scan (Amendment 6a run after a
    # low-memory kill of the all-rows version)
    loci = {u: pd.read_parquet(OUT / f"loci_{u}.parquet", columns=["studyLocusId", "candidates"]) for u in ("UKB", "FinnGen")}
    sl_all = set().union(*[set(L.studyLocusId) for L in loci.values()])
    pqset = list(pq_gene)
    parts = []
    for f in done:
        d = ds.dataset(f, format="parquet")
        base = (pc.field("colocalisationMethod") == METHOD) & (pc.field("h4") >= H4)
        for lcol, rcol in (("leftStudyLocusId", "rightStudyLocusId"), ("rightStudyLocusId", "leftStudyLocusId")):
            t = d.to_table(columns=[lcol, rcol], filter=base & pc.field(rcol).isin(pqset)).to_pandas()
            t = t[t[lcol].isin(sl_all)]
            parts.append(t.rename(columns={lcol: "sl", rcol: "pq"}))
    m_all = pd.concat(parts, ignore_index=True).drop_duplicates()
    m_all["gene"] = m_all.pq.map(pq_gene)
    for u, L in loci.items():
        cand = dict(zip(L.studyLocusId, L.candidates))
        m = m_all[m_all.sl.isin(set(L.studyLocusId))]
        m = m[np.array([g in set(cand[s_]) for s_, g in zip(m.sl, m.gene)], dtype=bool)] if len(m) else m
        calls = m.groupby("sl")["gene"].agg(lambda x: sorted(set(x))).reset_index().rename(columns={"sl": "studyLocusId", "gene": "call_pqtl_coloc"}) \
            if len(m) else pd.DataFrame({"studyLocusId": [], "call_pqtl_coloc": []})
        calls.to_parquet(OUT / f"coloc_calls_{u}.parquet", index=False)
        lc = L[["studyLocusId"]].merge(calls, on="studyLocusId", how="left")
        nlab = lc.call_pqtl_coloc.apply(lambda x: len(x) if isinstance(x, (list, np.ndarray)) else 0)
        meta[u] = {"gwas_ukbppp_coloc_pairs_h4_ge_0.8": int(len(m_all[m_all.sl.isin(set(L.studyLocusId))])),
                   "credible_sets_with_call": int(len(calls)), "credible_sets_single_call": int((calls.call_pqtl_coloc.str.len() == 1).sum()),
                   "loci_with_call": int((nlab > 0).sum()), "loci_single_call": int((nlab == 1).sum()),
                   "note": "a credible set can be the lead of several loci (one per EFO trait); Amendment 7 D5"}
        print(u, meta[u], flush=True)
    json.dump(meta, open(OUT / "coloc_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
