"""v124_01 - map the screened elements to the v112 GWAS loci with the rule of the existing CRISPRi labels (element, half-open, contains a credible-set variant; gene is a candidate of the locus).
COUNTS ONLY: no pick is compared with a label. Writes results/v124_crispr_labels/{map.parquet, counts.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v124_crispr_labels/ (F40); amendments named in its code: Amendment 31, Amendment 32.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v124_crispr_labels/v124_01_counts.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/21_v124/v124_01_counts.py
End of reproduction notes.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "1_core/v112_independent_labels")]
from v101_01_coverage import OT  # noqa: E402

OUT = REPO / "results/v124_crispr_labels"


def element_map(E, ids):
    """(studyLocusId, variantId, pip, e) for every credible-set variant inside element e (row of E)."""
    E = E.reset_index(drop=True); by = {}
    for c, g in E.groupby("chrom"):
        g = g.sort_values("start"); by[c] = (g.start.to_numpy(), g.end.to_numpy(), g.index.to_numpy(), int((g.end - g.start).max()))
    ids = pa.array(sorted(ids)); out = []
    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))):
        t = pq.read_table(f, columns=["studyLocusId", "locus"], filters=pc.field("studyLocusId").isin(ids))
        if not len(t):
            continue
        l = t["locus"].combine_chunks(); par = pc.list_parent_indices(l); s = pc.list_flatten(l); v = pc.struct_field(s, "variantId")
        d = pd.DataFrame({"sl": t["studyLocusId"].combine_chunks().take(par).to_pandas(), "v": v.to_pandas(), "pip": pc.fill_null(pc.struct_field(s, "posteriorProbability"), 0.0).to_pandas()})
        k = d.v.str.split("_", n=2, expand=True); d["c"], d["p"] = k[0], pd.to_numeric(k[1], errors="coerce")
        for c, g in d.dropna(subset=["p"]).groupby("c"):
            if c not in by:
                continue
            a, b, i, w = by[c]; p = g.p.to_numpy(np.int64); hi = np.searchsorted(a, p, side="left"); lo = np.searchsorted(a, p - w, side="left")  # start < p and start >= p - w
            for j in np.nonzero(hi > lo)[0]:
                for q in range(lo[j], hi[j]):
                    if p[j] <= b[q]:
                        r = g.iloc[j]; out.append((r.sl, r.v, r.pip, i[q]))
    return pd.DataFrame(out, columns=["studyLocusId", "variantId", "pip", "e"])


if __name__ == "__main__":
    K = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId"]); E = pd.read_parquet(OUT / "elements.parquet")
    U = E.drop_duplicates(["chrom", "start", "end"])[["chrom", "start", "end"]].reset_index(drop=True)
    M = element_map(U, set(K.studyLocusId)); M = M.merge(U, left_on="e", right_index=True).drop(columns="e"); M.to_parquet(OUT / "map.parquet", index=False)
    print(len(M), M.studyLocusId.nunique(), M[["chrom", "start", "end"]].drop_duplicates().shape)
