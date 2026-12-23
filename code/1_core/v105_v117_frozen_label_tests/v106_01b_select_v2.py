"""v106_01b — P1 study choice per EFO, Amendment 11: candidates = UKB-cohort OT 25.12 GWAS studies of the EFO with a
GWAS Catalog harmonised file >= 200 MB; choose the largest nSamples among files <= 1.5 GB, else the largest-N candidate.
EFO ranking as v106_01 (labelled loci). Stops after cumulative chosen bytes exceed 100 GB. Writes results/v106/p1_selection_v2.tsv.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v106/ (F22, F24); amendments named in its code: Amendment 10, Amendment 13, Amendment 9, Amendment 11.
  Inputs from earlier results (paths written in this file or its imports): v102.
  Raw inputs named in this file or its imports: Data/ot_25_12/disease.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v106_01b_select_v2.py  (logged runtime 100 min, logs/v100/v106_01b_select_v2.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v106_01b_select_v2.py
End of reproduction notes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v106_01_select import OT, OUT, REPO, SRC, harmonised  # noqa: E402

MIN_B, PREF_MAX_B, CAP = 200e6, 1.5e9, 100e9


def main():
    L = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet")
    c = pd.read_parquet(REPO / "results/v102/coloc_calls_UKB.parquet")
    L = L.merge(c, on="studyLocusId", how="left")
    L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    L["lab"] = np.column_stack([(L[f"call_{s}"].str.len() == 1).to_numpy() for s in SRC]).any(1)
    rank = L.groupby("efo").agg(labelled=("lab", "sum"), loci=("locus", "size")).sort_values("labelled", ascending=False)
    rank = rank[rank.labelled > 0]
    st = ds.dataset(OT / "study_25.12").to_table(columns=["studyId", "studyType", "cohorts", "diseaseIds", "nSamples", "hasSumstats"]).to_pandas()
    st = st[(st.studyType == "gwas") & st.cohorts.apply(lambda x: x is not None and list(x) == ["UKB"]) & st.studyId.str.startswith("GCST")]
    st = st.explode("diseaseIds")
    vm = pd.read_csv(OUT / "p1_validation_map.tsv", sep="\t")
    val = set(vm.efo.dropna())
    rows, tot = [], 0.0
    for k, (efo, r) in enumerate(rank.iterrows(), 1):
        cand = st[(st.diseaseIds == efo) & (st.hasSumstats == True)].sort_values("nSamples", ascending=False).head(8)  # noqa: E712
        found = []
        for s in cand.itertuples(index=False):
            url, size = harmonised(s.studyId)
            if url and size and size >= MIN_B:
                found.append((s.studyId, int(s.nSamples), url, int(size)))
        small = [f for f in found if f[3] <= PREF_MAX_B]
        pick = (small or found or [None])[0]
        rows.append({"rank": k, "efo": efo, "labelled_loci": int(r.labelled), "validation": efo in val, "n_candidates_checked": int(len(cand)),
                     "n_genomewide": len(found), "studyId": pick[0] if pick else None, "nSamples": pick[1] if pick else None,
                     "url": pick[2] if pick else None, "bytes": pick[3] if pick else None})
        tot += pick[3] if pick else 0
        print(k, efo, pick[0] if pick else None, round((pick[3] if pick else 0) / 1e9, 2), round(tot / 1e9, 1), flush=True)
        if tot > CAP:
            break
    pd.DataFrame(rows).to_csv(OUT / "p1_selection_v2.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
