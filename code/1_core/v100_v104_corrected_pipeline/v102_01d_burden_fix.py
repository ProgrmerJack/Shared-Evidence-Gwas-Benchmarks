"""v102_01d — Amendment 20: recompute only the Genebass burden calls (call_burden) of results/v102/loci_<U>.parquet without
gene-trait pairs whose only support is the synonymous-variant mask (statisticalMethod == 'synonymous'). Same EFO, same
candidates, same single-call rule. The old definition is recomputed first and must reproduce the stored column exactly.
--write replaces the column (atomic rename) and writes the corrected pair list; without it only counts are printed.
Writes with --write: loci_<U>.parquet, burden_pairs_corrected.parquet (geneId, diseaseId), burden_fix_meta.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_01d_burden_fix.py --write  (logged runtime 2 s, logs/A20/v102_01d.log)
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_01d_burden_fix.py --after  (logged runtime 0 s, logs/A20/v102_01d_after.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_01d_burden_fix.py
End of reproduction notes.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v101_01_coverage import pds  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v102"
MASKS = {"pLoF", "missense|LC", "pLoF|missense|LC", "synonymous"}


def main():
    write = "--write" in sys.argv
    t = pds(REPO / "Data/genebass/ot_25_12_evidence_gene_burden", ["targetId", "diseaseId", "projectId", "statisticalMethod"])
    t = t[t.projectId == "Genebass"]
    if set(t.statisticalMethod) != MASKS:
        raise RuntimeError(f"unexpected Genebass masks {set(t.statisticalMethod)}")
    new = t[t.statisticalMethod != "synonymous"]; P = [x[["targetId", "diseaseId"]].drop_duplicates() for x in (t, new)]
    sets = [p.groupby("diseaseId").targetId.agg(set).to_dict() for p in P]
    meta = {"pairs_old": len(P[0]), "pairs_new": len(P[1]), "synonymous_rows": int((t.statisticalMethod == "synonymous").sum()), "write": write}
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(OUT / f"loci_{u}.parquet")
        co, cn = ([sorted(s.get(e, set()) & set(c)) for e, c in zip(L.efo, L.candidates)] for s in sets)
        if (cn if "--after" in sys.argv else co) != [sorted(x) for x in L.call_burden]:
            raise RuntimeError(f"{u}: stored call_burden is not reproduced by the expected definition")
        meta[u] = {"any_call_old": sum(map(bool, co)), "any_call_new": sum(map(bool, cn)), "single_call_old": sum(len(x) == 1 for x in co),
                   "single_call_new": sum(len(x) == 1 for x in cn), "loci_changed": sum(a != b for a, b in zip(co, cn)),
                   "single_lost": sum(len(a) == 1 and len(b) != 1 for a, b in zip(co, cn)), "single_gained": sum(len(a) != 1 and len(b) == 1 for a, b in zip(co, cn))}
        if write:
            L["call_burden"] = cn; tmp = OUT / f"loci_{u}.parquet.tmp"
            L.to_parquet(tmp, index=False); os.replace(tmp, OUT / f"loci_{u}.parquet")
    if write:
        P[1].rename(columns={"targetId": "geneId"}).sort_values(["diseaseId", "geneId"]).to_parquet(OUT / "burden_pairs_corrected.parquet", index=False)
        json.dump(meta, open(OUT / "burden_fix_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
