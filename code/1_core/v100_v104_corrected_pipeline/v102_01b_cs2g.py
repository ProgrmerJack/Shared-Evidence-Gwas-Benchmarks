"""v102_01b — cS2G picks with rsID/Affx-keyed cS2G rows placed through allsnps.txt.gz (Amendment 7, defect D1).
For every locus of loci_<U>.parquet: credible-set variants of its lead studyLocusId (OT 25.12), hg38 -> hg19 liftover,
gene score = sum over variants of PIP x cS2G score, top candidate gene(s). Computes the pre-fix positional-only rule too
and requires it to reproduce loci_<U>.cs2g_top exactly. Writes results/v102/cs2g_picks_<U>.parquet
(locus, studyLocusId, cs2g_top_old, cs2g_top) and cs2g_meta.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_01b_cs2g.py  (logged runtime 39 s, logs/v100/v102_01b_cs2g.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_01b_cs2g.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import OT, pds  # noqa: E402
from v102_01_build import cs2g_idpos, cs2g_table  # noqa: E402

OUT = D.REPO / "results" / "v102"


def picks(L, csv, lo, c2g, sym2g):
    out = []
    for sl, ch, cand in zip(L.studyLocusId, L.chrom.astype(str), L.candidates):
        Cs = set(cand); score = {}
        for v, p in csv.get(sl, []):
            r = lo.convert_coordinate(f"chr{ch}", int(v.split("_")[1]))
            if not r:
                continue
            for sym, s in c2g.get((ch, int(r[0][1])), []):
                g = sym2g.get(sym)
                if g in Cs:
                    score[g] = score.get(g, 0.0) + p * s
        out.append(sorted(g for g, s in score.items() if s == max(score.values()) and s > 0) if score else [])
    return out


def main():
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover" / "hg38ToHg19.over.chain.gz"))
    sym2g = genes_pc().drop_duplicates("symbol").set_index("symbol")["gene"].to_dict()
    meta = {}
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(OUT / f"loci_{u}.parquet", columns=["locus", "studyLocusId", "chrom", "candidates", "cs2g_top"])
        cs = pds(OT / "credible_set_25.12", ["studyLocusId", "locus"], pc.field("studyLocusId").isin(list(set(L.studyLocusId))))
        csv = {r.studyLocusId: [(x["variantId"], float(x["posteriorProbability"] or 0)) for x in (r.locus if r.locus is not None else [])]
               for r in cs.itertuples(index=False)}
        need19 = {}
        for sl, ch in zip(L.studyLocusId, L.chrom.astype(str)):
            for v, _ in csv.get(sl, []):
                r = lo.convert_coordinate(f"chr{ch}", int(v.split("_")[1]))
                if r:
                    need19.setdefault(ch, set()).add(int(r[0][1]))
        idpos = cs2g_idpos(need19)
        old = picks(L, csv, lo, cs2g_table(need19, None), sym2g)
        new = picks(L, csv, lo, cs2g_table(need19, idpos), sym2g)
        same_old = float(np.mean([sorted(a) == sorted(list(b)) for a, b in zip(old, L.cs2g_top)]))
        if same_old < 1.0:
            raise RuntimeError(f"{u}: positional-only rule reproduces loci cs2g_top at {same_old:.4f}, not 1.0")
        out = pd.DataFrame({"locus": L.locus, "studyLocusId": L.studyLocusId, "cs2g_top_old": old, "cs2g_top": new})
        out.to_parquet(OUT / f"cs2g_picks_{u}.parquet", index=False)
        meta[u] = {"rsid_affx_ids_placed": len(idpos), "old_rule_reproduced": same_old,
                   "loci_with_pick_old": int(sum(len(x) > 0 for x in old)), "loci_with_pick_new": int(sum(len(x) > 0 for x in new)),
                   "loci_pick_changed": int(sum(sorted(a) != sorted(b) for a, b in zip(old, new)))}
        print(u, meta[u], flush=True)
    json.dump(meta, open(OUT / "cs2g_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
