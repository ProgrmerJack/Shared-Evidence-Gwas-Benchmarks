"""v102_01c — Amendment 17: recompute only the K562 CRISPRi calls (call_crispri) of results/v102/loci_<U>.parquet with
positives = significant expression DECREASES (is_positive and effect_size < 0; 471 pairs, the published 'Regulated' set).
Everything else in v102_01_build is unchanged, including its element-overlap rule (start <= pos <= end). The old positive
definition is recomputed first and must reproduce the stored column exactly. --write replaces the column (atomic rename);
without it only counts are printed. Writes results/v102/crispri_fix_meta.json with --write.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_01c_crispri_fix.py --write  (logged runtime 45 s, logs/A17/v102_01c.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_01c_crispri_fix.py
End of reproduction notes.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import CRISPR, OT, pds  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v102"
PUBLISHED = REPO / "Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.training_K562.GRCh38.tsv.gz"


def key(chrom, s, e, g):
    return chrom + ":" + s.astype(str) + "-" + e.astype(str) + "|" + g.fillna("")


def by_chrom(c, sym2g):
    c = c.assign(gene=c.gene_symbol.map(sym2g), ch=c.enhancer_chrom.str.replace("chr", "", regex=False)).dropna(subset=["gene"])
    return {k: (g.enhancer_start.to_numpy(), g.enhancer_end.to_numpy(), g.gene.to_numpy()) for k, g in c.groupby("ch")}


def calls(L, pos, table):
    out = []
    for sl, ch, cand in zip(L.studyLocusId, L.chrom.astype(str), L.candidates):
        vp = pos.get(sl); t = table.get(ch)
        if vp is None or t is None or len(vp) == 0:
            out.append([]); continue
        s, e, g = t
        hit = {gg for a, b, gg in zip(s, e, g) if ((vp >= a) & (vp <= b)).any()}
        out.append(sorted(hit & set(cand)))
    return out


def main():
    write = "--write" in sys.argv
    sym2g = genes_pc().drop_duplicates("symbol").set_index("symbol")["gene"].to_dict()
    c = pd.read_csv(CRISPR, sep="\t")
    old = c[c.is_positive.astype(str).str.upper().eq("TRUE")]
    new = old[old.effect_size < 0]
    p = pd.read_csv(PUBLISHED, sep="\t", low_memory=False)
    p = p[p.Regulated.astype(str).str.upper().eq("TRUE")]
    same = set(key(new.enhancer_chrom, new.enhancer_start, new.enhancer_end, new.gene_ensembl_id)) == \
        set(key(p.chrom, p.chromStart, p.chromEnd, p.measuredGeneEnsemblId))
    if not same or len(new) != 471:
        raise RuntimeError("corrected positives do not equal the published Regulated set")
    meta = {"positives_old": int(len(old)), "positives_new": int(len(new)), "equals_published_regulated_set": same, "write": write}
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(OUT / f"loci_{u}.parquet")
        t = pds(OT / "credible_set_25.12", ["studyLocusId", "locus"], pc.field("studyLocusId").isin(list(set(L.studyLocusId))))
        pos = {s: np.array([int(x["variantId"].split("_")[1]) for x in l]) if l is not None else np.array([])
               for s, l in zip(t.studyLocusId, t.locus)}
        del t
        co, cn = calls(L, pos, by_chrom(old, sym2g)), calls(L, pos, by_chrom(new, sym2g))
        stored = [sorted(x) for x in L.call_crispri]
        ref = co if "--after" not in sys.argv else cn
        if ref != stored:
            raise RuntimeError(f"{u}: stored call_crispri is not reproduced by the expected definition")
        meta[u] = {"any_call_old": sum(len(x) > 0 for x in co), "any_call_new": sum(len(x) > 0 for x in cn),
                   "single_call_old": sum(len(x) == 1 for x in co), "single_call_new": sum(len(x) == 1 for x in cn),
                   "loci_changed": sum(a != b for a, b in zip(co, cn)),
                   "single_lost": sum(len(a) == 1 and len(b) != 1 for a, b in zip(co, cn)),
                   "single_gained": sum(len(a) != 1 and len(b) == 1 for a, b in zip(co, cn))}
        if write:
            L["call_crispri"] = cn
            tmp = OUT / f"loci_{u}.parquet.tmp"
            L.to_parquet(tmp, index=False); os.replace(tmp, OUT / f"loci_{u}.parquet")
    if write:
        json.dump(meta, open(OUT / "crispri_fix_meta.json", "w"), indent=1)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
