"""v108_02 — independent recomputation (separate code; no import of v108_01/v107_01/v102_lib) of the Amendment 15 headline
point estimates: P0b primary D for L2G (UKB), P1a stratum body-TSS gaps, P1b primary top-1 (UKB). Exact (4-dp) agreement
required, n exact. Writes results/v108/verify.json; exit 1 on failure.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v108/ (F2, F6, F13); amendments named in its code: Amendment 15.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v107.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v108_02_verify.py  (logged runtime 76 s, logs/A21/v108_02_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v108_02_verify.py
End of reproduction notes.
"""
import gzip
import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
from v102_04_A import contaminated_genes  # noqa: E402  (exclusion gene list as registered)
S = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]
IND = ["coding_ind", "burden", "crispri"]


def f(p, c):
    p = list(p)
    return (1 / len(p)) if c in p else 0.0


def main():
    A = json.load(open(REPO / "results/v108/analyses.json")); M = json.load(open(REPO / "results/v107/matched.json"))
    res, fails = {}, []
    L = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet")
    co = pd.read_parquet(REPO / "results/v102/coloc_calls_UKB.parquet")
    L = L.merge(co, on="studyLocusId", how="left")
    L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    L["cs2g"] = list(pd.read_parquet(REPO / "results/v102/cs2g_picks_UKB.parquet").cs2g_top)
    picks = (L.nearest1.str.len() > 0) & (L.nearest_body.str.len() > 0) & (L.l2g_top.str.len() > 0) & (L.cs2g.str.len() > 0)
    nlab = sum((L[f"call_{s}"].str.len() == 1).astype(int) for s in S)
    D = []
    for i in np.nonzero((picks & (nlab >= 2)).to_numpy())[0]:
        r = L.iloc[i]
        if len(r.call_pqtl_coloc) != 1 or not any(len(r[f"call_{s}"]) == 1 for s in IND):
            continue
        g = r.call_pqtl_coloc[0]
        dp = f(r.l2g_top, g) - f(r.nearest_body, g)
        di = np.mean([f(r.l2g_top, r[f"call_{s}"][0]) - f(r.nearest_body, r[f"call_{s}"][0]) for s in IND if len(r[f"call_{s}"]) == 1])
        D.append(dp - di)
    res["P0b_UKB_L2G_D"] = {"indep": round(100 * float(np.mean(D)), 2), "n_indep": len(D),
                           "pipeline": A["P0b"]["UKB"]["primary"]["L2G"]["D_pp"], "n_pipeline": A["P0b"]["UKB"]["primary"]["n"]}
    if len(D) != A["P0b"]["UKB"]["primary"]["n"] or abs(res["P0b_UKB_L2G_D"]["indep"] - res["P0b_UKB_L2G_D"]["pipeline"]) > 0.01:
        fails.append("P0b differs")
    # P1a: strata from own gene bodies (GENCODE GTF) and the E2 coding covariate
    gtf = Path(os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ensembl/gencode.v38.annotation.gtf.gz")
    body = {}
    with gzip.open(gtf, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            x = line.split("\t", 9)
            if x[2] == "gene" and 'gene_type "protein_coding"' in x[8]:
                body.setdefault(x[0][3:], []).append((int(x[3]), int(x[4])))
    byc = {c: np.array(v) for c, v in body.items()}
    cov = pd.read_parquet(REPO / "results/v104/e2_covariates_UKB.parquet", columns=["locus", "coding_in_cs"]).set_index("locus").coding_in_cs
    gs, _ = contaminated_genes()
    contam_n = M["l2g_excluded_genes"]
    import sqlite3
    from v101_01_coverage import CHEMBL, OTL, pds
    con = sqlite3.connect(f"file:{CHEMBL}?mode=ro", uri=True)
    acc = {r[0] for r in con.execute("""SELECT DISTINCT cs.accession FROM drug_indication di JOIN molecule_hierarchy mh ON mh.molregno=di.molregno
        JOIN drug_mechanism dm ON dm.molregno=mh.parent_molregno OR dm.molregno=di.molregno JOIN target_components tc ON tc.tid=dm.tid
        JOIN component_sequences cs ON cs.component_id=tc.component_id WHERE di.max_phase_for_ind=4""")}
    tg = pds(OTL / "target", ["id", "proteinIds"])
    contam = gs | {r.id for r in tg.itertuples(index=False) for p in (r.proteinIds if r.proteinIds is not None else []) if p["id"] in acc}
    assert len(contam) == contam_n
    st = {}
    for s in ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri"]:
        for i in np.nonzero(picks.to_numpy())[0]:
            r = L.iloc[i]; c = r[f"call_{s}"]
            if len(c) != 1 or c[0] in contam:
                continue
            ch = str(r.chrom); a = byc.get("" + ch if not ch.startswith("chr") else ch[3:])
            inside = a is not None and bool(((a[:, 0] <= r.pos) & (r.pos <= a[:, 1])).any())
            k = "coding_in_cs" if cov[r.locus] == 1 else ("intragenic_noncoding" if inside else "intergenic")
            st.setdefault(k, []).append(f(r.nearest_body, c[0]) - f(r.nearest1, c[0]))
    res["P1a"] = {k: {"n": len(v), "gap_indep": round(100 * float(np.mean(v)), 2), "gap_pipeline": A["P1a"]["strata"][k]["body_minus_TSS_pp"],
                      "n_pipeline": A["P1a"]["strata"][k]["n"]} for k, v in st.items()}
    for k, v in res["P1a"].items():
        if v["n"] != v["n_pipeline"] or abs(v["gap_indep"] - v["gap_pipeline"]) > 0.01:
            fails.append(f"P1a {k} differs")
    # P1b: held-out CRISPR labels recomputed with own interval overlap
    H = pd.read_csv(REPO / "Data/encode_re2g_crispr/EPCrisprBenchmark_combined_data.heldout_5_cell_types.GRCh38.tsv.gz", sep="\t", low_memory=False)
    H = H[H.Regulated.astype(str).str.upper() == "TRUE"]
    cs = ds.dataset(os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ot_25_12_l2g_prediction/credible_set_25.12").to_table(
        columns=["studyLocusId", "locus"], filter=ds.field("studyLocusId").isin(list(L.studyLocusId))).to_pandas()
    vpos = {r.studyLocusId: [v["variantId"] for v in (r.locus if r.locus is not None else [])] for r in cs.itertuples(index=False)}
    hb = {c: g for c, g in H.groupby(H.chrom.str[3:])}
    acc_ = {"TSS": [], "body": [], "L2G": [], "cS2G": []}
    for i in np.nonzero(picks.to_numpy())[0]:
        r = L.iloc[i]; g = hb.get(str(r.chrom))
        if g is None:
            continue
        ps = [int(v.split("_")[1]) for v in vpos.get(r.studyLocusId, []) if v.split("_")[0] == str(r.chrom) and v.split("_")[1].isdigit()]
        genes = {e for a_, b_, e in zip(g.chromStart, g.chromEnd, g.measuredGeneEnsemblId) if any(a_ < p_ <= b_ for p_ in ps)} & set(r.candidates)  # BED: 0-based half-open
        if len(genes) != 1:
            continue
        c = next(iter(genes))
        if c in contam:
            continue
        for nm, pk in (("TSS", r.nearest1), ("body", r.nearest_body), ("L2G", r.l2g_top), ("cS2G", r.cs2g)):
            acc_[nm].append(f(pk, c))
    pp = A["P1b"]["UKB"]["primary_with_L2G_exclusions"]
    res["P1b_UKB"] = {"n_indep": len(acc_["TSS"]), "n_pipeline": pp["n"], "top1_indep": {k: round(float(np.mean(v)), 4) for k, v in acc_.items()},
                      "top1_pipeline": pp["top1"]}
    if len(acc_["TSS"]) != pp["n"] or any(abs(res["P1b_UKB"]["top1_indep"][k] - pp["top1"][k]) > 1e-4 for k in acc_):
        fails.append("P1b differs")
    res["failures"] = fails; res["all_pass"] = not fails
    json.dump(res, open(REPO / "results/v108/verify.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
