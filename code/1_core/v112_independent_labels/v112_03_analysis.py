"""v112_03 — Amendment 19 analysis: L2G and cS2G vs nearest gene body on labels not built from L2G/cS2G features, over all
de-duplicated SuSiE GWAS loci (v112_00/01). Rows: single-call loci where nearest TSS, gene body, L2G and cS2G all have a pick
and the called gene is outside the L2G exclusion set (3,227 genes of v102/v107 + every positive gene of the 25.12 L2G gold
standard, train and test files). Fractional ties. Gene-cluster bootstrap (2,000, seed 20261231; clusters over called gene and
all picks). --counts-only prints rows, clusters and effective clusters without computing any correctness.
Writes results/v112/counts.json or results/v112/analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v112/ (F5, F6); amendments named in its code: Amendment 19, Amendment 21, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v112_independent_labels/v112_03_analysis.py --counts-only  (logged runtime 63 s, logs/A21/v112_03_counts.log)
  Run: .venv/bin/python code/1_core/v112_independent_labels/v112_03_analysis.py  (logged runtime 71 s, logs/A21/v112_03.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/14_v112/v112_03_analysis.py
End of reproduction notes.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "1_core/v112_independent_labels")]
import v102_lib as V  # noqa: E402
from v101_01_coverage import OTL, mismapped_burden, pds  # noqa: E402
from v102_01e_freeze import is_blood  # noqa: E402
from v107_01_matched import contam_set  # noqa: E402
from v112_01_build import read_sets  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v112"
R = {"TSS": "nearest1", "body": "nearest_body", "L2G": "l2g_top", "cS2G": "cs2g_top"}
CON = [("L2G", "body"), ("cS2G", "body"), ("L2G", "TSS"), ("cS2G", "TSS"), ("body", "TSS"), ("L2G", "cS2G")]
UMBRELLA = {"EFO_0010118", "EFO_0007010", "EFO_0005674", "EFO_0004503", "EFO_0004302", "EFO_0004732", "EFO_0005106", "EFO_0008002", "EFO_0010351"}
SEED, NB, MARGIN = 20261231, 2000, 2.0


def gold():
    r = [json.loads(x) for p in sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_gold_standard_input/*.json"))) for x in open(p) if x.strip()]
    tr = pd.concat([pd.read_parquet(REPO / f"Data/ot_l2g_model_25_12/{x}.parquet", columns=["studyLocusId", "geneId", "goldStandardSet"]) for x in ("train", "test")])
    g = {x["geneId"] for x in r if x["goldStandardSet"] == "positive"} | set(tr[tr.goldStandardSet == 1].geneId)
    return g, {x["studyLocusId"] for x in r} | set(tr.studyLocusId)


def rows(K, srcs, excl):
    out = []
    ok = np.all([K[c].str.len() > 0 for c in R.values()], axis=0)
    for s in srcs:
        m = ok & (K[f"call_{s}"].str.len() == 1).to_numpy(); x = K[m].copy()
        x["gene"] = [c[0] for c in x[f"call_{s}"]]; x["source"] = s
        out.append(x[~x.gene.isin(excl)])
    x = pd.concat(out, ignore_index=True)
    x["genes"] = [sorted({g}.union(*p)) for g, p in zip(x.gene, zip(*[x[c] for c in R.values()]))]
    return x


def size(x):
    c = pd.Series(V.gene_clusters(x.genes.tolist())).value_counts().to_numpy(float) if len(x) else np.zeros(1)
    return {"rows": int(len(x)), "loci": int(len(x[["efo", "studyLocusId"]].drop_duplicates())), "called_genes": int(x.gene.nunique()), "traits": int(x.efo.nunique()),
            "clusters": int(len(c)) if len(x) else 0, "effective_clusters": round(float(c.sum() ** 2 / (c ** 2).sum()), 1) if len(x) else 0, "largest_cluster_rows": int(c.max())}


def word(ci):
    if -MARGIN < ci[0] and ci[1] < MARGIN:
        return "no material gain"
    return "real gain" if ci[0] > 0 else "undecided"


def analyse(x):
    e = size(x)
    Y = np.column_stack([[(1 / len(p)) if g in p else 0.0 for g, p in zip(x.gene, x[c])] for c in R.values()])
    cl = V.gene_clusters(x.genes.tolist()); B = np.array([(w[:, None] * Y).sum(0) / w.sum() for w in V.boot_multiplicities(cl, NB, SEED)])
    e["top1"] = {k: round(float(v), 4) for k, v in zip(R, Y.mean(0))}
    cm = pd.DataFrame(Y).groupby(cl).mean().to_numpy(); e["cluster_balanced"] = {}
    k = list(R)
    for a, b in CON:
        i, j = k.index(a), k.index(b); d = B[:, i] - B[:, j]; ci = [100 * float(np.percentile(d, q)) for q in (2.5, 97.5)]
        e[f"{a}-{b}"] = {"diff_pp": round(100 * float((Y[:, i] - Y[:, j]).mean()), 2), "ci95_pp": [round(c, 2) for c in ci]}
        if b == "body":
            e[f"{a}-{b}"]["word"] = word(ci)
            q = cm[:, i] - cm[:, j]; h = 196 * q.std(ddof=1) / np.sqrt(len(q))
            e["cluster_balanced"][f"{a}-{b}"] = {"diff_pp": round(100 * float(q.mean()), 2), "ci95_pp": [round(100 * float(q.mean()) - h, 2), round(100 * float(q.mean()) + h, 2)]}
    return e


def main():
    co = "--counts-only" in sys.argv
    K = pd.read_parquet(OUT / "loci.parquet"); K = K[K.labelled].reset_index(drop=True)
    for c in list(R.values()) + [c for c in K if c.startswith("call_")]:
        K[c] = K[c].map(list)
    gate = json.load(open(OUT / "mouse_gate.json")); mc = pd.read_parquet(OUT / "mouse_calls.parquet")
    K = K.merge(mc, on=["efo", "studyLocusId"], how="left", validate="one_to_one")
    ms = [s for s in ("mouse_mp", "mouse_impc") if gate[s]["passes_gate"]]
    for s in ("mouse_mp", "mouse_impc", "mouse_mp_sys"):
        K[f"call_{s}"] = K[f"call_{s}"].map(lambda v: list(v) if v is not None else [])
    g, tl = gold(); base = contam_set(); excl = base | g
    prim = ["burden", "crispri"]  # mouse labels are secondary: the systematic-allele subset failed the gate (Amendment 19)
    P = rows(K, prim, excl)
    old = pd.concat([pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["efo", "studyLocusId"]) for u in ("UKB", "FinnGen")]).drop_duplicates()
    P = P.merge(old.assign(in_v102=True), on=["efo", "studyLocusId"], how="left"); P["in_v102"] = P.in_v102.eq(True)
    tv = set(read_sets(tl).variantId); cv = pd.read_parquet(OUT / "cs_variants.parquet", columns=["studyLocusId", "variantId"])
    hit = set(cv[cv.variantId.isin(tv)].studyLocusId)
    b = pds(REPO / "Data/genebass/ot_25_12_evidence_gene_burden", ["targetId", "diseaseId", "statisticalMethod", "diseaseFromSource", "pValueMantissa", "pValueExponent"])
    b = b[~b.statisticalMethod.isin(["synonymous", "syn"]) & ~mismapped_burden(b) & (np.log10(b.pValueMantissa.clip(lower=1e-300)) + b.pValueExponent <= np.log10(6.7e-7))]
    bs = b.groupby("diseaseId").targetId.agg(set).to_dict(); K["call_burden_uniform"] = [sorted(bs.get(e, set()) & set(c)) for e, c in zip(K.efo, K.candidates)]
    trg = set(pd.concat([pd.read_parquet(REPO / f"Data/ot_l2g_model_25_12/{x}.parquet", columns=["geneId"]) for x in ("train", "test")]).geneId)
    nt = ~P.gene.isin(trg)  # post hoc (Note 19c): training rows of either label, not only positives
    nm = pds(OTL / "disease", ["id", "name"]).set_index("id").name; bl = P.efo.map(lambda e: is_blood(str(nm.get(e, ""))))  # Amendment 21
    f = size if co else analyse
    sets = {"PRIMARY": P, **{f"source:{s}": P[P.source == s] for s in prim}, "secondary:burden + CRISPRi + mouse": rows(K, prim + ms, excl),
            **{f"source:{s}": rows(K, [s], excl) for s in ms},
            "subset:UKB+FinnGen leads": P[P.universe != "other"], "subset:other-cohort leads": P[P.universe == "other"],
            "subset:loci not in v102": P[~P.in_v102], "sens:no credible-set variant shared with L2G gold-standard loci": P[~P.studyLocusId.isin(hit)],
            "sens:uniform burden P <= 6.7e-7": rows(K, ["burden_uniform"] + prim[1:], excl), "sens:Genebass burden only": rows(K, ["burden_genebass"] + prim[1:], excl),
            "sens:umbrella traits removed": P[~P.efo.isin(UMBRELLA)], "sens:plus held-out CRISPR": rows(K, prim + ["crispri_ho"], excl),
            "posthoc:called gene in no L2G training row": P[nt], "posthoc:same, and no variant shared": P[nt & ~P.studyLocusId.isin(hit)],
            "posthoc:burden, called gene in no L2G training row": P[nt & (P.source == "burden")],
            "sens:CRISPRi at blood-cell traits only (with burden)": P[(P.source == "burden") | bl], "sens:CRISPRi alone, blood-cell traits": P[(P.source == "crispri") & bl],
            "separate:mouse_mp_sys": rows(K, ["mouse_mp_sys"], excl), "separate:crispri_ho": rows(K, ["crispri_ho"], excl), "separate:coding_ind": rows(K, ["coding_ind"], excl)}
    res = {"primary_sources": prim, "excluded_genes": len(excl), "added_to_v107_exclusions": len(g - base),
           "rows_dropped_by_exclusion": int(len(rows(K, prim, set())) - len(P)), "sets": {k: f(x.reset_index(drop=True)) for k, x in sets.items()}}
    if not co:
        p = res["sets"]["PRIMARY"]; res["decision"] = {m: p[f"{m}-body"]["word"] for m in ("L2G", "cS2G")}
    json.dump(res, open(OUT / ("counts.json" if co else "analysis.json"), "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
