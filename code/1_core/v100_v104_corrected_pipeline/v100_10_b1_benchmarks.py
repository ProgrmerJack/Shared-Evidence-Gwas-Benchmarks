"""v100_10 — Phase B1 benchmark assembly (labels + candidate genes) and the decidability counts.

Mode --counts (run BEFORE any B1 model; analysis notes Phase B decidability): builds the locus/candidate tables
for each label source and reports loci, positive labels, gene components, reuse density, traits, chromosomes, and
the expected half-width of the seed-mean LOLO - LOGO inflation projected from the FinnGen v100 noise.

Label sources (inputs are read only; provenance notes beside each copy in Data/):
  OT_GS_2019   Data/ot_gold_standards/gwas_gold_standards.191108.jsonl, highest_confidence High|Medium
  OT_GS_2023   Data/ot_gold_standards/otg_gs_230511.json, High|Medium
  OT_GS_union  both, deduplicated on (study, chromosome, GRCh38 position)
  Genebass     Data/genebass/ot_25_12_evidence_gene_burden (Open Targets 25.12 gene_burden evidence,
               projectId == Genebass; OT ingests Genebass gene-burden hits at p <= 6.7e-7) labelling genes at GWAS
               loci of the same EFO trait (OT 25.12 credible sets of GWAS studies mapped to that EFO).
Candidates: GENCODE v38 protein-coding genes with TSS within +-500 kb of the locus lead/sentinel (GRCh38).
A locus is kept if it has >= 2 candidates and >= 1 positive among them.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: V100_CRISPRI_FIX=1 .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_10_b1_benchmarks.py --counts  (logged runtime 17 s, logs/A18/v100_10_b1_counts.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v100_10_b1_benchmarks.py
End of reproduction notes.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from lib.splits import gene_components  # noqa: E402

WINDOW = 500_000
GTF = D.NEWBIO / "data/external/ensembl/gencode.v38.annotation.gtf.gz"
OTGS = D.REPO / "Data/ot_gold_standards"
BURDEN = D.REPO / "Data/genebass/ot_25_12_evidence_gene_burden"
OT = D.NEWBIO / "data/external/ot_25_12_l2g_prediction"
B1 = D.OUT / "b1"


def genes_pc():
    rows = []
    with gzip.open(GTF, "rt") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            p = line.split("\t", 8)
            if p[2] != "gene" or 'gene_type "protein_coding"' not in p[8]:
                continue
            gid = re.search(r'gene_id "([^".]+)', p[8]).group(1)
            name = re.search(r'gene_name "([^"]+)"', p[8]).group(1)
            ch = p[0].replace("chr", "")
            if ch not in [str(i) for i in range(1, 23)] + ["X"]:
                continue
            s, e = int(p[3]), int(p[4])
            rows.append((gid, name, ch, s, e, p[6], s if p[6] == "+" else e))
    return pd.DataFrame(rows, columns=["gene", "symbol", "chrom", "start", "end", "strand", "tss"]).drop_duplicates("gene")


def candidates(loci: pd.DataFrame, genes: pd.DataFrame) -> pd.DataFrame:
    """loci: locus, chrom, pos, trait, positives(set). Returns one row per (locus, candidate gene) with y."""
    out = []
    by_chr = {c: g.sort_values("tss") for c, g in genes.groupby("chrom")}
    for r in loci.itertuples(index=False):
        g = by_chr.get(str(r.chrom))
        if g is None:
            continue
        t = g["tss"].to_numpy()
        lo, hi = np.searchsorted(t, r.pos - WINDOW), np.searchsorted(t, r.pos + WINDOW, side="right")
        sub = g.iloc[lo:hi]
        if len(sub) < 2:
            continue
        y = sub["gene"].isin(r.positives).astype(int).to_numpy()
        if y.sum() == 0:
            continue
        out.append(pd.DataFrame({"locus": r.locus, "gene": sub["gene"].to_numpy(), "y": y, "chrom": str(r.chrom),
                                 "trait": r.trait, "lead_pos": r.pos, "tss": sub["tss"].to_numpy(),
                                 "gstart": sub["start"].to_numpy(), "gend": sub["end"].to_numpy()}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def ot_gs(path, label):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    rows, n_nopos, n_conf = [], 0, 0
    for r in recs:
        if r["gold_standard_info"].get("highest_confidence") not in ("High", "Medium"):
            continue
        n_conf += 1
        loc = r["sentinel_variant"].get("locus_GRCh38") or {}
        if not loc.get("chromosome") or not loc.get("position"):
            n_nopos += 1
            continue
        ai = r.get("association_info", {})
        study = ai.get("otg_id") or ai.get("gwas_catalog_id") or "NA"
        trait = (r.get("trait_info", {}).get("ontology") or ["NA"])[0]
        rows.append((study, str(loc["chromosome"]), int(loc["position"]), trait, r["gold_standard_info"]["gene_id"]))
    df = pd.DataFrame(rows, columns=["study", "chrom", "pos", "trait", "gene"])
    loci = df.groupby(["study", "chrom", "pos"]).agg(trait=("trait", "first"), positives=("gene", lambda x: set(x))).reset_index()
    loci["locus"] = loci["study"] + ":" + loci["chrom"] + ":" + loci["pos"].astype(str)
    return loci, {"label_source": label, "records_high_medium": n_conf, "records_without_GRCh38": n_nopos,
                  "gold_standard_loci_before_candidates": int(len(loci))}


def genebass_loci():
    bt = pd.concat([pd.read_parquet(f, columns=["targetId", "diseaseId", "projectId"]) for f in sorted(glob.glob(str(BURDEN / "*.parquet")))])
    gb = bt[bt.projectId == "Genebass"].drop_duplicates(["targetId", "diseaseId"])
    efo_genes = gb.groupby("diseaseId")["targetId"].agg(set).to_dict()
    st = pd.concat([pd.read_parquet(f, columns=["studyId", "studyType", "diseaseIds"]) for f in sorted(glob.glob(str(OT / "study_25.12/*.parquet")))])
    st = st[st.studyType == "gwas"].explode("diseaseIds")
    st = st[st.diseaseIds.isin(efo_genes)]
    cs = pd.concat([pd.read_parquet(f, columns=["studyId", "chromosome", "position", "pValueMantissa", "pValueExponent", "studyType"])
                    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet")))])
    cs = cs[(cs.studyType == "gwas") & cs.studyId.isin(set(st.studyId))].copy()
    cs["log10p"] = np.log10(cs.pValueMantissa.astype(float).clip(lower=1e-300)) + cs.pValueExponent
    cs = cs[cs.log10p <= np.log10(5e-8)]
    m = cs.merge(st[["studyId", "diseaseIds"]], on="studyId")
    rows = []
    for (efo, ch), g in m.groupby(["diseaseIds", "chromosome"]):  # per trait: greedy clumping of leads at +-500 kb
        g = g.sort_values("log10p")
        kept = []
        for pos in g.position.to_numpy():
            if all(abs(pos - k) > WINDOW for k in kept):
                kept.append(int(pos))
        rows += [(efo, str(ch), p) for p in kept]
    loci = pd.DataFrame(rows, columns=["trait", "chrom", "pos"])
    loci["positives"] = loci.trait.map(efo_genes)
    loci["locus"] = loci["trait"] + ":" + loci["chrom"] + ":" + loci["pos"].astype(str)
    return loci, {"label_source": "Genebass gene-burden (OT 25.12 evidence, projectId Genebass)", "genebass_gene_trait_pairs": int(len(gb)),
                  "genebass_EFO_traits": int(len(efo_genes)), "gwas_studies_mapped_to_those_EFOs": int(st.studyId.nunique()),
                  "genome_wide_significant_credible_sets": int(len(cs)), "clumped_trait_loci_before_candidates": int(len(loci))}


def describe(fr: pd.DataFrame) -> dict:
    _, lc = gene_components(fr)
    comp = pd.Series(lc).value_counts()
    pos = fr[fr.y == 1]
    rd = D.reuse_density(fr)
    return {"n_loci": int(fr.locus.nunique()), "n_candidate_rows": int(len(fr)), "candidates_per_locus_median": float(fr.groupby("locus").size().median()),
            "n_positive_labels": int(len(pos)), "n_positive_genes": int(pos.gene.nunique()),
            "loci_with_ge2_positives": int((pos.groupby("locus").gene.nunique() >= 2).sum()),
            "n_gene_components": int(len(comp)), "largest_component_loci": int(comp.max()),
            "unique_gene_loci": int((comp == 1).sum()), "n_traits": int(fr.trait.nunique()), "n_chromosomes": int(fr.chrom.nunique()),
            **{k: round(v, 2) for k, v in rd.items()}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--counts", action="store_true"); a = ap.parse_args()
    B1.mkdir(parents=True, exist_ok=True)
    genes = genes_pc()
    fg = json.load(open(D.OUT / "stats_finngen__L2G_int.json")); e2 = json.load(open(D.OUT / "stats_e2g__XGB22.json"))
    ref = {}
    for lab, s in (("FinnGen", fg), ("E2G", e2)):
        c = s["differences"]["LOLO_minus_LOGO"]["ci95_pp"]
        ref[lab] = {"half_width_pp": (c[1] - c[0]) / 2, "n_loci": s["n_loci"], "n_components": s["n_components"],
                    "inflation_pp": s["differences"]["LOLO_minus_LOGO"]["est_pp"]}
    out = {"window_bp": WINDOW, "gene_set": "GENCODE v38 protein_coding, chr1-22,X", "needed_effect_pp": 5.0,
           "reference_noise": ref, "benchmarks": {}}
    srcs = {"OT_GS_2019": lambda: ot_gs(OTGS / "gwas_gold_standards.191108.jsonl", "OT 2019 (191108) High/Medium"),
            "OT_GS_2023": lambda: ot_gs(OTGS / "otg_gs_230511.json", "OT 2023 (230511) High/Medium")}
    built = {}
    for name, fn in srcs.items():
        loci, meta = fn(); built[name] = loci
        fr = candidates(loci, genes)
        out["benchmarks"][name] = {**meta, **describe(fr)}
        fr.to_csv(B1 / f"{name}_candidates.tsv.gz", sep="\t", index=False)
    u = pd.concat([built["OT_GS_2019"], built["OT_GS_2023"]])
    u = u.groupby(["chrom", "pos", "study"]).agg(trait=("trait", "first"), positives=("positives", lambda x: set().union(*x)),
                                                 locus=("locus", "first")).reset_index()
    fr = candidates(u, genes)
    out["benchmarks"]["OT_GS_union"] = {"label_source": "OT 2019 + 2023 High/Medium, dedup on (study, chrom, pos)",
                                        "gold_standard_loci_before_candidates": int(len(u)), **describe(fr)}
    fr.to_csv(B1 / "OT_GS_union_candidates.tsv.gz", sep="\t", index=False)
    loci, meta = genebass_loci()
    fr = candidates(loci, genes)
    out["benchmarks"]["Genebass"] = {**meta, **describe(fr)}
    fr.to_csv(B1 / "Genebass_candidates.tsv.gz", sep="\t", index=False)
    # projection of the seed-mean LOLO-LOGO half-width from the FinnGen noise, scaled by size
    for name, b in out["benchmarks"].items():
        proj = {}
        for lab, r in ref.items():
            hl = r["half_width_pp"] * np.sqrt(r["n_loci"] / b["n_loci"])
            hc = r["half_width_pp"] * np.sqrt(r["n_components"] / b["n_gene_components"])
            proj[lab] = {"half_width_scaled_by_loci_pp": round(hl, 2), "ratio_by_loci": round(5 / hl, 2),
                         "half_width_scaled_by_components_pp": round(hc, 2), "ratio_by_components": round(5 / hc, 2)}
        b["projection"] = proj
    json.dump(out, open(B1 / "b1_decidability_counts.json", "w"), indent=1, default=str)
    for n, b in out["benchmarks"].items():
        p = b["projection"]["FinnGen"]
        print(f"{n}: loci {b['n_loci']}, positives {b['n_positive_labels']} ({b['n_positive_genes']} genes), components {b['n_gene_components']}, "
              f"reuse {b['pct_positive_genes_reused_ge2']}%, traits {b['n_traits']} | FinnGen-noise half-width {p['half_width_scaled_by_loci_pp']} pp "
              f"(ratio {p['ratio_by_loci']}) by loci; {p['half_width_scaled_by_components_pp']} (ratio {p['ratio_by_components']}) by components")


if __name__ == "__main__":
    main()
