"""v100_11 — COUNTS ONLY for the draft pooled B1' test (docs/B1prime_registration_DRAFT.md). No model is trained.
Pools the v100_10 candidate tables (OT_GS_2019, OT_GS_2023, Genebass) and deduplicates loci that share the same lead
variant: one locus per distinct GRCh38 (chromosome, position) across studies, traits and label sources; positives = union;
trait = most frequent trait among the merged records (ties: lexicographically first). Reports counts with and without
deduplication and the decidability ratio from the FinnGen and E2G v100 noise. Writes results/v100_corrected/b1/b1prime_counts.json
"""
# Reproduction (see reproduce/manifest.yaml):
#   Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
#   Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
#   Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
#   Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards.
#   Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
#   Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_11_b1prime_counts.py  (logged runtime 4 s, logs/A18/v100_11_b1prime_counts.log)
#   Run: V100_CRISPRI_FIX=1 .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_11_b1prime_counts.py  (logged runtime 4 s, logs/A18/v100_11_b1prime_counts.log)
#   Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
#   the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
#   Former path: scripts/10_corrected/v100_11_b1prime_counts.py
# End of reproduction notes.
# 
# 
# 
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from v100_10_b1_benchmarks import describe  # noqa: E402

B1 = D.OUT / "b1"


def signal_merge(raw, window):
    """Merge distinct-variant loci whose leads lie within `window` bp on a chromosome AND share >= 1 positive gene
    (single linkage): the same association signal reported with different lead variants across studies."""
    loc = raw[raw.y == 1].groupby("vkey").agg(chrom=("chrom", "first"), pos=("lead_pos", "first"), genes=("gene", lambda x: set(x)))
    parent = {k: k for k in loc.index}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for _, g in loc.groupby("chrom"):
        g = g.sort_values("pos"); K = g.index.tolist(); P = g.pos.to_numpy(); G = g.genes.tolist()
        for i in range(len(g)):
            j = i + 1
            while j < len(g) and P[j] - P[i] <= window:
                if G[i] & G[j]:
                    parent[find(K[j])] = find(K[i])
                j += 1
    m = {k: find(k) for k in loc.index}
    d = raw.copy(); d["locus"] = d["vkey"].map(m); d["trait"] = d["trait"].fillna("NA")
    tr = d.drop_duplicates(["vkey", "trait"]).groupby("locus")["trait"].agg(
        lambda x: sorted(x.value_counts()[x.value_counts() == x.value_counts().max()].index)[0])
    dd = d.groupby(["locus", "gene"], as_index=False).agg(y=("y", "max"), chrom=("chrom", "first"))
    dd["trait"] = dd["locus"].map(tr)
    return dd


def main():
    parts = []
    for name in ("OT_GS_2019", "OT_GS_2023", "Genebass"):
        f = pd.read_csv(B1 / f"{name}_candidates.tsv.gz", sep="\t", dtype={"chrom": str})
        f["source"] = "OT_GS" if name.startswith("OT") else "Genebass"
        parts.append(f)
    raw = pd.concat(parts, ignore_index=True)
    raw["src_locus"] = raw["source"] + "|" + raw["locus"]
    # without dedup: every (source, study/trait, variant) locus kept (OT 2019/2023 identical keys merged)
    nodup = raw.groupby(["src_locus", "gene"], as_index=False).agg(y=("y", "max"), chrom=("chrom", "first"), trait=("trait", "first"))
    nodup["locus"] = nodup["src_locus"]; nodup["trait"] = nodup["trait"].fillna("NA")
    # dedup on the lead variant
    raw["vkey"] = raw["chrom"] + ":" + raw["lead_pos"].astype(str)
    lt = raw.drop_duplicates(["src_locus"])[["vkey", "trait", "source"]].fillna({"trait": "NA"})
    trait_of = lt.groupby("vkey")["trait"].agg(lambda x: sorted(x.value_counts()[x.value_counts() == x.value_counts().max()].index)[0])
    srcs = lt.groupby("vkey")["source"].agg(lambda x: "+".join(sorted(set(x))))
    dd = raw.groupby(["vkey", "gene"], as_index=False).agg(y=("y", "max"), chrom=("chrom", "first"), lead_pos=("lead_pos", "first"))
    dd["locus"] = dd["vkey"]; dd["trait"] = dd["vkey"].map(trait_of); dd["source"] = dd["vkey"].map(srcs)
    out = {"definition": __doc__.strip().splitlines()[1:4]}
    out["without_variant_dedup"] = describe(nodup)
    out["with_variant_dedup"] = describe(dd)
    out["with_variant_dedup"]["loci_by_label_source"] = dd.drop_duplicates("locus")["source"].value_counts().to_dict()
    for w in (10_000, 50_000):
        out[f"with_signal_merge_{w // 1000}kb"] = describe(signal_merge(raw, w))
    fg = json.load(open(D.OUT / "stats_finngen__L2G_int.json")); e2 = json.load(open(D.OUT / "stats_e2g__XGB22.json"))
    ref = {}
    for lab, s in (("FinnGen", fg), ("E2G", e2)):
        c = s["differences"]["LOLO_minus_LOGO"]["ci95_pp"]
        ref[lab] = {"half_width_pp": (c[1] - c[0]) / 2, "n_loci": s["n_loci"], "n_components": s["n_components"]}
    out["reference_noise"] = ref
    keys = ["without_variant_dedup", "with_variant_dedup", "with_signal_merge_10kb", "with_signal_merge_50kb"]
    for k in keys:
        b = out[k]; pr = {}
        for lab, r in ref.items():
            hl = r["half_width_pp"] * np.sqrt(r["n_loci"] / b["n_loci"]); hc = r["half_width_pp"] * np.sqrt(r["n_components"] / b["n_gene_components"])
            pr[lab] = {"half_width_by_loci_pp": round(hl, 2), "ratio_by_loci": round(5 / hl, 2),
                       "half_width_by_components_pp": round(hc, 2), "ratio_by_components": round(5 / hc, 2)}
        b["projection"] = pr
    json.dump(out, open(B1 / "b1prime_counts.json", "w"), indent=1)
    for k in keys:
        b = out[k]
        print(k, {x: b[x] for x in ("n_loci", "n_positive_labels", "n_positive_genes", "n_gene_components", "unique_gene_loci",
                                    "pct_positive_genes_reused_ge2", "n_traits")}, b["projection"])


if __name__ == "__main__":
    main()
