"""v101_02 — COUNTS ONLY for the discordant-locus test (PoPS-type pick vs nearest gene; docs/research/R3 route 1).
No label is compared with either pick. A locus is discordant when the set of top-PoPS genes and the set of nearest genes
are disjoint (ties kept as sets). Per label source on disk: loci, discordant loci, gene components among discordant loci
(union-find over positive genes, code/lib/splits.gene_components), and the decidability ratio for a 15 pp and a 10 pp
paired top-1 difference using the R3 paired-binomial approximation var(d) = p_m + p_n - d^2 with ASSUMED accuracies
(15 pp: 0.42 vs 0.27; 10 pp: 0.40 vs 0.30; these are assumptions taken from R3, not data), half-width = 1.96 sqrt(var/n),
with n = discordant loci (independent loci) and, conservatively, n = gene components.
Label sources: ENCODE-rE2G UKB credible sets (independent coding-signal labels; PoPS = file column POPS.Score, nearest =
smallest GeneBodyDistanceToBestSNP), FinnGen CRISPRi (PoPS_Score = gene-level FLAMES pan-trait mean, not trait-specific;
nearest = largest distance_score), FLAMES training loci (ExWAS-implicated labels; PoPS_Score; nearest = smallest
weighted_distance). Writes results/v101_counts/discordant_counts.json
"""
# Reproduction (see reproduce/manifest.yaml):
#   Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
#   Result: results/v101_counts/ (F11); amendments named in its code: Amendment 4, Amendment 17, Amendment 21, Amendment 5.
#   Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected.
#   Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
#   Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
#   Run: V100_CRISPRI_FIX=1 .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v101_02_discordant_counts.py  (logged runtime 1 s, logs/A18/v101_02_discordant_counts.log)
#   Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v101_02_discordant_counts.py  (logged runtime 1 s, logs/A18/v101_02_discordant_counts.log)
#   Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
#   the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
#   Former path: scripts/10_corrected/v101_02_discordant_counts.py
# End of reproduction notes.
# 
# 
# 
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
from lib.splits import gene_components  # noqa: E402

OUT = D.OUT if D.CRISPRI_FIX else D.REPO / "results" / "v101_counts"
ASSUMED = {"15pp": (0.42, 0.27), "10pp": (0.40, 0.30)}


def top_sets(fr, col, largest=True):
    s = fr[col].astype(float)
    if not largest:
        s = -s
    m = s.groupby(fr["locus"]).transform("max")
    top = fr[(s == m) & s.notna()]
    return top.groupby("locus")["gene"].agg(set)


def count(fr, pops_col, near_col, near_largest, label):
    fr = fr[fr.locus.isin(set(fr.loc[fr.y == 1, "locus"]))]
    loci_with_pops = fr.groupby("locus")[pops_col].apply(lambda x: x.notna().any())
    P = top_sets(fr, pops_col); N = top_sets(fr, near_col, near_largest)
    loci = sorted(set(P.index) & set(N.index))
    disc = [l for l in loci if not (P[l] & N[l])]
    fd = fr[fr.locus.isin(disc)]
    _, lc = gene_components(fd) if len(fd) else ({}, {})
    ncomp = len(set(lc.values()))
    out = {"label_source": label, "n_loci": int(fr.locus.nunique()), "n_loci_with_pops": int(loci_with_pops.sum()),
           "n_loci_compared": len(loci), "n_discordant": len(disc), "share_discordant": round(len(disc) / max(len(loci), 1), 4),
           "n_gene_components_discordant": ncomp, "n_positive_genes_discordant": int(fd.loc[fd.y == 1, "gene"].nunique()),
           "decidability": {}}
    for k, (pm, pn) in ASSUMED.items():
        d = pm - pn; var = pm + pn - d * d
        for lab, n in (("by_loci", len(disc)), ("by_components", ncomp)):
            hw = 1.96 * math.sqrt(var / n) if n else float("inf")
            out["decidability"][f"{k}_{lab}"] = {"half_width_pp": round(100 * hw, 2), "ratio": round(d / hw, 2) if n else 0.0}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"definition": __doc__.strip().splitlines()[1:6], "assumed_accuracies": ASSUMED, "label_sources": []}
    # ENCODE-rE2G: raw PoPS (no imputation)
    e = pd.read_csv(D.E2G_FILE, sep="\t", low_memory=False)
    e["y"] = e.truth.astype(str).str.upper().eq("TRUE").astype(int)
    e["locus"] = e.CredibleSet; e["gene"] = e.TargetGene.astype(str)
    e["pops"] = pd.to_numeric(e["POPS.Score"], errors="coerce")
    e["near"] = -pd.to_numeric(e["GeneBodyDistanceToBestSNP"], errors="coerce")
    sz = e.groupby("locus").size(); e = e[e.locus.map(sz) >= 3]
    res["label_sources"].append(count(e, "pops", "near", True, "ENCODE-rE2G UKB (independent coding-signal labels)"))
    f, _ = D.load_finngen()
    s = pd.read_csv(D.FG_SCORED, sep="\t", usecols=["locus_id", "gene_name", "PoPS_Score"])
    f = f.drop(columns=["PoPS_Score"]).merge(s.rename(columns={"locus_id": "locus", "gene_name": "gene"}), on=["locus", "gene"], how="left")
    f["pops"] = pd.to_numeric(f.PoPS_Score, errors="coerce")
    res["label_sources"].append(count(f, "pops", "distance_score", True, "FinnGen CRISPRi (gene-level PoPS, not trait-specific)"))
    fl, _, _ = D.load_flames()
    raw = pd.read_csv(D.FLAMES_FILE, low_memory=False, usecols=["filename", "ensg", "type", "PoPS_Score", "weighted_distance"])
    raw = raw[raw.type == "protein_coding"].reset_index(drop=True)
    if not np.array_equal(raw.filename.astype(str).to_numpy(), fl.locus.to_numpy()):
        raise RuntimeError("FLAMES row misalignment")
    fl["pops"] = pd.to_numeric(raw.PoPS_Score, errors="coerce").to_numpy()
    fl["near"] = -pd.to_numeric(raw.weighted_distance, errors="coerce").to_numpy()
    fl = fl.drop_duplicates(["locus", "gene"])
    res["label_sources"].append(count(fl, "pops", "near", True, "FLAMES training loci (ExWAS-implicated labels)"))
    res["not_countable"] = {"OT gold standards / Genebass-at-GWAS (v100 b1)": "no trait-matched PoPS scores on disk (Weeks 2023 "
                            "released scores would need a download)", "drug launched-vs-failed (Ji design)": "outcome data not on disk"}
    json.dump(res, open(OUT / "discordant_counts.json", "w"), indent=1)
    for r in res["label_sources"]:
        print(r["label_source"], {k: r[k] for k in ("n_loci", "n_loci_with_pops", "n_discordant", "share_discordant", "n_gene_components_discordant")})
        print("   ", r["decidability"])


if __name__ == "__main__":
    main()
