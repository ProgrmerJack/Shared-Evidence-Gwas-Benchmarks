"""v102_05 — C: PoPS top gene vs nearest gene at discordant loci, pooled across label sources (Amendment 6).
Label sources with PoPS on disk (genome-wide Weeks 2023 scores could not be downloaded; deviation): ENCODE-rE2G UKB
credible sets (Weeks PoPS, independent coding-signal labels), FLAMES training loci (ExWAS-implicated labels), FinnGen
CRISPRi (gene-level PoPS). Discordant = top-PoPS set and nearest set disjoint (as v101_02). Per locus
d = mean label of the PoPS top set - mean label of the nearest set. Primary: pooled mean of d over all discordant loci,
gene-cluster bootstrap (clusters = loci sharing a positive gene symbol, across sources; 2,000 resamples).
Decision: 'PoPS better' if CI > 0, 'nearest better' if CI < 0, else 'undecided'. Per-source estimates secondary.
Writes results/v102/C.json

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v100_crispri_fix.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: V100_CRISPRI_FIX=1 .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_05_C.py  (logged runtime 2 s, logs/A18/v102_05_C.log)
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_05_C.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_05_C.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402
import v102_lib as V  # noqa: E402

OUT = D.OUT if D.CRISPRI_FIX else D.REPO / "results" / "v102"  # Amendment 18 rerun goes to results/v100_crispri_fix
N_BOOT = 2000
SEED = 20261212


def disc_rows(fr, pops, near, label):
    fr = fr[fr.locus.isin(set(fr.loc[fr.y == 1, "locus"]))].copy()
    rows = []
    for l, g in fr.groupby("locus"):
        ps = g[pops].astype(float); ns = g[near].astype(float)
        if ps.notna().sum() == 0 or ns.notna().sum() == 0:
            continue
        P = g[ps == ps.max()]; N = g[ns == ns.max()]
        if set(P.sym) & set(N.sym):
            continue
        rows.append({"source": label, "locus": l, "y_pops": float(P.y.mean()), "y_near": float(N.y.mean()),
                     "genes": sorted(set(g.loc[g.y == 1, "sym"]))})
    return pd.DataFrame(rows)


def summ(df):
    d = (df.y_pops - df.y_near).to_numpy()
    cl = V.gene_clusters(df.genes.tolist())
    bs = [np.sum(m * d) / np.sum(m) for m in V.boot_multiplicities(cl, N_BOOT, SEED)]
    return {"n_discordant": int(len(d)), "n_clusters": int(len(np.unique(cl))), "pops_acc": round(float(df.y_pops.mean()), 4),
            "nearest_acc": round(float(df.y_near.mean()), 4), "diff_pp": round(100 * float(d.mean()), 2),
            "ci95_pp": [round(100 * float(np.percentile(bs, 2.5)), 2), round(100 * float(np.percentile(bs, 97.5)), 2)]}


def main():
    e = pd.read_csv(D.E2G_FILE, sep="\t", low_memory=False)
    e["y"] = e.truth.astype(str).str.upper().eq("TRUE").astype(int)
    e["locus"] = e.CredibleSet; e["sym"] = e.TargetGene.astype(str)
    e["pops"] = pd.to_numeric(e["POPS.Score"], errors="coerce")
    e["near"] = -pd.to_numeric(e["GeneBodyDistanceToBestSNP"], errors="coerce")
    e = e[e.locus.map(e.groupby("locus").size()) >= 3]
    f, _ = D.load_finngen()
    s = pd.read_csv(D.FG_SCORED, sep="\t", usecols=["locus_id", "gene_name", "PoPS_Score"])
    f = f.drop(columns=["PoPS_Score"]).merge(s.rename(columns={"locus_id": "locus", "gene_name": "gene"}), on=["locus", "gene"], how="left")
    f["pops"] = pd.to_numeric(f.PoPS_Score, errors="coerce"); f["sym"] = f.gene
    raw = pd.read_csv(D.FLAMES_FILE, low_memory=False, usecols=["filename", "symbol", "type", "TP", "PoPS_Score", "weighted_distance"])
    raw = raw[raw.type == "protein_coding"].copy()
    fl = pd.DataFrame({"locus": raw.filename.astype(str), "sym": raw.symbol.astype(str), "y": pd.to_numeric(raw.TP, errors="coerce").fillna(0).astype(int),
                       "pops": pd.to_numeric(raw.PoPS_Score, errors="coerce"), "near": -pd.to_numeric(raw.weighted_distance, errors="coerce")}).drop_duplicates(["locus", "sym"])
    parts = [disc_rows(e, "pops", "near", "ENCODE-rE2G (coding-signal)"), disc_rows(f, "pops", "distance_score", "FinnGen CRISPRi"),
             disc_rows(fl, "pops", "near", "FLAMES ExWAS")]
    allr = pd.concat(parts, ignore_index=True)
    res = {"n_boot": N_BOOT, "per_source": {p.source.iat[0]: summ(p) for p in parts if len(p)}, "POOLED": summ(allr)}
    pc_ = res["POOLED"]["ci95_pp"]
    res["POOLED"]["decision"] = "PoPS better" if pc_[0] > 0 else "nearest better" if pc_[1] < 0 else "undecided"
    json.dump(res, open(OUT / "C.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
