"""v122_05 — POST HOC (after the Amendment 29 outcome and the code review): loss from removing the GTEx strategy, split by which eQTL studies call the gene.
Uses the verified picks in rows.parquet. Writes results/v122_second_method/posthoc.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v122_second_method/ (F41); amendments named in its code: Amendment 29.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v122_second_method/v122_05_posthoc.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v122/v122_05_posthoc.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v122_02_matrix import T, credit  # noqa: E402
from v122_lib import FAMILIES, OUT, REPO  # noqa: E402


def main():
    R = pd.read_parquet(OUT / "rows.parquet"); q = pd.read_parquet(REPO / "results/v117_swap/qtl_calls.parquet").query("ty == 'eqtl'"); key = {k: set(zip(g.sl, g.gene)) for k, g in q.assign(k=np.where(q.proj == "GTEx", "gtex", "other")).groupby("k")}; anyg = set(q.sl[q.proj == "GTEx"]); out = {}
    for u in ("UKB", "FinnGen"):
        P = R[(R.u == u) & (R.pick_FULL.str.len() > 0)].reset_index(drop=True); k = list(zip(P.studyLocusId, P.called)); g = np.array([x in key["gtex"] for x in k]); o = np.array([x in key["other"] for x in k]); hasg = P.studyLocusId.isin(anyg).to_numpy(); full = credit(P.pick_FULL, P.called); cl = T.clusters(P, ["TSS", "body", "FULL"]); s = P.source.to_numpy()
        S = {"eqtl_gtex: gene also called by other cohorts": (s == "eqtl_gtex") & o, "eqtl_gtex: gene not called by other cohorts": (s == "eqtl_gtex") & ~o, "eqtl_other: gene also called by GTEx": (s == "eqtl_other") & g, "eqtl_other: gene not called by GTEx": (s == "eqtl_other") & ~g, "eqtl_other: no GTEx call at the locus": (s == "eqtl_other") & ~hasg}; dis = {l: s == l for l in ("coding_own", "coding_ind", "burden", "crispri")}
        cells = {**S, **dis}; D = np.column_stack([full - credit(P[f"pick_{f}"], P.called) for f in FAMILIES]); r = {}; rep = {}
        idx = np.concatenate([np.nonzero(m)[0] for m in cells.values()]); lab = np.concatenate([np.full(m.sum(), i) for i, m in enumerate(cells.values())]); B = T.boot_means(D[idx], lab, len(cells), cl[idx], 4000, 20261262)
        for i, (n, m) in enumerate(cells.items()):
            rep[n] = B[:, i]; r[n] = {"n": int(m.sum()), "accuracy_full": float(100 * full[m].mean()), **{f: {"est": float(100 * D[m, j].mean()), "ci95": T.ci(100 * B[:, i, j])} for j, f in enumerate(FAMILIES)}}
        j = list(FAMILIES).index("EQTL_GTEX")
        for n in S:
            r[n]["excess_GTEX_over_disjoint"] = {"est": float(r[n]["EQTL_GTEX"]["est"] - np.mean([r[l]["EQTL_GTEX"]["est"] for l in dis])), "ci95": T.ci(100 * (rep[n][:, j] - np.mean([rep[l][:, j] for l in dis], axis=0)))}
        out[u] = {n: r[n] for n in S}
    json.dump(out, open(OUT / "posthoc.json", "w"), indent=1)
    for u in out:
        for n, v in out[u].items():
            print(u, n, v["n"], "GTEx loss %.2f [%.2f, %.2f]" % (v["EQTL_GTEX"]["est"], *v["EQTL_GTEX"]["ci95"]), "excess %.2f [%.2f, %.2f]" % (v["excess_GTEX_over_disjoint"]["est"], *v["excess_GTEX_over_disjoint"]["ci95"]), "eQTLGen %.2f [%.2f, %.2f]" % (v["EQTL_EQTLGEN"]["est"], *v["EQTL_EQTLGEN"]["ci95"]))


if __name__ == "__main__":
    main()
