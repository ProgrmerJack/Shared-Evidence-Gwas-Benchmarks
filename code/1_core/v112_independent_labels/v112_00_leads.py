"""v112_00 — Amendment 19, loci (no label, no outcome): every Open Targets 25.12 GWAS credible set fine-mapped with SuSiE
(PICS excluded), p <= 5e-8, all cohorts. Per mapped EFO, credible sets of ALL studies are clumped greedily by p at +-500 kb
(v102 rule), so the same signal seen in several studies of a trait is one locus. Also clumps the v102 UKB-only and FinnGen R12
subsets separately as a regression check (must equal results/v102 loci). Writes results/v112/leads.parquet and leads_meta.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v112/ (F5, F6); amendments named in its code: Amendment 19, Amendment 21, Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v112_independent_labels/v112_00_leads.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/14_v112/v112_00_leads.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
from v101_01_coverage import OT, W, pds  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v112"


def clump(u):
    """Greedy clumping by log10 p within (EFO, chromosome); same order and tie rule as v102_01_build."""
    keep = []
    for _, g in u.groupby(["efo", "chromosome"], sort=False):
        g = g.sort_values("position"); P = g.position.to_numpy(); order = np.argsort(g.log10p.to_numpy(), kind="mergesort")
        taken = np.zeros(len(P), bool)
        for i in order:
            if not taken[i]:
                keep.append(g.index[i])
                taken[np.searchsorted(P, P[i] - W):np.searchsorted(P, P[i] + W, side="right")] = True
    return u.loc[keep]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = pds(OT / "study_25.12", ["studyId", "studyType", "projectId", "cohorts", "diseaseIds", "nSamples", "traitFromSource"])
    st = st[st.studyType == "gwas"].set_index("studyId")
    cs = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "chromosome", "position", "variantId", "pValueMantissa", "pValueExponent", "confidence"],
             pc.field("studyType") == "gwas")
    cs = cs[cs.confidence.str.startswith("SuSiE")]
    cs["log10p"] = np.log10(cs.pValueMantissa.astype(float).clip(lower=1e-300)) + cs.pValueExponent
    cs = cs[cs.log10p <= np.log10(5e-8)].drop(columns=["pValueMantissa", "pValueExponent"])
    coh = st.cohorts.map(lambda x: list(x) if x is not None else [])
    cls = pd.Series(np.where(coh.map(lambda x: x == ["UKB"]), "UKB", np.where(st.projectId == "FINNGEN_R12", "FinnGen", "other")), index=st.index)
    cs["universe"] = cs.studyId.map(cls); cs["n"] = cs.studyId.map(st.nSamples)
    cs["efo"] = cs.studyId.map(st.diseaseIds)
    u = cs.explode("efo").dropna(subset=["efo"]).reset_index(drop=True)
    u["chromosome"] = u.chromosome.astype(str)
    meta = {"susie_gwas_credible_sets": int(len(cs)), "studies": int(cs.studyId.nunique()), "credible_sets_by_universe": cs.universe.value_counts().to_dict()}
    for s in ("UKB", "FinnGen"):
        k = clump(u[u.universe == s]); old = pd.read_parquet(REPO / f"results/v102/loci_{s}.parquet", columns=["efo", "studyLocusId"])
        a, b = set(zip(k.efo, k.studyLocusId)), set(zip(old.efo, old.studyLocusId))
        meta[f"regression_{s}"] = {"new": len(a), "v102": len(b), "v102_not_in_new": len(b - a), "new_not_in_v102": len(a - b)}
    k = clump(u).reset_index(drop=True)
    nm = u.assign(t=u.studyId.map(st.traitFromSource)).groupby("efo").agg(efo_traits=("t", "nunique"), efo_studies=("studyId", "nunique"))
    k = k.merge(nm, left_on="efo", right_index=True, how="left")
    k.to_parquet(OUT / "leads.parquet", index=False)
    meta.update({"rows_before_clumping": int(len(u)), "loci": int(len(k)), "efos": int(k.efo.nunique()), "loci_by_lead_universe": k.universe.value_counts().to_dict(),
                 "unique_credible_sets": int(k.studyLocusId.nunique())})
    json.dump(meta, open(OUT / "leads_meta.json", "w"), indent=1, default=int); print(json.dumps(meta, indent=1, default=int))


if __name__ == "__main__":
    main()
