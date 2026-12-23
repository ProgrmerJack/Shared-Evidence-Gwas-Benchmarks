"""v153_00_pilot — label-free sizing of the nomination rate, which the forecast of v153_00 had to assume (v149's rate, one half and one quarter of it). The half-rate forecast gave
28.9 judged primary genes against the threshold of 30, so the rate decides; it is measured here on loci that carry no primary label, before any primary locus is run.
  select: 80 loci drawn at random (seed 153) among loci with a burden label (coincidence-filtered), no metabolite or Mendelian label, a study read by byte range, an autosome and an
          instrumented candidate; writes results/v153_disease_mr/pilot_loci.parquet and pilot_studies.txt (v153_01 fetches these studies; v153_02 and v153_03 run them).
  rate:   share of pilot loci with a tested candidate that get at least one nomination (P_SMR < 0.05/m, P_HEIDI >= 0.01, candidate); no label is read. The primary forecast is redone
          with this rate (same simulation as v153_00) and the decision rule of v153_00 is applied; written to forecast.json under "pilot" and "decision_after_pilot".
Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v153_disease_mr/.
  Inputs: results/v153_disease_mr/{loci.parquet, smr_eqtlgen.parquet, forecast.json}; results/v149_mr_protocol/{smr_genomewide_m.json, one_pick.json, analysis.json}.
  Run: code/4_consequences/v153_disease_mr/run_build.sh pilot (memory cap 5 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v153_disease_mr"; N_PILOT = 80


def select():
    L = pd.read_parquet(OUT / "loci.parquet"); k = L.label_burden.notna() & L.label_primary_all.isna() & (L.route == "tbi") & L.fetch & L.chromosome.isin([str(i) for i in range(1, 23)]) & L.cand_instr.str.len().gt(0)
    q = L[k].sort_values("id"); s = q.iloc[np.sort(np.random.default_rng(153).choice(len(q), N_PILOT, replace=False))][["id", "studyId", "chromosome", "pos", "cand_probe", "cand_instr"]]
    s.to_parquet(OUT / "pilot_loci.parquet", index=False); (OUT / "pilot_studies.txt").write_text("\n".join(sorted(set(s.studyId))) + "\n"); print(len(k[k]), "eligible;", len(s), "loci,", s.studyId.nunique(), "studies")


def rate():
    S = pd.read_parquet(OUT / "pilot_loci.parquet"); T = pd.read_parquet(OUT / "smr_eqtlgen.parquet"); m = json.load(open(REPO / "results/v149_mr_protocol/smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]
    T["probe"] = T.probeID.str.split(".").str[0]; x = S[["id", "studyId", "chromosome", "cand_probe"]].explode("cand_probe").rename(columns={"cand_probe": "probe"}).merge(T, on=["studyId", "chromosome", "probe"])
    tested = x.id.nunique(); nom = x[(x.p_SMR < 0.05 / m) & (x.p_HEIDI >= 0.01)]; r = nom.id.nunique() / tested if tested else 0.0
    se = np.sqrt(r * (1 - r) / tested) if tested else np.nan
    F = json.load(open(OUT / "forecast.json")); L = pd.read_parquet(OUT / "loci.parquet"); O = json.load(open(REPO / "results/v149_mr_protocol/one_pick.json"))["ALL NOMINATED ASSAYS"]; A = json.load(open(REPO / "results/v149_mr_protocol/analysis.json"))["PRIMARY"]
    hw1 = (O["difference pick - nearest"]["ci95"][1] - O["difference pick - nearest"]["ci95"][0]) / 2; g1 = O["encoding_genes"]; hwp = (A["W_nom (P1)"]["ci95"][1] - A["W_nom (P1)"]["ci95"][0]) / 2
    rng = np.random.default_rng(1531); out = {"pilot_loci": len(S), "pilot_loci_with_a_tested_candidate": int(tested), "pilot_loci_with_a_nomination": int(nom.id.nunique()), "pilot_nominations": int(len(nom)),
                                              "rate": round(r, 4), "rate_95_interval_binomial": [round(max(0.0, r - 1.96 * se), 4), round(min(1.0, r + 1.96 * se), 4)]}
    for nm in ("primary", "metabolite", "mendelian", "burden"):
        lab = f"label_{nm}"; q = L[L[lab].notna() & L.fetch & L.cand_instr.str.len().gt(0)]; o = {}
        for k, rr in (("pilot rate", r), ("lower end of its interval", out["rate_95_interval_binomial"][0])):
            d = [q[lab][rng.random(len(q)) < rr].nunique() for _ in range(2000)]; n = float(np.mean(d)); hw = hw1 * np.sqrt(g1 / max(n, 1))
            o[k] = {"rate": round(rr, 4), "expected_loci_with_a_nomination": round(len(q) * rr, 1), "expected_judged_labelled_genes": round(n, 1), "one_pick_half_width": round(hw, 2), "ratio_10_over_half_width": round(10 / hw, 2), "P1_half_width": round(hwp * np.sqrt(g1 / max(n, 1)), 2)}
        out[nm] = o
    pr = out["primary"]["pilot rate"]; F["pilot"] = out
    F["decision_after_pilot"] = ("run: ratio >= 2" if pr["ratio_10_over_half_width"] >= 2 else "run: ratio below 2 but at least 30 labelled genes would be judged; P1 with its interval answers the stated limit even if the one-pick contrast is undecided"
                                 if pr["expected_judged_labelled_genes"] >= 30 else "stop: fewer than 30 labelled genes would be judged")
    json.dump(F, open(OUT / "forecast.json", "w"), indent=1); print(json.dumps(out, indent=1)); print(F["decision_after_pilot"])


if __name__ == "__main__":
    {"select": select, "rate": rate}[sys.argv[1]]()
