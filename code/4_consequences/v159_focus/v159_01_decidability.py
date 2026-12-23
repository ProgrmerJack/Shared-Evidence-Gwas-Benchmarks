"""v159_01 — decidability of the FOCUS comparison, written after the go/no-go runs and before the full run; label-free (no pick is compared with the encoding gene).
Half-width of reference: F77's interval of the MR protocol's pick minus the nearest gene at the 311 nominated assays (one_pick.json). It is scaled by
sqrt(311 / n), n = assays expected to carry a FOCUS pick: all 311 in the primary analysis (silent assays take the nearest gene), and 311 times the share of
go/no-go assays with a FOCUS pick (candidate gene above the null) when silent assays are left out. Effects: about 10 points (FOCUS against the nearest gene, or
FOCUS against the MR pick if FOCUS removes half of the MR excess) and 19.4 points (FOCUS against the MR pick if FOCUS errs as often as the nearest gene).
Writes results/v159_focus/decidability.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v159_focus/.
  Inputs: results/v149_mr_protocol/{one_pick.json, cand.parquet}; results/v159_focus/{focus_gonogo.parquet, runs_gonogo.json}.
  Run: code/4_consequences/v159_focus/v159_01_decidability.py.
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3]; O = R / "results/v159_focus"


def main():
    f77 = json.load(open(R / "results/v149_mr_protocol/one_pick.json"))["ALL NOMINATED ASSAYS"]; lo, hi = f77["difference pick - nearest"]["ci95"]; hw = (hi - lo) / 2; n0 = f77["assays"]
    F = pd.read_parquet(O / "focus_gonogo.parquet"); run = json.load(open(O / "runs_gonogo.json")); K = pd.read_parquet(R / "results/v149_mr_protocol/cand.parquet")
    cand = K.groupby(["study", "assay"]).gene.agg(set); F["gid"] = F.ens_gene_id.str.split(".").str[0]; picks = 0
    for (s, a), g in F.groupby(["study", "assay"]):
        nul = g[g.ens_gene_id == "NULL.MODEL"].pips_pop1; gg = g[g.ens_gene_id != "NULL.MODEL"]
        picks += int(len(gg) > 0 and not (len(nul) and nul.iloc[0] >= gg.pips_pop1.max()) and gg.gid.isin(cand.get((s, a), set())).any())
    share = picks / run["assays"]; n_ex = n0 * share
    o = {"F77 half-width (points), 311 assays": round(hw, 2), "go/no-go assays": run["assays"], "go/no-go assays with a FOCUS pick": picks, "expected assays with a pick when silent ones are left out": round(n_ex, 1)}
    for lab, n in (("primary (silent -> nearest), n = 311", n0), ("silent left out", n_ex)):
        h = hw * np.sqrt(n0 / n) if n > 0 else float("inf"); o[lab] = {"half-width": round(h, 2), "ratio effect 10 / half-width": round(10 / h, 2), "ratio effect 19.4 / half-width": round(19.4 / h, 2)}
    o["reading"] = ("ratio >= 3 proceed; < 2 run only if a null result changes a named sentence. FOCUS vs nearest gene at 10 points is below 2: a null result still changes the "
                    "manuscript sentence that the paper has no remedy (it would read: a co-regulation-aware method does no better than the nearest gene). FOCUS vs MR pick at 19.4 points is the decidable contrast.")
    json.dump(o, open(O / "decidability.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
