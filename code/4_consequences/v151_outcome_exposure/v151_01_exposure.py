"""v151_01 -- how many genetically supported drug programmes rest only on gene picks that depend on QTL features (F76). Descriptive counts; no outcome is compared.

Target-indication pairs with trial evidence (ChEMBL in Open Targets 25.06) are joined to GWAS support (released L2G 26.12 picks of v141, a pick being QTL-dependent
when it changes without the QTL features). A GWAS disease supports an indication when it is the indication or one of its descendants in the disease ontology.
A pair is exposed when every supporting pick is QTL-dependent.

Writes results/v151_outcome_exposure/c1_counts_prop.json and exposure.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v151_outcome_exposure/ (F76).
  Raw inputs: Data/ot_25_06/evidence/sourceId=chembl, Data/ot_25_12/disease.
  Run: .venv/bin/python code/4_consequences/v151_outcome_exposure/v151_01_exposure.py  (seconds, under 1 GB)
End of reproduction notes.
"""
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v151_outcome_exposure"


def main():
    sp = pd.read_parquet(REPO / "results/v141_released_l2g/supported_pairs.parquet"); sp = sp[sp.source == "ot2612"][["gene", "disease", "rows", "dep"]]
    dis = pd.read_parquet(REPO / "Data/ot_25_12/disease/disease.parquet", columns=["id", "ancestors"]); anc = dis.explode("ancestors").dropna(); anc.columns = ["disease", "indication"]
    up = pd.concat([anc, pd.DataFrame({"disease": dis.id, "indication": dis.id})]).drop_duplicates(); files = sorted((REPO / "Data/ot_25_06/evidence/sourceId=chembl").glob("*.parquet"))
    ch = pd.concat([pq.read_table(f, columns=["targetId", "diseaseId", "clinicalStatus", "studyStopReasonCategories"]).to_pandas() for f in files])
    ch["stopped"] = ch.clinicalStatus.isin(["Terminated", "Withdrawn", "Suspended"]); ch["has_reason"] = ch.studyStopReasonCategories.apply(lambda x: x is not None and len(x) > 0)
    pair = ch.groupby(["targetId", "diseaseId"]).agg(n=("clinicalStatus", "size"), stopped=("stopped", "sum"), reason=("has_reason", "sum")).reset_index()
    s = sp.merge(up, on="disease").merge(pair[["targetId", "diseaseId"]], left_on=["gene", "indication"], right_on=["targetId", "diseaseId"])
    g = s.groupby(["targetId", "diseaseId"]).agg(rows=("rows", "sum"), dep=("dep", "sum")).reset_index()
    g["arm"] = ["X_only_QTLdep" if d == r else "Z_mixed" if d > 0 else "Y_indep" for r, d in zip(g["rows"], g["dep"])]
    m = pair.merge(g, on=["targetId", "diseaseId"], how="left"); m["arm"] = m.arm.fillna("U_none")
    t = m.groupby("arm").agg(TD=("n", "size"), trial_rows=("n", "sum"), TD_with_stopped=("stopped", lambda x: int((x > 0).sum())), reason_rows=("reason", "sum")).astype(int)
    exposed = int(t.TD["X_only_QTLdep"]); supported = int(t.TD.drop("U_none").sum()); OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"propagated": t.reset_index().to_dict("records")}, open(OUT / "c1_counts_prop.json", "w"), indent=1)
    json.dump({"supported_pairs_with_trial_evidence": supported, "exposed_only_QTL_dependent": exposed, "exposed_share_pct": round(100 * exposed / supported, 1),
               "derived_from": "c1_counts_prop.json, arms X_only_QTLdep + Y_indep + Z_mixed (propagated support)"}, open(OUT / "exposure.json", "w"), indent=1)
    print(t); print(f"{exposed} of {supported} supported pairs rest only on QTL-dependent picks")


if __name__ == "__main__":
    main()
