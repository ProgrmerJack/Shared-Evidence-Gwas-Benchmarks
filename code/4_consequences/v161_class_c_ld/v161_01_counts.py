"""v161_01 — variants of every class c call (protein lead, encoding-gene eQTL leads within 1 Mb, control leads of the called gene's colocalising GTEx sets), their match to the 1000 Genomes European reference, and label-free
counts; no r^2 is computed here. Writes results/v161_class_c_ld/{variants.parquet, counts.json}.
Decidability: the word turns on whether a share reaches 50%. Predicted half-width of a share among N matched calls = v155 half-width of the class c share (71.6 [68.1, 74.9] over 1,204 calls: 3.4 points) scaled by the square root
of 1,204 / N; the word is decidable unless the share falls within about that distance of 50%.
Run: RUN_LOG_DIR=logs/v161 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v161_01_counts .venv/bin/python code/4_consequences/v161_class_c_ld/v161_01_counts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v161_lib as L  # noqa: E402


def main():
    C, n = L.calls(); st = L.study_table(); E = L.encoding_leads(C, st); K = L.control_leads(C); P = L.Panel(L.ld_dir())
    rows = [C[["set", "studyLocusId", "lead variant"]].rename(columns={"lead variant": "variantId"}).assign(role="protein lead", eqtl_set=None, projectId=None, biosampleId=None, eqtl_pos=np.nan),
            E[["set", "studyLocusId", "variantId", "eqtl_set", "projectId", "biosampleId", "position"]].rename(columns={"position": "eqtl_pos"}).assign(role="encoding-gene eQTL lead"),
            K.rename(columns={"right": "eqtl_set"}).assign(role="control: called gene colocalising GTEx lead", projectId="GTEx", biosampleId=None, eqtl_pos=np.nan)]
    X = pd.concat(rows, ignore_index=True); lf = L.lift(set(X.variantId.dropna())); m = {v: P.find(k) for v, k in lf.items()}; X["lifted"] = X.variantId.map(lambda v: lf.get(v) is not None); X["ref_chr"] = X.variantId.map(lambda v: m.get(v)[0] if m.get(v) else None); X["ref_row"] = X.variantId.map(lambda v: m.get(v)[1] if m.get(v) else -1)
    X["matched"] = X.ref_row >= 0; L.OUT.mkdir(exist_ok=True); X.to_parquet(L.OUT / "variants.parquet", index=False)
    pl = X[X.role == "protein lead"].set_index(["set", "studyLocusId"]).matched; en = X[(X.role == "encoding-gene eQTL lead")].groupby(["set", "studyLocusId"]).matched.agg(["size", "sum"]); ct = X[X.role.str.startswith("control")].groupby(["set", "studyLocusId"]).matched.agg(["size", "sum"])
    idx = pd.MultiIndex.from_frame(C[["set", "studyLocusId"]]); a, b = pl.reindex(idx).fillna(False).to_numpy(bool), en["sum"].reindex(idx).fillna(0).to_numpy() > 0; c = ct["sum"].reindex(idx).fillna(0).to_numpy() > 0
    res = {**n, "calls analysed (class c, ARIC_AA left out)": len(C), "by set": C.set.value_counts().to_dict(), "MESA_ALL calls (multi-ethnic; European reference used)": int(C.studyLocusId.str.startswith("MESA_ALL|").sum()),
           "reference": f"1000 Genomes Phase 3 European, {P.n} people", "protein lead matched": int(a.sum()), "calls with an encoding-gene eQTL lead within 1 Mb": int((en["size"].reindex(idx).fillna(0) > 0).sum()), "calls with at least one matched encoding-gene lead": int(b.sum()),
           "calls analysable (protein lead and at least one encoding-gene lead matched)": int((a & b).sum()), "calls with no LD-reference match (either side)": int((~(a & b)).sum()), "encoding-gene eQTL leads (rows), matched share": [int(en["size"].sum()), float(en["sum"].sum() / max(en["size"].sum(), 1))]}
    res["control: calls with a colocalising GTEx set of the called gene"] = int((ct["size"].reindex(idx).fillna(0) > 0).sum()); res["control: calls analysable (protein lead and a control lead matched)"] = int((a & c).sum())
    N = res["calls analysable (protein lead and at least one encoding-gene lead matched)"]; hw = 3.4 * np.sqrt(1204 / max(N, 1)); res["decidability"] = {"predicted half-width of a share, points": float(hw), "word undecidable only if a share lies within this of 50%": True}
    json.dump(res, open(L.OUT / "counts.json", "w"), indent=1); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
