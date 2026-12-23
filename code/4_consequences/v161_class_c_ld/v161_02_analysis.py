"""v161_02 — LD between the protein lead and the encoding gene's eQTL leads at class c calls (definitions in v161_lib, fixed before this step). Per analysable call: max r^2 (PRIMARY), r^2 with the nearest matched lead (secondary),
LD class at 0.1 / 0.8 and the 0.5 sensitivity cut; gene-weighted shares with block-bootstrap intervals (v136_05.Boot); positive control = max r^2 of the protein lead with the called gene's colocalising GTEx leads.
Descriptive: tissue of the encoding gene's nearest eQTL set (any, by hg38 distance to the protein lead), and the share of calls whose encoding gene has a GTEx liver eQTL set within 1 Mb. Writes results/v161_class_c_ld/{calls_ld.parquet, analysis.json}.
Run: RUN_LOG_DIR=logs/v161 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v161_02_analysis .venv/bin/python code/4_consequences/v161_class_c_ld/v161_02_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v161_lib as L  # noqa: E402

A = L.A


def main():
    C, _ = L.calls(); X = pd.read_parquet(L.OUT / "variants.parquet"); P = L.Panel(L.ld_dir()); m = X[X.matched]; dos = {}
    for ch, g in m.groupby("ref_chr"):
        dos.update({(ch, i): v for i, v in P.dosage(ch, g.ref_row.astype(int)).items()})
    pos = lambda v: int(str(v).split("_")[1])  # noqa: E731
    o = []
    for (s, sl), g in X.groupby(["set", "studyLocusId"]):
        pl = g[(g.role == "protein lead") & g.matched]; en = g[(g.role == "encoding-gene eQTL lead") & g.matched].drop_duplicates("variantId"); ct = g[g.role.str.startswith("control") & g.matched].drop_duplicates("variantId"); r = {"set": s, "studyLocusId": sl, "max_r2": np.nan, "nearest_r2": np.nan, "control_r2": np.nan, "n_leads": len(en)}
        if len(pl):
            x = dos[(pl.ref_chr.iloc[0], int(pl.ref_row.iloc[0]))]; p0 = pos(pl.variantId.iloc[0])
            if len(en):
                rr = np.array([L.r2(x, dos[(c, int(i))]) for c, i in zip(en.ref_chr, en.ref_row)]); r["max_r2"] = float(np.nanmax(rr)) if np.isfinite(rr).any() else np.nan; d = np.abs(en.variantId.map(pos).to_numpy() - p0); r["nearest_r2"] = float(rr[np.argmin(d)])
            if len(ct):
                rc = np.array([L.r2(x, dos[(c, int(i))]) for c, i in zip(ct.ref_chr, ct.ref_row)]); r["control_r2"] = float(np.nanmax(rc)) if np.isfinite(rc).any() else np.nan
        o.append(r)
    R = C.merge(pd.DataFrame(o), on=["set", "studyLocusId"], how="left"); R["class"] = L.ld_class(R.max_r2.to_numpy(float)); R["class_nearest"] = L.ld_class(R.nearest_r2.to_numpy(float))
    st = L.study_table().set_index("studyId"); meta = pd.read_csv(L.REPO / "Data/eqtl_catalogue_r8_meta/dataset_metadata.tsv", sep="\t").drop_duplicates("tissue_id").set_index("tissue_id").tissue_label
    E = X[X.role == "encoding-gene eQTL lead"].copy(); lp = X[X.role == "protein lead"].set_index(["set", "studyLocusId"]).variantId.map(pos); E["d"] = (E.eqtl_pos - [lp.get((a, b), np.nan) for a, b in zip(E.set, E.studyLocusId)]).abs()
    near = E.sort_values(["set", "studyLocusId", "d", "eqtl_set"]).drop_duplicates(["set", "studyLocusId"]).set_index(["set", "studyLocusId"]); key = pd.MultiIndex.from_frame(R[["set", "studyLocusId"]])
    R["nearest_set_tissue"] = near.biosampleId.reindex(key).map(lambda b: meta.get(b, b)).to_numpy(); R["nearest_set_project"] = near.projectId.reindex(key).to_numpy(); liv = set(map(tuple, E[(E.projectId == "GTEx") & (E.biosampleId == L.LIVER)][["set", "studyLocusId"]].to_numpy())); R["gtex_liver_set_near"] = [k in liv for k in zip(R.set, R.studyLocusId)]
    Q = R[np.isfinite(R.max_r2)].reset_index(drop=True); B = A.Boot(Q); res = {"calls analysed": len(R), "calls analysable": len(Q), "calls with no LD-reference match": int(len(R) - len(Q)), "genes (set|gene)": int(Q.gene.nunique()), "blocks": int(Q.block.nunique())}
    sh = lambda k: A.ci(B.m(k))  # noqa: E731
    res["PRIMARY: max r^2, shares %"] = {c: sh((Q["class"] == c).to_numpy()) for c in ("same signal", "ambiguous", "distinct")}; res["sensitivity: max r^2 >= 0.5, share %"] = sh((Q.max_r2 >= .5).to_numpy())
    qn = Q[np.isfinite(Q.nearest_r2)]; Bn = A.Boot(qn.reset_index(drop=True)); res["secondary: nearest-lead r^2, shares %"] = {c: A.ci(Bn.m((qn["class_nearest"] == c).to_numpy())) for c in ("same signal", "ambiguous", "distinct")}
    res["max r^2 quantiles (10, 25, 50, 75, 90)"] = [float(x) for x in np.percentile(Q.max_r2, [10, 25, 50, 75, 90])]; res["nearest r^2 median"] = float(np.median(qn.nearest_r2)); res["matched encoding-gene leads per call, median"] = float(Q.n_leads.median())
    qc = R[np.isfinite(R.control_r2)].reset_index(drop=True); Bc = A.Boot(qc); res["positive control: called gene's colocalising GTEx lead"] = {"calls": len(qc), "share with r^2 >= 0.8, %": A.ci(Bc.m((qc.control_r2 >= .8).to_numpy())), "share with r^2 >= 0.5, %": A.ci(Bc.m((qc.control_r2 >= .5).to_numpy())), "share with r^2 < 0.1, %": A.ci(Bc.m((qc.control_r2 < .1).to_numpy())), "median r^2": float(qc.control_r2.median())}
    for s in L.SETS:
        q = Q[Q.set == s]; res.setdefault("by set (unweighted counts)", {})[s] = {k: int((q["class"] == k).sum()) for k in ("same signal", "ambiguous", "distinct")}
    p = res["PRIMARY: max r^2, shares %"]; res["word"] = L.word(p["same signal"]["est"], p["distinct"]["est"])
    BR = A.Boot(R.reset_index(drop=True)); res["descriptive: nearest eQTL set of the encoding gene, tissue (calls)"] = R.nearest_set_tissue.value_counts().head(15).to_dict(); res["descriptive: nearest set from GTEx, share %"] = A.ci(BR.m((R.nearest_set_project == "GTEx").to_numpy()))
    res["descriptive: encoding gene has a GTEx liver eQTL set within 1 Mb, share % (all analysed calls)"] = A.ci(BR.m(R.gtex_liver_set_near.to_numpy())); res["descriptive: same, among calls classed 'distinct' / 'same signal' (counts)"] = [int((Q.gtex_liver_set_near & (Q["class"] == "distinct")).sum()), int((Q["class"] == "distinct").sum()), int((Q.gtex_liver_set_near & (Q["class"] == "same signal")).sum()), int((Q["class"] == "same signal").sum())]
    R.to_parquet(L.OUT / "calls_ld.parquet", index=False); json.dump(res, open(L.OUT / "analysis.json", "w"), indent=1); print(json.dumps(res, indent=1)); print("finished")


if __name__ == "__main__":
    main()
