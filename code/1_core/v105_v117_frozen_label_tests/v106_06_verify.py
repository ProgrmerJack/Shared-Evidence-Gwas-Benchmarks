"""v106_06 — independent recomputation (Amendment 10), separate code (no import of v106_*/v102_lib):
P3: primary and secondary pair agreement, null and single-causal prediction from loci_UKB + coloc calls + B_UKB.json.
P1 (if p1.json exists): validation Pearson r for each validation trait recomputed from pops.preds and the benchmark file,
and the A/C POOLED point estimates recomputed from pops.preds and the locus table. Writes results/v106/verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v106/ (F22, F24); amendments named in its code: Amendment 10, Amendment 13, Amendment 9, Amendment 11.
  Inputs from earlier results (paths written in this file or its imports): v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v106_06_verify.py  (logged runtime 0 s, logs/v117/v106_06_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v106_06_verify.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v106"
S7 = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]


def main():
    res, fails = {}, []
    L = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet")
    co = pd.read_parquet(REPO / "results/v102/coloc_calls_UKB.parquet")
    L = L.merge(co, on="studyLocusId", how="left")
    L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    B = json.load(open(REPO / "results/v102/B_UKB.json"))
    r = {s: B["sources"][s]["nearest1_ipw"]["est"] for s in S7}
    ok = [s for s in B["eligible_sources"] if not B["positivity"][s]["positivity_violated"]]
    th = max(r[s] for s in ok); q = {s: min(1, r[s] / th) for s in S7}
    p3 = json.load(open(OUT / "p3.json"))["UKB"]["pairs"]
    for a, b in (("pqtl_coloc", "coding_ind"), ("pqtl_coloc", "burden"), ("coding_ind", "burden")):
        sel = [(x[0], y[0], n) for x, y, n in zip(L[f"call_{a}"], L[f"call_{b}"], L.n_candidates) if len(x) == 1 and len(y) == 1]
        agree = np.mean([x == y for x, y, _ in sel]); null = np.mean([1 / n for *_, n in sel])
        pred = np.mean([q[a] * q[b] + (1 - q[a]) * (1 - q[b]) / max(n - 1, 1) for *_, n in sel])
        k = f"{a}|{b}"; pp = p3[k]
        res[k] = {"n": len(sel), "agree": round(float(agree), 4), "null": round(float(null), 4), "pred": round(float(pred), 4),
                  "pipeline": {x: pp[x] for x in ("n", "agree", "null", "pred_single_causal")}}
        if len(sel) != pp["n"] or abs(agree - pp["agree"]) > 1e-4 or abs(pred - pp["pred_single_causal"]) > 1e-4 or abs(null - pp["null"]) > 1e-4:
            fails.append(f"P3 {k} differs")
    if (OUT / "p1.json").exists():
        p1 = json.load(open(OUT / "p1.json"))
        e = pd.read_csv(REPO / "Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv", sep="\t", low_memory=False,
                        usecols=["Disease", "TargetGene", "POPS.Score"])
        ann = pd.read_csv(REPO / "tools/pops/example/data/utils/gene_annot_jun10.txt", sep="\t")
        vc = ann.NAME.value_counts(); nm = {a: b for a, b in zip(ann.NAME, ann.ENSGID) if vc[a] == 1}
        for t, v in p1["validation"]["traits"].items():
            pr = pd.read_csv(OUT / "pops" / v["efo"] / "pops.preds", sep="\t")
            sc = dict(zip(pr.ENSGID, pr.PoPS_Score))
            b = e[(e.Disease == t) & e["POPS.Score"].notna()]
            k = b.groupby("TargetGene")["POPS.Score"].nunique(); b = b[b.TargetGene.isin(k.index[k == 1])].drop_duplicates("TargetGene")
            pairs = [(x, sc[nm[g]]) for g, x in zip(b.TargetGene, b["POPS.Score"]) if g in nm and nm[g] in sc]
            rr = np.corrcoef([x for x, _ in pairs], [y for _, y in pairs])[0, 1]
            res[f"val_{t}"] = {"r_indep": round(float(rr), 4), "r_pipeline": v["pearson_r"]}
            if abs(rr - v["pearson_r"]) > 1e-3:
                fails.append(f"validation r {t} differs")
        if "A" in p1:
            scor = set(ann.ENSGID)
            L["candidates"] = L.candidates.apply(list)
            dA, dC = [], []
            cache = {}
            for i, (efo, cand, near) in enumerate(zip(L.efo, L.candidates, L.nearest1.apply(list))):
                f = OUT / "pops" / efo / "pops.preds"; rj = OUT / "pops" / efo / "run.json"
                if efo not in cache:
                    cache[efo] = (dict(zip(*pd.read_csv(f, sep="\t")[["ENSGID", "PoPS_Score"]].T.values))
                                  if f.exists() and rj.exists() and json.load(open(rj)).get("status") == "ok" else None)
                sc = cache[efo]
                if sc is None:
                    continue
                s = {g: sc[g] for g in cand if g in sc}
                if not s:
                    continue
                mx = max(s.values()); top = [g for g, v in s.items() if v == mx]
                for src in S7:
                    c = L[f"call_{src}"].iat[i]
                    if len(c) != 1 or c[0] not in scor or not all(g in scor for g in near):
                        continue
                    d = ((1 / len(top)) if c[0] in top else 0) - ((1 / len(near)) if c[0] in near else 0)
                    dA.append(d)
                    if not set(top) & set(near):
                        dC.append(d)
            res["A_pooled_indep"] = round(100 * float(np.mean(dA)), 2); res["A_pooled_pipeline"] = p1["A"]["POOLED"]["diff_pp"]
            res["C_pooled_indep"] = round(100 * float(np.mean(dC)), 2); res["C_pooled_pipeline"] = p1["C"]["POOLED"]["diff_pp"]
            if abs(res["A_pooled_indep"] - res["A_pooled_pipeline"]) > 0.01 or abs(res["C_pooled_indep"] - res["C_pooled_pipeline"]) > 0.01:
                fails.append("A/C pooled differ")
    res["failures"] = fails; res["all_pass"] = not fails
    json.dump(res, open(OUT / "verify.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
