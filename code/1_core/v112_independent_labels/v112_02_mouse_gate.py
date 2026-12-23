"""v112_02 — Amendment 19: rater-free quality gate for candidate mouse-knockout label sources. No method pick is read.
Sources: mouse_mp  = genes whose mouse model (OT 25.12 mouse_phenotype, MGI/IMPC) has the MP term that measures the GWAS trait
                     (fixed name map below; increased / decreased / abnormal <term>);
         mouse_impc = OT 25.12 evidence_impc (PhenoDigm) disease-gene pairs, same disease term.
Gate, fixed before computing: the source is used at all (secondary pool, see Amendment 19) only if, at loci where it and exome burden both name exactly
one gene, they name the same gene in >= 50% of >= 50 loci with a gene-cluster bootstrap lower 95% bound > 30%.
mouse_mp_sys = mouse_mp restricted to alleles of the systematic knockout programmes (KOMP / EUCOMM / IMPC), whose genes were not
picked by GWAS position; added after the gate result, before any method outcome; sensitivity only, never in the primary pool.
Writes results/v112/mouse_calls.parquet and mouse_gate.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v112/ (F5, F6); amendments named in its code: Amendment 19, Amendment 21, Amendment 20.
  Raw inputs named in this file or its imports: Data/ot_25_12.
  Run: .venv/bin/python code/1_core/v112_independent_labels/v112_02_mouse_gate.py  (logged runtime 4 s, logs/A21/v112_02.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/14_v112/v112_02_mouse_gate.py
End of reproduction notes.
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
import v102_lib as V  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v112"
OTD = REPO / "Data/ot_25_12"
# GWAS trait (OT disease-index name) -> mouse phenotype root(s)
MAP = {"erythrocyte count": ["erythrocyte cell number"], "mean corpuscular hemoglobin": ["mean corpuscular hemoglobin"],
       "mean corpuscular hemoglobin concentration": ["mean corpuscular hemoglobin concentration"], "erythrocyte volume": ["mean corpuscular volume"],
       "hematocrit": ["hematocrit"], "hemoglobin measurement": ["hemoglobin content"], "platelet count": ["platelet cell number"],
       "platelet volume": ["mean platelet volume"], "neutrophil count": ["neutrophil cell number"], "lymphocyte count": ["lymphocyte cell number"],
       "monocyte count": ["monocyte cell number"], "eosinophil count": ["eosinophil cell number"], "basophil count": ["basophil cell number"],
       "leukocyte count": ["leukocyte cell number"], "Red cell distribution width": ["red blood cell distribution width"],
       "reticulocyte count": ["reticulocyte cell number"], "reticulocyte amount": ["reticulocyte cell number"],
       "high density lipoprotein cholesterol measurement": ["circulating HDL cholesterol level"],
       "low density lipoprotein cholesterol measurement": ["circulating LDL cholesterol level"],
       "total cholesterol measurement": ["circulating cholesterol level"], "triglyceride measurement": ["circulating triglyceride level"],
       "alkaline phosphatase measurement": ["circulating alkaline phosphatase level"], "bilirubin measurement": ["circulating bilirubin level"],
       "calcium measurement": ["circulating calcium level"], "serum albumin amount": ["circulating serum albumin level"],
       "serum creatinine amount": ["circulating creatinine level"], "urate measurement": ["blood uric acid level"],
       "glucose measurement": ["circulating glucose level", "fasting circulating glucose level"], "IGF-1 measurement": ["circulating insulin-like growth factor I level"],
       "heel bone mineral density": ["bone mineral density"], "body height": ["body length"], "lean body mass": ["lean body mass"],
       "serum alanine aminotransferase amount": ["circulating alanine transaminase level"],
       "aspartate aminotransferase measurement": ["circulating aspartate transaminase level"],
       "systolic blood pressure": ["systemic arterial systolic blood pressure", "systemic arterial blood pressure"],
       "diastolic blood pressure": ["systemic arterial diastolic blood pressure", "systemic arterial blood pressure"]}


def P(d, cols):
    return ds.dataset(sorted(glob.glob(str(OTD / d / "*.parquet")))).to_table(columns=cols).to_pandas()


def agree(K, a, b, seed=20261230):
    m = (K[a].str.len() == 1) & (K[b].str.len() == 1); x = K[m]
    if not len(x):
        return {"n": 0}
    s = np.array([p[0] == q[0] for p, q in zip(x[a], x[b])], float); cl = V.gene_clusters([sorted({p[0], q[0]}) for p, q in zip(x[a], x[b])])
    bs = [np.sum(w * s) / np.sum(w) for w in V.boot_multiplicities(cl, 2000, seed) if w.sum()]
    return {"n": int(len(x)), "clusters": int(len(np.unique(cl))), "agree": round(float(s.mean()), 4), "ci95": [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)],
            "chance_1_over_n": round(float((1 / x.n_candidates).mean()), 4)}


def main():
    K = pd.read_parquet(OUT / "loci.parquet", columns=["efo", "studyLocusId", "candidates", "n_candidates", "call_burden", "call_crispri", "call_crispri_ho", "call_coding_ind"])
    for c in K.columns[4:]:
        K[c] = K[c].map(list)
    cand = [set(c) for c in K.candidates]
    nm = P("disease", ["id", "name"]); n2e = nm.groupby("name").id.agg(list).to_dict()
    m = P("mouse_phenotype", ["targetFromSourceId", "modelPhenotypeLabel"]); lab = m.groupby("modelPhenotypeLabel").targetFromSourceId.agg(set).to_dict()
    y = P("mouse_phenotype", ["targetFromSourceId", "modelPhenotypeLabel", "biologicalModels"])
    sy = [any(re.search(r"EUCOMM|KOMP|IMPC|Wtsi", z.get("allelicComposition") or "") for z in (b if b is not None else [])) for b in y.biologicalModels]
    labs = y[sy].groupby("modelPhenotypeLabel").targetFromSourceId.agg(set).to_dict(); syss = {}; del y
    sets, info = {}, {}
    for t, roots in MAP.items():
        g = set().union(*[lab.get(f"{d} {r}", set()) for r in roots for d in ("increased", "decreased", "abnormal")])
        ids = [e for e in n2e.get(t, []) if e in set(K.efo)]
        info[t] = {"efo": ids, "mouse_genes": len(g), "loci": int(K.efo.isin(ids).sum())}
        for e in ids:
            sets[e] = g
            syss[e] = set().union(*[labs.get(f"{d} {r}", set()) for r in roots for d in ("increased", "decreased", "abnormal")])
    K["call_mouse_mp"] = [sorted(sets.get(e, set()) & c) for e, c in zip(K.efo, cand)]
    K["call_mouse_mp_sys"] = [sorted(syss.get(e, set()) & c) for e, c in zip(K.efo, cand)]
    i = P("evidence_impc", ["targetId", "diseaseId"]); i = i[i.diseaseId.isin(set(K.efo))].groupby("diseaseId").targetId.agg(set).to_dict()
    K["call_mouse_impc"] = [sorted(i.get(e, set()) & c) for e, c in zip(K.efo, cand)]
    res = {"trait_map": info, "unmatched_trait_names": [t for t, v in info.items() if not v["efo"]], "gate": ">=50% agreement with burden at >=50 loci, lower bound >30%"}
    for s in ("mouse_mp", "mouse_impc", "mouse_mp_sys", "crispri", "crispri_ho", "coding_ind"):
        e = {"single_call_loci": int((K[f"call_{s}"].str.len() == 1).sum()), "any_call_loci": int((K[f"call_{s}"].str.len() > 0).sum()),
             "vs_burden": agree(K, f"call_{s}", "call_burden"), "vs_coding_ind": agree(K, f"call_{s}", "call_coding_ind") if s != "coding_ind" else None}
        if s.startswith("mouse"):
            b = e["vs_burden"]; e["passes_gate"] = bool(b["n"] >= 50 and b["agree"] >= 0.5 and b["ci95"][0] > 0.3)
        res[s] = e
    K[["efo", "studyLocusId", "call_mouse_mp", "call_mouse_impc", "call_mouse_mp_sys"]].to_parquet(OUT / "mouse_calls.parquet", index=False)
    json.dump(res, open(OUT / "mouse_gate.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "trait_map"}, indent=1))


if __name__ == "__main__":
    main()
