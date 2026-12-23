"""v106_01 — P1 trait selection (Amendment 9 rule; no MAGMA/PoPS outcome): UKB labelled loci (single call by any of the 7
sources) grouped by EFO; EFOs ranked by labelled loci; per EFO the UKB-cohort OT 25.12 GWAS study with the largest nSamples
that has GWAS Catalog harmonised summary statistics (file found on the EBI FTP). Records URL and size. Also the fixed
map from ENCODE-rE2G benchmark trait codes to EFO (OT 25.12 disease index name search, listed explicitly below).
Writes results/v106/p1_selection.tsv, p1_validation_map.tsv.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v106/ (F22, F24); amendments named in its code: Amendment 10, Amendment 13, Amendment 9, Amendment 11.
  Inputs from earlier results (paths written in this file or its imports): v102.
  Raw inputs named in this file or its imports: Data/ot_25_12/disease.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v106_01_select.py --map-only  (logged runtime 1 s, logs/v100/v106_01_select_map2.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v106_01_select.py
End of reproduction notes.
"""
import json
import re
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v106"
OT = Path(os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ot_25_12_l2g_prediction")
FTP = "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/"
SRC = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]
# ENCODE-rE2G (Weeks/Kanai UKB) trait codes -> OT disease-index names used to look up the EFO (exact name match)
E2G_NAMES = {"Height": "body height", "HbA1c": "HbA1c measurement", "Plt": "platelet count", "GGT": "gamma-glutamyl transferase measurement",
             "TP": "total blood protein measurement", "ALP": "alkaline phosphatase measurement", "Eosino": "eosinophil count",
             "SHBG": "sex hormone-binding globulin measurement", "MCH": "mean corpuscular hemoglobin", "CRP": "C-reactive protein measurement",
             "Neutro": "neutrophil count", "Mono": "monocyte count", "RBC": "erythrocyte count", "MCV": "mean corpuscular volume",
             "MCHC": "mean corpuscular hemoglobin concentration", "Alb": "serum albumin measurement", "Ca": "calcium measurement",
             "IGF1": "insulin-like growth factor 1 measurement", "HDLC": "high density lipoprotein cholesterol measurement",
             "AST": "aspartate aminotransferase measurement", "UA": "urate measurement", "Lym": "lymphocyte count",
             "eBMD": "heel bone mineral density", "TG": "triglyceride measurement", "Hb": "hemoglobin measurement",
             "ApoA": "apolipoprotein A 1 measurement", "ApoB": "apolipoprotein B measurement", "TC": "total cholesterol measurement"}


# Amendment 13: explicit EFOs for benchmark codes whose OT name did not match exactly (the selected EFO for that trait);
# eGFRcys and IGF1 have no unambiguous selected EFO and stay unmapped
E2G_EFO_OVERRIDE = {"MCV": "OBA_0003460", "GGT": "EFO_0004532", "Alb": "OBA_2050068", "AG": "EFO_0005128", "FEV1FVC": "EFO_0004713"}


def get(url, method="GET"):
    for i in range(8):
        try:
            req = urllib.request.Request(url, method=method)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode(errors="ignore") if method == "GET" else int(r.headers.get("Content-Length", 0))
        except Exception:
            time.sleep(5 * (i + 1))
    return None


def harmonised(study):
    n = int(study[4:]); lo = (n - 1) // 1000 * 1000 + 1
    d = f"{FTP}GCST{lo:08d}-GCST{lo + 999:08d}/{study}/harmonised/"
    h = get(d)
    if not h:
        return None, None
    f = [x for x in re.findall(r'href="([^"]+\.h\.tsv\.gz)"', h)]
    if not f:
        return None, None
    return d + f[0], get(d + f[0], "HEAD")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--map-only" in sys.argv:
        return write_map(pd.read_csv(OUT / "p1_selection.tsv", sep="\t"))
    L = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet")
    c = pd.read_parquet(REPO / "results/v102/coloc_calls_UKB.parquet")
    L = L.merge(c, on="studyLocusId", how="left")
    L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    L["lab"] = np.column_stack([(L[f"call_{s}"].str.len() == 1).to_numpy() for s in SRC]).any(1)
    rank = L.groupby("efo").agg(labelled=("lab", "sum"), loci=("locus", "size")).sort_values("labelled", ascending=False)
    rank = rank[rank.labelled > 0]
    st = ds.dataset(OT / "study_25.12").to_table(columns=["studyId", "studyType", "cohorts", "diseaseIds", "nSamples", "hasSumstats"]).to_pandas()
    st = st[(st.studyType == "gwas") & st.cohorts.apply(lambda x: x is not None and list(x) == ["UKB"]) & st.studyId.str.startswith("GCST")]
    st = st.explode("diseaseIds")
    rows = []
    for efo, r in rank.iterrows():
        cand = st[(st.diseaseIds == efo) & (st.hasSumstats == True)].sort_values("nSamples", ascending=False)  # noqa: E712
        pick = None
        for s in cand.itertuples(index=False):
            url, size = harmonised(s.studyId)
            if url:
                pick = (s.studyId, int(s.nSamples), url, size); break
        rows.append({"efo": efo, "labelled_loci": int(r.labelled), "loci": int(r.loci), "studyId": pick[0] if pick else None,
                     "nSamples": pick[1] if pick else None, "url": pick[2] if pick else None, "bytes": pick[3] if pick else None})
        if len(rows) % 25 == 0:
            print(len(rows), flush=True)
        if sum(1 for x in rows if x["url"]) >= 200:
            break
    S = pd.DataFrame(rows)
    S["rank"] = range(1, len(S) + 1)
    S.to_csv(OUT / "p1_selection.tsv", sep="\t", index=False)
    write_map(S)


def write_map(S):
    import glob
    d = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/disease/*.parquet")))).to_table(columns=["id", "name"]).to_pandas()
    names = dict(E2G_NAMES, AG="albumin:globulin ratio measurement", FEV1FVC="FEV/FVC ratio")
    vm = pd.DataFrame([{"e2g_trait": k, "ot_name": v, "efo": E2G_EFO_OVERRIDE.get(k) or (d.loc[d.name == v, "id"].tolist() or [None])[0]}
                       for k, v in names.items()])
    vm.to_csv(OUT / "p1_validation_map.tsv", sep="\t", index=False)
    print(vm.to_string()); print(S.head(30).to_string())
    print(json.dumps({"rows": int(len(S)), "with_sumstats": int(S.url.notna().sum()),
                      "bytes_with_sumstats_first150": int(S[S.url.notna()].head(150).bytes.sum())}))


if __name__ == "__main__":
    main()
