"""v102_06 — independent recomputation of the B headline numbers (Amendment 6 verification plan).
Separate code path: nearest TSS gene recomputed from the GENCODE v38 GTF with its own parser; correctness, raw mean and
IPW estimate recomputed without v102_lib; propensity fitted with statsmodels (unpenalized GLM, binomial) on independently
built features. Compared with results/v102/B_<U>.json: raw must match exactly, IPW within 1 pp.
Writes results/v102/verify_B.json

Reproduction (see reproduce/manifest.yaml):
  Result: results/v102/ (F10, F11, F25, F29, F30); amendments named in its code: Amendment 7, Amendment 6, Amendment 17, Amendment 20.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v102_06_verify_B.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v102_06_verify_B.py
End of reproduction notes.
"""
import gzip
import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v102"
GTF = Path(os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ensembl/gencode.v38.annotation.gtf.gz")
SRC = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]


def tss_table():
    rows = []
    with gzip.open(GTF, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if f[2] != "gene" or 'gene_type "protein_coding"' not in f[8]:
                continue
            gid = re.search(r'gene_id "(ENSG\d+)', f[8]).group(1)
            ch = f[0][3:]
            if ch in ("Y", "M"):
                continue
            rows.append((gid, ch, int(f[3]) if f[6] == "+" else int(f[4])))
    return pd.DataFrame(rows, columns=["g", "ch", "tss"]).drop_duplicates("g")


def main():
    T = tss_table()
    byc = {c: (d.tss.to_numpy(), d.g.to_numpy()) for c, d in T.groupby("ch")}
    out = {}
    for u in ("UKB", "FinnGen"):
        L = pd.read_parquet(OUT / f"loci_{u}.parquet")
        c = pd.read_parquet(OUT / f"coloc_calls_{u}.parquet")
        L = L.merge(c, on="studyLocusId", how="left")
        L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
        near = []
        for ch, pos in zip(L.chrom.astype(str), L.pos):
            t, g = byc[ch]
            d = np.abs(t - pos); m = d.min()
            near.append(set(g[d == m]) if m <= 500_000 else set())
        agree = float(np.mean([a == set(b) for a, b in zip(near, L.nearest1)]))
        maf = L.lead_maf.astype(float)
        tc = L.trait_class.fillna("none"); share = tc.value_counts(normalize=True)
        tc = tc.where(tc.isin(share.index[share >= 0.01]), "other")
        X = pd.DataFrame({"a": np.log10(L.d_nearest_tss + 1.0), "b": np.log(L.n_candidates.astype(float)), "c": L.gene_density_100kb.astype(float),
                          "d": maf.fillna(maf.median()), "e": maf.isna().astype(float), "f": np.log(L.cs_size.clip(lower=1).astype(float)),
                          "g": np.log10(L.cs_width + 1.0)})
        X = pd.concat([X, pd.get_dummies(tc, drop_first=True, dtype=float)], axis=1)
        X = sm.add_constant((X - X.mean()) / X.std(ddof=0).replace(0, 1))
        B = json.load(open(OUT / f"B_{u}.json"))
        res = {"nearest1_identical_share": agree, "sources": {}}
        for s in SRC:
            calls = L[f"call_{s}"].tolist()
            lab = np.array([len(x) == 1 for x in calls])
            if lab.sum() < 5:
                continue
            y = np.array([(1.0 / len(n)) if (len(x) == 1 and x[0] in n) else 0.0 for x, n in zip(calls, near)])
            raw = float(y[lab].mean())
            p = sm.GLM(lab.astype(float), X, family=sm.families.Binomial()).fit().predict(X)
            w = 1.0 / np.clip(p[lab], 1e-6, 1); w = np.minimum(w, np.quantile(w, 0.99))
            ipw = float(np.sum(w * y[lab]) / np.sum(w))
            b = B["sources"].get(s, {})
            pr = b.get("nearest1_raw", {}).get("est"); pi = b.get("nearest1_ipw", {}).get("est")
            res["sources"][s] = {"raw_indep": round(raw, 4), "raw_pipeline": pr, "ipw_indep": round(ipw, 4), "ipw_pipeline": pi,
                                 "raw_match": pr is not None and abs(raw - pr) < 1e-4, "ipw_within_1pp": pi is not None and abs(ipw - pi) <= 0.01}
        res["all_pass"] = bool(agree > 0.999 and all(v["raw_match"] and v["ipw_within_1pp"] for v in res["sources"].values()))
        out[u] = res
        print(u, json.dumps(res), flush=True)
    json.dump(out, open(OUT / "verify_B.json", "w"), indent=1)
    sys.exit(0 if all(v["all_pass"] for v in out.values()) else 1)


if __name__ == "__main__":
    main()
