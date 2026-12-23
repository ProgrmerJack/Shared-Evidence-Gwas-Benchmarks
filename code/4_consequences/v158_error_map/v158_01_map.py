"""v158_01 — the error map (results/v158_error_map/error_map.tsv: one row per wrong single GTEx call) and label-free counts; no GWAS credible set is read here. The rules for the GWAS overlap and for named examples
are fixed in v158_lib before this step runs. Also writes variants.parquet (error-map signal x pQTL credible-set variant, with a lead flag) for v158_02, and counts.json.
Run: RUN_LOG_DIR=logs/v158 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v158_01_map .venv/bin/python code/4_consequences/v158_error_map/v158_01_map.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v158_lib as M  # noqa: E402


def main():
    X = M.error_map(); M.OUT.mkdir(exist_ok=True); v = X[["set", "studyLocusId", "lead variant", "pQTL credible-set variants"]].explode("pQTL credible-set variants").rename(columns={"pQTL credible-set variants": "variantId"}).dropna(subset=["variantId"])
    lead = X[["set", "studyLocusId", "lead variant"]].rename(columns={"lead variant": "variantId"}); v = pd.concat([v[["set", "studyLocusId", "variantId"]], lead]).drop_duplicates().reset_index(drop=True)
    v = v.merge(lead.rename(columns={"variantId": "lv"}), on=["set", "studyLocusId"], how="left"); v["is_lead"] = v.variantId == v.lv; v = v.drop(columns="lv"); v.to_parquet(M.OUT / "variants.parquet", index=False)
    T = X.assign(**{"pQTL credible-set variants": X["pQTL credible-set variants"].map(len)}).rename(columns={"pQTL credible-set variants": "pQTL credible-set size (variants with an Open Targets id)"}); T.to_csv(M.OUT / "error_map.tsv", sep="\t", index=False)
    res = {"rules": M.__doc__, "rows (wrong single GTEx calls)": {s: int((X.set == s).sum()) for s in M.SETS}, "signals": int(X.studyLocusId.nunique()), "encoding genes": int(X["encoding gene"].nunique()), "called genes": int(X["called gene"].nunique()),
           "distinct (encoding, called) pairs": int(X[["encoding gene", "called gene"]].drop_duplicates().shape[0]), "lead variants (distinct)": int(X["lead variant"].nunique()), "lead variant missing": int(X["lead variant"].isna().sum()), "pQTL credible-set variants (distinct)": int(v.variantId.nunique()),
           "rows where another cohort names the called gene": int((X["other cohorts naming the called gene"] != "").sum()), "rows where the other bulk cohorts name the same wrong gene alone": int(X["other bulk cohorts name the same wrong gene alone"].sum()),
           "decidability": "not a test: a resource table and counts; no interval is estimated. The named-example go/no-go (at least 3 distinct GWAS loci meeting the rules in 'rules') is the only gate.", "go/no-go for named examples": "at least 3 distinct (error-map signal, GWAS trait) loci meeting the rules"}
    json.dump(res, open(M.OUT / "counts.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "rules"}, indent=1))


if __name__ == "__main__":
    main()
