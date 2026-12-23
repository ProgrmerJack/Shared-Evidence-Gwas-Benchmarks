"""v153_02 — outcome files for SMR (GCTA-COJO format: SNP A1 A2 freq b se p n) from the region extracts of v153_01, one per (study, chromosome), and the list of SMR runs. No label is read.
Columns: GWAS-SSF harmonised files (rsid, effect_allele, other_allele, beta, standard_error, effect_allele_frequency, p_value, odds_ratio, ci_lower, ci_upper, n) or the older harmonised
layout (hm_rsid, hm_effect_allele, hm_other_allele, hm_beta, hm_odds_ratio, hm_ci_lower, hm_ci_upper, hm_effect_allele_frequency, standard_error, p_value).
b = beta, else log(odds ratio); se = standard_error, else from the 95% interval of the odds ratio ((ln upper - ln lower) / 3.92), else |b| / z(p); a study that gives only z-scores gets
b = z / d with d = sqrt(2 f (1 - f) (n + z^2)) (SD units; Zhu et al. 2018 Nat Commun 9:224, PMC5768719, Methods, read 2026-12-19) and se = b / z = 1 / d; p = p_value, else 10^-(neg|minus)_log_10_p_value,
floored at 1e-300 (never dropped; FAILURES 2026-12-12); frequency NA when absent (SMR then skips the outcome's frequency check; on a v149 outcome file the SMR results were identical with
NA frequencies, checked 2026-12-19); n NA when absent. Rows without an rs id, b or a positive se are dropped and counted by reason; an rs id repeated in a study (multi-allelic) is dropped in
all its copies (as v149). Runs: loci of fetched studies on chromosomes 1-22 (the LD reference has no X) with at least one candidate that has an eQTLGen probe; probes = those candidates.
Writes data_cache/v153_disease_mr/ma/<studyId>/<chromosome>.ma, results/v153_disease_mr/{runs.parquet, ma_counts.json}. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v153_disease_mr/.
  Inputs: Data/smr_disease_outcomes/{regions,records}; results/v153_disease_mr/loci.parquet.
  Run: code/4_consequences/v153_disease_mr/run_build.sh ma (memory cap 5 GB).
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v153_disease_mr"; CACHE = REPO / "data_cache/v153_disease_mr"; DS = REPO / "Data/smr_disease_outcomes"
AUTO = [str(i) for i in range(1, 23)]


def num(s):
    return pd.to_numeric(s, errors="coerce")


def ma(st):
    x = pd.read_csv(DS / "regions" / f"{st}.tsv.gz", sep="\t", dtype=str, keep_default_na=False, na_values=["NA", "na", "", "NaN", "nan", "-"])
    old = "hm_chrom" in x
    g = (lambda a, b: x[a] if (old and a in x) else (x[b] if b in x else pd.Series(np.nan, index=x.index)))  # noqa: E731
    o = pd.DataFrame({"chrom": g("hm_chrom", "chromosome"), "SNP": g("hm_rsid", "rsid"), "A1": g("hm_effect_allele", "effect_allele"), "A2": g("hm_other_allele", "other_allele")})
    beta = num(g("hm_beta", "beta")); orr = num(g("hm_odds_ratio", "odds_ratio")); lo = num(g("hm_ci_lower", "ci_lower")); hi = num(g("hm_ci_upper", "ci_upper"))
    se = num(x["standard_error"]) if "standard_error" in x else pd.Series(np.nan, index=x.index); p = num(x["p_value"]) if "p_value" in x else pd.Series(np.nan, index=x.index)
    for c_ in ("neg_log_10_p_value", "minus_log_10_p_value"):
        if c_ in x:
            nl = num(x[c_]); p = p.where(p > 0, 10 ** -nl)
    c = {"rows": len(x), "layout": "pre-GWAS-SSF harmonised" if old else "GWAS-SSF harmonised"}
    b = beta.copy(); use_or = b.isna() & (orr > 0); b[use_or] = np.log(orr[use_or]); c["b_from_odds_ratio"] = int(use_or.sum())
    ci_se = (np.log(hi) - np.log(lo)) / 3.92; s2 = se.where(se > 0); k = s2.isna() & (ci_se > 0); s2[k] = ci_se[k]; c["se_from_interval"] = int(k.sum())
    p = p.clip(lower=1e-300); z = stats.norm.isf(p / 2); k2 = s2.isna() & b.notna() & (z > 0) & (b != 0); s2[k2] = (b.abs() / z)[k2]; c["se_from_p"] = int(k2.sum())
    o["freq"] = num(g("hm_effect_allele_frequency", "effect_allele_frequency")); o["n"] = num(x["n"]) if "n" in x else np.nan
    zc = next((c_ for c_ in ("z-score", "z_score", "zscore", "z") if c_ in x), None)  # z only: b and se in SD units from z, frequency and n (Zhu et al. 2018, PMC5768719)
    if zc:
        zz = num(x[zc]); d = np.sqrt(2 * o.freq * (1 - o.freq) * (o.n + zz ** 2)); k3 = b.isna() & s2.isna() & zz.notna() & (d > 0); b[k3] = (zz / d)[k3]; s2[k3] = (1 / d)[k3]; c["b_se_from_z_freq_n"] = int(k3.sum())
    o["b"] = b; o["se"] = s2; o["p"] = p; o["A1"] = o.A1.str.upper(); o["A2"] = o.A2.str.upper()
    bad = {"no rs id": ~o.SNP.fillna("").str.startswith("rs"), "no alleles": o.A1.isna() | o.A2.isna(), "no b": o.b.isna(), "no positive se": ~(o.se > 0), "no p": o.p.isna()}
    drop = np.zeros(len(o), bool)
    for k_, m in bad.items():
        c[f"dropped: {k_}"] = int((m & ~drop).sum()); drop |= m.to_numpy()
    o = o[~drop]; n0 = len(o); o = o.drop_duplicates(["SNP"], keep=False); c["dropped: repeated rs id"] = n0 - len(o); c["rows_kept"] = len(o); c["freq_missing"] = int(o.freq.isna().sum())
    return o, c


def main():
    L = pd.read_parquet(OUT / "loci.parquet"); recs = {p.stem: json.load(open(p)) for p in (DS / "records").glob("*.json") if not p.name.endswith(".error.json")}
    L = L[L.studyId.isin(set(recs)) & L.chromosome.isin(AUTO) & L.cand_probe.str.len().gt(0)]; C = {"studies": int(L.studyId.nunique()), "loci": len(L), "per_study": {}}; runs = []
    for st, g in L.groupby("studyId"):
        o, c = ma(st); C["per_study"][st] = c; (CACHE / "ma" / st).mkdir(parents=True, exist_ok=True)
        for ch, q in g.groupby("chromosome"):
            m = o[o.chrom.astype(str) == ch]
            if not len(m):
                continue
            f = CACHE / "ma" / st / f"{ch}.ma"; t = f.with_suffix(".ma.tmp"); m[["SNP", "A1", "A2", "freq", "b", "se", "p", "n"]].to_csv(t, sep=" ", index=False, na_rep="NA", float_format="%.6g")
            if f.exists() and f.read_bytes() == t.read_bytes():  # unchanged: keep the file an SMR run may be reading
                t.unlink()
            else:
                t.replace(f)
            runs.append({"studyId": st, "chromosome": ch, "loci": len(q), "probes": sorted(set().union(*q.cand_probe)), "ma_snps": len(m)})
    R = pd.DataFrame(runs); R.to_parquet(OUT / "runs.parquet", index=False)
    C.update({"runs": len(R), "loci_in_runs": int(R.loci.sum()), "probes_offered": int(R.probes.str.len().sum()), "studies_without_rows": sorted(set(L.studyId) - set(R.studyId)),
              "rows_kept_total": int(sum(v["rows_kept"] for v in C["per_study"].values())), "studies_by_layout": pd.Series([v["layout"] for v in C["per_study"].values()]).value_counts().to_dict(),
              "studies_with_se_from_interval_or_p": int(sum((v["se_from_interval"] + v["se_from_p"]) > 0 for v in C["per_study"].values())), "studies_without_freq": int(sum(v["freq_missing"] == v["rows_kept"] for v in C["per_study"].values()))})
    json.dump(C, open(OUT / "ma_counts.json", "w"), indent=1); print(json.dumps({k: v for k, v in C.items() if k != "per_study"}, indent=1))


if __name__ == "__main__":
    main()
