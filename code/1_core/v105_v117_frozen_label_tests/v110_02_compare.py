"""v110_02 — Amendment 18: old (results/v100_corrected, results/v102/C.json) vs new (results/v100_crispri_fix) for every
affected headline. No number typed. Run with V100_CRISPRI_FIX=1. Writes compare.json and OLD_VS_NEW.md in the new folder.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v100_crispri_fix, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/Train_FLAMES.ipynb, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v110_02_compare.py  (logged runtime 1 s, logs/A18/v110_02_compare.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v110_02_compare.py
End of reproduction notes.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
import v100_21_b3_census as B3C  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
O, N = REPO / "results/v100_corrected", REPO / "results/v100_crispri_fix"


def J(d, n):
    return json.load(open(d / n))


def diff(x):
    return f"{x['est_pp']:+.1f} [{x['ci95_pp'][0]:+.1f}, {x['ci95_pp'][1]:+.1f}]"


def holds(d):
    out = {}
    for l in open(d / "SUMMARY.md"):
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if l.startswith("| ") and len(c) == 4 and c[0][:1].isdigit():
            out["claim " + c[0][0]] = (c[3], c[1])
    return out


def both(f):
    return f(O), f(N)


def main():
    R = []
    add = lambda b, q, f: R.append((b, q, *map(str, both(f))))  # noqa: E731
    P = "stats_finngen__L2G_int.json"
    for k in ("n_loci", "n_rows", "n_components"):
        add("benchmark", k, lambda d, k=k: J(d, P)[k])
    for k in ("n_positive_genes", "pct_positive_genes_reused_ge2"):
        add("benchmark", k, lambda d, k=k: round(J(d, P)["reuse"][k], 1))
    for j, n in (("L2G_int", "primary (L2G-integrated)"), ("ABC_int", "ABC-integrated"), ("cS2G_int", "cS2G-integrated"), ("logistic_L2G", "logistic")):
        add("claim 1", f"LOLO - LOGO top-1, {n} (pp)", lambda d, j=j: diff(J(d, f"stats_finngen__{j}.json")["differences"]["LOLO_minus_LOGO"]))
    for k in ("LOGO_minus_untrained_distance", "LOGO_minus_untrained_L2G_raw"):
        add("claim 1", f"primary model, {k} (pp)", lambda d, k=k: diff(J(d, P)["differences"][k]))
    for s in ("LOLO", "LOGO", "untrained_distance"):
        add("claim 1", f"top-1 {s}", lambda d, s=s: json.dumps(J(d, P)["top1"][s])[:60])
    for i in range(1, 6):
        add(f"claim {i}", "registered verdict", lambda d, i=i: holds(d)[f"claim {i}"][0])
        add(f"claim {i}", "summary line", lambda d, i=i: holds(d)[f"claim {i}"][1].replace("|", "/"))
    sub = lambda d: dict(re.findall(r"([\w -]+): LOCO-LOGO .*?\[((?:not )?met)\]", holds(d)["claim 4"][1]))  # noqa: E731
    for m in sub(O):
        add("claim 4", f"per-benchmark verdict:{' ' + m.strip()}", lambda d, m=m: sub(d)[m])
    for k in ("1", "2", "3-4", ">=5"):
        add("A3 dose-response", f"reuse {k} (pp)", lambda d, k=k: diff(J(d, "a3_reuse_dose_response.json")["bins"][k]["inflation"]))
    add("A3 dose-response", "Spearman rho", lambda d: J(d, "a3_reuse_dose_response.json")["spearman_rho"])
    add("A3 dose-response", "pp per doubling", lambda d: diff({**J(d, "a3_reuse_dose_response.json")["ols_slope_per_log2_reuse_pp"], "ci95_pp": J(d, "a3_reuse_dose_response.json")["ols_slope_per_log2_reuse_pp"]["ci95_pp_cluster_robust"]}))
    for b in ("design_A_within_unique_subset", "design_B_train_all_eval_unique"):
        for p in (0, 1):
            add("claim 5", f"{b[:8]} {['FinnGen', 'ENCODE-rE2G'][p]} (n; pp)", lambda d, b=b, p=p: (lambda x: f"{x['n_loci']}; {x['adv_pp']:+.1f} {x['ci95_pp']}")(J(d, "claim5_deployment.json")[b]["per_benchmark"][p]))
        add("claim 5", f"{b[:8]} pooled (n; pp)", lambda d, b=b: (lambda x: f"{x['n_loci']}; {x['adv_pp']:+.1f} {x['ci95_pp']}")(J(d, "claim5_deployment.json")[b]["pooled"]))
    C = lambda d: json.load(open(REPO / "results/v102/C.json" if d == O else N / "C.json"))  # noqa: E731
    for s in ("ENCODE-rE2G (coding-signal)", "FinnGen CRISPRi", "FLAMES ExWAS", "POOLED"):
        add("C (PoPS - nearest)", f"{s} (n; pp)", lambda d, s=s: (lambda x: f"{x['n_discordant']}; {x['diff_pp']:+.2f} {x['ci95_pp']}")({**C(d)["per_source"], "POOLED": C(d)["POOLED"]}[s]))
    add("C (PoPS - nearest)", "registered decision", lambda d: C(d)["POOLED"]["decision"])
    fr = B3C.bench_frames()
    for k in fr:
        add("census prediction (post hoc)", f"{k} predicted LOLO inflation (pp)", lambda d, k=k: "{1:.1f} [{2:.1f}, {3:.1f}]".format(*B3C.predict(fr[k], J(d, "a3_reuse_dose_response.json"))))
    add("B1 projection (planning)", "OT gold-standard union, FinnGen-noise ratio by loci / components", lambda d: (lambda x: f"{x['ratio_by_loci']} / {x['ratio_by_components']}")(J(d, "b1/b1_decidability_counts.json")["benchmarks"]["OT_GS_union"]["projection"]["FinnGen"]))
    dec = [r for r in R if "verdict" in r[1] or "decision" in r[1]]
    ch = [r for r in dec if r[2] != r[3]]
    json.dump({"rows": R, "decisions": dec, "decisions_changed": ch}, open(N / "compare.json", "w"), indent=1)
    L = ["# Amendment 18 — v100 FinnGen labels restricted to CRISPRi decreases: old vs new (generated by v110_02_compare.py)", "",
         f"Registered verdicts and sub-verdicts compared: {len(dec)}; changed: {len(ch)}.", ""] + [f"- {r[0]}, {r[1]}: {r[2]} -> {r[3]}" for r in ch]
    L += ["", "| block | quantity | old | new |", "|---|---|---|---|"] + ["| " + " | ".join(r) + " |" for r in R]
    (N / "OLD_VS_NEW.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
