"""v109_01 — Amendment 17: old (archive/pre_A17_crispri) vs new (results/) for every registered output that uses the K562
CRISPRi labels. Lists every registered decision word with a changed flag, then the key numbers. No number is typed.
Writes results/v109_crispri_fix/compare.json and SUMMARY.md.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v109_crispri_fix/ (no finding cites this folder directly); amendments named in its code: Amendment 17.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v109_01_compare.py  (logged runtime 0 s, logs/v100/v109_01_compare.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v109_01_compare.py
End of reproduction notes.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
OLD, NEW = REPO / "archive/pre_A17_crispri/results", REPO / "results"
OUT = NEW / "v109_crispri_fix"
DEC_KEYS = {"decision", "verdict", "convergent", "primary_decision", "verdict_primary", "primary_decision_UKB", "positivity_violated",
            "decays", "passes", "sum_le_1"}
FILES = ["v102/B_UKB.json", "v102/B_FinnGen.json", "v102/A.json", "v104/e1_accuracy.json", "v104/e1.json", "v104/e2.json",
         "v105/p2_accuracy.json", "v105/p2.json", "v106/p3.json", "v107/matched.json", "v107/gamma.json", "v108/analyses.json"]


def walk(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in DEC_KEYS:
                for p, x in (walk(v, path + (k,)) if isinstance(v, dict) else [(path + (k,), v)]):
                    yield p, x
            else:
                yield from walk(v, path + (k,))
    elif path and any(k in DEC_KEYS for k in path):
        yield path, o


def get(d, p):
    for k in p.split("/"):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def f(x):
    if isinstance(x, list):
        return "[" + ", ".join(f(v) for v in x) + "]"
    return "-" if x is None else (f"{x:.4g}" if isinstance(x, float) else str(x))


ROWS = []
for u in ("UKB", "FinnGen"):
    b = f"v102/B_{u}.json"
    ROWS += [("B", f"{u} crispri single-call loci", b, "sources/crispri/n_single_call"),
             ("B", f"{u} crispri raw", b, "sources/crispri/nearest1_raw/est"), ("B", f"{u} crispri IPW", b, "sources/crispri/nearest1_ipw/est"),
             ("B", f"{u} crispri IPW 95% CI", b, "sources/crispri/nearest1_ipw/ci95"), ("B", f"{u} pooled IPW", b, "pooled_nearest1/ipw/pooled"),
             ("B", f"{u} pooled IPW 95% CI", b, "pooled_nearest1/ipw/pooled_ci95"), ("B", f"{u} pooled raw", b, "pooled_nearest1/raw/pooled"),
             ("B", f"{u} heterogeneity P (IPW)", b, "pooled_nearest1/ipw/Q_p"), ("B", f"{u} max deviation", b, "pooled_nearest1/ipw/max_abs_dev_from_pooled"),
             ("B", f"{u} gene-body pooled IPW", b, "pooled_nearest_body/ipw/pooled"),
             ("B", f"{u} post hoc (b) pooled IPW", b, "POSTHOC_b_convergence_on_sources_without_positivity_violation/pooled_nearest1/ipw/pooled"),
             ("B", f"{u} post hoc (b) P (IPW)", b, "POSTHOC_b_convergence_on_sources_without_positivity_violation/pooled_nearest1/ipw/Q_p")]
    for m in ("l2g_top", "cs2g_top"):
        for blk in ("crispri", "POOLED", "POOLED_POSTHOC_excl_coding"):
            for k in ("n", "diff_pp", "ci95_pp"):
                ROWS.append(("A", f"{u} {m} {blk} {k}", "v102/A.json", f"{u}/{m}/{blk}/{k}"))
for r in ("r1", "r2", "r3", "r4"):
    ROWS += [("E1", f"a ({r})", "v104/e1_accuracy.json", f"pooled/{r}/est"), ("E1", f"RS_true ({r})", "v104/e1.json", f"primary/rs_true/{r}/est")]
ROWS += [("E1", "consistency Wald P", "v104/e1.json", "primary/consistency/p"), ("E1", "S1 crispri-only Wald P", "v104/e1.json", "sensitivities/S1_crispri/consistency/p"),
         ("E2", "conditional Wald P (registered)", "v104/e2.json", "tests/S7_weighted_cond/p"), ("E2", "unconditional Wald P", "v104/e2.json", "tests/S7_weighted_uncond/p"),
         ("E2", "crispri coefficient", "v104/e2.json", "tests/S7_weighted_cond/coef/crispri")]
for k in ("a_L_disc", "a_other_disc", "a_conc", "D_pred", "D_pred_ci95"):
    ROWS.append(("P2", f"L2G vs TSS {k} (registered pool)", "v105/p2.json", f"pairs/L2G_vs_TSS/prediction/NC/{k}"))
ROWS.append(("P2", "D_obs (label-independent)", "v105/p2.json", "pairs/L2G_vs_TSS/D_obs/est"))
ROWS.append(("P3", "UKB theta", "v106/p3.json", "UKB/theta"))
for p in ("pqtl_coloc|coding_ind", "pqtl_coloc|crispri"):
    for k in ("n", "agree", "ci95", "pred_single_causal"):
        ROWS.append(("P3", f"UKB {p} {k}", "v106/p3.json", f"UKB/pairs/{p}/{k}"))
for u in ("UKB", "FinnGen"):
    for blk in ("POOLED", "crispri", "POOLED_POSTHOC_excl_coding"):
        ROWS.append(("M", f"{u} {blk} n", "v107/matched.json", f"{u}/primary_with_L2G_exclusions/{blk}/n"))
        for c in ("L2G-body", "cS2G-body", "L2G-TSS", "cS2G-TSS", "body-TSS"):
            for k in ("diff_pp", "ci95_pp"):
                ROWS.append(("M", f"{u} {blk} {c} {k}", "v107/matched.json", f"{u}/primary_with_L2G_exclusions/{blk}/{c}/{k}"))
for u in ("UKB", "FinnGen"):
    for s in ("crispri", "POOLED_inverse_variance"):
        for k in ("G_at_point", "G_at_lower", "G_at_upper"):
            ROWS.append(("gamma", f"{u} {s} {k}", "v107/gamma.json", f"{u}/{s}/{k}"))
for m in ("L2G", "cS2G"):
    for k in ("D_pp", "ci95_pp", "minus_body_vs_pqtl_label_pp", "minus_body_vs_independent_label_pp"):
        ROWS.append(("P0b", f"UKB {m} {k}", "v108/analyses.json", f"P0b/UKB/primary/{m}/{k}"))
ROWS += [("P0b", "UKB loci (>= 2 labels)", "v108/analyses.json", "P0b/UKB/n_loci"), ("P0b", "UKB loci (pQTL + independent)", "v108/analyses.json", "P0b/UKB/primary/n"),
         ("P1a", "rows", "v108/analyses.json", "P1a/n"), ("P1a", "gap_pp", "v108/analyses.json", "P1a/gap_pp")]
for s in ("coding_in_cs", "intragenic_noncoding", "intergenic"):
    for k in ("n", "body_minus_TSS_pp", "ci95_pp", "contribution_pp"):
        ROWS.append(("P1a", f"{s} {k}", "v108/analyses.json", f"P1a/strata/{s}/{k}"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    O = {x: json.load(open(OLD / x)) for x in FILES}; N = {x: json.load(open(NEW / x)) for x in FILES}
    dec = []
    for x in FILES:
        o, n = dict(walk(O[x])), dict(walk(N[x]))
        for k in sorted(set(o) | set(n), key=str):
            dec.append({"file": x, "key": "/".join(map(str, k)), "old": o.get(k), "new": n.get(k), "changed": o.get(k) != n.get(k)})
    rows = [{"block": b, "quantity": q, "file": fl, "key": p, "old": get(O[fl], p), "new": get(N[fl], p)} for b, q, fl, p in ROWS]
    missing = [r["quantity"] for r in rows if r["old"] is None and r["new"] is None]
    ch = [d for d in dec if d["changed"]]
    json.dump({"decisions_compared": len(dec), "decisions_changed": ch, "rows": rows, "missing": missing}, open(OUT / "compare.json", "w"), indent=1)
    L = ["# Amendment 17 — K562 CRISPRi labels restricted to decreases: old vs new (generated by v109_01_compare.py)", "",
         f"Decision and check words compared: {len(dec)}; changed: {len(ch)}.", ""]
    L += [f"- {d['file']} :: {d['key']}: {d['old']} -> {d['new']}" for d in ch] + ["", "| block | quantity | old | new |", "|---|---|---|---|"]
    L += [f"| {r['block']} | {r['quantity']} | {f(r['old'])} | {f(r['new'])} |" for r in rows if r["quantity"] not in missing]
    (OUT / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print("\n".join(L)); print("missing keys:", missing)


if __name__ == "__main__":
    main()
