"""v119_03 — writes results/v119_external/SUMMARY.md from counts.json, matrix.json, heldout.json, posthoc.json, verify.json and defa_feasibility.json. No number is typed here.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v119_external/ (F31, F32); amendments named in its code: Amendment 26.
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v119_03_summary.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v119_03_summary.py
End of reproduction notes.
"""
from __future__ import annotations

import json
from pathlib import Path

R = Path(__file__).resolve().parents[3] / "results/v119_external"
J = {k: json.load(open(R / f"{k}.json")) for k in ("counts", "matrix", "heldout", "defa_feasibility", "posthoc")}
V = json.load(open(R / "verify.json")) if (R / "verify.json").exists() else None
M, H, C, D = J["matrix"], J["heldout"], J["counts"], J["defa_feasibility"]
f = lambda e, c=None: f"{e:+.2f} [{c[0]:.2f}, {c[1]:.2f}]" if c else f"{e:+.2f}"  # noqa: E731
fe = lambda x: f(x["est"], x["ci95"])  # noqa: E731
def reading():
    u, G, K = M["UKB"], M["FinnGen"], J["posthoc"]; p, z = u["primary"], u["release_25_12_same_rows"]; c = lambda q, k: f(q["cells"][k]["drop_pp"], q["cells"][k]["ci95"]); a, b = p["claim_A"]["quantities"], z["claim_A"]["quantities"]  # noqa: E731
    e = p["claim_A"]["estimates"]; w = H["arms"]["no_PQTLALL"]; e5 = z["claim_A"]["estimates"]
    return [
        f"- **Replicates: pQTL.** Without its pQTL features 26.12 loses {f(a['Dp_pp'], a['Dp_ci95_pp'])} on pQTL labels, {100 * a['frac']:.0f}% of its lead over nearest gene body ({a['A_F_pp']:+.1f} to {a['A_N_pp']:+.1f}), and {f(a['Di_pp'], a['Di_ci95_pp'])} on independent labels. 25.12 on the same rows: {f(b['Dp_pp'], b['Dp_ci95_pp'])}, {100 * b['frac']:.0f}%. All four 5-seed ensembles agree.",
        f"- **Replicates: coding variants.** Removing variant-effect features costs {c(p, 'VEP|coding_own')} on labels from a coding variant in the same signal (25.12: {c(z, 'VEP|coding_own')}). The interval is wide.",
        f"- **Does not replicate at a material size: eQTL and sQTL.** The losses are {c(p, 'EQTL|eqtl_coloc')} and {c(p, 'SQTL|sqtl_coloc')}: above 0, below the registered 2 points (25.12 on the same rows: {c(z, 'EQTL|eqtl_coloc')} and {c(z, 'SQTL|sqtl_coloc')}). This is why the word is 'holds in part' and not 'holds'.",
        f"- **Against the paper: there is no eQTL or sQTL lead to explain in 26.12.** The full model is {f(e['eqtl_coloc']['FULL-body']['diff_pp'], e['eqtl_coloc']['FULL-body']['ci95_pp'])} and {f(e['sqtl_coloc']['FULL-body']['diff_pp'], e['sqtl_coloc']['FULL-body']['ci95_pp'])} against nearest gene body on these labels (25.12: {f(e5['eqtl_coloc']['FULL-body']['diff_pp'], e5['eqtl_coloc']['FULL-body']['ci95_pp'])} and {f(e5['sqtl_coloc']['FULL-body']['diff_pp'], e5['sqtl_coloc']['FULL-body']['ci95_pp'])}). F4 is therefore a statement about 25.12.",
        f"- **Against the paper: on the official held-out set the pQTL features help, although its labels are not built from pQTLs.** Without them top-1 falls by {f(w['unweighted']['drop_pp'], w['unweighted']['drop_ci95_pp'])} per row and {f(w['per_association']['drop_pp'], w['per_association']['drop_ci95_pp'])} with each association counted once. Post hoc: {K['genes_with_net_loss']} of {K['genes']} genes lose, and two lipid genes ({', '.join(t['symbol'] for t in K['top_genes'][:2])}) carry most of it; without the three largest the loss is {K['drop_without_top3']['unweighted']:+.1f} and {K['drop_without_top3']['per_association']:+.1f}. With each gene counted once it is {f(K['equal_weight_per_gene'], K['equal_weight_per_gene_ci95'])}. So pQTL evidence is not worthless outside pQTL labels, and the paper should not say so.",
        f"- **General contrast.** S = {fe(p['contrasts']['S'])}; without the pQTL families {fe(p['S_without_pQTL_families'])}. Post hoc: from eQTL and sQTL alone {fe(K['S_eqtl_sqtl_only_UKB'])}, so outside pQTL it rests on the coding-variant cell.",
        f"- **Burden and coding labels are not independent of 26.12's training standard** (rare-variant genes are among its positives). Its lead there (coding_ind {f(e['coding_ind']['FULL-body']['diff_pp'], e['coding_ind']['FULL-body']['ci95_pp'])}, burden {f(e['burden']['FULL-body']['diff_pp'], e['burden']['FULL-body']['ci95_pp'])}) is not evidence from independent labels. The drops are not affected.",
        f"- **FinnGen** (secondary): {G['primary']['overall']}{' (seed-unstable)' if G['seed_unstable'] else ''}; pQTL loss {f(G['primary']['claim_A']['quantities']['Dp_pp'], G['primary']['claim_A']['quantities']['Dp_ci95_pp'])}, word '{G['primary']['claim_A']['quantities']['verdict']}' because only {sum(G['n'].get(l, 0) for l in ('coding_ind', 'burden', 'crispri'))} independent rows exist.",
        f"- **Limit.** The labels are frozen from 25.12 data; {100 * (1 - C['UKB']['evidence_of_called_gene']['eqtl_coloc']['eQTL H4>=0.8']):.0f}% of eQTL and {100 * (1 - C['UKB']['evidence_of_called_gene']['sqtl_coloc']['sQTL H4>=0.8']):.0f}% of sQTL calls no longer have a 26.12 colocalisation. That does not explain the small losses: on the rows that keep it (post hoc) they are {fe(K['UKB_eqtl_coloc_kept_in_26_12']['drop'])} and {fe(K['UKB_sqtl_coloc_kept_in_26_12']['drop'])}, still below 2 points. Labels rebuilt from 26.12 colocalisations would be a new test.",
        "- **DEFA** could not be tested; see below."]


o = ["# External check of the evidence-sharing result: L2G 26.12 and DEFA (v119)", "",
     "Generated by code/2_evidence_sharing/v108_v119_l2g_refits/v119_03_summary.py; do not edit.", "",
     f"**Registered decision (UKB, L2G 26.12): {M['registered_decision_UKB']}**", "",
     f"**DEFA: {D['verdict']}**", "", "Percentage points with 95% gene-cluster bootstrap intervals unless stated.", "",
     "## Reading", "", *reading(), "", "## Checks before any decision", "",
     f"- Released classifier = refit on train + test rows with association-unit weights (xgboost {M['xgboost']}): largest score difference {M['refit_train_plus_test_max_abs_diff']:g}. It has therefore seen the official held-out rows.",
     f"- Refit on train.parquet alone reproduces the three published held-out top-1 and average-precision values: {H['published_reproduced']}.",
     f"- Released model on the downloaded feature matrix against platform scores: {M['G0b']['pairs_with_published_score']:,} pairs, largest difference {M['G0b']['max_abs_diff']:.1e}.",
     f"- Panel mapping: {C['mapped_sets']['exact']:,} of {C['mapped_sets']['panel']:,} credible sets found in 26.12 by study, lead variant and fine-mapping method.", ""]
for u in ("UKB", "FinnGen"):
    r = M[u]; p = r["primary"]; ls = list(r["n"]); order = [l for l in ("pqtl_coloc", "eqtl_coloc", "sqtl_coloc", "coding_own", "coding_ind", "burden", "crispri") if l in ls]
    o += [f"## {u}", "", f"Outcome: **{p['overall']}**; claim A (pQTL): {p['claim_A']['quantities']['verdict']}; claim B (matrix): {p['decision']}" + ("" if u == "UKB" else " (descriptive; seed-unstable)" if r["seed_unstable"] else " (descriptive)") + f". {p['n_clusters']} gene clusters. Chromosome-held-out FULL names the released top gene on {100 * r['G1_FULL_equals_released_top']:.1f}% of rows.", "",
          "Drop in accuracy when a family is removed (S shared, P partly shared, unmarked disjoint):", "",
          "| family removed | " + " | ".join(f"{l} (n {r['n'][l]})" for l in order) + " |", "|" + "---|" * (len(order) + 1)]
    for k in M["families"]:
        o.append(f"| {k} | " + " | ".join({"SHARED": "**S** ", "PARTLY": "P ", "DISJOINT": ""}[p["cells"][f"{k}|{l}"]["class"]] + f(p["cells"][f"{k}|{l}"]["drop_pp"], p["cells"][f"{k}|{l}"]["ci95"]) for l in order) + " |")
    z = r["release_25_12_same_rows"]; q = r["union_training"]["contrasts"]
    o += ["", "| contrast | 26.12 (registered) | 26.12 without crispri | mean of single fits (clusters and seeds resampled) | 26.12 trained on train + test | 25.12 on the same rows |", "|---|---|---|---|---|---|"]
    for k in p["contrasts"]:
        o.append(f"| {k} | {fe(p['contrasts'][k])} | {fe(p['contrasts_without_crispri'][k]) if 'contrasts_without_crispri' in p else ''} | {fe(r['single_fit_average'][k])} | {fe(q[k])} | {fe(z['contrasts'][k])} |")
    for k in ("S_without_pQTL_families", "S_sharing_families_only"):
        o.append(f"| {k} | {fe(p[k])} | | | | {fe(z[k])} |")
    o += ["", "Claim A, advantage over nearest gene body with and without all six pQTL features:", "", "| run | pQTL labels: FULL | pQTL labels: no pQTL | lost | share lost | independent labels: lost | word |", "|---|---|---|---|---|---|---|"]
    def qa(n, a):
        o.append(f"| {n} | {a['A_F_pp']:+.2f} | {a['A_N_pp']:+.2f} | {f(a['Dp_pp'], a['Dp_ci95_pp'])} | {100 * a['frac']:.0f}% | {f(a['Di_pp'], a['Di_ci95_pp'])} | {a['verdict']} |")
    qa("26.12 (registered)", p["claim_A"]["quantities"]); qa("26.12 trained on train + test", r["union_training"]["claim_A"]); qa("26.12, new 26.12 training genes kept", r["sens_keep_new_positives"]["claim_A"]["quantities"])
    qa("26.12, no gene of the effector list", r["sens_no_effector_list_gene"]["claim_A"]["quantities"]); qa("25.12 on the same rows", z["claim_A"]["quantities"])
    e = p["claim_A"]["estimates"]; o += ["", "Advantage over nearest gene body by label (26.12): " + "; ".join(f"{l} FULL {f(e[l]['FULL-body']['diff_pp'], e[l]['FULL-body']['ci95_pp'])}, no pQTL {f(e[l]['NOPQTL-body']['diff_pp'], e[l]['NOPQTL-body']['ci95_pp'])}, released {f(e[l]['REL-body']['diff_pp'], e[l]['REL-body']['ci95_pp'])}" for l in order + ["INDEP"] if l in e) + ".",
          "", "Evidence-disjoint score (D2: shared and partly shared families removed) against nearest gene body:", "", "| label | top-1 % FULL / D2 / cS2G / body / TSS | FULL - body | D1 - body | D2 - body |", "|---|---|---|---|---|"]
    for l in order:
        k = r["ranking"][l]; o.append(f"| {l} (D1 {k['D1_arm']}, D2 {k['D2_arm']}) | " + " / ".join(f"{k['acc'][a]:.1f}" for a in ("FULL", "D2", "cS2G", "body", "TSS")) + f" | {fe(k['vs']['FULL-body'])} | {fe(k['vs']['D1-body'])} | {fe(k['vs']['D2-body'])} |")
    o += ["", "Seed spread:", "", f"| run | overall | claim B | claim A | S | W3 | lost on pQTL / eQTL / sQTL / coding_own labels |", "|---|---|---|---|---|---|---|"]
    sd = lambda b: " / ".join(f"{b['shared_drops'].get(x, float('nan')):.1f}" for x in ("PQTL|pqtl_coloc", "EQTL|eqtl_coloc", "SQTL|sqtl_coloc", "VEP|coding_own"))  # noqa: E731
    for i, b in enumerate(r["blocks"]):
        o.append(f"| seeds {5 * i + 1}-{5 * i + 5} | {b['overall']} | {b['decision']} | {b['claim_A']['verdict']} | {fe(b['contrasts']['S'])} | {fe(b['contrasts']['W3'])} | {sd(b)} |")
    s1 = r["single_seeds"]; cnt = lambda g: ", ".join(f"{k} {n}" for k, n in sorted({x: sum(g(b) == x for b in s1) for x in {g(b) for b in s1}}.items(), key=lambda t: -t[1]))  # noqa: E731
    S1 = [b["contrasts"]["S"]["est"] for b in s1]; o += ["", f"Twenty single seeds: overall {cnt(lambda b: b['overall'])}; claim B {cnt(lambda b: b['decision'])}; claim A {cnt(lambda b: b['claim_A']['verdict'])}; S from {min(S1):.2f} to {max(S1):.2f}.",
          f"Row sensitivities: new 26.12 training genes kept: {r['sens_keep_new_positives']['overall']} ({r['sens_keep_new_positives']['decision']}), S {fe(r['sens_keep_new_positives']['contrasts']['S'])}; no gene of the effector list: {r['sens_no_effector_list_gene']['overall']} ({r['sens_no_effector_list_gene']['decision']}), S {fe(r['sens_no_effector_list_gene']['contrasts']['S'])}. 25.12 on the same rows (seed 777): {z['overall']} ({z['decision']}).", ""]
o += ["## Official held-out set (trained on train.parquet only; descriptive)", "", f"{H['n_positive_rows']:,} positive rows, {H['n_credible_sets']:,} credible sets, {H['n_positive_genes']} positive genes in {H['n_gene_clusters']} gene clusters. {H['positives_with_cis_pqtl_h4_ge_0.8']} positives have a colocalised cis-pQTL, {H['positives_with_trans_pqtl_h4_ge_0.8']} a trans-pQTL.", "",
      "| arm | top-1 unweighted | drop | unit-weighted | drop | per association | drop | AP unweighted | seeds (unweighted top-1) |", "|---|---|---|---|---|---|---|---|---|"]
for a, r in H["arms"].items():
    c = [f"{100 * r[w]['ensemble']:.1f} | " + (f(r[w]["drop_pp"], r[w]["drop_ci95_pp"]) if "drop_pp" in r[w] else "") for w in ("unweighted", "unit_weighted", "per_association")]; x = [100 * v for v in r["unweighted"]["seeds"]]
    o.append(f"| {a} | " + " | ".join(c) + f" | {r['unweighted']['ap_ensemble']:.3f} | {min(x):.1f} to {max(x):.1f} |")
w = H["released_classifier_on_heldout_top1"]; o += ["", "Published: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in H["published_top1"].items()) + ". The released classifier scores " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in w.items()) + " on the same rows, because it was refitted on them; it must not be used for a held-out evaluation.", "",
      "## DEFA", "", *[f"- {x}" for x in D["reasons"]], "", "What the preprint already shows (read in full):", "", *[f"- {x}" for x in D["already_shown"]], "", "What it does not show:", "", *[f"- {x}" for x in D["not_shown"]], "", "## Verification (v119_02, separate code)", ""]
if V:
    o += [f"All checks pass: **{V['all_match']}**. Tests: {V['tests']}."] + [f"- {u}: rows identical {V[u]['rows_identical']}; words {V[u]['words']} (match {V[u]['words_match']}); largest difference in estimates {V[u]['max_abs_diff_estimates_pp']:.3f} pp, in interval ends {V[u]['max_abs_diff_ci_pp']:.2f} pp; rows with the same top gene {min(V[u]['share_of_rows_with_identical_pick'].values()):.4f} or more." for u in ("UKB", "FinnGen") if u in V] + [f"- Held-out loss without pQTL features: {f(V['heldout']['drop_without_pqtl_pp'], V['heldout']['ci95'])} against {f(V['heldout']['main'], V['heldout']['main_ci95'])}.", "- Not recomputed: single seeds and 5-seed ensembles, train + test arms, row sensitivities, post hoc results. No independent review was run."]
else:
    o.append("NOT RUN YET.")
open(R / "SUMMARY.md", "w").write("\n".join(o) + "\n"); print("written", len(o))
