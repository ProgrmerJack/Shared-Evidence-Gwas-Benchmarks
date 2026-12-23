"""v126_07 — results/v126_headline/SUMMARY.md from corrected/*.json (Note 33a; these numbers lead), headline.json, verify.json, reach.json, l2g2612.json, counts.json. No result is typed here.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_07_summary.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_07_summary.py
End of reproduction notes.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]; D = REPO / "results/v126_headline"
c = lambda e: f"{e['est']:+.1f} [{e['ci95'][0]:.1f}, {e['ci95'][1]:.1f}]" if e else "too few rows"  # noqa: E731
NM = {"strict_clean": "PRIMARY: strict, no biobank participants", "wide_clean": "Wide, no biobank participants", "strict": "Strict, biobank studies kept", "wide": "Wide, biobank studies kept"}


def rd(f):
    return json.load(open(D / f)) if (D / f).exists() else None


def corrected(Q, V, F, N0, H, VR, N26):
    """Lead section: the numbers of Note 33a, the checks that can speak against them, and the checks made after the outcome was read."""
    o = lambda s: (Q[s]["L2G_and_raw_cS2G"]["L2G"]["all_QTL"], Q[s]["cS2G"]["minus_random_label_expectation"], Q[s]["cS2G"]["both_versions_answer"]); a, b, e = o("strict_clean"); w = Q["strict_clean"]["words"]; r = H["strict_clean"]["registered"]["L2G"]["all_QTL"]
    L = [f"**Joint decision (corrected, fixed before any outcome was read): {w['joint']}**  ", f"**L2G (all 12 QTL features): {c(a['overstatement'])} -> {w['L2G']}**; QTL-built labels {c(a['shared'])}, other labels {c(a['non_shared'])}; as registered {c(r['overstatement'])}, {r['word']}  ", f"**cS2G (GTEx eQTL strategy), random-label expectation removed: {c(b['overstatement'])} -> {w['cS2G']}**; GTEx labels {c(b['shared'])}, other labels {c(b['non_shared'])}; only loci answered with and without GTEx {c(e['overstatement'])}, {e['word']}", "", f"Independent recomputation: corrected {'VERIFIED' if V and V['all_match'] else 'NOT VERIFIED'} (v126_09), registered {'VERIFIED' if VR and VR['all_match'] else 'NOT VERIFIED'} (v126_06).", "",
         "| set | rows QTL-built (pQTL / sQTL / eQTL) | rows reference (burden / CRISPRi / metabolite) | L2G: QTL-built | L2G: other | L2G overstatement | cS2G overstatement | cS2G, both answer | joint |", "|---" * 9 + "|"]
    for s in NM:
        x, y, z = o(s); n = Q[s]["L2G_and_raw_cS2G"]["n"]; L.append(f"| {NM[s]} | {n['pqtl_coloc']} / {n['sqtl_coloc']} / {n['eqtl_coloc']} | {n['burden']} / {n['crispri']} / {n['metabolite']} | {c(x['shared'])} | {c(x['non_shared'])} | **{c(x['overstatement'])}** | **{c(y['overstatement'])}** | {c(z['overstatement'])} | {Q[s]['words']['joint']} |")
    K = rd("corrected/coincidence.json")
    if K:
        K = K["note33a_labels"]; x = K["strict_clean"]["L2G"]; y = K["strict_clean"]["cS2G_random_expectation_removed"]; L[3:3] = [f"**To be quoted with the headline (post hoc, Note 33b): about {100 * K['strict_clean']['chance_share']['burden']:.0f}% of the burden reference labels could be coincidental.** Corrected for it: L2G {c(x['correction']['overstatement'])}, cS2G {c(y['correction']['overstatement'])}; only traits with at most 25% coincidental labels: L2G {c(x['filter']['overstatement'])}, cS2G {c(y['filter']['overstatement'])}. No word changes.  "]
        L += ["", "Coincidental labels in the reference (post hoc, Note 33b; CRISPRi has no estimate and counts as 0):", "", "| set | coincidental share, burden / metabolite | burden rows passing the filter | L2G, filter | L2G, correction | L2G, both | cS2G, filter | cS2G, correction | L2G lower bound reaches 0 at a share of |", "|---" * 9 + "|"]
        for s in NM:
            x, y = K[s]["L2G"], K[s]["cS2G_random_expectation_removed"]; h = K[s]["rows_kept_by_filter"]["burden"]; L.append(f"| {NM[s]} | {100 * K[s]['chance_share']['burden']:.0f}% / {100 * K[s]['chance_share']['metabolite']:.0f}% | {h[0]} of {h[1]} | " + " | ".join(c(z[v].get("overstatement")) for z, v in ((x, "filter"), (x, "correction"), (x, "filter_and_correction"), (y, "filter"), (y, "correction"))) + f" | {100 * x.get('share_at_which_lower_bound_reaches_0', 1):.0f}% |")
        L += [""] + [f"- Same loci, two labels, reference rows passing the filter, {NM[s]}: {z['loci']} loci, difference {c(z.get('difference'))} (all reference rows: {c(K[s]['same_loci']['all']['every'].get('difference'))})" for s in NM for z in [K[s]["same_loci"]["reference_rows_passing_filter"]["every"]]]
    L += ["", "L2G by evidence family and by label type:", "", "| set | pQTL evidence, pQTL labels | eQTL, eQTL labels | sQTL, sQTL labels | all QTL, without pQTL labels | all QTL against burden alone | CRISPRi alone | metabolite alone | control: shuffled QTL features |", "|---" * 9 + "|"]
    for s in NM:
        z = Q[s]["L2G_and_raw_cS2G"]["L2G"]; L.append(f"| {NM[s]} | " + " | ".join(c(z[k]["overstatement"]) for k in ("pQTL", "eQTL", "sQTL")) + " | " + " | ".join(c(z["all_QTL"][k]) for k in ("overstatement_without_pqtl_labels", "overstatement_against_burden_alone", "overstatement_against_crispri_alone", "overstatement_against_metabolite_alone")) + f" | {c(z['NOISE_control']['overstatement'])} |")
    L += ["", "Is it the labels, or the loci they sit at?", "", "| set | L2G, reference given the same share of loci with a pQTL colocalisation (reference rows with / without) | cS2G, only loci with a GTEx link | same loci, two labels: loci | difference | word |", "|---" * 6 + "|"]
    for s in NM:
        m, k, t = Q[s]["L2G_opportunity_matched"], Q[s]["cS2G_loci_with_a_GTEx_link"]["minus_random_label_expectation"], Q[s]["both_label_types"]; L.append(f"| {NM[s]} | {c(m.get('overstatement'))} ({m['reference_rows'][0]} / {m['reference_rows'][1]}) | {c(k.get('overstatement'))} | {t['loci']} | {c(t.get('difference'))} | {t.get('word', '')} |")
    L += ["", "When QTL features change the gene L2G names (rows where the pick changes; new gene right, old gene right, neither):", ""] + [f"- {NM[s]}, {l}: {x['changed']} of {x['rows']}; {x['new_right']:.1f}, {x['old_right']:.1f}, {x['neither']:.1f}" + (f"; new - old {c(x['new_minus_old'])}" if "new_minus_old" in x else "") for s in ("strict_clean", "wide_clean") for l, x in Q[s]["override"].items() if "labels" in l]
    L += ["", "Share of 200 random-label draws with an overstatement word (should be about 2.5%): " + "; ".join(f"{NM[s]}: " + ", ".join(f"{k} {x['overstatement_pct']:.1f}% (mean {x['mean']:+.2f})" for k, x in N0[s].items()) for s in N0) + "."]
    if F:
        L += ["", "## Checks made after the outcome was read", ""]
        for s, x in F.items():
            t, g = x["without_transaminase"], x["cS2G_reference"]; L += [f"- {NM[s]}: cS2G reference, picks changed by GTEx / answered: " + ", ".join(f"{l} {v['pick_changed']}/{v['answered']}" for l, v in g["counts"].items()) + f"; overstatement interval with a Dirichlet reference [{g['overstatement_dirichlet_reference_ci95'][0]:.1f}, {g['overstatement_dirichlet_reference_ci95'][1]:.1f}]", f"- {NM[s]}: without the {t['rows_removed']} rows of ALT studies the protein rule missed: L2G {c(t['L2G'])}, cS2G {c(t['cS2G'])}"] + [f"- {NM[s]}: same loci, {k.replace('_', ' ')} ({x[k]['loci']} loci): QTL-built {c(x[k]['gain_QTL_built'])}, other {c(x[k]['gain_other'])}, difference {c(x[k]['difference'])}" for k in ("labels_share_a_gene", "labels_disagree")]
    if N26:
        L += [f"- L2G 26.12 on the corrected labels, {NM[s]}: {c(N26[s]['26.12']['overstatement'])}, {N26[s]['26.12']['word']}" for s in NM]
    return L


def main():
    H, V, R, N, C = (rd(f) for f in ("headline.json", "verify.json", "reach.json", "l2g2612.json", "counts.json")); d = H["decision"]; p = H["strict_clean"]["registered"]; w = H["wide_clean"]["registered"]; a = p["L2G"]["all_QTL"]; b = p["cS2G"]["GTEx_eQTL"]
    Q, VQ, F, N0 = (rd("corrected/" + f) for f in ("headline.json", "verify.json", "after.json", "null.json")); T = corrected(Q, VQ, F, N0, H, V, rd("corrected/l2g2612.json"))
    L = ["# Headline test: by how much do labels built from QTL evidence overstate its value? (analysis notes, Amendment 33, Note 33a)", "", "Generated by code/2_evidence_sharing/v126_headline/v126_07_summary.py. Points of top-1 accuracy, 95% intervals over gene clusters and seeds.", "", *T, "", "# Registered version, as run (its cS2G and joint words are WITHDRAWN: the contrast gives an overstatement on random labels)", "", f"Joint word (withdrawn): {d['joint']}  ", f"L2G (all 12 QTL features): {c(a['overstatement'])} -> {d['L2G']}; QTL-built labels {c(a['shared'])}, other labels {c(a['non_shared'])}  ", f"cS2G (GTEx eQTL strategy): {c(b['overstatement'])} -> {d['cS2G']} (withdrawn); GTEx labels {c(b['shared'])}, other labels {c(b['non_shared'])}", "",
         f"Independent recomputation (v126_06): {'VERIFIED' if V and V['all_match'] else 'NOT VERIFIED'}.", "", f"Loci: {C['other_cohort_loci']} from other cohorts; strict {C['untouched']['loci']}, of these without biobank participants {C['untouched']['biobank']['none']}.", "", "## Overstatement in the four locus sets", "", "| set | rows QTL-built (pQTL / sQTL / eQTL) | rows reference (burden / CRISPRi / metabolite) | L2G: QTL-built | L2G: reference | L2G overstatement | word | cS2G overstatement | word | joint |", "|---" * 10 + "|"]
    for s in NM:
        x = H[s]["registered"]; n = x["n"]; y, z = x["L2G"]["all_QTL"], x["cS2G"]["GTEx_eQTL"]; L.append(f"| {NM[s]} | {n['pqtl_coloc']} / {n['sqtl_coloc']} / {n['eqtl_coloc']} | {n['burden']} / {n['crispri']} / {n['metabolite']} | {c(y['shared'])} | {c(y['non_shared'])} | **{c(y['overstatement'])}** | {y['word']} | **{c(z['overstatement'])}** | {z['word']} | {x['joint']} |")
    for s in ("strict_clean", "wide_clean"):
        x = H[s]["registered"]; ls = [l for l in ("pqtl_coloc", "sqtl_coloc", "eqtl_coloc", "eqtl_gtex", "burden", "crispri", "metabolite", "protein", "coding_ind") if l in x["n"]]
        L += ["", f"## {NM[s]}: gain by label type", "", "| evidence | " + " | ".join(f"{l} ({x['n'][l]} / {x['clusters'][l]})" for l in ls) + " | overstatement | word |", "|---" * (len(ls) + 3) + "|"]
        for m, z in (("L2G", x["L2G"]), ("cS2G", x["cS2G"])):
            for f, e in z.items():
                if f != "answered":
                    L.append(f"| {m} {f} | " + " | ".join(c(e["by_label"].get(l)) for l in ls) + f" | {c(e.get('overstatement'))} | {e.get('word', '')} |")
        y = x["L2G"]["all_QTL"]; L += ["", "L2G, one label type at a time against the reference: " + "; ".join(f"{l} {c(y[f'overstatement_{l}_alone'])}" for l in ("pqtl_coloc", "sqtl_coloc", "eqtl_coloc")) + f"; without pQTL labels {c(y['overstatement_without_pqtl_labels'])}. Against one reference type alone: " + "; ".join(f"{l} {c(y[f'overstatement_against_{l}_alone'])}" for l in ("burden", "crispri", "metabolite")) + "."]
    L += ["", "## Opportunity: both sides only at loci where a candidate has a QTL colocalisation (registered)", "", "| set | rows reference | L2G QTL-built | L2G reference | L2G overstatement | word | cS2G overstatement | word |", "|---" * 8 + "|"]
    for s in NM:
        x = H[s]["opportunity_any_candidate_has_QTL"]; y, z, n = x["L2G"]["all_QTL"], x["cS2G"]["GTEx_eQTL"], x["n"]; L.append(f"| {NM[s]} | {n.get('burden', 0)} / {n.get('crispri', 0)} / {n.get('metabolite', 0)} | {c(y.get('shared'))} | {c(y.get('non_shared'))} | {c(y.get('overstatement'))} | {y.get('word', '')} | {c(z.get('overstatement'))} | {z.get('word', '')} |")
    L += ["", "Loci where the model without QTL features is wrong (no word; what a random label would gain is subtracted):", "", "| set | QTL-built | reference | difference |", "|---|---|---|---|"] + [f"| {NM[s]} | {c(x.get('shared'))} | {c(x.get('non_shared'))} | {c(x.get('overstatement'))} |" for s in NM for x in [H[s]["opportunity_model_without_QTL_is_wrong"]["minus_random_label_expectation"]]]
    L += ["", "## Same loci, two judges", "", "| set | loci / clusters | labels name the same gene | gain, QTL-built label | gain, other label | difference | word |", "|---" * 7 + "|"] + [f"| {NM[s]} | {x['loci']} / {x['clusters']} | {100 * x['labels_name_the_same_gene']:.0f}% | {c(x['gain_QTL_built'])} | {c(x['gain_non_shared'])} | {c(x['difference'])} | {x['word']} |" for s in NM for x in [H[s]["both_label_types"]] if "difference" in x]
    L += ["", "## (a) Override: when QTL features change the gene named, who is right?", "", "| set | label | rows | changed | new gene right | old gene right | neither | new - old |", "|---" * 8 + "|"]
    for s in ("strict_clean", "wide_clean", "wide"):
        for l, x in H[s]["override"].items():
            L.append(f"| {NM[s]} | {l} | {x['rows']} | {x['changed']} ({x['changed_pct']:.1f}%) | " + (f"{c(x['new_right_pct'])}% | {c(x['old_right_pct'])}% | {x['neither_pct']['est']:.0f}% | {c(x['new_minus_old'])} |" if "new_right_pct" in x else f"{x['new_right']:.1f} of {x['changed']} | {x['old_right']:.1f} | {x['neither']:.1f} | too few |"))
    if R:
        f = lambda k, x: f"| {k} | {x['loci']} | {x['changed']} ({x['changed_pct']:.1f}%) | {x['changed_in_every_refit']} ({x['changed_in_every_refit_pct']:.1f}%) | {x['seed_noise_pct_full_model']:.1f}% | {x['seed_noise_pct_without_QTL']:.1f}% |"  # noqa: E731
        L += ["", "## (b) Reach: where does the released L2G 25.12 name another gene because of QTL features? Counts only", "", f"Released picks reproduced at {100 * R['released_tops_equal_published']:.2f}% of loci with a published pick. A candidate with a QTL colocalisation exists at {R['share_with_QTL']:.0f}% of loci.", "", "| loci | n | name changes without QTL features (same seed) | changes against all six refits without QTL | changes by another seed, full model | by another seed, model without QTL |", "|---" * 6 + "|", f("all", R["all_loci"]), f("released score >= 0.5", R["score_at_least_0.5"]), f("a candidate has a QTL colocalisation", R["a_candidate_has_a_QTL_colocalisation"])] + [f(k, x) for k, x in {**R["by_lead_study_cohort"], **R["by_therapeutic_area"]}.items()]
    if N:
        L += ["", "## (c) L2G 26.12, same contrast", "", f"Matched rows: {N['matched_rows']} of {N['all_rows']}.", "", "| set | release | QTL-built | reference | overstatement | word |", "|---|---|---|---|---|---|"] + [f"| {NM[s]} | {v} | {c(x.get('shared'))} | {c(x.get('non_shared'))} | {c(x.get('overstatement'))} | {x.get('word', '')} |" for s in NM for v in ("26.12", "25.12 on the same rows") for x in [N[s][v]]]
    x = H["strict_clean"]["one_row_per_gene"]["L2G"]["all_QTL"]; y = H["wide_clean"]["one_row_per_gene"]["L2G"]["all_QTL"]; L += ["", f"Each gene once per label type: L2G overstatement {c(x.get('overstatement'))} (primary), {c(y.get('overstatement'))} (wide, no biobank)."]
    P = rd("notes.json")
    if P:
        L += ["", "## Notes", ""] + [f"- {z}" for z in P]
    (D / "SUMMARY.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
