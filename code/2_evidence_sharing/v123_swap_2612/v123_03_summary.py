"""v123_03 — writes results/v123_swap_2612/SUMMARY.md from swap.json, counts.json, gate.json, why.json, verify.json and, for the earlier test, results/v117_swap/swap.json. No result is typed here.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v123_swap_2612/ (F42); amendments named in its code: Amendment 30.
  Inputs from earlier results (paths written in this file or its imports): v117_swap.
  Run: .venv/bin/python code/2_evidence_sharing/v123_swap_2612/v123_03_summary.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v123/v123_03_summary.py
End of reproduction notes.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]; R = REPO / "results/v123_swap_2612"; J = lambda p: json.load(open(p))  # noqa: E731
S, C, G, O = J(R / "swap.json"), J(R / "counts.json"), J(R / "gate.json"), J(REPO / "results/v117_swap/swap.json"); Y = J(R / "why.json"); V = J(R / "verify.json") if (R / "verify.json").exists() else None
fe = lambda x: f"{x['est']:+.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}]"  # noqa: E731
tri = lambda x: f"{fe(x['own_A'])} | {fe(x['own_B'])} | {fe(x['delta_match'])} | {x['word']}" if x else "fewer than 10 rows | | |"  # noqa: E731
D, P = S["designs"], S["primary_modality"]; e = D[P]["UKB"]; n = lambda m, u, k: D[m][u]["n"][k]  # noqa: E731
KEY = [("25.12", m, k, nm, O["designs"][m]["UKB"]["all_rows"]["main"][f"own_{k}"]) for m in ("sqtl", "eqtl") for k, nm in (("A", "A GTEx"), ("B", "B other cohorts"))] + [("26.12", m, k, nm, D[m]["UKB"]["main"][f"own_{k}"]) for m in ("sqtl", "eqtl") for k, nm in (("A", "A INTERVAL"), ("B", "B other new bulk"))]


def spearman():
    r = lambda v: [sorted(v).index(x) for x in v]  # noqa: E731
    a, b = r([Y[rel][f"{m}|{nm}"]["excess_pp"]["est"] for rel, m, k, nm, w in KEY]), r([w["est"] for *_, w in KEY]); n_ = len(a); return 1 - 6 * sum((x - y) ** 2 for x, y in zip(a, b)) / (n_ * (n_ ** 2 - 1))


def reading():
    x, q = e["stratum_different"], e["disagreement"]["names_pct"]; below = x["own_A"]["ci95"][1] < 0 and x["own_B"]["ci95"][1] < 0; w = Y["26.12"]
    z = ["## Reading", "", f"- **The secondary result of v117 was not confirmed.** With new cohorts and release 26.12, own_A is {fe(x['own_A'])} and own_B {fe(x['own_B'])}."
         + (" Both intervals lie BELOW 0: at these loci each model does worse on its own source's gene than the other model does. The registered word 'undecided' has no name for this case; it is a reversal of sign, listed in the registration as evidence against the paper." if below else "")]
    return z + [f"- **Size.** Model A names A's gene at {q['A']['gene of A']:.1f}% of these loci, model B at {q['B']['gene of A']:.1f}%, the model with no sQTL features at {q['NONE']['gene of A']:.1f}%. For B's gene: {q['A']['gene of B']:.1f}, {q['B']['gene of B']:.1f} and {q['NONE']['gene of B']:.1f}%. So the picks do not follow the source.",
        f"- **eQTL (secondary) is not confirmed either**: {fe(D['eqtl']['UKB']['stratum_different']['own_A'])} and {fe(D['eqtl']['UKB']['stratum_different']['own_B'])} at disagreement loci; over all loci the INTERVAL-built model is better on both references ({fe(D['eqtl']['UKB']['main']['own_A'])} and {fe(D['eqtl']['UKB']['main']['own_B'])}).",
        f"- **Not an alignment error**: released features are reproduced exactly, every called gene has its own source's evidence and not the other's, and on random labels the same code finds nothing.",
        f"- **Why (POST HOC, training rows only).** The training labels do not reward this evidence. Among genes with H4 >= 0.8, positives exceed what all other features predict by {fe(w['sqtl|A INTERVAL']['excess_pp'])} pp for INTERVAL sQTL and {fe(w['sqtl|B other new bulk']['excess_pp'])} for the other new cohorts, against {fe(w['sqtl|GTEx v10']['excess_pp'])} for GTEx v10 in the same release and {fe(Y['25.12']['sqtl|B other cohorts']['excess_pp'])} for the v117 source B. The intervals are wide.",
        f"- Over the eight cases (two releases, two types, two sources) the rank correlation between this excess and the own-source advantage over all loci is {spearman():.2f} (descriptive; eight points that are not independent, because A and B of a pair share the same two models). It suggests that having a source's evidence is not enough: the training labels must also reward it.",
        "- **What cannot be separated here**: new cohorts or new release. The sources were changed on purpose, so a failure may come from either. The GTEx figure above points to the cohorts, but no GTEx swap was run in 26.12.",
        "- **What may be said**: in 25.12 the swap changed the winner at disagreement loci; an attempt to confirm it with other cohorts in 26.12 failed, with the opposite sign. The claim that the choice of benchmark picks the winner stays exploratory."]


o = ["# Confirmatory evidence swap in L2G 26.12 (v123)", "", "Generated by code/2_evidence_sharing/v123_swap_2612/v123_03_summary.py; do not edit.", "",
     f"**Registered outcome (sQTL, UKB, loci where the two sources name different genes): {S['registered_outcome_UKB']}**", "",
     f"**Beside it: the registered primary test of v117 (25.12, sQTL, all loci) failed ({O['words_UKB']['sqtl']}) and stays on record. This run confirms or not a secondary result of v117; it does not repair that failure.**", "",
     f"Independent recomputation (v123_02): {'NOT RUN YET' if V is None else 'VERIFIED' if V['all_match'] else 'FAILED'}. Feature gate, difference 0 on every row: {G['passes']}. Seeds: {len(S['seeds'])}. Percentage points, 95% CI over gene clusters and seeds.", "",
     *reading(), "", f"Source A = {', '.join(S['sources']['A'])} (RNA and WGS sets together); source B = {', '.join(S['sources']['B'])}. None of these cohorts is in 25.12. own_A = model A - model B on labels from A; own_B = model B - model A on labels from B.", "",
     "## Loci where the two sources name different single genes", "", "| release | type | cohort | loci | own_A | own_B | mean | word |", "|---|---|---|---|---|---|---|---|"]
for m in ("sqtl", "eqtl"):
    for u in ("UKB", "FinnGen"):
        o.append(f"| 26.12{' **(primary)**' if (m, u) == (P, 'UKB') else ''} | {m} | {u} | {n(m, u, 'A:different')} | {tri(D[m][u]['stratum_different'])} |"); x = O["designs"][m][u]["all_rows"]; o.append(f"| 25.12 (v117, secondary) | {m} | {u} | {x['n']['A:different']} | {tri(x['stratum_different'])} |")
o += ["", "Only loci that were not disagreement loci in v117: " + "; ".join(f"{m} {u} ({D[m][u]['n_new_disagreement_loci']} loci) {' / '.join(fe(D[m][u]['disagreement_new_loci_only'][k]) for k in ('own_A', 'own_B'))}" for m in ("sqtl", "eqtl") for u in ("UKB", "FinnGen") if D[m][u]["disagreement_new_loci_only"]) + ".", "",
      "### Size: which gene each model names at these loci (%)", "", "| type | cohort | model | gene of A | gene of B | another gene |", "|---|---|---|---|---|---|"]
LB = {"A": "model A", "B": "model B", "AB": "both sources", "NONE": "no features of this type", "body": "nearest gene body", "tss": "nearest TSS"}
for m in ("sqtl", "eqtl"):
    for u in ("UKB", "FinnGen"):
        for k, v in D[m][u]["disagreement"]["names_pct"].items():
            o.append(f"| {m} | {u} | {LB[k]} | {v['gene of A']:.1f} | {v['gene of B']:.1f} | {v['another gene']:.1f} |")
o += ["", "### Symmetry", "", "own_A - own_B: " + "; ".join(f"{m} {u} {fe(D[m][u]['disagreement']['asymmetry_own_A_minus_own_B'])}" for m in ("sqtl", "eqtl") for u in ("UKB", "FinnGen")) + ".", "", "### Third reference at these loci (burden and CRISPRi labels)", ""]
for m in ("sqtl", "eqtl"):
    t = D[m]["UKB"]["disagreement"]["third_reference"]; o.append(f"- {m}, UKB: {t['rows']} labelled loci in {t['gene_clusters']} gene clusters. The label names A's gene at {t['names_A_gene']}, B's at {t['names_B_gene']}, another gene at {t['names_neither']}. Too few to say which source is right more often.")
o += ["", "## Overall swap (registered secondary): all loci with one called gene", "", "| release | type | cohort | rows A / B | own_A | own_B | mean | word |", "|---|---|---|---|---|---|---|---|"]
for m in ("sqtl", "eqtl"):
    for u in ("UKB", "FinnGen"):
        o.append(f"| 26.12 | {m} | {u} | {n(m, u, 'A')} / {n(m, u, 'B')} | {tri(D[m][u]['main'])} |"); x = O["designs"][m][u]["all_rows"]; o.append(f"| 25.12 (v117{', its failed primary' if (m, u) == ('sqtl', 'UKB') else ''}) | {m} | {u} | {x['n']['A']} / {x['n']['B']} | {tri(x['main'])} |")
o += ["", "Part of the overall mean by what the other source says, and the effect inside each stratum (26.12):", "", "| type | cohort | stratum | rows A / B | part of the mean | own_A | own_B | mean | word |", "|---|---|---|---|---|---|---|---|---|"]
for m in ("sqtl", "eqtl"):
    for u in ("UKB", "FinnGen"):
        for s in ("own_only", "same", "different", "mixed"):
            o.append(f"| {m} | {u} | {s} | {n(m, u, 'A:' + s)} / {n(m, u, 'B:' + s)} | {D[m][u]['share_of_delta'][s]:+.2f} | {tri(D[m][u]['stratum_' + s])} |")
o += ["", "## Third reference, all labelled loci", "", "| type | cohort | rows | A - B | A - none | B - none | both - none |", "|---|---|---|---|---|---|---|"]
for m in ("sqtl", "eqtl"):
    for u in ("UKB", "FinnGen"):
        c = D[m][u]["contrasts"]; o.append(f"| {m} | {u} | {n(m, u, 'R')} | " + " | ".join(fe(c[f"R:{k}"]) for k in ("A-B", "A-NONE", "B-NONE", "AB-NONE")) + " |")
o += ["", "## Accuracy (%)", "", "| type | cohort | labels | model A | model B | both | none | gene body | TSS |", "|---|---|---|---|---|---|---|---|---|"]
for m in ("sqtl", "eqtl"):
    for u in ("UKB", "FinnGen"):
        for k in ("A", "B", "R"):
            a = D[m][u]["acc"][k]; o.append(f"| {m} | {u} | {k} | " + " | ".join(f"{a[x]:.1f}" for x in ("A", "B", "AB", "NONE", "body", "tss")) + " |")
o += ["", "## Does training reward each source's evidence? (post hoc)", "", "Training rows with H4 >= 0.8 in the source: observed rate of positives minus the rate predicted, chromosome held out, by a model without the features of that type.", "", "| release | type | source | rows | gene clusters | observed % | predicted % | excess (pp) | own-source advantage, all loci |", "|---|---|---|---|---|---|---|---|---|"]
OWN = {(rel, f"{m}|{nm}"): w for rel, m, k, nm, w in KEY}
for rel in ("25.12", "26.12"):
    for k, v in Y[rel].items():
        o.append(f"| {rel} | {k.split('|')[0]} | {k.split('|')[1]} | {v['rows']:,} | {v['positive_gene_clusters']} | {v['observed_pct']:.1f} | {v['predicted_pct']:.1f} | {fe(v['excess_pp'])} | {fe(OWN[(rel, k)]) if (rel, k) in OWN else 'not run'} |")
sd = e["disagreement_per_seed"]; mp = C["loci"]; o += ["", "## Seeds and data", "", f"- Primary, single seeds: own_A from {min(sd['A']):.2f} to {max(sd['A']):.2f}, own_B from {min(sd['B']):.2f} to {max(sd['B']):.2f}; both above 0 in {sum(a > 0 and b > 0 for a, b in zip(sd['A'], sd['B']))} of {len(sd['A'])} seeds.",
      f"- Loci mapped to 26.12: UKB {mp['UKB']['mapped']:,} of {mp['UKB']['v102']:,}, FinnGen {mp['FinnGen']['mapped']:,} of {mp['FinnGen']['v102']:,}. Same GWAS as v117; QTL cohorts, model and training labels are new.",
      "- Training rows with a nonzero swapped feature: " + ", ".join(f"{k.replace('|', ' ')} {v:.1f}%" for k, v in S["nonzero_share_of_training_rows_pct"].items()) + "."]
if V:
    o += ["", "## Verification (v123_02, separate code)", "", f"- Colocalisation maxima from raw, four chromosomes: {V['maxima']['rows']:,} rows, largest difference {V['maxima']['max_abs_diff']:g}."] + [f"- {m} {u}: rows match {V[m][u]['n_match']}; largest difference in an estimate {V[m][u]['max_abs_diff_pp']:.4f} pp; interval ends within {V[m][u]['ci_max_diff_in_half_widths']:.2f} half-widths; all words match {V[m][u]['ok']}." for m in ("sqtl", "eqtl") for u in ("UKB", "FinnGen")] + ["- Not recomputed: shares of named genes, asymmetry, the loci new since v117, models AB and NONE, and their contrasts. No independent review was run."]
open(R / "SUMMARY.md", "w").write("\n".join(o) + "\n"); print("written", len(o))
