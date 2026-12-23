"""v137_03 — writes results/v137_published_evidence/SUMMARY.md from analysis.json, gate.json, counts.json, verify.json. With a directory of PMC XML files as argument, first checks every quote word for word and stores quotes.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v137_published_evidence/ (F58); amendments named in its code: Amendment 45.
  Run: .venv/bin/python code/5_published_claims/v137_published_evidence/v137_03_summary.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/31_v137/v137_03_summary.py
End of reproduction notes.
"""
import html
import json
import re
import sys
from pathlib import Path

O = Path(__file__).resolve().parents[3] / "results/v137_published_evidence"; J = lambda f: json.load(open(O / f))  # noqa: E731
Q = [  # paper, PMCID, quote, labels, evidence shared, public data here, ratio (loss of a third / of a half), verdict
    ("Mountjoy 2021 (L2G)", "PMC7611956", "molecular QTL colocalization (average precision = 0.36)", "445 curated loci", "Little: 82 loci (18%) classed as observational functional data", "Scores of release 22.09; labels in Table S8", "1.5 / 2.2", "TESTED (A)"),
    ("Mountjoy 2021 (L2G)", "PMC7611956", "when molecular QTL colocalization evidence was removed from the model, we saw similar classification results, with 3 fewer true positives identified", "same", "same", "same", "—", "secondary of A"),
    ("Aragam 2022 (CAD GWAS)", "PMC9729111", "was high across predictors, including nearest gene (84%), PoPS (83%) and eQTLs (86%; Fig. 5a )", "Gene with most votes of eight predictors", "Complete for the own vote", "All votes, Tables S30, S31", "2.8 / 4.2", "TESTED (B)"),
    ("Aragam 2022 (CAD GWAS)", "PMC9729111", "All predictors demonstrated high accuracy, including nearest gene (90%), PoPS (90%), eQTL (85%)", "30 a priori genes (mouse models, MR, drugs)", "Little for eQTL", "Yes, 13 genes with an eQTL", "too few", "not tested"),
    ("Open Targets 2026", "PMC13142515", "yielded low sensitivity (21.8%) and a high false discovery rate (FDR, 65.1%)", "Effector gene list, held-out part", "Partly: the curated part includes older gold standards", "Yes, reproduced exactly", "0.5 / 0.7", "not decidable: 54 genes"),
    ("Gazal 2022 (cS2G)", "PMC9894581", "0.68±0.07 vs. 0.40±0.04 in GTeX, 0.81±0.11 vs. 0.29±0.03 in eQTLGen", "Heritability enrichment near critical gene sets", "None direct", "Not per locus; curated table has 4 eQTL calls", "—", "no gate"),
    ("Tambets 2024", "PMC11416642", "the colocalization method with the highest recall (coloc.susie - 46.3%) also had the lowest precision (45.1%)", "Gene encoding the protein (793 proteins)", "None: no eQTL in the label", "Per-protein table not served on the day", "—", "no gate"),
    ("Lessard 2024", "PMC11577829", "molQTL colocalization also enriched for gold standard genes (colocalization H4 posterior probability (PP) > 95%, OR = 13.3", "Open Targets gold standards", "Little", "No per-locus scores", "—", "no gate"),
    ("Zheng 2020", "PMC7610464", "target-indication pairs with MR and colocalization support were more likely to be approved", "Drug approvals", "None", "Would need the full MR pipeline", "—", "no gate"),
    ("Multi-INTACT 2025", "PMC11789355", "the KBA nominates 423 unique gene-metabolite pairs in total", "Metabolite genes from biochemistry", "None", "Would need the full pipeline", "—", "no gate"),
    ("Weeks 2023 (PoPS)", "PMC10836580", "except CLPP, which had both the highest precision, 52%, and the lowest recall, 4%", "Fine-mapped coding variants", "None: already little-shared", "—", "—", "nothing to redo"),
    ("CALDERA 2026", "PMC13012518", "many commonly-used gene prioritization features could be removed without meaningfully affecting performance", "Coding variants", "None: already little-shared", "—", "—", "nothing to redo"),
    ("Connally 2022", "PMC9842386", "for only 7 genes out of 147 (4.8%) for coloc", "Mendelian genes", "None: already little-shared", "—", "—", "nothing to redo"),
    ("pgBoost 2025", "PMC12704523", "ENCODE-rE2G significantly outperformed pgBoost on CRISPR evaluation data", "eQTL or CRISPR links", "Own training data", "see R7", "—", "method against method"),
    ("ENCODE-rE2G 2026", "PMC13471189", "achieved the highest precision at identifying target genes (68% versus 67% for ABC", "Coding variants", "None", "see R7", "—", "method against method"),
    ("UKB-PPP 2023", "PMC10567551", "65% (1,220 out of 1,889) shared casual variants with direct effects on both gene and protein expression levels", "—", "pQTL with eQTL", "—", "—", "agreement, no accuracy claimed"),
    ("INTERVAL 2018", "PMC6697541", "was highly likely (posterior probability (PP) > 0.8) for 179 (78.5%)", "—", "pQTL with eQTL", "—", "—", "agreement, no accuracy claimed"),
    ("Pietzner 2021", "PMC9904207", "we annotated a gene different from the reported or mapped gene", "—", "—", "—", "—", "no accuracy claimed"),
    ("Eldjarn 2023", "PMC10567571", "39% and 35% for Olink and SomaScan, respectively", "—", "pQTL with eQTL", "—", "—", "agreement, no accuracy claimed")]
norm = lambda s: re.sub(r"\s+", " ", s).strip()  # noqa: E731
if len(sys.argv) > 1:
    T = {}; r = {}
    for p, i, q, *_ in Q:
        T.setdefault(i, norm(html.unescape(re.sub(r"<[^>]+>", " ", open(Path(sys.argv[1]) / f"{i}.xml").read())))); r[f"{i}|{q[:60]}"] = norm(q) in T[i]
    json.dump(r, open(O / "quotes.json", "w"), indent=1); print("quotes found word for word", sum(r.values()), "of", len(r), [k for k, v in r.items() if not v])
a, g, n, v, q = J("analysis.json"), J("gate.json"), J("counts.json"), J("verify.json"), J("quotes.json"); A, B = a["A"], a["B"]; P = A["primary"]; E = B["primary"]["eqtl"]; pv = a["prevalence"]
f2 = lambda x: f"{x:.2f}"; i2 = lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]"; pc = lambda x: f"{100 * x:.0f}%"; ip = lambda c: f"[{100 * c[0]:.0f}, {100 * c[1]:.0f}]"  # noqa: E731
L = []; w = L.append
w("# Does the published value of QTL evidence hold on labels that do not share it? (Amendment 45)\n\nGenerated by `code/5_published_claims/v137_published_evidence/v137_03_summary.py`. Do not edit by hand.\n")
w(f"""## Result

**No published claim was found whose value for a QTL evidence type is shown to rest on shared evidence.** Two claims could be tested.

| | Published | Same quantity, less shared | Share of the value kept (95% interval) | Registered word |
|---|---|---|---|---|
| A. L2G 2021: molecular QTL alone, average precision | 0.36 ({f2(g['A']['ap']['molecularQTL'])} reproduced) | {f2(P['molecularQTL']['value_new'] + pv)} | {f2(P['molecularQTL']['R'])} {i2(P['molecularQTL']['ci'])} | **{P['molecularQTL']['word']}** |
| B. CAD GWAS 2022: eQTL agrees with the consensus gene | 88/97, 91% ({E['agree']}/{E['of']}, {pc(E['share'])} reproduced) | {E['own_vote_removed']['agree']}/{E['own_vote_removed']['of']}, {pc(E['own_vote_removed']['share'])} {ip(E['own_vote_removed']['ci'])} | {f2(E['R'])} {i2(E['ci'])} | **{E['word']}** |

Value = the number above what chance gives. The quoted text of claim B gives 86%, counted over genes; the test counts associations.

- **A: the fall, if real, is not specific to QTLs.** Distance alone falls by about as much (kept {f2(P['distance']['R'])} {i2(P['distance']['ci'])}; QTL relative to distance {f2(P['QTL_relative_to_distance']['R'])} {i2(P['QTL_relative_to_distance']['ci'])}). Both conditions set in advance for blaming shared evidence fail: the QTL value falls no more than the distance value, and within the published labels it is lower, not higher, in the class that can include colocalisation evidence ({f2(A['published_by_class']['functional observational']['molecularQTL']['V'])} against {f2(A['published_by_class']['other classes']['molecularQTL']['V'])}).
- **A: the paper's order of evidence types is unchanged** on the new labels: distance, pathogenicity, molecular QTL, interaction (point estimates). Adding the QTL features is worth {A['value_of_adding_QTL']['published']['est']:.3f} on the published labels and {A['value_of_adding_QTL']['new']['est']:.3f} {'[' + ', '.join(f'{x:.3f}' for x in A['value_of_adding_QTL']['new']['ci']) + ']'} on the new ones.
- **B: the eQTL's own vote explains about {100 * (E['share'] - E['own_vote_removed']['share']):.0f} points of the agreement.** The direction is fixed by construction; only the size is a result, and it is small.
""")
w("## What limits claim B\n")
w(f"- Without the eQTL vote, {E['consensus_lost']} of {E['of']} associations have no consensus gene any more. If these count as no agreement, the share is {pc(E['fixed_denominator']['share'])} {ip(E['fixed_denominator']['ci'])}.\n- An eQTL predictor that named random genes of the locus would still reach {pc(B['random_eqtl_vote']['mean'])} agreement, against {pc(E['chance'])} by chance without a vote.\n- The other seven predictors are not independent labels: nearest gene and PoPS vote at every locus.\n- Against labels from rare variants, monogenic disease and mouse knock-outs only, the eQTL gene is right at {pc(B['direct_labels']['eqtl'])} {ip(B['direct_labels']['ci'])} of {B['direct_labels']['of']} associations; the nearest gene at {pc(B['direct_labels']['nearest_same_loci'])} {ip(B['direct_labels']['ci_nearest'])}. Coincidental labels are not filtered there, and an eQTL predictor may name several genes.\n- The paper calls agreement a summary of each predictor's contribution, not an accuracy. It also gives a separate check on 30 genes chosen beforehand (eQTL 11 of 13).\n")
w("| Predictor | As published | Own vote removed | Share of value kept |\n|---|---|---|---|")
for k, b in B["primary"].items():
    w(f"| {k} | {b['agree']}/{b['of']} | {b['own_vote_removed']['agree']}/{b['own_vote_removed']['of']} | {f2(b['R'])} {i2(b['ci'])} |")
w(f"\n## Claim A in detail\n\nNew labels: {A['size']['loci']} leads, {A['size']['genes']} genes; published: {g['A']['loci']} loci, {n['published_genes']} genes. Upper estimate of coincidental labels {pc(A['coincidental_share_upper'])}; at that share the QTL model keeps {f2(A['primary_if_upper_share']['R'])} {i2(A['primary_if_upper_share']['ci'])}, word unchanged ({A['primary_if_upper_share']['word']}).\n")
w("| Evidence alone | Value, published labels | Value, new labels | Share kept |\n|---|---|---|---|")
for c in ("distance", "pathogenicity", "molecularQTL", "interaction", "full"):
    w(f"| {c} | {f2(P[c]['value_published_labels'])} | {f2(P[c]['value_new'])} {i2(P[c]['ci_new'])} | {f2(P[c]['R'])} {i2(P[c]['ci'])} |")
w("\n| Version | Molecular QTL kept | Distance kept |\n|---|---|---|")
for t, d in [("each gene once", A["gene_once"]), ("without the coincidence filter", A["without_filter"]), ("genes of the published set kept", A["gold_genes_kept"]), *[(f"{t} only ({d['loci']} leads)", d) for t, d in A["by_type"].items()]]:
    w(f"| {t} | {f2(d['molecularQTL']['R'])} {i2(d['molecularQTL']['ci'])} | {f2(d['distance']['R'])} {i2(d['distance']['ci'])} |")
w(f"\n- Without the filter the QTL value falls and the interval excludes 1, but so does distance, more strongly: coincidental labels lower every evidence type.\n- The gate limit of 0.05 was missed for pathogenicity ({f2(g['A']['ap']['pathogenicity'])} against 0.48), so it gets no word.\n- The scores are of release 22.09, not the 2021 one. New and published labels are compared with the same scores.\n- The new loci differ from the curated ones in more than their labels (traits, cohorts, share of studies with full statistics).\n")
w("## Claims considered\n\nRatio = loss of a third / of a half of the value, divided by the expected half-width. The choice rule did not use the expected direction.\n\n| Paper | Quote | Labels | Evidence shared | Data | Ratio | Verdict |\n|---|---|---|---|---|---|---|")
for p, i, t, *r in Q:
    w(f"| {p}, {i} | \"{t}\" | " + " | ".join(r) + " |")
w(f"\n- Quotes found word for word in the downloaded texts: {sum(q.values())} of {len(q)}.\n- Open Targets 2026: 1,134 held-out loci carry 54 genes, and the pQTL rule fires at loci of 7. The half-width of the published eQTL precision is about 0.19.\n- Not covered: FLAMES (only the article page and supplement were readable), Effector Index 2022 and deCODE 2021 (no open full text found). The verdict \"needs the full pipeline\" for Zheng and Multi-INTACT is a judgement from the texts, not an attempt.\n- The search was not systematic: the named papers plus a short literature query, part of which failed on server errors.\n")
w(f"## Checks\n\n- Separate code (`v137_02`): labels equal {v['labels_equal']} ({v['labels']}), claim A within 0.005 and interval ends within 0.04 {v['A_ok']}, all 16 vote counts equal {v['B_ok']}. Its first run failed through its own error (chromosome read as 2.0) and is kept in `verify_first_run.json`.\n- The first analysis run stopped on an empty resample of a rare predictor before writing any number; one guard was added.\n- No second check has seen this.")
(O / "SUMMARY.md").write_text("\n".join(L) + "\n")
