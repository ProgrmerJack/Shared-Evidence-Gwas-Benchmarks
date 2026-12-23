# v151: exposure of clinical drug programmes to QTL-dependent gene picks (feasibility bound, 2026-12-18)

Descriptive feasibility counts; no outcome was compared between arms. Scripts in scripts/ were run once from a scratch
folder (paths inside them point there) and are kept as the record of how the counts were made; they are not part of
`python -m reproduce`.

- Target–indication pairs with trial evidence (ChEMBL in Open Targets 25.06) joined to GWAS support (Open Targets 26.12,
  v141 supported pairs, support propagated up the disease ontology): 74,187 pairs; 790 with GWAS support. Of these, 8
  rest only on L2G picks that change when QTL features are removed (4 pQTL-driven), 747 on picks that do not, 35 mixed.
- Trial stop reasons (Razuvayevskaya 2024 classification): 6 reason rows in the exposed arm, 1,168 in the other.
- Decidability (ratios.txt): realistic 0.05 (exposed support wrong 27 points more often) or 0.004 (F71 gap for L2G
  eQTL/sQTL-dependent picks); ceiling 1.3 with a perfectly balanced split and an exposed arm always wrong.
- Drug launch with the colocalisation-only arm of Minikel et al. (PICCOLO only vs PICCOLO plus Open Targets Genetics):
  realistic 0.20, ceiling 1.08 (the 15/110 split is scaled from 31/178 counts at similarity >= 0.8, not counted directly).
- Genome-wide Perturb-seq (Replogle 2022, K562) as truth for co-regulated neighbours: 7–9 usable wrong-call pairs;
  half-width about 0.35. Not a consequence test.

Conclusion: drug-outcome data cannot show a consequence of QTL-shared evaluation, because about 1% of genetically
supported clinical pairs are exposed; this is a bound, not evidence of no harm.
