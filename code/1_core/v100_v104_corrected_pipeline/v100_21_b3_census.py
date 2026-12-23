"""v100_21 — B3 literature census table and its method note (analysis notes Amendments 3, 3a-3c).

The extraction rows below were filled by reading the sources listed in each row (URL + access date); split-protocol
quotes are verbatim. Where the fetched text is cached in the run's scratch directory (CACHE), every quote is checked to
occur in it (whitespace-normalised) and the check result is written to the TSV. Reuse density and the model-based
inflation prediction are computed here from data on disk; nothing numeric is typed except values printed by a source.
Writes results/v100_corrected/b3/census.tsv and census_method.md (generated from the TSV and the search log).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_corrected/ (F17); amendments named in its code: Amendment 1, Amendment 3, Amendment 18, Amendment 4.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/Train_FLAMES.ipynb, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_21_b3_census.py  (logged runtime 1 s, logs/v100/v100_21_b3_census.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v100_21_b3_census.py
End of reproduction notes.
"""
from __future__ import annotations

import html
import os
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402

B3 = D.OUT / "b3"
CACHE = Path(os.environ.get("FLAMES_CENSUS_CACHE", str(Path.home() / ".cache/flames/census_fulltext")))  # fetched full texts (not redistributed); the logged run used a scratch folder
ACC = "2026-12-11"

ROWS = [
 dict(id="L2G_2021", kind="method", method="Open Targets L2G (Mountjoy et al. 2021, Nat Genet)", year=2021,
      doi="10.1038/s41588-021-00945-5", url="https://europepmc.org/article/PMC/PMC7611956 (Europe PMC fullTextXML)",
      access="full text", cache="PMC7611956.xml",
      split="chromosome-grouped 5-fold (nested CV)",
      quote="The outer CV consisted of 5 folds split by chromosomes so that each group contained an approximately equal number of GSPs.",
      benchmark="Open Targets gold standards, high/medium confidence, 445 GWAS loci",
      metric="average precision = 0.65 (cross-validated; 238 of 445 true positives with 86 false positives at score >= 0.5)",
      recurrence="no", recurrence_reason="a gene lies on one chromosome, so a held-out chromosome's positive genes are absent from training",
      reuse_bench="OT_GS_2019", reuse_note="approximate: OT 2019 High/Medium set as rebuilt here (1112 study x sentinel loci), not L2G's 445-locus training table"),
 dict(id="L2G_gentropy", kind="method", method="Open Targets L2G, gentropy implementation (Platform 2025-2026 releases)", year=2025,
      doi="", url="https://platform-docs.opentargets.org/gentropy/locus-to-gene-l2g", access="documentation page (no date/version stated)",
      cache="gentropy_l2g.html",
      split="fixed held-out test GENES (gene-disjoint positives); no cross-validation",
      quote="A credible set goes to the test set if all of its positive genes are test genes, and to the training set if it has no test gene. Credible sets with positive genes on both sides are dropped, so no positive gene is shared between training and testing.",
      benchmark="Effector gene list rebuilt each release (curated gold standards, approved-drug targets, rare-disease genes)",
      metric="not reported on the page (metrics.json referenced; file not found at etc/model/locus_to_gene_model/metrics.json on GitHub main/dev, 404)",
      recurrence="no (positives); negatives not addressed", recurrence_reason="positives gene-disjoint by construction; the page does not say whether a test positive can appear as a training negative",
      reuse_bench="OT_GS_2023", reuse_note="approximate: OT 2023 (230511) High/Medium set; the gentropy effector gene list is larger"),
 dict(id="PoPS_2023", kind="method", method="PoPS (Weeks et al. 2023, Nat Genet)", year=2023,
      doi="10.1038/s41588-023-01443-6", url="https://pmc.ncbi.nlm.nih.gov/articles/PMC10836580/", access="full text (author manuscript)",
      cache="pops_pmc.html",
      split="model fitted to genome-wide MAGMA gene z-scores (no gold-standard labels in training); evaluation with coding-variant signal removed; optional leave-one-chromosome-out fitting",
      quote="taking advantage of the fact that PoPS can be run using a leave-one-chromosome-out approach, allowing us to use held-out locus association data for validation.",
      benchmark="1,348 non-coding credible sets near genes with fine-mapped coding variants (95 UK Biobank traits; 589 genes)",
      metric="PoPS precision and recall of 50%; PoPS+local expected precision 74%",
      recurrence="not applicable", recurrence_reason="evaluation labels are not used to fit the model; the authors removed variants in LD with the labelling coding variants",
      reuse_bench="", reuse_note="evaluation set not on disk"),
 dict(id="FLAMES_2025", kind="method", method="FLAMES (Schipper et al. 2025, Nat Genet)", year=2025,
      doi="10.1038/s41588-025-02084-7",
      url="https://www.nature.com/articles/s41588-025-02084-7 (main text paywalled; figure legends read) + released training notebook Data/flames/FLAMES_paper_analyses-main/Train_FLAMES.ipynb",
      access="figure legends + released code (main text paywalled)", cache="Train_FLAMES.ipynb",
      split="leave-one-chromosome-out (22 models) per released training notebook; the held-out chromosome is also passed as eval_set for early stopping",
      quote="#Train LOCO models",
      benchmark="FLAMES training loci (all_FLAMES.csv; 1,181 loci); external: expert-curated, ExWAS, molecular-trait sets",
      metric="own paper's numbers not read (paywalled); CALDERA paper reports FLAMES AUPRC 56.0% (ExWAS set) and 66.0% (three external sets combined)",
      recurrence="no", recurrence_reason="chromosome-held-out training", reuse_bench="FLAMES", reuse_note="all_FLAMES.csv on disk (Data/flames)"),
 dict(id="cS2G_2022", kind="method", method="cS2G (Gazal et al. 2022, Nat Genet)", year=2022,
      doi="10.1038/s41588-022-01087-y", url="https://pmc.ncbi.nlm.nih.gov/articles/PMC9894581/", access="full text (author manuscript)",
      cache="cs2g_pmc.html",
      split="weights optimised on a non-trait-specific training critical gene set; evaluated on trait-specific validation critical gene sets (heritability-based; no locus CV)",
      quote="We used a non-trait-specific training critical gene set to construct an optimal combined S2G strategy (see below), and trait-specific validation critical gene sets to evaluate the optimal combined S2G strategy while avoiding overfitting.",
      benchmark="S-LDSC on 63 independent traits; training set = top 10% constrained-exon/conserved-promoter genes; validation = top 10% PoPS genes per trait; 25 experimentally validated SNP-gene pairs",
      metric="precision 0.75 (s.e. 0.06), recall 0.33 (s.e. 0.03); experimental pairs precision 11/16 = 0.69",
      recurrence="partly", recurrence_reason="training and validation gene sets overlap ('the excess overlap between the gene sets was limited'); not a locus-level evaluation",
      reuse_bench="", reuse_note="not locus-level; not computable"),
 dict(id="CALDERA_2026", kind="method", method="CALDERA (Schipper et al. 2026, PLoS Genet; preprint 2024)", year=2026,
      doi="10.1371/journal.pgen.1012079", url="https://europepmc.org/article/PMC/PMC13012518 (Europe PMC fullTextXML)", access="full text",
      cache="PMC13012518.xml",
      split="leave-one-trait-out over 25 UK Biobank traits (nested LOTO for XGBoost tuning)",
      quote="We held one trait out as a test set, trained models on the remaining 24 traits, and used these trained models to predict causal gene probability in the held-out test set.",
      quote2="If a causal gene was shared by multiple non-coding credible sets across traits, we subsetted to the trait with the fewest causal genes to achieve a more balanced distribution of causal genes per trait.",
      benchmark="UK Biobank non-coding credible sets within 300 kb of a single coding gene for the same trait (coding gene = positive)",
      metric="held-out-trait AUPRC = 64.1% (95% CI 57.2% to 70.5%); three external sets combined AUPRC = 67.7%",
      recurrence="no (positives)", recurrence_reason=("each causal gene is kept in one credible set and one trait (corrected 2026-12-11, Amendment 4): "
      "'If a causal gene was shared by multiple non-coding credible sets across traits, we subsetted to the trait with the fewest causal genes'; "
      "final model is logistic regression on 4 features"),
      reuse_bench="", reuse_note="training table not on disk; by construction each positive gene occurs once"),
 dict(id="Ei_2022", kind="method", method="Effector Index, Ei (Forgetta et al. 2022, Hum Genet)", year=2022,
      doi="10.1007/s00439-022-02434-z", url="https://www.researchsquare.com/article/rs-629030/v1 (preprint full text; journal version paywalled)",
      access="preprint full text", cache="ei_rs.html",
      split="leave-one-trait-out over 12 diseases/traits",
      quote="The training was conducted using a leave-one-out approach (i.e. leaving out one disease or trait) and the final predictions were then aggregated across all 12 diseases and traits.",
      benchmark="positive control genes (Mendelian forms + drug targets) at GWAS loci of 12 traits; external T2D set",
      metric="AUC-ROC 0.79, AUC-PRC 0.24 (XGBoost, aggregated leave-one-trait-out; preprint)",
      recurrence="yes", recurrence_reason="positive control genes can be shared across related traits; LOTO does not block genes (extent not reported)",
      reuse_bench="", reuse_note="not on disk"),
 dict(id="GPrior_2021", kind="method", method="GPrior (Kolosov et al. 2021, Eur J Hum Genet)", year=2021,
      doi="10.1038/s41431-021-00930-w", url="https://pmc.ncbi.nlm.nih.gov/articles/PMC8484264/", access="full text",
      cache="gprior.html",
      split="disjoint positive gene sets within a trait (training / algorithm-evaluation / validation genes); positive-unlabelled learning",
      quote="Independent validation set used only for performance evaluation included 51 genes found within monogenic loci",
      benchmark="per-trait GWAS gene sets (IBD case: 31 training, 14 evaluation, 51 validation genes)",
      metric="AUC = 0.8 (IBD validation set); AUC 0.92 (second case study)",
      recurrence="no (positives)", recurrence_reason="validation genes are disjoint from training positives; they are present as unlabelled genes during PU training",
      reuse_bench="", reuse_note="not on disk"),
 dict(id="BPML_2023", kind="method", method="Post-GWAS ML for blood pressure genes (Nicholls et al. 2023, preprint)", year=2023,
      doi="10.21203/rs.3.rs-2402775/v1", url="https://www.researchsquare.com/article/rs-2402775/v1", access="preprint full text",
      cache="bpml.html",
      split="repeated 5-fold nested CV over 293 labelled genes (one row per gene)",
      quote="All models were evaluated using repeated 5-fold nested cross-validation to calculate median performances.",
      benchmark="293 genes scored 1 / 0.75 / 0.1 (BP regulators, text-mined BP genes, non-BP genes)",
      metric="XGBoost median r2 0.744, predicted r2 0.897 (regression, not top-1)",
      recurrence="no", recurrence_reason="gene-level table: each gene is one row, so a gene cannot be in train and test",
      reuse_bench="", reuse_note="gene-level, not locus-level"),
 dict(id="rE2G_2026", kind="method", method="ENCODE-rE2G (Gschwind et al. 2026, Nature)", year=2026,
      doi="10.1038/s41586-026-10781-4", url="https://europepmc.org/article/PMC/PMC13471189 (Europe PMC fullTextXML)", access="full text",
      cache="PMC13471189.xml",
      split="trained on K562 CRISPR element-gene pairs with hold-one-chromosome-out CV; GWAS gene benchmark external (not used in training)",
      quote="We trained logistic regression classifiers to distinguish positives from negatives using hold-one-chromosome-out cross-validation.",
      benchmark="external: 560 UK Biobank noncoding credible sets near one coding-variant gene (197 blood-trait loci primary)",
      metric="blood-trait GWAS benchmark: precision 68%, recall 51%",
      recurrence="not for GWAS labels", recurrence_reason="GWAS labels are not used in training; CRISPR-tested genes and GWAS truth genes may overlap (not quantified)",
      reuse_bench="E2G", reuse_note="the 560-credible-set GWAS table is on disk (Data/E2G_benchmarking)"),
 dict(id="KPoPS_2026", kind="method", method="K-PoPS (Tan & Samee 2026, bioRxiv)", year=2026,
      doi="10.64898/2026.07.08.737338", url="https://europepmc.org/article/PPR/PPR1277675", access="abstract only",
      cache="", split="", quote="", benchmark="38 Pan-UK Biobank traits",
      metric="closest-gene enrichment improved vs default PoPS for 26 of 37 evaluable traits",
      recurrence="", recurrence_reason="abstract only", reuse_bench="", reuse_note=""),
 dict(id="PathProb_2025", kind="unclear", method="Path-probability mechanism graphs (Ashuraliyev 2025, Research Square)", year=2025,
      doi="10.21203/rs.3.rs-8270134/v1", url="https://www.researchsquare.com/article/rs-8270134/v1", access="abstract only (full text not rendered)",
      cache="", split="'anti-leak holdout benchmarks' (not specified in abstract)", quote="", benchmark="not stated in abstract",
      metric="recall at rank 20 = 76% [95% CI 71-81%] vs 58% [52-64%] for OTG L2G", recurrence="", recurrence_reason="abstract only; whether the model is supervised is unclear",
      reuse_bench="", reuse_note=""),
 dict(id="PsyOPS_2022", kind="unclear", method="PsyOPS (Wainberg et al. 2022, Mol Psychiatry)", year=2022,
      doi="10.1038/s41380-022-01542-6", url="https://europepmc.org/article/MED/35411039", access="abstract only (paywalled)",
      cache="", split="", quote="", benchmark="psychiatric GWAS loci", metric="no number in abstract ('state-of-the-art performance')",
      recurrence="", recurrence_reason="abstract only; three binary features, whether weights are fitted is not stated", reuse_bench="", reuse_note=""),
 dict(id="mV2G_2026", kind="unclear", method="mV2G atlas (Zhang et al. 2026, bioRxiv)", year=2026,
      doi="10.64898/2026.08.11.743997", url="https://europepmc.org/article/PPR/PPR1300630", access="abstract only",
      cache="", split="", quote="", benchmark="", metric="no accuracy in abstract", recurrence="", recurrence_reason="abstract only; supervision unclear",
      reuse_bench="", reuse_note=""),
 dict(id="Kohleick_2026", kind="positioning", method="DEFA (Kohleick et al. 2026, bioRxiv) — benchmarks methods and trains five domain-specific XGBoost models", year=2026,
      doi="10.64898/2026.11.17.766419", url="https://europepmc.org/article/PPR/PPR1371139 + https://github.com/lkohleick/DEFA (README)",
      access="abstract + code README (full text behind bioRxiv bot protection)", cache="",
      split="not stated in abstract/README", quote="", benchmark="three independent evaluation sets; 340 approved drug targets; six common diseases",
      metric="AUPRC 0.91 to 0.46 for the same method across domains; models share 17.1%-31.8% of assignments; drug-target recovery 38.8% (mean), 36.5% (joint training), 52.1% (union of five)",
      recurrence="", recurrence_reason="not stated in the opened text", reuse_bench="", reuse_note=""),
 dict(id="Ji_2025", kind="positioning", method="Ji et al. 2025, medRxiv — benchmarking GWAS causal-gene prioritisation for drug discovery", year=2025,
      doi="10.1101/2025.09.23.25336370", url="https://europepmc.org/article/PPR/PPR1090353", access="abstract only (medRxiv full text returned 403)",
      cache="", split="no model trained (evaluation of Open Targets L2G, eQTL colocalisation, nearest gene against drug-trial outcomes)", quote="",
      benchmark="drug trial outcomes for 445 diseases", metric="neither eQTL colocalisation nor L2G outperformed nearest gene at prioritising future approved targets (no number in abstract)",
      recurrence="", recurrence_reason="", reuse_bench="", reuse_note=""),
 dict(id="Wang_2024", kind="positioning", method="Wang, Wen & Morrison 2024, Commun Biol — imperfect gold standards", year=2024,
      doi="10.1038/s42003-024-06482-1", url="https://europepmc.org/article/MED/39020054", access="abstract", cache="", split="no model trained", quote="",
      benchmark="", metric="argues GS-based evaluation misestimates sensitivity/specificity/AUC", recurrence="", recurrence_reason="", reuse_bench="", reuse_note=""),
 dict(id="Liang_2023", kind="positioning", method="Liang et al. 2023, Hum Genet — predicting ExWAS genes from GWAS (evaluates Ei, L2G, PoPS, ABC)", year=2023,
      doi="10.1007/s00439-023-02548-y", url="https://europepmc.org/article/MED/37009933", access="abstract only (paywalled)", cache="", split="no new model",
      quote="", benchmark="ExWAS-significant genes, nine traits", metric="AUPRC Ei 0.52, L2G 0.37, PoPS 0.18, ABC 0.14",
      recurrence="", recurrence_reason="", reuse_bench="", reuse_note=""),
]


def norm(t: str) -> str:
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    return re.sub(r"\s+", " ", t).strip()


def verify(row) -> str:
    if row.get("quote2"):
        a = _verify(row, row["quote"]); b = _verify(row, row["quote2"])
        return a if a != "verified" else b
    return _verify(row, row["quote"])


def _verify(row, quote) -> str:
    row = {**row, "quote": quote}
    if not row["quote"]:
        return "no quote"
    if row["cache"] == "Train_FLAMES.ipynb":
        nb = json.load(open(D.REPO / "Data/flames/FLAMES_paper_analyses-main/Train_FLAMES.ipynb"))
        txt = " ".join("".join(c["source"]) for c in nb["cells"])
        return "verified" if row["quote"] in txt else "NOT FOUND"
    p = CACHE / row["cache"]
    if not p.exists():
        return "cache absent"
    return "verified" if norm(row["quote"]) in norm(p.read_text(errors="ignore")) else "NOT FOUND"


def bench_frames():
    out = {}
    for name in ("OT_GS_2019", "OT_GS_2023"):
        out[name] = pd.read_csv(D.OUT / "b1" / f"{name}_candidates.tsv.gz", sep="\t", usecols=["locus", "gene", "y"])
    out["FLAMES"] = D.load_flames()[0][["locus", "gene", "y"]]
    out["E2G"] = D.load_e2g()[0][["locus", "gene", "y"]]
    return out


def predict(fr, a3):
    p = fr[fr.y == 1].drop_duplicates(["locus", "gene"])
    per_gene = p.groupby("gene")["locus"].nunique()
    r = p.assign(r=p.gene.map(per_gene)).groupby("locus")["r"].max()
    share = {"1": (r == 1).mean(), "2": (r == 2).mean(), "3-4": ((r >= 3) & (r <= 4)).mean(), ">=5": (r >= 5).mean()}
    est = sum(share[k] * a3["bins"][k]["inflation"]["est_pp"] for k in share)
    lo = sum(share[k] * a3["bins"][k]["inflation"]["ci95_pp"][0] for k in share)
    hi = sum(share[k] * a3["bins"][k]["inflation"]["ci95_pp"][1] for k in share)
    return share, est, lo, hi


def main():
    B3.mkdir(parents=True, exist_ok=True)
    a3 = json.load(open(D.OUT / "a3_reuse_dose_response.json"))
    frames = bench_frames()
    bench = {}
    for k, fr in frames.items():
        share, est, lo, hi = predict(fr, a3)
        bench[k] = {"reuse": D.reuse_density(fr)["pct_positive_genes_reused_ge2"], "share": share, "pred": (est, lo, hi)}
    recs = []
    for r in ROWS:
        d = {k: r[k] for k in ("id", "kind", "method", "year", "doi", "url", "access", "split", "quote", "benchmark", "metric",
                               "recurrence", "recurrence_reason")}
        d["access_date"] = ACC
        d["quote_check"] = verify(r)
        d["quote2"] = r.get("quote2", "")
        b = r["reuse_bench"]
        d["benchmark_reuse_pct"] = round(bench[b]["reuse"], 1) if b else ""
        d["reuse_note"] = r["reuse_note"]
        exposed = r["recurrence"].startswith("yes")
        if r["kind"] != "method":
            d["predicted_inflation_pp"] = ""
        elif r["recurrence"] in ("no", "no (positives)", "no (positives); negatives not addressed"):
            d["predicted_inflation_pp"] = "0 by construction (gene identity blocked for positives)"
        elif r["recurrence"].startswith("not"):
            d["predicted_inflation_pp"] = "not exposed (evaluation labels not used in training)"
        elif exposed and b:
            e, lo, hi = bench[b]["pred"]
            d["predicted_inflation_pp"] = f"PREDICTION {e:.1f} [{lo:.1f}, {hi:.1f}]"
        elif exposed or r["recurrence"] == "partly":
            d["predicted_inflation_pp"] = "not computable (benchmark not on disk / not locus-level)"
        else:
            d["predicted_inflation_pp"] = "not computable (abstract only)"
        recs.append(d)
    t = pd.DataFrame(recs)
    t.to_csv(B3 / "census.tsv", sep="\t", index=False)
    # benchmark-level predictions (post hoc, labelled): what a LOLO-type split would add on each on-disk benchmark
    bp = pd.DataFrame([{"benchmark": k, "pct_positive_genes_reused": round(v["reuse"], 1),
                        **{f"share_loci_reuse_{s}": round(x, 3) for s, x in v["share"].items()},
                        "predicted_LOLO_inflation_pp": round(v["pred"][0], 1),
                        "range_from_bin_CIs_pp": f"[{v['pred'][1]:.1f}, {v['pred'][2]:.1f}]"} for k, v in bench.items()])
    bp.to_csv(B3 / "benchmark_predictions_posthoc.tsv", sep="\t", index=False)
    write_md(t, bp)
    print(t[["id", "kind", "split", "recurrence", "quote_check", "benchmark_reuse_pct", "predicted_inflation_pp"]].to_string())
    print(bp.to_string())


def write_md(t, bp):
    run = json.load(open(B3 / "search_log" / "run.json"))
    pool = pd.read_csv(B3 / "screening_pool.tsv", sep="\t")
    m = t[t.kind == "method"]
    L = ["# B3 literature census — method note (generated by code/1_core/v100_v104_corrected_pipeline/v100_21_b3_census.py from census.tsv; do not edit)", "",
         "Protocol: analysis notes, Amendment 3 (registered 2026-12-11T17:55Z before any search result was read), with "
         "Amendments 3a-3c (screening aid and its correction, written before screening outcomes). Access date of every source: "
         f"{ACC}.", "", "## Searches (run " + run["run_utc"] + ")", ""]
    for k, v in run["queries"].items():
        L.append(f"- {k}: " + (f"{v['hitCount']} hits, {v['retrieved']} retrieved — `{v['query']}` with {v['date_filter']}" if "hitCount" in v
                              else f"{v['retrieved_2019_2026']} records 2019-2026"))
    for k, v in run["seeds"].items():
        L.append(f"- seed {k} ({v['source']} {v['id']}): {v['references']} references, {v['citations']} citations")
    L += ["", f"Unique 2019-2026 records: {len(pool)}; passing stage 1: {int(pool.stage1.sum())}. Backward references of the six seeds "
          "read in full; forward citations read when matching the Amendment 3c pattern.", "",
          "## Census counts", "",
          f"- Included supervised methods: {len(m)} (of which abstract-only: {int((m.access.str.startswith('abstract')).sum())}); "
          f"eligibility unclear (abstract only): {int((t.kind == 'unclear').sum())}; positioning papers: {int((t.kind == 'positioning').sum())}.",
          "- Included methods by split protocol:"]
    for s, n in m.split.replace("", "not stated (abstract only)").value_counts().items():
        L.append(f"  - {n} x {s}")
    ex = m[m.recurrence.str.startswith("yes") | (m.recurrence == "partly")]
    L.append(f"- Published accuracies whose split lets positive genes recur between training and test: {len(ex)} "
             f"({', '.join(ex.id)}); full gene recurrence (LOTO): {int(m.recurrence.str.startswith('yes').sum())}.")
    L += ["", "## Predicted inflation (MODEL-BASED PREDICTION, not a measurement)", "",
          "Rule (Amendment 3): sum over v100 A3 reuse bins of the benchmark's share of loci x the FinnGen primary-model bin "
          "inflation; range from the bin CIs. Caveat: one model (XGBoost on gene-level-constant features) on one benchmark; LOLO-type "
          "splits; transfer to LOTO and to other feature sets is not established (v100 E2G LOTO - LOGO was +2.3 pp vs LOLO - LOGO +8.5 pp).", ""]
    for r in t.itertuples():
        if r.kind == "method":
            L.append(f"- {r.id}: {r.predicted_inflation_pp}")
    L += ["", "Post-hoc addition (not in Amendment 3; labelled): benchmark-level predictions for the gold standards on disk, "
          "i.e. what a LOLO-type split would add on each benchmark regardless of which method uses it:", "",
          "| benchmark | reuse % | predicted LOLO inflation (pp) | range from bin CIs |", "|---|---|---|---|"]
    for r in bp.itertuples():
        L.append(f"| {r.benchmark} | {r.pct_positive_genes_reused} | {r.predicted_LOLO_inflation_pp} | {r.range_from_bin_CIs_pp} |")
    meas = {"FLAMES": "stats_flames__native.json", "E2G": "stats_e2g__XGB22.json"}
    L += ["", "Calibration check of the prediction rule against v100 MEASUREMENTS (post hoc): the rule is applied to benchmarks where "
          "LOLO - LOGO was measured with the benchmark's own model.", "", "| benchmark | predicted (pp) | measured v100 LOLO - LOGO (pp, 95% CI) |",
          "|---|---|---|"]
    for k, f in meas.items():
        d = json.load(open(D.OUT / f))["differences"]["LOLO_minus_LOGO"]
        r = bp[bp.benchmark == k].iloc[0]
        L.append(f"| {k} | {r.predicted_LOLO_inflation_pp} {r.range_from_bin_CIs_pp} | {d['est_pp']} [{d['ci95_pp'][0]}, {d['ci95_pp'][1]}] |")
    L += ["", "The FinnGen bin effects over-predict on both benchmarks with measurements, so they do not transfer across models/feature "
          "sets; the benchmark-level predictions above are upper-range illustrations, not estimates.", ""]
    L += ["", "## Positioning papers (what the opened text says)", ""]
    for r in t[t.kind == "positioning"].itertuples():
        L.append(f"- {r.method} ({r.access}; {r.url}): {r.metric}. Split/training: {r.split or 'not stated'}.")
    L += ["", "## Limits", "",
          "- One screener; stage 1 is a keyword filter and can miss methods described in other words (Amendment 3a/3c).",
          "- Paywalled or bot-protected texts (FLAMES main text, PsyOPS, Ei journal version, the two positioning preprints) were "
          "read as abstract, preprint or released code only; this is stated per row.",
          "- Quotes were checked against the fetched texts where cached (column quote_check)."]
    (B3 / "census_method.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
