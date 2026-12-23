"""v119_05 — DEFA feasibility record (Amendment 26, part 2): which evidence the ten released models use (JSON files only; the .pkl copies are never
opened) and whether our loci can be tested. Writes results/v119_external/defa_feasibility.json. Preprint facts: results/ng_v3_ms/source_cache/defa_v1_full.txt.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v119_external/ (F31, F32); amendments named in its code: Amendment 26.
  Inputs from earlier results (paths written in this file or its imports): ng_v3_ms.
  Raw inputs named in this file or its imports: Data/defa_zenodo_24160786/models/defa_data/models/defa_models_v1.0.0.
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v119_05_defa.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v119_05_defa.py
End of reproduction notes.
"""
import collections
import glob
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
D = REPO / "Data/defa_zenodo_24160786/models/defa_data/models/defa_models_v1.0.0"
GRAPH = ("graph_distance", "adamic_adar", "pagerank_score", "txgnn_distmult")


def fam(f):
    if re.match(r"eqtl_|CLPP_|max_CLPP|mean_CLPP", f):
        return "eQTL (incl. rQTL)"
    if f.startswith(("VEP", "CADD")) or f == "weight_sum":
        return "VEP and CADD"
    if "CRISPR" in f:
        return "CRISPRi-validated ABC links"
    if "distance_to" in f:
        return "distance"
    if f in GRAPH or f.endswith("with_exclusions"):
        return "knowledge graph"
    if f == "omim_gene":
        return "OMIM"
    if f.startswith("random"):
        return "random columns"
    if f in ("chr", "marker_name_hg38", "hgnc_symbol"):
        return "label-encoded chromosome, variant name, gene symbol"
    if re.match(r"ABC|HACER|Jung|Javierre|F5|GeneHancer|Roadmap|EpiMap|cicero|Promoter", f):
        return "other regulatory links"
    raise ValueError(f)


models = {}
for p in sorted(glob.glob(str(D / "*.json"))):
    L = json.load(open(p))["learner"]; n = L["feature_names"]; g = collections.Counter()
    for t in L["gradient_booster"]["model"]["trees"]:
        for l, s, c in zip(t["left_children"], t["split_indices"], t["loss_changes"]):
            if l != -1:
                g[fam(n[s])] += c
    T = sum(g.values()); models[Path(p).stem[4:]] = {"features": len(n), "pqtl_or_sqtl_features": sum("pqtl" in x.lower() or "sqtl" in x.lower() for x in n), "gain_share_pct": {k: round(100 * v / T, 1) for k, v in g.most_common()}}
if len(models) != 10:
    raise RuntimeError("expected ten models")
free = {k: v["gain_share_pct"] for k, v in models.items() if "without" in k}
rng = lambda k, m: f"{min(x.get(k, 0) for x in m.values()):.0f} to {max(x.get(k, 0) for x in m.values()):.0f}%"  # noqa: E731
E, V, I = "eQTL (incl. rQTL)", "VEP and CADD", "label-encoded chromosome, variant name, gene symbol"
tab = [f"{k.replace('_informed_without_graph_features', '')}: eQTL {v.get(E, 0)}, VEP and CADD {v.get(V, 0)}, distance {v.get('distance', 0)}, encoded names {v.get(I, 0)}" for k, v in free.items()]
out = {"verdict": "no valid test with the released files; stopped before any DEFA score was computed", "models": models, "reasons": [
    "Ten models = five training-label sets (FLAMES-style exome signal, metabolite QTL genes, Open Targets gold standard, PoPS-style coding signal, trans-pQTL partners), each with and without knowledge-graph features.",
    f"Inputs shared with our label sources: eQTL ({rng(E, free)} of gain in the five graph-free models), VEP and CADD ({rng(V, free)}), CRISPRi-validated ABC links (at most {max(x.get('CRISPRi-validated ABC links', 0) for x in free.values())}%). No pQTL, sQTL or burden feature in any model ({sum(v['pqtl_or_sqtl_features'] for v in models.values())} found), so our main pQTL result has no counterpart in DEFA. pQTL and burden evidence enter only through training labels (trans-pQTL partners; exome signals).",
    "Gain share, % (graph-free models): " + "; ".join(tab) + ".",
    "Our result compares a model refitted with and without an evidence type on the same labels. DEFA's labelled training tables are not released (the preprint: data 'upon final publication'; the repository holds the training code and three test loci), so no arm can be refitted. No DEFA score for any locus is released either.",
    "Exact scoring of new loci needs CADD v1.6 (86.6 GB compressed), above the 25 GB download limit and the free disk; the VEP 106 cache is 15.5 GB. An approximate score is possible (CADD left out or looked up per variant), and eQTL features could then be set to zero at scoring. That was not run: zeroing an input of a fixed model is not the same as refitting without it, and a null result would not count against the claim.",
    f"The graph-free models also split on label-encoded gene symbols, variant names and chromosome ({rng(I, free)} of gain). The codes are assigned afresh to each scored table, so a gene's score depends on which other loci are scored with it.",
    "What would lift this: the five labelled training tables, or DEFA scores for public credible sets from models trained with and without eQTL and variant-effect features."],
    "already_shown": [
    "The same method scores very differently on labels from different domains: FLAMES AUPRC 0.91 on metabolite QTL genes, 0.69 on drug targets, 0.46 on trans-pQTL partners.",
    "Five models with the same features but different training labels transfer poorly between domains; 153 of 269 features differ in their association, distance to the gene body most.",
    "Curation assumptions pass into predictions and 'can become self-confirming': druggability marks the Open Targets labels (odds ratio 1.93) and hardly the FLAMES ones (1.05). The authors name the loop for the gold standard L2G learns from.",
    "Knowledge-graph features, tested with models trained with and without them: against L2G (26.06) +13.4, +20.0 and +7.9 points on burden, Mendelian and drug labels with the graph, -1.6 to 0.0 without. The gain is 20.9 to 25.5 points where the graph already singles out the true gene and absent where it points elsewhere. They state that Mendelian and drug labels are relations the graph encodes.",
    "So the general idea (labels that repeat a model's inputs inflate it) and the design (retrain without the shared input, compare by label) are already in this preprint, for curated knowledge and for their own model. We must cite it for both."],
    "not_shown": [
    "No QTL, variant-effect or other molecular feature is removed, from DEFA or from L2G.",
    "No labels from cis-pQTL, eQTL or sQTL colocalisation, and no comparison of label types at the same loci.",
    "No estimate of how much of L2G's own lead over the nearest gene depends on evidence shared with the labels. L2G 26.12 is not examined."]}
json.dump(out, open(REPO / "results/v119_external/defa_feasibility.json", "w"), indent=1)
print(json.dumps({k: out[k] for k in ("verdict", "reasons")}, indent=1))
