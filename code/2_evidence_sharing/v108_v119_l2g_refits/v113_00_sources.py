"""v113_00 — evidence source of every L2G 25.12 training positive (labels only; nothing is scored).
Effector-gene-list branches rebuilt from OT 25.06 evidence and otg_gs_230511.json with the rules of the developers' notebook
(Data/ot_gentropy_manuscript/05_effector_gene_list.ipynb); gate: the union must equal the published list (ST18) exactly.
Support of a (gene, disease) pair: drug = ChEMBL phase 3/4 (25.06) or legacy 'ot_platform' (drug-derived per gentropy PR 1364) or legacy
'otg_original' whose 191108 records are all ChEMBL; non-drug = rare-disease branch (score >= 0.95) or legacy record from a non-ChEMBL set.
A positive row takes the union over its study's disease ids found in the list. Writes results/v113_l2g_drug/{positives.parquet, sources.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v113_l2g_drug/ (F8); amendments named in its code: Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_06/evidence, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gentropy_manuscript/ST18_effector_gene_list.csv, Data/ot_gold_standards, Data/ot_gold_standards/gwas_gold_standards.191108.jsonl, Data/ot_gold_standards/otg_gs_230511.json and 1 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v113_00_sources.py  (logged runtime 5 s, logs/v113/v113_00_sources.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v113_00_sources.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v113_lib as T  # noqa: E402

REPO = T.REPO
OUT = REPO / "results/v113_l2g_drug"
EV = REPO / "Data/ot_25_06/evidence"
RARE = ["eva", "uniprot_variants", "gene2phenotype", "genomics_england", "clingen", "uniprot_literature", "orphanet"]


def pairs(src, filt):
    f = sorted(glob.glob(str(EV / f"sourceId={src}/*.parquet")))
    if len(f) != 100:
        raise RuntimeError(f"{src}: {len(f)}/100 files")
    d = ds.dataset(f, format="parquet").to_table(columns=["targetId", "diseaseId"], filter=filt).to_pandas().dropna().drop_duplicates()
    return set(zip(d.targetId, d.diseaseId))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ch = pairs("chembl", pc.field("clinicalPhase").isin([3, 4]))
    rare = {s: pairs(s, pc.field("score") >= 0.95) for s in RARE}
    rare_all = set().union(*rare.values())
    old = {}
    for l in open(REPO / "Data/ot_gold_standards/gwas_gold_standards.191108.jsonl"):
        x = json.loads(l)
        for o in x["trait_info"].get("ontology") or []:
            old.setdefault((x["gold_standard_info"]["gene_id"], o), set()).add(x["metadata"]["set_label"])
    plat, orig_drug, orig_other = set(), set(), set()
    for l in open(REPO / "Data/ot_gold_standards/otg_gs_230511.json"):
        x = json.loads(l)
        if x["gold_standard_info"]["highest_confidence"] not in ("High", "Medium"):
            continue
        for o in x["trait_info"]["ontology"] or []:
            k = (x["gold_standard_info"]["gene_id"], o)
            if x["metadata"]["set_label"] == "ot_platform":
                plat.add(k)
            else:
                sets = old[k]
                if any(s.startswith("ChEMBL") for s in sets):
                    orig_drug.add(k)
                if any(not s.startswith("ChEMBL") for s in sets):
                    orig_other.add(k)
    e = pd.read_csv(REPO / "Data/ot_gentropy_manuscript/ST18_effector_gene_list.csv")
    egl = set(zip(e["Ensembl gene ID"], e["EFO ID"]))
    union = ch | rare_all | plat | orig_drug | orig_other
    gate = {"chembl": len(ch), "chembl_published": 25685, "rare": len(rare_all), "rare_published": 16371,
            "legacy": len(plat | orig_drug | orig_other), "legacy_published": 812, "union": len(union), "published": len(egl),
            "missing": len(egl - union), "extra": len(union - egl)}
    gate["passes"] = union == egl and len(ch) == 25685 and len(rare_all) == 16371 and gate["legacy"] == 812
    print("GATE", json.dumps(gate), flush=True)
    drug_genes = {g for g, _ in pairs("chembl", None)}
    tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet", columns=["studyLocusId", "geneId", "goldStandardSet"])
    m = T.credible_meta(set(tr.studyLocusId), ("studyId", "variantId", "chromosome"))
    P = tr[tr.goldStandardSet == 1].join(m, on="studyLocusId")
    g = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/l2g_gold_standard_input/*.json")))], ignore_index=True)
    g = g[g.goldStandardSet == "positive"].drop_duplicates(["studyId", "variantId", "geneId"])
    P = P.merge(g[["studyId", "variantId", "geneId", "diseaseIds"]], on=["studyId", "variantId", "geneId"], how="left", validate="many_to_one")
    if P.diseaseIds.isna().any():
        raise RuntimeError("positive without gold-standard record")
    src = {"chembl_p34": ch, "legacy_platform": plat, "legacy_chembl": orig_drug, "rare": rare_all, "legacy_nondrug": orig_other}
    for k, s in src.items():
        P[k] = [any((a, d) in s for d in D) for a, D in zip(P.geneId, P.diseaseIds)]
    P["drug"] = P.chembl_p34 | P.legacy_platform | P.legacy_chembl
    P["nondrug"] = P.rare | P.legacy_nondrug
    if not (P.drug | P.nondrug).all():
        raise RuntimeError("positive without any source")
    P["cls"] = P.drug.map({True: "drug", False: ""}) + P.nondrug.map({True: "nondrug", False: ""})
    P["cls"] = P.cls.map({"drug": "drug_only", "nondrug": "nondrug_only", "drugnondrug": "both"})
    P["gene_has_chembl_drug"] = P.geneId.isin(drug_genes)
    loc = P.groupby("studyLocusId").cls.agg(lambda x: "+".join(sorted(set(x))))
    res = {"gate": gate, "positives": int(len(P)), "loci": int(P.studyLocusId.nunique()), "genes": int(P.geneId.nunique()),
           "rows_by_class": P.cls.value_counts().to_dict(), "genes_by_class": P.groupby("cls").geneId.nunique().to_dict(),
           "loci_by_class": loc.value_counts().to_dict(), "rows_by_source": {k: int(P[k].sum()) for k in src},
           "drug_only_rows_resting_on_legacy_platform_alone": int((P.cls.eq("drug_only") & ~P.chembl_p34 & ~P.legacy_chembl).sum()),
           "of_those_gene_without_any_chembl_drug": int((P.cls.eq("drug_only") & ~P.chembl_p34 & ~P.legacy_chembl & ~P.gene_has_chembl_drug).sum()),
           "top_drug_only_genes": P[P.cls == "drug_only"].geneId.value_counts().head(15).to_dict(),
           "top_nondrug_only_genes": P[P.cls == "nondrug_only"].geneId.value_counts().head(15).to_dict()}
    P.drop(columns="diseaseIds").to_parquet(OUT / "positives.parquet", index=False)
    json.dump(res, open(OUT / "sources.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
    if not gate["passes"]:
        raise SystemExit("GATE FAILED: rebuilt list differs from the published list")


if __name__ == "__main__":
    main()
