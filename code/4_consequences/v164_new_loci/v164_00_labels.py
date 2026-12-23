"""v164_00 — labels that use no QTL statistic at GWAS loci of studies that entered Open Targets after release 25.12, so that no earlier stage of this project has used the studies. Counts only: no
score, pick, colocalisation call or Mendelian-randomisation result is read. The file written here is frozen (sha256 in counts.json) before v164_01 and v165 open any outcome.
Studies: GWAS of 26.12 whose studyId is not in 25.12. Loci: their 26.12 credible sets. Labels: v129_00 run unchanged (same gene-trait maps, candidates, clumping, own-product rule); the only
replacement is the table of credible sets. 26.12 gives no p-value per set, so sets are ordered within a trait by log Bayes factor where there is one, fine-mapped sets first (as v129).
Clean label = burden, metabolite or Mendelian label whose coincidental share for the trait is at most 0.25 (v129's tau); a locus whose labels name different genes is dropped.
Columns new_F63 and new_F88: the labelled gene was not among the genes that carried F63/F87 (loci with a call) or that were judged in F88.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v164_new_loci/{labels,loci}.parquet, counts.json.
  Inputs: Data/ot_26_12/{study,credible_set}; those of v129_00; results/{v139_gwas_same_loci/loci.parquet,v162_disease_mr_gtex/picks.parquet} (gene lists only).
  Run: systemd-run --user --scope -p MemoryMax=6G .venv/bin/python -P code/4_consequences/v164_new_loci/v164_00_labels.py
End of reproduction notes.
"""
import glob
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v164_new_loci"; V129 = REPO / "code/3_label_value/v129_true_value/v129_00_labels.py"
sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
from v101_01_coverage import OT, pds  # noqa: E402


def new_sets(st):
    """The credible-set table v129_00 expects, for the new studies."""
    tab = lambda d, c: ds.dataset(sorted(glob.glob(str(REPO / f"Data/ot_26_12/{d}/*.parquet")))).to_table(columns=c, filter=pc.field("studyType") == "gwas").to_pandas()  # noqa: E731
    s = set(tab("study", ["studyId", "studyType"]).studyId) - set(pds(OT / "study_25.12", ["studyId", "studyType"]).query("studyType == 'gwas'").studyId)
    c = tab("credible_set", ["id", "studyId", "chromosome", "leadVariantId", "fineMappingMethod", "confidence", "logBayesFactor", "studyType"]); c = c[c.studyId.isin(s)].drop_duplicates("id"); p = c.leadVariantId.str.split("_").str[1].astype(int)
    o = pd.DataFrame({"id": c.id, "studyId": c.studyId, "chromosome": c.chromosome.astype(str), "pos": p, "confidence": c.confidence, "lp": -pd.to_numeric(c.logBayesFactor, errors="coerce").fillna(0), "susie": c.fineMappingMethod.str.startswith("SuSiE"), "leadVariantId": c.leadVariantId})
    COUNT.update({"new GWAS studies": len(s), "their credible sets": len(o)}); return o[o.chromosome.isin([str(i) for i in range(1, 23)] + ["X"])].merge(st, on="studyId").reset_index(drop=True)


COUNT = {}
src = V129.read_text(); a, b = src.index('; c = B.pds(B.OT / "credible_set_25.12"'), src.index("    # --- gene-trait maps"); src = src[:a] + "; c = new_sets(st)\n" + src[b:]
end = 'R.to_parquet(OUT / "labels.parquet", index=False); json.dump(cnt, open(OUT / "label_counts.json", "w"), indent=1); print(json.dumps(cnt, indent=1)); return 0'; assert src.count(end) == 1
g = {"__name__": "v129_labels", "__file__": str(V129), "new_sets": new_sets}; exec(compile(src.replace(end, "return R, cnt"), str(V129), "exec"), g); R, cnt = g["main"]()
OUT.mkdir(parents=True, exist_ok=True); R = R.sort_values(["id", "trait", "type", "gene"]).reset_index(drop=True); R.to_parquet(OUT / "labels.parquet", index=False)
q = R[R.type.isin(["metabolite", "mendelian", "burden"])].copy(); q["share"] = q.trait_chance / q.trait_labels; q = q[q.share <= 0.25]; n = q.groupby("id").gene.transform("nunique"); drop = q.id[n > 1].nunique(); q = q[n == 1]
q["o"] = q.type.map({"metabolite": 0, "mendelian": 1, "burden": 2}); L = q.sort_values(["id", "o", "share"]).drop_duplicates("id").drop(columns="o").reset_index(drop=True)
o = pd.read_parquet(REPO / "results/v139_gwas_same_loci/loci.parquet"); p = pd.read_parquet(REPO / "results/v162_disease_mr_gtex/picks.parquet"); L["new_F63"] = ~L.gene.isin(set(o.gene[o.call_any.notna()])); L["new_F88"] = ~L.gene.isin(set(p.lab[p.set.str.startswith("PRIMARY")]))
L.to_parquet(OUT / "loci.parquet", index=False); u = lambda m: {"loci": int(m.sum()), "genes": int(L.gene[m].nunique()), "studies": int(L.studyId[m].nunique())}  # noqa: E731
COUNT |= {"clean loci": u(L.gene.notna()), "by type": {t: u(L.type == t) for t in ("metabolite", "mendelian", "burden")}, "dropped, labels disagree": int(drop), "gene not used in F63": u(L.new_F63), "gene not judged in F88": u(L.new_F88), "mean coincidental share": float(L.share.mean()), "sha256 of loci (id, gene)": hashlib.sha256("\n".join(L.id + "|" + L.gene).encode()).hexdigest()}
json.dump(COUNT, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(COUNT, indent=1))
