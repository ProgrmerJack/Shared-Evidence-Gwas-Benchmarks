"""v149_08 — separate recomputation of v149_07 from the parquet tables, without the v149 helper module: own nomination rule
(P_SMR < 0.05/m, P_HEIDI >= 0.01, protein-coding candidate), own pick (smallest P_SMR), own comparison with the nearest gene.
Counts and unweighted shares (the weighted estimates of v149_07 use one weight per encoding gene). Writes one_pick_verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v149_mr_protocol/ (F77).
  Inputs: results/v149_mr_protocol/{assays,cand,smr_eqtlgen}.parquet, smr_genomewide_m.json.
  Run: code/4_consequences/v149_mr_protocol/v149_08_one_pick_verify.py.
End of reproduction notes.
"""
import json
from pathlib import Path

import pandas as pd

O = Path(__file__).resolve().parents[3] / "results/v149_mr_protocol"
A = pd.read_parquet(O / "assays.parquet"); K = pd.read_parquet(O / "cand.parquet"); T = pd.read_parquet(O / "smr_eqtlgen.parquet")
m = json.load(open(O / "smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]
T["gene"] = T.probeID.str.split(".").str[0]
cand = set(zip(K.study, K.assay, K.gene))
ok = (T.p_SMR < 0.05 / m) & (T.p_HEIDI >= 0.01) & pd.Series([x in cand for x in zip(T.study, T.assay, T.gene)], index=T.index)
N = T[ok.values]
P = N.loc[N.groupby(["study", "assay"]).p_SMR.idxmin(), ["study", "assay", "gene"]].merge(A[["study", "assay", "gene", "nearest_index"]].rename(columns={"gene": "egene"}), on=["study", "assay"])
d = P[P.gene != P.nearest_index]
o = {"nominations": int(len(N)), "assays": int(len(P)), "pick wrong (unweighted %)": round(100 * (P.gene != P.egene).mean(), 2),
     "nearest wrong (unweighted %)": round(100 * (P.nearest_index != P.egene).mean(), 2), "assays where the picks differ": int(len(d)),
     "protocol right, nearest wrong": int(((d.gene == d.egene) & (d.nearest_index != d.egene)).sum()),
     "nearest right, protocol wrong": int(((d.nearest_index == d.egene) & (d.gene != d.egene)).sum()), "both wrong": int(((d.gene != d.egene) & (d.nearest_index != d.egene)).sum())}
json.dump(o, open(O / "one_pick_verify.json", "w"), indent=1); print(json.dumps(o, indent=1))
