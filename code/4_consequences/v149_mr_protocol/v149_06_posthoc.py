"""v149_06 — POST HOC rows for F74 (Note 57b), chosen after the outcomes of Amendment 57 were read; not part of the analysis.
(a) P1 restricted to nominations at assays whose encoding gene has an eQTLGen instrument (any probe of the encoding gene tested by SMR there), and the rest.
    Same nomination rule, weights and bootstrap as v149_03 (imports its functions).
(b) Symbol-collision check redone with a symbol map from the 49 GTEx v8 .epi files: wrong nominations whose gene symbol equals the encoding gene's symbol.
    (The registered CONTEXT check used Data/reference/ensg_to_symbol.tsv, which covers none of the wrong pairs; Note 57b.)
Writes results/v149_mr_protocol/posthoc.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v149_mr_protocol/ (F74); amendments named in its code: Amendment 57, Note 57b.
  Inputs: results/v149_mr_protocol/{assays,cand,smr_eqtlgen}.parquet, smr_genomewide_m.json; data_cache/v149_mr_protocol/gtex (unpacked by run_build.sh).
  Run: .venv/bin/python -I code/4_consequences/v149_mr_protocol/v149_06_posthoc.py (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent)); from v149_02_counts import OUT, REPO, RULES, Boot, ci, load, nominate  # noqa: E402

GTEX = REPO / "data_cache/v149_mr_protocol/gtex/GTEx_V8_cis_eqtl_summary_lite/eQTL_besd_lite"


def main():
    A, K, T, G, m = load(); B = Boot(A.cluster.unique()); ai = A.set_index(["study", "assay"])
    N = nominate(T, m, next(iter(RULES))).copy().reset_index(drop=True)
    N["egene"] = [ai.gene[(s, a)] for s, a in zip(N.study, N.assay)]; N["cluster"] = [ai.cluster[(s, a)] for s, a in zip(N.study, N.assay)]; N["wrong"] = N.probe != N.egene
    tested = T[["study", "assay", "probe"]].merge(A[["study", "assay", "gene"]], on=["study", "assay"])
    inst = set(map(tuple, tested[tested.probe == tested.gene][["study", "assay"]].drop_duplicates().values))
    k = pd.Series([(s, a) in inst for s, a in zip(N.study, N.assay)])
    o = {"note": "POST HOC (Note 57b); not registered", "all nominations (equals v149_03 P1)": {"pairs": len(N), "W": ci(B.share(N.egene, N.cluster, N.wrong))}}
    for nm, sel in (("encoding gene has an eQTLGen instrument at the assay", k), ("encoding gene has no eQTLGen instrument at the assay", ~k)):
        q = N[sel.values]
        o[nm] = {"pairs": len(q), "assays": int(q.groupby(["study", "assay"]).ngroups), "encoding_genes": int(q.egene.nunique()), "W": ci(B.share(q.egene, q.cluster, q.wrong))}
    o["assays tested by SMR"] = int(T.groupby(["study", "assay"]).ngroups); o["assays whose encoding gene has an eQTLGen instrument"] = len(inst)
    sym = pd.concat([pd.read_csv(p, sep="\t", header=None, usecols=[1, 4], names=["ensg", "symbol"]) for p in sorted(GTEX.glob("*.lite.epi"))]).drop_duplicates("ensg").set_index("ensg").symbol
    w = N[N.wrong]; both = w.probe.isin(sym.index) & w.egene.isin(sym.index)
    o["symbol check (GTEx .epi map)"] = {"ids in map": int(len(sym)), "wrong pairs": int(len(w)), "wrong pairs with both ids in map": int(both.sum()),
                                         "wrong pairs whose symbols are equal": int((w.probe[both].map(sym) == w.egene[both].map(sym)).sum())}
    json.dump(o, open(OUT / "posthoc.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
