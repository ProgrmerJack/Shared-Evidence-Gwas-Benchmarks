"""v136_03 — Amendment 44: what each evidence source names at the cis-pQTL loci. Rule of every QTL label of the project: h4 >= 0.8, QTL lead within 1 Mb of the gene's TSS, gene among the candidates, union over tissues and studies.
Sources: gtex (bulk GTEx eQTL), eother (bulk eQTL of all other cohorts), eqtl (all eQTL including single-cell), sqtl (splicing and transcript usage). No method's pick is read.
Writes results/v136_real_errors/calls.parquet (locus, source, genes, n, single, wrong) and counts_calls.json (rows, wrong calls; NOT how often two sources make the same wrong call).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v136_real_errors/ (F61, F62); amendments named in its code: Amendment 44.
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_03_calls.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/30_v136/v136_03_calls.py
End of reproduction notes.
"""
import json
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[3] / "results/v136_real_errors"; L = pd.read_parquet(OUT / "loci.parquet"); K = pd.read_parquet(OUT / "cand.parquet", columns=["studyLocusId", "gene", "rank", "para"]); C = pd.read_parquet(OUT / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4", "clpp", "tissue"]); C = C[C.cis & (C.h4 >= .8)].merge(K.rename(columns={"gene": "geneId"}), on=["studyLocusId", "geneId"]); S = {"gtex": (C.kind == "eqtl") & (C.project == "GTEx"), "eother": (C.kind == "eqtl") & (C.project != "GTEx"), "eqtl": C.kind.isin(["eqtl", "sceqtl"]), "sqtl": C.kind.isin(["sqtl", "tuqtl", "scsqtl", "sctuqtl"])}; tr = dict(zip(L.studyLocusId, L.gene)); o = []
for s, k in S.items():
    g = C[k].groupby("studyLocusId").geneId.agg(lambda v: sorted(set(v))).rename("genes").reset_index(); g["source_e"] = s; o.append(g)
D = pd.concat(o, ignore_index=True); D["n"] = D.genes.str.len(); D["single"] = D.n == 1; D["called"] = [x[0] if len(x) == 1 else None for x in D.genes]; D["truth"] = D.studyLocusId.map(tr); D["wrong"] = D.single & (D.called != D.truth); D["truth_named"] = [t in x for t, x in zip(D.truth, D.genes)]; D.to_parquet(OUT / "calls.parquet", index=False)
x = L[["studyLocusId", "gene", "first", "seen", "block", "source", "cod_true", "cod_other", "para"]]; R = {}
for nm, k in (("PRIMARY: one locus per gene, new genes", x["first"] & ~x.seen), ("one locus per gene, seen genes", x["first"] & x.seen), ("all signals, new genes", ~x.seen)):
    q = x[k]; R[nm] = {"loci": len(q), "genes": int(q.gene.nunique())}
    for s in S:
        d = D[D.source_e == s].merge(q, on="studyLocusId"); w = d[d.wrong]; clean = w[(w.cod_true <= .01) & (w.cod_other <= .01)]; R[nm][s] = {"any call": len(d), "single call": int(d.single.sum()), "wrong": len(w), "wrong, genes": int(w.gene.nunique()), "wrong, blocks": int(w.block.nunique()), "wrong, no altering variant": len(clean), "several genes named": int((d.n > 1).sum())}
json.dump(R, open(OUT / "counts_calls.json", "w"), indent=1); print(json.dumps(R, indent=1))
