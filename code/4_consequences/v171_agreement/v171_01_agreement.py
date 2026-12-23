"""v171_01 — does support from more eQTL cohorts make a single-gene colocalisation call right?
F62 compared GTEx with all other cohorts taken as one source. Here the support is counted: at every signal where GTEx names exactly one gene (1,568 signals of the first protein set, 2,221 of the
replication set; the published sets), how often does the call miss the encoding gene, by the number of other eQTL Catalogue projects whose colocalisation names the same gene?
Design, fixed on label-free counts before any call was compared with the encoding gene in this stage:
  support    number of bulk eQTL projects other than GTEx with h4 >= 0.8 for the called gene (cis, candidate gene; rule of every call of the project); dissent = number that name any other gene.
  bins       0, 1, 2-3, 4-7, 8 or more supporting projects.
  outcome    W = share of calls that are not the encoding gene; N = share at which the nearest gene (gene body) is not. Each encoding gene has weight 1 per set within a bin; intervals from the block
             bootstrap of v152 (blocks over the pooled signals, 5,000 draws).
  PRIMARY    W where 8 or more projects support the call, both sets pooled: 'support from many cohorts leaves errors' if the lower end is above 10%, 'support from many cohorts removes most errors' if
             the upper end is below 10%, else 'undecided'.
  SECONDARY  the change from 1 to 8 or more supporting projects; the same where no project dissents; each set; strongest signal per protein (first set); W - N per bin.
  The estimate is of interest whatever it is: it says how much a user gains by asking for more cohorts.
Steps: counts | analysis. Writes results/v171_agreement/{counts,analysis}.json, support.parquet.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v171_agreement/ (F97).
  Inputs: results/v136_real_errors/{loci,calls,cand,coloc}.parquet; results/v138_replication/{loci,calls,cand,coloc}.parquet; Data/pqtl_epic_norfolk_zenodo_7576293 (assay list).
  Run: .venv/bin/python -P code/4_consequences/v171_agreement/v171_01_agreement.py counts analysis (memory cap 5 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v152_second_source"))
import v152_lib as V  # noqa: E402

A = V.A; OUT = V.REPO / "results/v171_agreement"; EDGES = [(0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 7, "4-7"), (8, 99, "8 or more")]; LIMIT = 10.0


def support(which):
    out, K, D = V.gtex_single(which); c = pd.read_parquet(out / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4"]); c = c[(c.kind == "eqtl") & (c.project != "GTEx") & c.cis & (c.h4 >= 0.8)]
    c = c.merge(K.K[["studyLocusId", "gene"]], left_on=["studyLocusId", "geneId"], right_on=["studyLocusId", "gene"])[["studyLocusId", "geneId", "project"]].drop_duplicates(); c["called"] = c.studyLocusId.map(D.set_index("studyLocusId").called); c = c[c.called.notna()]
    s = c.geneId == c.called; D["support"] = D.studyLocusId.map(c[s].groupby("studyLocusId").project.nunique()).fillna(0).astype(int); D["dissent"] = D.studyLocusId.map(c[~s].groupby("studyLocusId").project.nunique()).fillna(0).astype(int)
    k = K.K; near = k[k["rank"] == 0].drop_duplicates("studyLocusId").set_index("studyLocusId").gene; D["nearest"] = D.studyLocusId.map(near); first = pd.read_parquet(out / "loci.parquet"); D["strongest"] = D.studyLocusId.map(first.set_index("studyLocusId")["first"]) if "first" in first else np.nan
    D["set"] = V.SETS[which]; return D[["set", "studyLocusId", "study", "gene", "called", "nearest", "support", "dissent", "strongest", "block", "chromosome", "position"]]


def load():
    P = pd.concat([support(w) for w in (0, 1)], ignore_index=True); P["g"] = P.set + "|" + P.gene; P["bin"] = [next(n for a, b, n in EDGES if a <= x <= b) for x in P.support]; P["block"] = V.pooled_blocks(P); return P


def counts():
    P = load(); C = {"signals": len(P)}
    for nm, d in [("both sets", P), *[(s, P[P.set == s]) for s in V.SETS]]:
        C[nm] = {b: {"signals": int((d.bin == b).sum()), "genes": int(d.g[d.bin == b].nunique()), "no dissent": int(((d.bin == b) & (d.dissent == 0)).sum())} for _, _, b in EDGES}
    g = np.random.default_rng(171); B = A.Boot(P.assign(gene=P.g)); k = (P.bin == "8 or more").to_numpy(); h = []
    for p in (0.1, 0.2, 0.3):
        q = A.ci(B.m((g.random(len(P)) < p).astype(float), k)); h.append(round((q["ci95"][1] - q["ci95"][0]) / 2, 2))
    C["forecast half-width of the primary share (points) if the true share were 10, 20, 30%"] = h; OUT.mkdir(exist_ok=True); json.dump(C, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(C, indent=1))


def word(c):
    return "support from many cohorts leaves errors" if c[0] > LIMIT else "support from many cohorts removes most errors" if c[1] < LIMIT else "undecided"


def table(P, B, k0):
    w, n = (P.called != P.gene).to_numpy(float), (P.nearest != P.gene).to_numpy(float); o = {}; dr = {}
    for _, _, b in EDGES:
        k = k0 & (P.bin == b).to_numpy()
        if k.sum() < 20:
            o[b] = {"signals": int(k.sum())}; continue
        dw, dn = B.m(w, k), B.m(n, k); dr[b] = dw; o[b] = {"signals": int(k.sum()), "genes": int(P.g[k].nunique()), "wrong calls": int(w[k].sum()), "W call misses the encoding gene": A.ci(dw), "N nearest gene misses it": A.ci(dn), "W - N": A.ci(dw - dn)}
    if "8 or more" in dr and "1" in dr:
        o["change from 1 to 8 or more"] = A.ci(dr["8 or more"] - dr["1"])
    if "8 or more" in dr and "0" in dr:
        o["change from 0 to 8 or more"] = A.ci(dr["8 or more"] - dr["0"])
    return o


def analysis():
    P = load(); Q = P.assign(gene=P.g); B = A.Boot(Q); al = np.ones(len(P), bool); R = {"sets": {}}
    for nm, k in [("both sets", al), *[(s, (P.set == s).to_numpy()) for s in V.SETS]]:
        R["sets"][nm] = {"all": table(P, B, k), "no other cohort names another gene": table(P, B, k & (P.dissent == 0).to_numpy()), "some cohort names another gene": table(P, B, k & (P.dissent > 0).to_numpy())}
    s = (P.set == V.SETS[0]).to_numpy() & (P.strongest == True).to_numpy(); R["strongest signal per protein, first set"] = table(P, B, s)  # noqa: E712
    w = (P.called != P.gene).to_numpy(float); R["gate: share wrong in the first set (F61: 37.9%)"] = A.ci(B.m(w, (P.set == V.SETS[0]).to_numpy())); R["all calls, both sets"] = A.ci(B.m(w)); m = (P.support >= 15).to_numpy(); R["15 or more supporting projects"] = {"signals": int(m.sum()), "genes": int(P.g[m].nunique()), "wrong": int(w[m].sum()), "W": A.ci(B.m(w, m))}
    p = R["sets"]["both sets"]["all"]["8 or more"]["W call misses the encoding gene"]; R["decision"] = {"word": word(p["ci95"]), "share": p}
    P.drop(columns="block").to_parquet(OUT / "support.parquet", index=False); json.dump(R, open(OUT / "analysis.json", "w"), indent=1); f = lambda q: f"{q['est']:.1f} [{q['ci95'][0]:.1f}, {q['ci95'][1]:.1f}]"  # noqa: E731
    for nm, t in [("both sets", R["sets"]["both sets"]["all"]), ("both, no dissent", R["sets"]["both sets"]["no other cohort names another gene"]), ("both, dissent", R["sets"]["both sets"]["some cohort names another gene"]), ("first", R["sets"][V.SETS[0]]["all"]), ("replication", R["sets"][V.SETS[1]]["all"]), ("strongest, first", R["strongest signal per protein, first set"])]:
        print(nm)
        for b, v in t.items():
            print("   ", b, "|", (f"{v['signals']} signals, {v['genes']} genes | W {f(v['W call misses the encoding gene'])} | N {f(v['N nearest gene misses it'])} | W-N {f(v['W - N'])}" if "genes" in v else f(v) if "est" in v else v))
    print("gate", f(R["gate: share wrong in the first set (F61: 37.9%)"]), "| all", f(R["all calls, both sets"]), "| 15+", R["15 or more supporting projects"]["signals"], f(R["15 or more supporting projects"]["W"])); print(R["decision"]["word"]); print("finished")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"counts": counts, "analysis": analysis}[s]()
