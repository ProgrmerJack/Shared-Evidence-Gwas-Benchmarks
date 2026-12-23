"""v173_03 — does colocalisation also repair the Mendelian-randomisation protocol at disease and trait loci (F88)? Same loci, labels, nominations and nearest genes as v162 (49 GTEx tissues as instruments; labels from metabolism,
Mendelian disease or rare-variant burden, coincidental share at most 0.25). A nomination now also needs a GTEx colocalisation call for the gene at the locus (Open Targets 25.12, h4 >= 0.8, the rule of every call of the project).
Design, fixed before any pick of this step met a label: one gene per locus, the nominated and colocalising gene with the smallest P_SMR; W = share of loci whose pick is not the labelled gene, against the nearest gene at the same loci;
each labelled gene weight 1; cluster bootstrap of v149. PRIMARY = all loci with such a gene, pooled labels; words of v173_01. Secondary: loci whose labelled gene was tested; the base protocol at the loci the step drops; metabolite and
Mendelian labels alone. Expected half-width about 10 points: a fall of the difference from +11.7 towards zero is visible only if large.
Steps: counts | analysis. Writes results/v173_mr_steps/{disease_calls.parquet,disease_counts.json,disease.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v173_mr_steps/ (F99).
  Inputs: as v162_04 (results/v162_disease_mr_gtex, results/v153_disease_mr); Open Targets 25.12 colocalisation and credible sets.
  Run: .venv/bin/python -P code/4_consequences/v173_mr_steps/v173_03_disease.py counts analysis (memory cap 5 GB; about 1 minute).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
H = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(H / d) for d in ("v162_disease_mr_gtex", "v153_disease_mr", "v149_mr_protocol", "v139_gwas_same_loci")]
from v162_03_forecast import REPO, load, nominate  # noqa: E402
from v149_02_counts import Boot, ci  # noqa: E402

OUT = REPO / "results/v173_mr_steps"


def data():
    L, E, G, m = load(); L = L[L.label_pooled.notna()].copy(); N = nominate(G[G.id.isin(set(L.id))], 0.05 / m["gtex"]); f = OUT / "disease_calls.parquet"
    if not f.exists():
        import v139_00_build as B0
        c = B0.calls(L[["id", "cand"]])["gtex"]; c.rename("called").rename_axis("id").reset_index().to_parquet(f, index=False)
    C = pd.read_parquet(f).set_index("id").called; cs = {(i, g) for i, v in C.items() for g in v}; N["coloc"] = [(i, g) in cs for i, g in zip(N.id, N.probe)]; S = G[G.id.isin(set(L.id))][["id", "probe"]].drop_duplicates().merge(L[["id", "label_pooled"]], on="id"); tested = set(S.id[S.probe == S.label_pooled])
    return L, N, C, tested


def pick(N, L, lab="label_pooled"):
    q = L[L[lab].notna()].set_index("id"); x = N[N.id.isin(q.index)].sort_values(["id", "p_SMR", "probe"]).drop_duplicates("id")[["id", "probe"]].rename(columns={"probe": "pick"}); x["lab"] = x.id.map(q[lab]); x["near"] = x.id.map(q.nearest); x["cluster"] = x.id.map(q.cluster); return x


def compare(B, x):
    a, b = B.share(x.lab, x.cluster, x.pick != x.lab), B.share(x.lab, x.cluster, x.near != x.lab); d = x[x.pick != x.near]; o = {"loci": len(x), "genes": int(x.lab.nunique()), "W pick": ci(a), "W nearest": ci(b), "difference": ci(a - b)}; c = o["difference"]["ci95"]
    o["word"] = "wrong more often than the nearest gene" if c[0] > 0 else "wrong less often than the nearest gene" if c[1] < 0 else "not distinguishable from the nearest gene"; o["picks differ"] = {"loci": len(d), "nearest right": int((d.near == d.lab).sum()), "protocol right": int((d.pick == d.lab).sum())}; return o


def counts():
    L, N, C, tested = data(); x, y = pick(N, L), pick(N[N.coloc], L); o = {"loci with a pooled label": len(L), "loci with a GTEx colocalisation call": int(L.id.isin(C.index).sum()), "base: loci, genes": [len(x), int(x.lab.nunique())], "with colocalisation: loci, genes": [len(y), int(y.lab.nunique())], "nominations (locus, gene)": int(len(N.drop_duplicates(["id", "probe"]))), "of which colocalise": int(len(N[N.coloc].drop_duplicates(["id", "probe"])))}
    json.dump(o, open(OUT / "disease_counts.json", "w"), indent=1); print(json.dumps(o, indent=1))


def analysis():
    L, N, C, tested = data(); B = Boot(np.sort(pd.read_parquet(REPO / "results/v153_disease_mr/loci.parquet", columns=["cluster"]).cluster.unique())); x, y = pick(N, L), pick(N[N.coloc], L); f = lambda q: f"{q['est']:.1f} [{q['ci95'][0]:.1f}, {q['ci95'][1]:.1f}]"  # noqa: E731
    R = {"base (F88)": compare(B, x), "coloc": compare(B, y), "base, labelled gene tested": compare(B, x[x.id.isin(tested)]), "coloc, labelled gene tested": compare(B, y[y.id.isin(tested)]), "base at the loci the step drops": compare(B, x[~x.id.isin(set(y.id))]), "base at the loci the step keeps": compare(B, x[x.id.isin(set(y.id))]),
         "base, metabolite and Mendelian labels": compare(B, pick(N, L, "label_primary")), "coloc, metabolite and Mendelian labels": compare(B, pick(N[N.coloc], L, "label_primary"))}
    s = json.load(open(REPO / "results/v162_disease_mr_gtex/analysis.json")); s = s[next(k for k in s if k.startswith("PRIMARY"))]["(a) all loci with a nomination"]["difference pick - nearest"]["est"]; R["gate: base equals F88"] = abs(s - R["base (F88)"]["difference"]["est"]) < 1e-9
    json.dump(R, open(OUT / "disease.json", "w"), indent=1); [print(f"{k:42s} {v['loci']:4d} loci {v['genes']:4d} genes | pick {f(v['W pick'])} | nearest {f(v['W nearest'])} | diff {f(v['difference'])} | {v['word']} | {v['picks differ']}") for k, v in R.items() if isinstance(v, dict)]; print("gate", R["gate: base equals F88"]); print("finished")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"counts": counts, "analysis": analysis}[s]()
