"""v171_02 — separate recomputation of v171_01 from the raw stage tables; imports nothing from v152, v136 or v138 code except the published list of signals (support.parquet holds ids; genes, calls and support are rebuilt here).
Own steps: colocalisation rows (bulk eQTL, h4 >= 0.8, cis, candidate gene), the single GTEx call, the number of other projects that name the same gene, the nearest gene by body distance (then TSS distance), own gene weights,
own 1 Mb blocks over the pooled signals, own bootstrap (4,000 draws, other seed). Compares calls, support, bins, point estimates (0.05 points) and interval ends (1.5 points). Writes results/v171_agreement/verify.json; exit 1 on a difference.
Run: .venv/bin/python -P code/4_consequences/v171_agreement/v171_02_verify.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3] / "results"; O = R / "v171_agreement"; T = pd.read_parquet(O / "support.parquet"); rows = []
for name, d in (("v136_real_errors", "first protein set (UKB-PPP, Sun 2018)"), ("v138_replication", "replication (ARIC, MESA, EPIC)")):
    ids = set(T.studyLocusId[T.set == d]); lo = pd.read_parquet(R / name / "loci.parquet"); lo = lo[lo.studyLocusId.isin(ids)].drop_duplicates("studyLocusId").set_index("studyLocusId"); k = pd.read_parquet(R / name / "cand.parquet"); k = k[k.studyLocusId.isin(ids)]; c = pd.read_parquet(R / name / "coloc.parquet"); c = c[c.studyLocusId.isin(ids) & (c.kind == "eqtl") & c.cis & (c.h4 >= .8)]
    cand = k.groupby("studyLocusId").gene.agg(set).to_dict(); named = {}
    for s, g, p in zip(c.studyLocusId, c.geneId, c.project):
        if g in cand[s]:
            named.setdefault(s, {}).setdefault(p, set()).add(g)
    near = k.sort_values(["studyLocusId", "dbody", "dtss", "gene"]).drop_duplicates("studyLocusId").set_index("studyLocusId").gene
    for s in ids:
        gt = named[s]["GTEx"]; assert len(gt) == 1, s; g = next(iter(gt)); oth = {p: v for p, v in named[s].items() if p != "GTEx"}; rows.append((d, s, lo.gene[s], g, near[s], sum(g in v for v in oth.values()), sum(bool(v - {g}) for v in oth.values()), str(lo.chromosome[s]), int(lo.position[s])))
D = pd.DataFrame(rows, columns=["set", "studyLocusId", "enc", "call", "near", "sup", "dis", "chrom", "pos"]); m = D.merge(T, on=["set", "studyLocusId"]); V = {"signals": len(m), "called gene equal": float((m.call == m.called).mean()), "encoding gene equal": float((m.enc == m.gene).mean()), "support equal": float((m["sup"] == m.support).mean()), "dissent equal": float((m.dis == m.dissent).mean()), "nearest gene equal": float((m.near == m.nearest).mean())}
D = D.sort_values(["chrom", "pos"], ignore_index=True); D["b"] = ((D.chrom != D.chrom.shift()) | (D.pos - D.pos.shift() > 1_000_000)).cumsum() - 1; D["g"] = D.set + D.enc; lab = np.array(["0", "1", "2-3", "4-7", "8 or more"]); D["bin"] = lab[np.searchsorted([1, 2, 4, 8], D["sup"], side="right")]
nb = D.b.max() + 1; W = np.random.default_rng(99).multinomial(nb, np.ones(nb) / nb, 4000); A = json.load(open(O / "analysis.json"))["sets"]["both sets"]; q = {}; worst = [0, 0]


def est(k, y):
    x = D[k]; w = 1 / x.groupby("g").g.transform("size"); n = np.bincount(x.b, w, nb); t = np.bincount(x.b, w * y[k], nb); return 100 * t.sum() / n.sum(), 100 * (W @ t) / (W @ n)


wr, nr = (D.call != D.enc).to_numpy(float), (D.near != D.enc).to_numpy(float)
for part, k0 in (("all", np.ones(len(D), bool)), ("no other cohort names another gene", (D.dis == 0).to_numpy())):
    for b in lab:
        k = k0 & (D.bin == b).to_numpy(); (e, r), (e2, r2) = est(k, wr), est(k, nr); s = A[part][b]
        for nm, x, y in (("W call misses the encoding gene", e, r), ("N nearest gene misses it", e2, r2), ("W - N", e - e2, r - r2)):
            ci = np.percentile(y, [2.5, 97.5]); d1, d2 = abs(x - s[nm]["est"]), max(abs(ci - s[nm]["ci95"])); worst = [max(worst[0], d1), max(worst[1], d2)]; q[f"{part} | {b} | {nm}"] = {"here": [round(float(v), 2) for v in (x, *ci)], "difference in the estimate": round(float(d1), 4), "largest difference in an interval end": round(float(d2), 3)}
V |= {"largest difference in an estimate": round(float(worst[0]), 4), "largest difference in an interval end": round(float(worst[1]), 3), "rows": q}; ok = all(v == 1 for a, v in V.items() if a.endswith("equal") and a != "nearest gene equal") and V["nearest gene equal"] > .98 and worst[0] < .5 and worst[1] < 1.5; V["VERIFIED"] = bool(ok); json.dump(V, open(O / "verify.json", "w"), indent=1); print(json.dumps({a: b for a, b in V.items() if a != "rows"}, indent=1)); sys.exit(not ok)
