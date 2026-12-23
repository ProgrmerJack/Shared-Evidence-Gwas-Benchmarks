"""v172_02 — separate recomputation of the primary of v172_01. Imports nothing from v139, v163 or v172 code.
Own steps: GTEx calls at the loci read from the Open Targets 25.12 colocalisation table (h4 >= 0.8, GTEx eQTL credible sets, lead within 1 Mb of the gene start in the stored target table, candidate gene), strongest call; cS2G picks and ranks from the stored
per-candidate scores with and without the GTEx strategy (best score, ties and silent loci to the nearest gene body); own gene weights; blocks = connected loci on one chromosome closer than 1 Mb or sharing a labelled or called gene; own bootstrap (4,000 draws, other
seed). Compares labels, point estimates (0.05 points) and interval ends (0.8 points) with analysis.json. Writes results/v172_cs2g_all_loci/verify.json; exit 1 on a difference.
Run: .venv/bin/python -P code/4_consequences/v172_cs2g_all_loci/v172_02_verify.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]; R = REPO / "results"; O = R / "v172_cs2g_all_loci"; X = Path(os.environ.get("NEWBIO_ROOT", str(REPO.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"
L = pd.read_parquet(R / "v139_gwas_same_loci/loci.parquet").sort_values("id", ignore_index=True); K = pd.read_parquet(R / "v139_gwas_same_loci/cand.parquet"); z = np.load(R / "v163_gwas_rank/cs2g_scores.npz"); K["f"], K["n"] = z["FULL"], z["noGTEX"]; ids = L.id[L.n_gtex >= 1].tolist()
t = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet")))).to_table(columns=["id", "genomicLocation", "tss"]).to_pandas(); tss = dict(zip(t.id, t.tss)); ch = {i: str(g["chromosome"]) for i, g in zip(t.id, t.genomicLocation) if g is not None}
co = [p for p in (X / "colocalisation", REPO / "Data/ot_25_12/colocalisation") if p.exists()][0]
m = ds.dataset(sorted(glob.glob(str(co / "*.parquet")))).to_table(columns=["leftStudyLocusId", "rightStudyLocusId", "rightStudyType", "h4"], filter=(pc.field("rightStudyType") == "eqtl") & (pc.field("h4") >= .8) & pc.field("leftStudyLocusId").isin(ids)).to_pandas()
s = ds.dataset(sorted(glob.glob(str(X / "credible_set_25.12/*.parquet")))).to_table(columns=["studyLocusId", "studyId", "chromosome", "position"], filter=pc.field("studyLocusId").isin(m.rightStudyLocusId.unique())).to_pandas(); s = s[s.studyId.str.lower().str.startswith("gtex")]; u = ds.dataset(sorted(glob.glob(str(X / "study_25.12/*.parquet")))).to_table(columns=["studyId", "geneId"], filter=pc.field("studyId").isin(s.studyId.unique())).to_pandas().drop_duplicates("studyId").set_index("studyId").geneId; s["gene"] = s.studyId.map(u)
s = s[[g in tss and tss[g] is not None and not pd.isna(tss[g]) and ch.get(g) == str(c) and abs(p - tss[g]) <= 1_000_000 for g, c, p in zip(s.gene, s.chromosome, s.position)]]
m = m.merge(s[["studyLocusId", "gene"]].rename(columns={"studyLocusId": "rightStudyLocusId"}), on="rightStudyLocusId").merge(K[["id", "gene", "dbody", "rank"]].rename(columns={"id": "leftStudyLocusId"}), on=["leftStudyLocusId", "gene"])
q = m.groupby(["leftStudyLocusId", "gene"]).agg(h=("h4", "max"), n=("rightStudyLocusId", "nunique"), r=("rank", "min")).reset_index(); q["h"] = q.h.round(6); q = q.sort_values(["h", "n", "r"], ascending=[False, False, True]).drop_duplicates("leftStudyLocusId").set_index("leftStudyLocusId").gene
S = pd.read_parquet(O / "labels.parquet").set_index("id"); D = L[L.id.isin(ids)].set_index("id"); D["call"] = q.reindex(D.index); V = {"loci": len(D), "label from the strongest call equal": float((D.call == S.callA.reindex(D.index)).mean())}


def rank_of(col):
    """Rank of each candidate: score descending (12 significant digits), no score last, then distance rank; a locus without any score is ranked by distance."""
    v = K[col].to_numpy(float); v = np.array([float(f"{a:.12g}") if np.isfinite(a) else -np.inf for a in v]); d = pd.DataFrame({"id": K.id, "gene": K.gene, "v": -v, "r": K["rank"]}).sort_values(["id", "v", "r"]); d["k"] = d.groupby("id").cumcount() + 1; return d.set_index(["id", "gene"]).k


rf, rn = rank_of("f"), rank_of("n"); g = lambda r, y: r.reindex(pd.MultiIndex.from_arrays([D.index, y])).to_numpy(float)  # noqa: E731
P = {}
for nm, y in (("A", D.call), ("B", D.gene)):
    a, b = g(rf, y), g(rn, y); P["top-1 accuracy", nm] = (a == 1) * 1. - (b == 1); P["reciprocal rank x 100", nm] = 1 / a - 1 / b
par = list(range(len(D))); D["i"] = range(len(D))


def root(i):
    while par[i] != i:
        par[i] = par[par[i]]; i = par[i]
    return i


o = D.sort_values(["chromosome", "pos"]); last = None; seen = {}
for i, c, p, y, u in zip(o.i, o.chromosome, o.pos.astype(int), o.gene, o.call):
    if last and last[1] == c and p - last[2] < 1_000_000:
        par[root(i)] = root(last[0])
    last = (i, c, p)
    for e in (y, u):
        if e in seen:
            par[root(i)] = root(seen[e])
        seen[e] = i
bl = np.unique([root(i) for i in range(len(D))], return_inverse=True)[1]; nb = bl.max() + 1; W = np.random.default_rng(4).multinomial(nb, np.ones(nb) / nb, 4000); n1 = (D.n_gtex == 1).to_numpy(); A = json.load(open(O / "analysis.json")); worst = [0, 0]; V["blocks"] = int(nb); V["rows"] = {}
for ms in ("top-1 accuracy", "reciprocal rank x 100"):
    for part, k in (("all", np.ones(len(D), bool)), ("one called gene", n1), ("several called genes", ~n1)):
        w = 1 / D.gene[k].groupby(D.gene[k]).transform("size").to_numpy()
        for nm, v in (("A", P[ms, "A"]), ("B", P[ms, "B"]), ("O", P[ms, "A"] - P[ms, "B"])):
            tt, nn = np.bincount(bl[k], w * v[k], nb), np.bincount(bl[k], w, nb); e = 100 * tt.sum() / nn.sum(); ci = np.percentile(100 * (W @ tt) / (W @ nn), [2.5, 97.5]); r = A[ms][part][nm]; d1, d2 = abs(e - r["est"]), max(abs(ci - r["ci"])); worst = [max(worst[0], d1), max(worst[1], d2)]; V["rows"][f"{ms} | {part} | {nm}"] = [round(float(x), 2) for x in (e, *ci, r["est"], *r["ci"])]
V |= {"largest difference in an estimate": round(float(worst[0]), 4), "largest difference in an interval end": round(float(worst[1]), 3)}; ok = V["label from the strongest call equal"] > .995 and worst[0] < .05 and worst[1] < .8; V["VERIFIED"] = bool(ok); json.dump(V, open(O / "verify.json", "w"), indent=1)
print(json.dumps({a: b for a, b in V.items() if a != "rows"}, indent=1)); [print(a, b) for a, b in V["rows"].items() if a.endswith("O")]; sys.exit(not ok)
