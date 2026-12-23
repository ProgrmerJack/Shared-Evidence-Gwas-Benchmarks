"""v173_04 — separate recomputation of v173_03 (colocalisation step at disease and trait loci). Imports nothing from v139, v149, v153, v162 or v173 code. Own steps: nominations from the stored SMR table (P_SMR < 0.05/m, P_HEIDI >= 0.01, candidate gene of the
locus), GTEx colocalisation calls from the Open Targets 25.12 tables (h4 >= 0.8, eQTL credible set of a GTEx study with its lead within 1 Mb of the gene start), picks, nearest gene, weights, bootstrap (4,000 draws of the stored clusters). Compares counts, estimates
(0.05 points) and interval ends (1.5 points). Writes results/v173_mr_steps/disease_verify.json; exit 1 on a difference.
Run: .venv/bin/python -P code/4_consequences/v173_mr_steps/v173_04_disease_verify.py
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

R = Path(__file__).resolve().parents[3]; O = R / "results/v173_mr_steps"; X = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))) / "data/external/ot_25_12_l2g_prediction"; st = json.load(open(O / "disease.json"))
P = pd.read_parquet(R / "results/v162_disease_mr_gtex/picks.parquet"); P = P[P.set.str.startswith("PRIMARY")]; L = pd.read_parquet(R / "results/v153_disease_mr/loci.parquet"); M = json.load(open(R / "results/v162_disease_mr_gtex/analysis.json"))["m"]["GTEx, all tissues"]; C0 = np.unique(L.cluster)
L = L[L.id.isin(P.id)].merge(P[["id", "lab", "tested"]].drop_duplicates("id"), on="id"); G = pd.read_parquet(R / "results/v162_disease_mr_gtex/smr_gtex_disease.parquet", columns=["studyId", "chromosome", "probeID", "p_SMR", "p_HEIDI"]); G = G[(G.p_SMR < .05 / M) & (G.p_HEIDI >= .01)]; G["gene"] = G.probeID.str[:15]
K = L[["id", "studyId", "chromosome", "cand"]].explode("cand").rename(columns={"cand": "gene"}); N = K.merge(G, on=["studyId", "chromosome", "gene"]).groupby(["id", "gene"], as_index=False).p_SMR.min()
t = ds.dataset(sorted(glob.glob(str(R / "Data/ot_25_12/target/*.parquet")))).to_table(columns=["id", "genomicLocation", "tss"]).to_pandas(); tss = dict(zip(t.id, t.tss)); ch = {i: str(g["chromosome"]) for i, g in zip(t.id, t.genomicLocation) if g is not None}
m = ds.dataset(sorted(glob.glob(str(R / "Data/ot_25_12/colocalisation/*.parquet")))).to_table(columns=["leftStudyLocusId", "rightStudyLocusId"], filter=(pc.field("rightStudyType") == "eqtl") & (pc.field("h4") >= .8) & pc.field("leftStudyLocusId").isin(pa.array(sorted(L.id)))).to_pandas()
s = ds.dataset(sorted(glob.glob(str(X / "credible_set_25.12/*.parquet")))).to_table(columns=["studyLocusId", "studyId", "chromosome", "position"], filter=pc.field("studyLocusId").isin(pa.array(m.rightStudyLocusId.unique()))).to_pandas(); s = s[s.studyId.str.lower().str.startswith("gtex")]
u = ds.dataset(sorted(glob.glob(str(X / "study_25.12/*.parquet")))).to_table(columns=["studyId", "geneId"], filter=pc.field("studyId").isin(pa.array(s.studyId.unique()))).to_pandas().drop_duplicates("studyId").set_index("studyId").geneId; s["gene"] = s.studyId.map(u)
s = s[[tss.get(g) is not None and not pd.isna(tss.get(g)) and ch.get(g) == str(c) and abs(p - tss[g]) <= 1_000_000 for g, c, p in zip(s.gene, s.chromosome, s.position)]]; call = set(zip(*m.merge(s.rename(columns={"studyLocusId": "rightStudyLocusId"}), on="rightStudyLocusId")[["leftStudyLocusId", "gene"]].drop_duplicates().T.to_numpy()))
N["co"] = [(i, g) in call for i, g in zip(N.id, N.gene)]; q = L.set_index("id"); W = np.random.default_rng(6).multinomial(len(C0), np.ones(len(C0)) / len(C0), 4000); V = {"m": M, "rows": {}}; worst = [0, 0]; tested = set(P.id[P.tested]); kept = set(N.id[N.co])
for nm, x in {"base (F88)": N, "coloc": N[N.co], "coloc, labelled gene tested": N[N.co & N.id.isin(tested)], "base at the loci the step drops": N[~N.id.isin(kept)], "base at the loci the step keeps": N[N.id.isin(kept)]}.items():
    x = x.sort_values(["id", "p_SMR", "gene"]).drop_duplicates("id"); g = q.lab.reindex(x.id).to_numpy(); nr = q.nearest.reindex(x.id).to_numpy(); c = np.searchsorted(C0, q.cluster.reindex(x.id)); w = 1 / pd.Series(g).groupby(g).transform("size").to_numpy(); n = np.bincount(c, w, len(C0)); y1, y2 = (x.gene.to_numpy() != g) * 1., (nr != g) * 1.; V["rows"][nm] = {"loci": [len(x), st[nm]["loci"]]}
    for lab, y in (("W pick", y1), ("W nearest", y2), ("difference", y1 - y2)):
        z = np.bincount(c, w * y, len(C0)); e = 100 * z.sum() / n.sum(); ci = np.percentile(100 * (W @ z) / (W @ n), [2.5, 97.5]); worst = [max(worst[0], abs(e - st[nm][lab]["est"])), max(worst[1], *abs(ci - st[nm][lab]["ci95"]))]; V["rows"][nm][lab] = [round(float(v), 2) for v in (e, *ci)]
V |= {"largest difference in an estimate": round(float(worst[0]), 4), "largest difference in an interval end": round(float(worst[1]), 2)}; ok = all(r["loci"][0] == r["loci"][1] for r in V["rows"].values()) and worst[0] < .05 and worst[1] < 1.5; V["VERIFIED"] = bool(ok); json.dump(V, open(O / "disease_verify.json", "w"), indent=1); print(json.dumps(V, indent=1)); sys.exit(not ok)
