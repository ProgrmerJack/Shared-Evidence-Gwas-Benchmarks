"""v173_02 — separate recomputation of v173_01. Imports nothing from v149 or v173 code. Own steps: the druggable probes with a cis SNP at P < 5e-8 are taken from the stored SMR query and the LD reference (m_d recounted with awk-free pandas code);
colocalisation by direct enumeration of the hypotheses (sums of prior-weighted products of Bayes factors over single variants, written without the log-difference step) at every nominated pair; nominations, picks, nearest gene, gene weights;
gene-cluster bootstrap with another seed (4,000 draws). Compares PP.H4 (0.001), picks, point estimates (0.05 points) and interval ends (2 points). Writes results/v173_mr_steps/verify.json; exit 1 on a difference.
Run: .venv/bin/python -P code/4_consequences/v173_mr_steps/v173_02_verify.py (needs data_cache/v173_mr_followup of v173_01).
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pv
import pyarrow.dataset as ds

R = Path(__file__).resolve().parents[3]; O = R / "results/v173_mr_steps"; I = R / "results/v149_mr_protocol"; C = R / "data_cache"
rd = lambda f: pv.read_csv(f, parse_options=pv.ParseOptions(delimiter="\t"), convert_options=pv.ConvertOptions(include_columns=["SNP", "Probe", "b", "SE"])).to_pandas()  # noqa: E731
A = pd.read_parquet(I / "assays.parquet"); T = pd.read_parquet(I / "smr_eqtlgen.parquet"); G = pd.read_parquet(I / "smr_gtex.parquet"); K = pd.read_parquet(I / "cand.parquet"); T["gene"] = T.probeID.str[:15]; G["gene"] = G.probeID.str[:15]
t = ds.dataset(sorted(glob.glob(str(R / "Data/ot_25_12/target/*.parquet")))).to_table(columns=["id", "approvedSymbol"]).to_pandas(); sy = dict(zip(t.approvedSymbol, t.id)); d = pd.read_csv(R / "Data/druggable_genome_dgidb/dgidb_genes_HingoraniCasas_2017-05-31.tsv", sep="\t", dtype=str)
D = {sy.get(a) or sy.get(b) for a, b in zip(d.gene_name, d.gene_claim_name)} - {None}; ref = set()
for c in range(1, 23):
    ref.update(line.split("\t")[1] for line in open(C / f"v149_mr_protocol/ld/1000G_EUR_Phase3_plink/1000G.EUR.QC.{c}.bim"))
top = rd(C / "v173_mr_followup/druggable_top.txt"); md = top.Probe[[s in ref for s in top.SNP]].nunique(); m = json.load(open(I / "smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]
cand = set(zip(K.study, K.assay, K.gene)); T["ok"] = [x in cand for x in zip(T.study, T.assay, T.gene)]; T = T[T.ok & (T.p_HEIDI >= .01)]; T["base"] = T.p_SMR < .05 / m; T["drug"] = T.gene.isin(D) & (T.p_SMR < .05 / md); N = T[T.base | T.drug].copy()
h = G[G.p_SMR < .05]; pos = {k: set(np.sign(v)) for k, v in h.groupby(["study", "assay", "gene"]).b_SMR}; N["rep"] = [np.sign(b) in pos.get((s, a, g), ()) for s, a, g, b in zip(N.study, N.assay, N.gene, N.b_SMR)]
E = {k: v.drop_duplicates("SNP").set_index("SNP") for k, v in rd(C / "v173_mr_followup/nominated.txt").groupby("Probe")}


def h4(s, a, p):
    y = pd.read_csv(C / f"v149_mr_protocol/ma/{s}/{a}.ma", sep=" ").drop_duplicates("SNP").set_index("SNP"); x = E[p].join(y[["b", "se"]].rename(columns={"b": "by", "se": "sy"}), how="inner"); x = x[(x.SE > 0) & (x.sy > 0) & (x.SE < 1e6) & (x.sy < 1e6)]; b = []
    for e, s_ in ((x.b, x.SE), (x.by, x.sy)):
        w = .0225; v = s_.to_numpy(float) ** 2; z2 = (e.to_numpy(float) ** 2) / v; b.append(.5 * np.log(v / (v + w)) + .5 * z2 * w / (v + w))
    k = [v.max() for v in b]; f1, f2 = np.exp(b[0] - k[0]), np.exp(b[1] - k[1]); one, two, both = 1e-4 * f1.sum(), 1e-4 * f2.sum(), 1e-5 * (f1 * f2).sum(); dist = 1e-8 * (f1.sum() * f2.sum() - (f1 * f2).sum())  # H1 to H4 scaled by the largest Bayes factors
    w = np.array([-k[0] - k[1], np.log(one) - k[1], np.log(two) - k[0], np.log(max(dist, 1e-300)), np.log(both) if both > 0 else -np.inf]); w = np.exp(w - w.max()); return w[4] / w.sum()


N["h4"] = [h4(s, a, p) for s, a, p in zip(N.study, N.assay, N.probeID)]; S = pd.read_parquet(O / "coloc.parquet"); j = N.merge(S, on=["study", "assay", "probeID"], how="outer", indicator=True)
V = {"m_d": int(md), "m_d equal": int(md) == json.load(open(O / "prep.json"))["m_d, with a cis SNP at P < 5e-8 in the LD reference"], "nominated pairs": len(N), "pairs equal": bool((j._merge == "both").all()), "largest difference in PP.H4": float((j.h4 - j.H4).abs().max())}
a = A.set_index(["study", "assay"]); st = json.load(open(O / "analysis.json")); u = np.unique(A.cluster); W = np.random.default_rng(5).multinomial(len(u), np.ones(len(u)) / len(u), 4000); worst = [0, 0]; V["rows"] = {}
for nm, k in {"base (F77)": N.base, "coloc": N.base & (N.h4 >= .8), "druggable": N.drug, "druggable and coloc": N.drug & (N.h4 >= .8), "replicated": N.base & N.rep, "replicated, not colocalising": N.base & N.rep & (N.h4 < .8), "coloc and replicated": N.base & (N.h4 >= .8) & N.rep, "all steps": N.drug & (N.h4 >= .8) & N.rep}.items():
    x = N[k].sort_values(["p_SMR", "gene"]).drop_duplicates(["study", "assay"]); q = a.loc[list(zip(x.study, x.assay))]; w = 1 / q.gene.groupby(q.gene.to_numpy()).transform("size").to_numpy(); c = np.searchsorted(u, q.cluster); n = np.bincount(c, w, len(u)); y1, y2 = (x.gene.to_numpy() != q.gene.to_numpy()) * 1., (q.nearest_index.to_numpy() != q.gene.to_numpy()) * 1.; s = st[nm]["all assays with a nomination"]
    V["rows"][nm] = {"assays": [len(x), s["assays"]]}
    for lab, y in (("W pick", y1), ("W nearest", y2), ("difference", y1 - y2)):
        z = np.bincount(c, w * y, len(u)); e = 100 * z.sum() / n.sum(); ci = np.percentile(100 * (W @ z) / (W @ n), [2.5, 97.5]); worst = [max(worst[0], abs(e - s[lab]["est"])), max(worst[1], *abs(ci - s[lab]["ci95"]))]; V["rows"][nm][lab] = [round(float(v), 2) for v in (e, *ci)]
V |= {"largest difference in an estimate": round(float(worst[0]), 4), "largest difference in an interval end": round(float(worst[1]), 2)}; ok = V["m_d equal"] and V["pairs equal"] and V["largest difference in PP.H4"] < 1e-3 and all(r["assays"][0] == r["assays"][1] for r in V["rows"].values()) and worst[0] < .05 and worst[1] < 2; V["VERIFIED"] = bool(ok); json.dump(V, open(O / "verify.json", "w"), indent=1); print(json.dumps(V, indent=1)); sys.exit(not ok)
