"""v104_07 — independent recomputation (Amendment 8 verification plan), separate code path (does not import v104_lib,
v104_01..06, v102_lib):
E1: (a) Minikel S5 'All OTG' counts from pp/indic/assoc/sim with own parsing; (b) r1 nearest-TSS support on the matched
loci: lead positions read from OT 25.12 credible sets, nearest protein-coding TSS from the GENCODE v38 GTF with its own
parser, own similarity lookup and RS; must equal results/v104/e1.json counts exactly; (c) a_r1 recomputed with an
unpenalized statsmodels propensity per source, pooled with pick-count weights: within 1 pp of e1_accuracy.json; RS_true r1
from (b) and (c) within 0.05 of e1.json.
E2: the dist_bin '<=5kb' pooled IPW accuracy recomputed the same independent way: within 1 pp of e2.json.
Writes results/v104/verify.json; exit 1 on any failure.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v104/ (F19, F20); amendments named in its code: Amendment 8, Amendment 5.
  Inputs from earlier results (paths written in this file or its imports): v102.
  Raw inputs named in this file or its imports: Data/minikel2024/data.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v104_07_verify.py  (logged runtime 10 s, logs/A21/v104_07_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v104_07_verify.py
End of reproduction notes.
"""
import gzip
import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import statsmodels.api as sm

REPO = Path(__file__).resolve().parents[3]
MK = REPO / "Data/minikel2024/data"
OUT = REPO / "results/v104"
GTF = Path(os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ensembl/gencode.v38.annotation.gtf.gz")
CS = Path(os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ot_25_12_l2g_prediction/credible_set_25.12")
SRC5 = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri"]


def gtf():
    rows = []
    with gzip.open(GTF, "rt") as fh:
        for line in fh:
            if line[0] == "#":
                continue
            f = line.rstrip("\n").split("\t")
            if f[2] != "gene" or 'gene_type "protein_coding"' not in f[8]:
                continue
            ch = f[0][3:]
            if ch in ("Y", "M") or "_" in ch:
                continue
            gid = re.search(r'gene_id "(ENSG\d+)', f[8]).group(1); nm = re.search(r'gene_name "([^"]+)"', f[8]).group(1)
            rows.append((gid, nm, ch, int(f[3]) if f[6] == "+" else int(f[4])))
    return pd.DataFrame(rows, columns=["g", "sym", "ch", "tss"]).drop_duplicates("g")


def universe():
    pp = pd.read_csv(MK / "pp.tsv", sep="\t", dtype=str)
    ind = pd.read_csv(MK / "indic.tsv", sep="\t", dtype=str)
    ok = set(ind.indication_mesh_id[ind.genetic_insight.fillna("none") != "none"])
    pp = pp[pp.ccat.notna() & (pp.ccat != "Other") & pp.gene.notna() & pp.indication_mesh_id.isin(ok)].copy()
    rank = {"Preclinical": 1, "Phase I": 2, "Phase II": 3, "Phase III": 4, "Launched": 5}
    pp["r"] = pp.ccat.map(rank)
    pp = pp.sort_values("r").groupby("ti_uid").tail(1)
    known = pp[["succ_1_2", "succ_2_3", "succ_3_a"]].isin(["TRUE", "FALSE"]).any(axis=1)
    return pp.assign(clin=known.to_numpy(), launch=(pp.succ_3_a == "TRUE").to_numpy())


def sims():
    s = pd.read_csv(MK / "sim.tsv.gz", sep="\t")
    s = s[s.comb_norm >= 0.8]
    d = {}
    for a, b in zip(s.meshcode_a, s.meshcode_b):
        d.setdefault(a, set()).add(b); d.setdefault(b, set()).add(a)
    return d


def rs(U, sup):
    c = U.clin.to_numpy(); la = U.launch.to_numpy()
    xy, ny = (c & sup & la).sum(), (c & sup).sum(); xn, nn = (c & ~sup & la).sum(), (c & ~sup).sum()
    return int(xy), int(ny), int(xn), int(nn), (xy / ny) / (xn / nn)


def supported(U, gene_mesh, S):
    out = []
    for g, i in zip(U.gene, U.indication_mesh_id):
        ms = gene_mesh.get(g, set())
        out.append(bool(ms & (S.get(i, set()) | {i})))
    return np.array(out)


def propensity_ipw(L, lab, y, sel=None):
    maf = L.lead_maf.astype(float)
    tc = L.trait_class.fillna("none"); share = tc.value_counts(normalize=True)
    tc = tc.where(tc.isin(share.index[share >= 0.01]), "other")
    X = pd.DataFrame({"a": np.log10(L.d_nearest_tss + 1.0), "b": np.log(L.n_candidates.astype(float)), "c": L.gene_density_100kb.astype(float),
                      "d": maf.fillna(maf.median()), "e": maf.isna().astype(float), "f": np.log(L.cs_size.clip(lower=1).astype(float)),
                      "g": np.log10(L.cs_width + 1.0)})
    X = pd.concat([X, pd.get_dummies(tc, drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant((X - X.mean()) / X.std(ddof=0).replace(0, 1))
    p = np.clip(sm.GLM(lab.astype(float), X, family=sm.families.Binomial()).fit().predict(X).to_numpy(), 1e-6, 1)
    use = lab & ~np.isnan(y)
    w = 1.0 / p
    w = np.minimum(w, np.quantile(w[use], 0.99))
    m = use if sel is None else use & sel
    return float(np.sum(w[m] * y[m]) / np.sum(w[m])), int(m.sum())


def main():
    res, fails = {}, []
    U = universe(); S = sims()
    a = pd.read_csv(MK / "assoc.tsv.gz", sep="\t", low_memory=False)
    a = a[(a.source == "OTG") & a.year.between(2005, 2022)]
    gm = {}
    for g, m in zip(a.gene[a.l2g_share >= 0.5], a.mesh_id[a.l2g_share >= 0.5]):
        gm.setdefault(g, set()).add(m)
    c = rs(U, supported(U, gm, S))
    res["E1_validation"] = c[:4]
    if c[:4] != (127, 484, 1392, 12538):
        fails.append(f"validation counts {c[:4]}")
    # r1 on matched loci, own nearest TSS
    E = pd.read_parquet(OUT / "e1_loci.parquet", columns=["gid", "matched", "studyLocusId", "mesh", "r1"])
    E = E[E.matched]
    t = ds.dataset(CS).to_table(columns=["studyLocusId", "chromosome", "position"],
                                filter=ds.field("studyLocusId").isin(list(E.studyLocusId))).to_pandas()
    E = E.merge(t, on="studyLocusId", how="left")
    G = gtf(); byc = {ch: (d.tss.to_numpy(), d.sym.to_numpy()) for ch, d in G.groupby("ch")}
    gm1, agree = {}, []
    for ch, pos, mesh, r1 in zip(E.chromosome.astype(str), E.position, E.mesh, E.r1):
        if ch not in byc:
            agree.append(len(r1) == 0); continue
        tt, sy = byc[ch]; d = np.abs(tt - int(pos))
        near = set(sy[d == d.min()]) if d.min() <= 500_000 else set()
        agree.append(near == set(r1))
        for g in near:
            gm1.setdefault(g, set()).update(mesh)
    res["E1_r1_gene_agreement"] = float(np.mean(agree))
    c1 = rs(U, supported(U, gm1, S))
    e1 = json.load(open(OUT / "e1.json"))
    pipe = e1["rs_obs"]["r1"]
    res["E1_r1_counts_indep"] = c1[:4]; res["E1_r1_counts_pipeline"] = [pipe[k] for k in ("x_yes", "n_yes", "x_no", "n_no")]
    if list(c1[:4]) != [int(x) for x in res["E1_r1_counts_pipeline"]]:
        fails.append("r1 counts differ")
    # a_r1 independently
    L = pd.read_parquet(REPO / "results/v102/loci_UKB.parquet")
    co = pd.read_parquet(REPO / "results/v102/coloc_calls_UKB.parquet")
    L = L.merge(co, on="studyLocusId", how="left")
    L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    num = den = 0.0; per = {}
    for s in SRC5:
        calls = L[f"call_{s}"].tolist(); lab = np.array([len(x) == 1 for x in calls])
        y = np.array([(1.0 / len(n)) if (len(x) == 1 and x[0] in list(n)) else 0.0 for x, n in zip(calls, L.nearest1)])
        est, npick = propensity_ipw(L, lab, y)
        per[s] = round(est, 4); num += npick * est; den += npick
    a1 = num / den
    acc = json.load(open(OUT / "e1_accuracy.json"))["pooled"]["r1"]["est"]
    res["E1_a_r1_indep"] = round(a1, 4); res["E1_a_r1_pipeline"] = acc; res["E1_a_r1_per_source_indep"] = per
    if abs(a1 - acc) > 0.01:
        fails.append("a_r1 differs > 1 pp")
    rt = 1 + (c1[4] - 1) / a1
    res["E1_rs_true_r1_indep"] = round(float(rt), 4); res["E1_rs_true_r1_pipeline"] = e1["primary"]["rs_true"]["r1"]["est"]
    if abs(rt - res["E1_rs_true_r1_pipeline"]) > 0.05:
        fails.append("RS_true r1 differs > 0.05")
    # E2 stratum dist <= 5 kb
    sel = (L.d_nearest_tss <= 5000).to_numpy()
    num = den = 0.0
    for s in SRC5:
        calls = L[f"call_{s}"].tolist(); lab = np.array([len(x) == 1 for x in calls])
        y = np.array([(1.0 / len(n)) if (len(x) == 1 and x[0] in list(n)) else 0.0 for x, n in zip(calls, L.nearest1)])
        est, n_in = propensity_ipw(L, lab, y, sel)
        if n_in >= 20:
            num += n_in * est; den += n_in
    e2 = json.load(open(OUT / "e2.json"))["map"]["dist_bin=<=5kb"]["pooled_ipw"]
    res["E2_dist_le5kb_indep"] = round(num / den, 4); res["E2_dist_le5kb_pipeline"] = e2
    if abs(num / den - e2) > 0.01:
        fails.append("E2 stratum differs > 1 pp")
    res["failures"] = fails; res["all_pass"] = not fails
    json.dump(res, open(OUT / "verify.json", "w"), indent=1, default=int)
    print(json.dumps(res, indent=1, default=int))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
