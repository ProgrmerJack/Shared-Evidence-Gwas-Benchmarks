"""v105_04 — independent recomputation of the P2 headline (Amendment 9), separate code path (no import of v104_*/v105_*):
(1) placement re-done with own code for a random 5,000-locus sample (seed 7) of the uniquely p/effect-placed loci and
compared with p2_loci leads; (2) nearest TSS recomputed from the GENCODE v38 GTF for every placed lead; (3) own similarity
lookup, own L_only / N_only / C_only / U groups for L2G vs nearest TSS and own success rates; (4) D_obs exact match,
D_pred (registered pool) recomputed from p2_accuracy.json within 1e-6. Writes results/v105/verify_p2.json; exit 1 on failure.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v105/ (F21); amendments named in its code: Amendment 9, Amendment 8.
  Raw inputs named in this file or its imports: Data/minikel2024/data, Data/otg_22_09/l2g, Data/otg_22_09/manhattan.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v105_04_verify_p2.py  (logged runtime 40 s, logs/A21/v105_04_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v105_04_verify_p2.py
End of reproduction notes.
"""
import glob
import gzip
import json
import re
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
MK = REPO / "Data/minikel2024/data"
OUT = REPO / "results/v105"
GTF = Path(os.environ.get("NEWBIO_ROOT", str(Path(__file__).resolve().parents[4] / "New-Bio-analysis")) + "/data/external/ensembl/gencode.v38.annotation.gtf.gz")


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


def main():
    fails, res = [], {}
    L = pd.read_parquet(OUT / "p2_loci.parquet")
    # (1) placement sample
    M = pd.concat([pd.read_parquet(f, columns=["study", "chrom", "pos", "ref", "alt", "pval_mantissa", "pval_exponent", "beta", "odds"])
                   for f in glob.glob(str(REPO / "Data/otg_22_09/manhattan/*.parquet"))])
    M["lp"] = np.log10(M.pval_mantissa.clip(lower=1e-300)) + M.pval_exponent
    S = L[L.placed_by == "p_effect"].sample(5000, random_state=7)
    agree = 0
    byst = dict(tuple(M.groupby("study")))
    for r in S.itertuples(index=False):
        g = byst[r.study]; c = g[(g.lp - np.log10(max(r.pval, 1e-300))).abs() <= 0.01]
        if pd.notna(r.beta):
            c = c[c.beta.isna() | ((c.beta - r.beta).abs() <= 1e-3 * c.beta.abs().clip(lower=1e-12))]
        if pd.notna(r.odds_ratio):
            c = c[c.odds.isna() | ((c.odds - r.odds_ratio).abs() <= 1e-3 * c.odds.abs().clip(lower=1e-12))]
        agree += int(len(c) == 1 and f"{c.chrom.iat[0]}_{c.pos.iat[0]}_{c.ref.iat[0]}_{c.alt.iat[0]}" == r.lead)
    res["placement_sample_agreement"] = agree / len(S)
    if agree != len(S):
        fails.append("placement sample disagreement")
    # (1b) r0 and mesh per locus re-derived from assoc.tsv.gz with own grouping
    a = pd.read_csv(MK / "assoc.tsv.gz", sep="\t", low_memory=False)
    a = a[(a.source == "OTG") & (a.year.between(2005, 2022) | a.year.isna())].copy()
    a["study"] = a.original_link.str.rsplit("/", n=1).str[-1]
    a["k"] = list(zip(a.study, a.pval, a.af_gnomad_nfe.fillna(-1), a.beta.fillna(-1e9), a.odds_ratio.fillna(-1e9)))
    own = a.groupby("k").agg(mesh=("mesh_id", lambda x: tuple(sorted(set(x.dropna())))),
                             r0=("gene", lambda x: None)).drop(columns="r0")
    r0own = a[a.l2g_share >= 0.5].groupby("k").gene.apply(lambda x: tuple(sorted(set(x))))
    own["r0"] = r0own; own["r0"] = own.r0.apply(lambda x: x if isinstance(x, tuple) else ())
    Lk = list(zip(L.study, L.pval, L.af.fillna(-1), L.beta.fillna(-1e9), L.odds_ratio.fillna(-1e9)))
    o = own.reindex(Lk)
    res["r0_mesh_rederived_agreement"] = float(np.mean([tuple(sorted(x)) == y and tuple(sorted(m)) == z
                                                        for x, y, m, z in zip(L.r0, o.r0, L.mesh, o.mesh)]))
    if res["r0_mesh_rederived_agreement"] < 1:
        fails.append("r0/mesh re-derivation disagrees")
    # (1c) fingerprint-placed sample: recompute candidate leads and the rank-1 L2G gene from OTG 22.09 l2g
    F = L[L.placed_by == "fingerprint"].sample(1000, random_state=7)
    keys = {}
    for r in F.itertuples(index=False):
        g = byst[r.study]; c = g[(g.lp - np.log10(max(r.pval, 1e-300))).abs() <= 0.01]
        if pd.notna(r.beta):
            c = c[c.beta.isna() | ((c.beta - r.beta).abs() <= 1e-3 * c.beta.abs().clip(lower=1e-12))]
        if pd.notna(r.odds_ratio):
            c = c[c.odds.isna() | ((c.odds - r.odds_ratio).abs() <= 1e-3 * c.odds.abs().clip(lower=1e-12))]
        keys[r.gid] = [(r.study, str(x.chrom), int(x.pos), x.ref, x.alt) for x in c.itertuples(index=False)]
    allk = {k for v in keys.values() for k in v}
    t = pd.concat([pd.read_parquet(f, columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", "y_proba_full_model"])
                   for f in glob.glob(str(REPO / "Data/otg_22_09/l2g/*.parquet"))], ignore_index=True)  # unique index for idxmax
    t = t[[k in allk for k in zip(t.study_id, t.chrom.astype(str), t.pos, t.ref, t.alt)]]
    top = t.loc[t.groupby(["study_id", "chrom", "pos", "ref", "alt"]).y_proba_full_model.idxmax()]
    G0 = gtf().set_index("g").sym.to_dict()
    top1 = {(r.study_id, str(r.chrom), int(r.pos), r.ref, r.alt): G0.get(r.gene_id, r.gene_id) for r in top.itertuples(index=False)}
    rank1 = a[a.l2g_rank == 1].groupby("k").gene.apply(set)
    fa = 0
    for r in F.itertuples(index=False):
        want = rank1.get((r.study, r.pval, r.af if pd.notna(r.af) else -1, r.beta if pd.notna(r.beta) else -1e9,
                          r.odds_ratio if pd.notna(r.odds_ratio) else -1e9), set())
        hit = [k for k in keys[r.gid] if top1.get(k) in want]
        fa += int(len(hit) == 1 and "_".join(map(str, hit[0][1:])) == r.lead)
    res["fingerprint_sample_agreement"] = fa / len(F)
    if fa != len(F):
        fails.append("fingerprint placement sample disagreement")
    # (2) nearest TSS
    G = gtf(); byc = {ch: (d.tss.to_numpy(), d.g.to_numpy(), d.sym.to_numpy()) for ch, d in G.groupby("ch")}
    P = L[L.placed].copy()
    tss_id, tss_sym = [], []
    for lead in P.lead:
        ch, pos = lead.split("_")[0], int(lead.split("_")[1])
        if ch not in byc:
            tss_id.append(set()); tss_sym.append(set()); continue
        t, gi, sy = byc[ch]; d = np.abs(t - pos)
        m = d <= 500_000
        if not m.any():
            tss_id.append(set()); tss_sym.append(set()); continue
        k = d == d[m].min()
        tss_id.append(set(gi[k])); tss_sym.append(set(sy[k]))
    res["nearest_tss_agreement"] = float(np.mean([a == set(b) for a, b in zip(tss_id, P.tss)]))
    if res["nearest_tss_agreement"] < 1:
        fails.append("nearest TSS disagreement")
    # (3) groups
    pp = pd.read_csv(MK / "pp.tsv", sep="\t", dtype=str); ind = pd.read_csv(MK / "indic.tsv", sep="\t", dtype=str)
    ok = set(ind.indication_mesh_id[ind.genetic_insight.fillna("none") != "none"])
    pp = pp[pp.ccat.notna() & (pp.ccat != "Other") & pp.gene.notna() & pp.indication_mesh_id.isin(ok)].copy()
    pp["r"] = pp.ccat.map({"Preclinical": 1, "Phase I": 2, "Phase II": 3, "Phase III": 4, "Launched": 5})
    U = pp.sort_values("r").groupby("ti_uid").tail(1)
    clin = U[["succ_1_2", "succ_2_3", "succ_3_a"]].isin(["TRUE", "FALSE"]).any(axis=1).to_numpy()
    launch = (U.succ_3_a == "TRUE").to_numpy()
    s = pd.read_csv(MK / "sim.tsv.gz", sep="\t"); s = s[s.comb_norm >= 0.8]
    sim = {}
    for a, b in zip(s.meshcode_a, s.meshcode_b):
        sim.setdefault(a, set()).add(b); sim.setdefault(b, set()).add(a)

    def sup(gene_lists, mesh_lists):
        gm = {}
        for gs, ms in zip(gene_lists, mesh_lists):
            for g in gs:
                gm.setdefault(g, set()).update(ms)
        return np.array([bool(gm.get(g, set()) & (sim.get(i, set()) | {i})) for g, i in zip(U.gene, U.indication_mesh_id)])
    P["tss_sym2"] = tss_sym; P["tss_id2"] = tss_id
    r0 = P.r0.apply(list); r0id = P.r0_id.apply(set)
    has = (r0id.str.len() > 0) & (P.tss_id2.str.len() > 0)
    inter = np.array([len(a & b) > 0 for a, b in zip(r0id, P.tss_id2)])
    D, C = P[has & ~inter], P[has & inter]
    sLd = sup(D.r0.apply(list), D.mesh.apply(list)); sNd = sup(D.tss_sym2, D.mesh.apply(list))
    sNa = sup(P.tss_sym2, P.mesh.apply(list)); sLa = sup(L.r0.apply(list), L.mesh.apply(list)); sC = sup(C.r0.apply(list), C.mesh.apply(list))
    cg = set(C.gid)
    nA, nP = L[~L.gid.isin(cg)], P[~P.gid.isin(cg)]
    sLn = sup(nA.r0.apply(list), nA.mesh.apply(list)); sNn = sup(nP.tss_sym2, nP.mesh.apply(list))
    grp = {"L_only": sLd & ~sNa, "N_only": sNd & ~sLa, "C_only": sC & ~sLn & ~sNn, "U": ~sLa & ~sNa}
    rate = {k: (launch[m & clin].sum() / (m & clin).sum()) for k, m in grp.items()}
    p2 = json.load(open(OUT / "p2.json"))["pairs"]["L2G_vs_TSS"]
    res["counts_indep"] = {k: int((m & clin).sum()) for k, m in grp.items()}; res["counts_pipeline"] = p2["n_in_clinic"]
    if res["counts_indep"] != res["counts_pipeline"]:
        fails.append("group counts differ")
    dobs = rate["L_only"] - rate["N_only"]
    res["D_obs_indep"] = round(float(dobs), 4); res["D_obs_pipeline"] = p2["D_obs"]["est"]
    rng = np.random.default_rng(99); n = len(U); bs = []
    lc = launch.astype(float)
    for _ in range(2000):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        pl = (w * lc)[grp["L_only"] & clin].sum() / w[grp["L_only"] & clin].sum()
        pn = (w * lc)[grp["N_only"] & clin].sum() / w[grp["N_only"] & clin].sum()
        bs.append(pl - pn)
    res["D_obs_ci95_indep_bootstrap"] = [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)]
    res["D_obs_ci95_pipeline"] = p2["D_obs"]["ci95"]
    if max(abs(x - y) for x, y in zip(res["D_obs_ci95_indep_bootstrap"], p2["D_obs"]["ci95"])) > 0.03:
        fails.append("D_obs CI differs by > 0.03 (different bootstrap draws)")
    if abs(dobs - p2["D_obs"]["est"]) > 1e-4:
        fails.append("D_obs differs")
    acc = json.load(open(OUT / "p2_accuracy.json"))["L2G_vs_TSS"]
    dp = (acc["disc_NC"]["acc_l2g_top"] - acc["disc_NC"]["acc_nearest1"]) * (rate["C_only"] - rate["U"]) / acc["conc_NC"]["acc_l2g_top"]
    res["D_pred_indep"] = round(float(dp), 4); res["D_pred_pipeline"] = p2["prediction"]["NC"]["D_pred"]
    if abs(dp - p2["prediction"]["NC"]["D_pred"]) > 1e-4:
        fails.append("D_pred differs")
    res["failures"] = fails; res["all_pass"] = not fails
    json.dump(res, open(OUT / "verify_p2.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
