"""v153_05 — separate recomputation of the primary set of v153_04, written without importing v153_00 to v153_04 or the v149 modules.
Rebuilds from the raw tables: labels (v129 panel rows, coincidence filter tau of v129 design.json, one gene per locus), the nearest gene (pick_body; ties by TSS distance from its own
reading of the GENCODE v38 GTF), clusters (scipy connected components: leads within 1 Mb, shared labelled genes), nominations from smr_eqtlgen.parquet (P_SMR < 0.05/m, P_HEIDI >= 0.01,
candidate), replication from smr_gtex.parquet, the shares and its own bootstrap (other seed, 2,000 draws). Checks the SMR output: p_SMR from the b and se columns (1-df chi-square of
z1^2 z2^2 / (z1^2 + z2^2)) for every nominated row, and b_GWAS / se_GWAS of the top SNP of every nominated row against the raw lines of the region extract (up to the sign of the coding).
Writes results/v153_disease_mr/verify.json: VERIFIED or the list of differences. Tolerances: estimates 0.05 points, interval ends 1.0 point, counts and words equal.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v153_disease_mr/.
  Inputs: results/v129_true_value/{panel.parquet, design.json}; results/v153_disease_mr/{smr_eqtlgen,smr_gtex}.parquet, analysis.json; results/v149_mr_protocol/smr_genomewide_m.json;
  Data/smr_disease_outcomes/regions; GENCODE v38 GTF (external root).
  Run: code/4_consequences/v153_disease_mr/run_after.sh (memory cap 5 GB).
End of reproduction notes.
"""
import gzip
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

R = Path(__file__).resolve().parents[3]; O = R / "results/v153_disease_mr"; DRAWS = 2000; SEED = 99153
GTF = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))) / "data/external/ensembl/gencode.v38.annotation.gtf.gz"


def tss_table():
    t = {}
    with gzip.open(GTF, "rt") as fh:
        for ln in fh:
            if ln[0] == "#":
                continue
            f = ln.split("\t", 8)
            if f[2] == "gene" and 'gene_type "protein_coding"' in f[8]:
                g = re.search(r'gene_id "(ENSG\d+)', f[8]).group(1); t.setdefault(g, int(f[3]) if f[6] == "+" else int(f[4]))
    return t


def main():
    P = pd.read_parquet(R / "results/v129_true_value/panel.parquet"); tau = json.load(open(R / "results/v129_true_value/design.json"))["tau"]
    P = P[P.type != "crispri"]; ratio = (P.trait_chance / P.trait_labels).clip(upper=1)
    loc = P.drop_duplicates("id").set_index("id")[["studyId", "chromosome", "pos", "cand", "pick_body"]]
    pr = P[(ratio <= tau) & P.type.isin(["metabolite", "mendelian"])].groupby("id").gene.agg(lambda s: s.iloc[0] if s.nunique() == 1 else None).dropna()
    one = lambda s: s.iloc[0] if s.nunique() == 1 else None  # noqa: E731
    prim_all = P[P.type.isin(["metabolite", "mendelian"])].groupby("id").gene.agg(one).dropna(); bur_all = P[P.type == "burden"].groupby("id").gene.agg(one).dropna()
    bur_f = P[(ratio <= tau) & (P.type == "burden")].groupby("id").gene.agg(one).dropna(); maps = [prim_all, bur_all, pr, bur_f]  # every label, with or without the filter
    tss = tss_table(); loc["near"] = [min(b, key=lambda g: (abs(tss.get(g, 10 ** 12) - p), g)) for b, p in zip(loc.pick_body, loc.pos)]
    # clusters over every locus that carries a label (primary or burden, with or without the filter), as the analysis
    keep_ids = sorted(set().union(*[set(x.index) for x in maps])); Lc = loc.loc[keep_ids].reset_index().sort_values(["chromosome", "pos", "id"]).reset_index(drop=True); n = len(Lc)
    near_edge = (Lc.chromosome.values[1:] == Lc.chromosome.values[:-1]) & (np.diff(Lc.pos.values) <= 1_000_000); i = np.arange(n - 1)
    rows, cols = list(i[near_edge]), list(i[near_edge] + 1)
    gl = pd.concat([pd.DataFrame({"k": np.arange(n), "g": Lc.id.map(x)}) for x in maps]).dropna()
    first = gl.groupby("g").k.transform("min"); rows += list(gl.k); cols += list(first)
    Lc["clu"] = connected_components(sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)[1]; clu = Lc.set_index("id").clu
    T = pd.read_parquet(O / "smr_eqtlgen.parquet"); G = pd.read_parquet(O / "smr_gtex.parquet"); m = json.load(open(R / "results/v149_mr_protocol/smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]
    T["g"] = T.probeID.str.replace(r"\..*$", "", regex=True); G["g"] = G.probeID.str.replace(r"\..*$", "", regex=True)
    q = loc.loc[loc.index.isin(pr.index)].reset_index(); q["lab"] = q.id.map(pr); q = q[q.id.isin(clu.index)]
    x = q[["id", "studyId", "chromosome", "cand"]].explode("cand").rename(columns={"cand": "g"}).merge(T, on=["studyId", "chromosome", "g"])
    N = x[(x.p_SMR < 0.05 / m) & (x.p_HEIDI >= 0.01)].copy().merge(q[["id", "lab", "near"]], on="id"); N["clu"] = N.id.map(clu); N["wrong"] = (N.g != N.lab).astype(float)
    ok = G[G.p_SMR < 0.05][["studyId", "chromosome", "g", "b_SMR"]].rename(columns={"b_SMR": "bg"}); y = N[["studyId", "chromosome", "g", "b_SMR"]].reset_index().merge(ok, on=["studyId", "chromosome", "g"])
    N["rep"] = N.index.isin(set(y["index"][np.sign(y.b_SMR) == np.sign(y.bg)]))
    cl = np.unique(clu.values); pos = {c: k for k, c in enumerate(cl)}; W = np.random.default_rng(SEED).multinomial(len(cl), np.full(len(cl), 1 / len(cl)), size=DRAWS).astype(float)

    def share(lab, c, yv):
        lab = pd.Series(np.asarray(lab)); w = 1.0 / lab.map(lab.value_counts()).to_numpy(float); k = np.array([pos[v] for v in c]); yv = np.asarray(yv, float)
        a = np.bincount(k, w * yv, len(cl)); b = np.bincount(k, w, len(cl))
        with np.errstate(all="ignore"):
            return 100 * a.sum() / b.sum(), 100 * (W @ a) / (W @ b)

    def summ(pt, rep):
        rep = rep[np.isfinite(rep)]; return {"est": float(pt), "ci95": [float(np.quantile(rep, .025)), float(np.quantile(rep, .975))]}
    a = q[q.id.isin(set(N.id))].copy(); a["clu"] = a.id.map(clu)
    wn = share(N.lab, N.clu, N.wrong); wq = share(a.lab, a.clu, a.near != a.lab)
    best = N.sort_values(["id", "p_SMR", "g"]).groupby("id").head(1).merge(a[["id"]], on="id"); wp = share(best.lab, best.clu, best.g != best.lab); wb = share(best.lab, best.clu, best.near != best.lab)
    mine = {"nominations": int(len(N)), "loci_with_a_nomination": int(N.id.nunique()), "labelled_genes_judged": int(N.lab.nunique()), "replicated nominations": int(N.rep.sum()),
            "W_nom (P1)": summ(*wn), "W_near, same loci": summ(*wq), "gap W_nom - W_near": summ(wn[0] - wq[0], wn[1] - wq[1]),
            "one pick: W pick": summ(*wp), "one pick: W nearest": summ(*wb), "one pick: difference": summ(wp[0] - wb[0], wp[1] - wb[1])}
    if N.rep.any():
        wr = share(N.lab[N.rep], N.clu[N.rep], N.wrong[N.rep]); mine["W_rep"] = summ(*wr)
    lo, hi = mine["W_nom (P1)"]["ci95"]; e = mine["W_nom (P1)"]["est"]; mine["P1 word"] = "the protocol names the wrong gene often at disease loci" if e >= 15 and lo >= 10 else "the protocol rarely names the wrong gene at disease loci" if hi < 10 else "not settled"
    lo, hi = mine["one pick: difference"]["ci95"]; mine["one pick word"] = "wrong more often than the nearest gene" if lo > 0 else "wrong less often than the nearest gene" if hi < 0 else "not distinguishable from the nearest gene"
    d = best[best.g != best.near]; mine["one pick table"] = [int(((d.g == d.lab) & (d.near != d.lab)).sum()), int(((d.near == d.lab) & (d.g != d.lab)).sum()), int(((d.g != d.lab) & (d.near != d.lab)).sum())]
    # SMR statistic from its own columns
    z1 = N.b_GWAS / N.se_GWAS; z2 = N.b_eQTL / N.se_eQTL; t = z1 ** 2 * z2 ** 2 / (z1 ** 2 + z2 ** 2); lp = stats.chi2.logsf(t, 1) / np.log(10); zero = (N.p_SMR <= 0).to_numpy()
    diff = np.abs(lp[~zero] - np.log10(N.p_SMR[~zero])); smr = {"rows": int(len(N)), "max abs difference in log10 p_SMR": float(diff.max()) if len(diff) else None, "rows off by more than 0.01": int((diff > 0.01).sum()), "rows printed as 0": int(zero.sum()), "of which recomputed above 1e-300": int((lp[zero] >= -300).sum())}
    # outcome effects of the top SNPs against the raw extract lines
    bad = miss = chk = 0
    for st, g in N.groupby("studyId"):
        raw = pd.read_csv(R / "Data/smr_disease_outcomes/regions" / f"{st}.tsv.gz", sep="\t", dtype=str)
        rs = "hm_rsid" if "hm_rsid" in raw else "rsid"; bc = "hm_beta" if "hm_beta" in raw else "beta"; oc = "hm_odds_ratio" if "hm_odds_ratio" in raw else "odds_ratio"
        raw = raw[raw[rs].isin(set(g.topSNP))]
        for r in g.itertuples():
            h = raw[raw[rs] == r.topSNP]
            if len(h) != 1:
                miss += 1; continue
            h = h.iloc[0]; b = pd.to_numeric(h.get(bc), errors="coerce")
            if not np.isfinite(b):
                b = np.log(pd.to_numeric(h.get(oc), errors="coerce"))
            if not np.isfinite(b) and "z-score" in h:  # z-only study: SD units from z, frequency and n
                z_, f_, n_ = (pd.to_numeric(h.get(c_), errors="coerce") for c_ in ("z-score", "effect_allele_frequency", "n")); b = z_ / np.sqrt(2 * f_ * (1 - f_) * (n_ + z_ ** 2))
            s = pd.to_numeric(h.get("standard_error"), errors="coerce"); chk += 1
            ok_b = np.isfinite(b) and abs(abs(b) - abs(r.b_GWAS)) <= 1e-3 * max(1, abs(b)) + 1e-4; ok_s = (not np.isfinite(s)) or abs(s - r.se_GWAS) <= 1e-3 * max(1, s) + 1e-4
            bad += int(not (ok_b and ok_s))
    rawc = {"nominated rows checked": chk, "differing": bad, "top SNP not found once": miss}
    A = json.load(open(O / "analysis.json"))["PRIMARY: metabolite and Mendelian labels"]; Ap = A.get("ONE PICK", {}); diffs = []
    pairs = {"nominations": A.get("nominations"), "loci_with_a_nomination": A.get("loci_with_a_nomination"), "labelled_genes_judged": A.get("labelled_genes_judged"), "replicated nominations": A.get("replicated nominations"),
             "P1 word": A.get("P1 word"), "one pick word": Ap.get("word"), "one pick table": [Ap.get("of these: protocol right, nearest wrong"), Ap.get("of these: nearest right, protocol wrong"), Ap.get("of these: both wrong")]}
    for k, v in pairs.items():
        if v != mine[k]:
            diffs.append(f"{k}: analysis {v} / verify {mine[k]}")
    est = {"W_nom (P1)": A.get("W_nom (P1)"), "W_near, same loci": A.get("W_near, same loci"), "gap W_nom - W_near": A.get("gap W_nom - W_near"), "W_rep": A.get("W_rep"),
           "one pick: W pick": Ap.get("W pick (protocol's best gene)"), "one pick: W nearest": Ap.get("W nearest gene"), "one pick: difference": Ap.get("difference pick - nearest")}
    for k, v in est.items():
        if v is None or k not in mine:
            if (v is None) != (k not in mine):
                diffs.append(f"{k}: present in one only")
            continue
        if abs(v["est"] - mine[k]["est"]) > 0.05 or max(abs(a_ - b_) for a_, b_ in zip(v["ci95"], mine[k]["ci95"])) > 1.0:
            diffs.append(f"{k}: analysis {v} / verify {mine[k]}")
    if smr["rows off by more than 0.01"] or smr["of which recomputed above 1e-300"] or bad:
        diffs.append("SMR statistic or raw-outcome check failed")
    out = {"status": "VERIFIED" if not diffs else "NOT VERIFIED", "differences": diffs, "recomputed": mine, "smr_statistic_check": smr, "raw_outcome_check": rawc,
           "tolerances": "estimates 0.05 points, interval ends 1.0 point, counts and words equal; own seed, 2,000 draws"}
    json.dump(out, open(O / "verify.json", "w"), indent=1); print(json.dumps({k: out[k] for k in ("status", "differences", "smr_statistic_check", "raw_outcome_check")}, indent=1))


if __name__ == "__main__":
    main()
