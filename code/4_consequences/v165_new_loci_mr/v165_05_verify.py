"""v165_05 — separate recomputation of every row of v165_04, written without importing any module of v149, v153, v162 or v165.
Rebuilt from raw tables: labels per locus and type (v164 label rows, share <= tau of v129 design.json) and their agreement with the frozen loci; nearest gene (pick_body, ties by TSS distance from its own reading of the
GENCODE v38 GTF); clusters (scipy connected components: leads within 1 Mb, shared labelled genes; for the descriptive row over F88's panel and the new rows); which loci could be run; genes judged in F88 and genes labelled
in v153; nominations, best genes, 'tested', right and wrong counts, shares, and intervals from its own bootstrap (other seed, 20,000 draws). For the best gene of every new locus also: P_SMR from the b and se columns, the
exposure effect of the top SNP against the original GTEx BESD values, and the outcome effect against the raw lines of the region extract (up to the sign of the coding).
Not recomputed: P_HEIDI (SMR's output; smr_selfcheck.json compares cut and uncut files) and m = 227,941 (recomputed from the binary files in v162_05).
Writes results/v165_new_loci_mr/verify.json: VERIFIED or the list of differences. Tolerances: estimates 0.05 points, interval ends 1.0 point, counts and words equal. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v165_new_loci_mr/.
  Inputs: results/v164_new_loci/{labels,loci}.parquet; results/v129_true_value/{panel.parquet,design.json}; results/v153_disease_mr/{loci,runs}.parquet; results/v162_disease_mr_gtex/{smr_gtex_disease,picks}.parquet, m.json;
  results/v149_mr_protocol/smr_genomewide_m.json; results/v165_new_loci_mr/{smr_gtex_disease,smr_eqtlgen}.parquet, analysis.json; Data/smr_new_outcomes; data_cache/v149_mr_protocol/{gtex,eqtlgen}; GENCODE v38 (external root).
  Run: code/4_consequences/v165_new_loci_mr/run_build.sh verify (memory cap 5 GB, swap 1 GB).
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

R = Path(__file__).resolve().parents[3]; O = R / "results/v165_new_loci_mr"; V = R / "data_cache/v149_mr_protocol"; DRAWS = 20000; SEED = 99165
if not V.exists():  # scratch copy of the reproduction check: the unpacked exposure files stay beside the linked Data/
    V = (R / "Data").resolve().parent / "data_cache/v149_mr_protocol"
LITE = V / "gtex/GTEx_V8_cis_eqtl_summary_lite/eQTL_besd_lite"; GTF = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))) / "data/external/ensembl/gencode.v38.annotation.gtf.gz"; AB = ("(a) all loci with a nomination", "(b) loci whose labelled gene was tested")


def tss_table():
    t = {}
    with gzip.open(GTF, "rt") as fh:
        for ln in fh:
            if ln[0] != "#":
                f = ln.split("\t", 8)
                if f[2] == "gene" and 'gene_type "protein_coding"' in f[8]:
                    t.setdefault(re.search(r'gene_id "(ENSG\d+)', f[8]).group(1), int(f[3]) if f[6] == "+" else int(f[4]))
    return t


def one(d):
    g = d.groupby("id").gene.agg(["nunique", "first"]); return g["first"][g["nunique"] == 1]


def prepare(P, tau, tss):
    """Per locus: lab (pooled clean), lab_s (metabolite or Mendelian), lab_b (burden), share, near, clu."""
    P = P[P.type != "crispri"].assign(ratio=lambda d: (d.trait_chance / d.trait_labels).clip(upper=1)); pr = P.type.isin(["metabolite", "mendelian"]); bu = P.type == "burden"; cl = P.ratio <= tau; maps = [one(P[pr]), one(P[bu]), one(P[pr & cl]), one(P[bu & cl])]
    q = P.drop_duplicates("id").set_index("id")[["studyId", "chromosome", "pos", "cand", "pick_body"]]; q = q.loc[sorted(set().union(*[set(x.index) for x in maps]))].reset_index().sort_values(["chromosome", "pos", "id"]).reset_index(drop=True); n = len(q); i = np.arange(n - 1)
    near_edge = (q.chromosome.values[1:] == q.chromosome.values[:-1]) & (np.diff(q.pos.values) <= 1_000_000); gl = pd.concat([pd.DataFrame({"k": np.arange(n), "g": q.id.map(x)}) for x in maps]).dropna(); a = np.r_[i[near_edge], gl.k]; b = np.r_[i[near_edge] + 1, gl.groupby("g").k.transform("min")]
    q["clu"] = connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]; q["near"] = [min(c, key=lambda g: (abs(tss.get(g, 10 ** 12) - p), g)) for c, p in zip(q.pick_body, q.pos)]
    q["lab_s"], q["lab_b"] = q.id.map(maps[2]), q.id.map(maps[3]); q["lab"] = q.lab_s.fillna(q.lab_b); q.loc[q.lab_s.notna() & q.lab_b.notna() & (q.lab_s != q.lab_b), "lab"] = None
    ms, mb = P[pr & cl].groupby("id").ratio.mean(), P[bu & cl].groupby("id").ratio.mean(); q["share"] = np.where(q.lab_s.notna(), q.id.map(ms), q.id.map(mb)); return q


def boot(c, seed):
    u = np.unique(c); rng = np.random.default_rng(seed); return u, np.vstack([rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=1000).astype(np.float32) for _ in range(DRAWS // 1000)])


def contrast(d, u, W):
    w = 1 / d.groupby("lab").lab.transform("size").to_numpy(float); k = np.searchsorted(u, d.clu); wp = (d.pick != d.lab).to_numpy(float); wn = (d.near != d.lab).to_numpy(float); t, s = np.bincount(k, w, len(u)), np.bincount(k, w * (wp - wn), len(u))
    with np.errstate(all="ignore"):
        z = 100 * (W @ s) / (W @ t)
    lo, hi = np.quantile(z[np.isfinite(z)], [.025, .975]); x = d[d.pick != d.near]; rp, rn = x.pick == x.lab, x.near == x.lab
    return {"loci": len(d), "genes": int(d.lab.nunique()), "pick wrong": 100 * float(w @ wp) / w.sum(), "nearest wrong": 100 * float(w @ wn) / w.sum(), "difference": 100 * float(w @ (wp - wn)) / w.sum(), "ci95": [float(lo), float(hi)], "differ": len(x), "protocol right": int((rp & ~rn).sum()),
            "nearest right": int((rn & ~rp).sum()), "both wrong": int((~rp & ~rn).sum()), "word": "more" if lo > 0 else "less" if hi < 0 else "not distinguishable"}


def besd_rows(tissue, want):
    """b and se of the wanted (probe, snp) pairs in one original lite BESD."""
    f = str(LITE / f"{tissue}.lite"); e = [x.split("\t", 2)[1] for x in open(f + ".esi")]; p = [x.split("\t", 2)[1] for x in open(f + ".epi")]; raw = np.memmap(f + ".besd", np.uint8, "r"); nv = int(raw[64:72].view("<u8")[0]); a = 72 + 8 * (2 * len(p) + 1); off = raw[72:a].view("<u8").astype(int); ix = raw[a:a + 4 * nv].view("<u4"); val = raw[a + 4 * nv:a + 8 * nv].view("<f4"); pi = {g: i for i, g in enumerate(p)}; o = {}
    for g, s in want:
        i = pi[g]; names = [e[j] for j in ix[off[2 * i]:off[2 * i + 1]]]; j = names.index(s); o[(g, s)] = (float(val[off[2 * i] + j]), float(val[off[2 * i + 1] + j]))
    return o


def main():
    A = json.load(open(O / "analysis.json")); diffs = []; tau = json.load(open(R / "results/v129_true_value/design.json"))["tau"]; tss = tss_table(); Z = pd.read_parquet(R / "results/v164_new_loci/loci.parquet"); P = pd.read_parquet(R / "results/v164_new_loci/labels.parquet"); P0 = pd.read_parquet(R / "results/v129_true_value/panel.parquet")
    qa = prepare(P, tau, tss); fro = Z.set_index("id").gene; q = qa[qa.id.isin(set(fro.index))].reset_index(drop=True)
    if len(q) != len(fro) or (q.lab != q.id.map(fro)).any():
        diffs.append("labels differ from the frozen loci")
    rec = {p.name[:-5] for p in (R / "Data/smr_new_outcomes/records").glob("*.json") if not p.name.endswith(".error.json")}; epi = {x.split()[1] for x in open(next((V / "eqtlgen").glob("*.epi")))}; rows_at = {}
    for st in sorted(rec & set(q.studyId)):  # chromosomes with at least one kept line
        h = pd.read_csv(R / f"Data/smr_new_outcomes/regions/{st}.tsv.gz", sep="\t", nrows=0).columns; rows_at[st] = set(pd.read_csv(R / f"Data/smr_new_outcomes/regions/{st}.tsv.gz", sep="\t", usecols=["hm_chrom" if "hm_chrom" in h else "chromosome"], dtype=str).iloc[:, 0].dropna())
    q = q[[c in rows_at.get(s, ()) and c not in ("X", "Y") and any(g in epi for g in k) for s, c, k in zip(q.studyId, q.chromosome, q.cand)]].reset_index(drop=True)
    if A["funnel"]["loci run"] != len(q):
        diffs.append(f"loci run: analysis {A['funnel']['loci run']} / verify {len(q)}")
    m = json.load(open(R / "results/v162_disease_mr_gtex/m.json"))["m: of which with such a SNP in the LD reference"]; me = json.load(open(R / "results/v149_mr_protocol/smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]
    K = ["studyId", "chromosome", "g", "tissue", "topSNP", "p_SMR", "p_HEIDI", "b_GWAS", "se_GWAS", "b_eQTL", "se_eQTL"]; G = pd.read_parquet(O / "smr_gtex_disease.parquet").rename(columns={"probeID": "g"})[K]; E = pd.read_parquet(O / "smr_eqtlgen.parquet").assign(g=lambda d: d.probeID.str.replace(r"\..*$", "", regex=True), tissue="eQTLGen")[K]; G0 = pd.read_parquet(R / "results/v162_disease_mr_gtex/smr_gtex_disease.parquet").rename(columns={"probeID": "g"})[K]
    ex = lambda d: d[["id", "studyId", "chromosome", "cand"]].explode("cand").rename(columns={"cand": "g"}); ok = lambda s, t: s[(s.p_SMR < t) & (s.p_HEIDI >= 0.01)]  # noqa: E731
    SG, SE = ex(q).merge(G, on=["studyId", "chromosome", "g"]), ex(q).merge(E, on=["studyId", "chromosome", "g"]); NG, NE = ok(SG, 0.05 / m), ok(SE, 0.05 / me)
    k8 = pd.read_parquet(R / "results/v162_disease_mr_gtex/picks.parquet"); judged = set(k8.lab[k8.set.str.startswith("PRIMARY")]); o53 = pd.read_parquet(R / "results/v153_disease_mr/loci.parquet"); had = set(o53[[c for c in o53 if c.startswith("label_")]].stack().dropna()); pm = q.id.map(P.drop_duplicates("id").set_index("id").pubmedId)
    # F88's loci and the new ones together
    qu = prepare(pd.concat([P0, P], ignore_index=True), tau, tss); run0 = pd.read_parquet(R / "results/v153_disease_mr/runs.parquet"); r0 = set(zip(run0.studyId, run0.chromosome))
    keep0 = qu.id.isin(set(P0.id)) & qu.lab.notna() & np.array([t in r0 for t in zip(qu.studyId, qu.chromosome)]); sel = qu[keep0 | qu.id.isin(set(q.id))]; uu = qu.clu[keep0 | qu.id.isin(set(fro.index))]
    SU = pd.concat([ex(sel[sel.id.isin(set(q.id))]).merge(G, on=["studyId", "chromosome", "g"]), ex(sel[~sel.id.isin(set(q.id))]).merge(G0, on=["studyId", "chromosome", "g"])])
    u, W = boot(qa[qa.id.isin(set(fro.index))].clu, SEED); u2, W2 = boot(uu, SEED + 1); mine = {}; kept = None
    sets = {"PRIMARY: new loci, GTEx 49 tissues, clean labels": (SG, NG, q, "lab"), "KEY SECONDARY: loci whose gene was not judged in F88": (SG, NG, q[~q.lab.isin(judged)], "lab"), "KEY SECONDARY: loci whose gene had no label in v153": (SG, NG, q[~q.lab.isin(had)], "lab"),
            "metabolite and Mendelian labels": (SG, NG, q[q.lab_s.notna()], "lab_s"), "burden labels": (SG, NG, q[q.lab_b.notna()], "lab_b"), "coincidental share <= 0.10": (SG, NG, q[q.share <= 0.10], "lab"), "eQTLGen as exposure (v153's protocol)": (SE, NE, q, "lab"),
            "union of eQTLGen and GTEx nominations": (pd.concat([SE, SG]), pd.concat([NE, NG]), q, "lab"), "DESCRIPTIVE: F88's loci and the new loci together, each gene counted once": (SU, ok(SU, 0.05 / m), sel, "lab")}
    sets.update({k: (SG, NG, q[pm != k.rsplit(" ", 1)[1]], "lab") for k in A if k.startswith("without publication ")})
    if set(sets) != {k for k, v in A.items() if isinstance(v, dict) and "labelled loci" in v}:
        diffs.append("the two lists of rows differ")
    for nm, (S, N, sub, lab) in sets.items():
        if "no contrast" in A[nm] or not N.id.isin(set(sub.id)).any():  # no locus with a nomination: both must say so
            s = S[S.id.isin(set(sub.id))].merge(sub[["id", lab]].rename(columns={lab: "truth"}), on="id"); c = {"labelled loci": len(sub), "labelled genes": int(sub[lab].nunique()), "loci with a tested candidate": int(s.id.nunique()), "loci whose labelled gene was tested": int(s.id[s.g == s.truth].nunique()), "nominations": int(N.id.isin(set(sub.id)).sum())}
            mine[nm] = c; diffs += [f"{nm}, {x}: analysis {A[nm].get(x, 0)} / verify {v}" for x, v in c.items() if A[nm].get(x, 0) != v]; continue
        qi = sub.set_index("id"); best = N[N.id.isin(set(sub.id))].sort_values(["id", "p_SMR", "g", "tissue"]).drop_duplicates("id").copy(); best["pick"] = best.g; best["lab"], best["near"], best["clu"] = (best.id.map(qi[c]) for c in (lab, "near", "clu")); kept = best if kept is None else kept
        s = S[S.id.isin(set(sub.id))]; te = set(s.id[s.g == s.id.map(qi[lab])])
        for k, d in zip(AB, (best, best[best.id.isin(te)])):
            r = contrast(d, *((u2, W2) if nm.startswith("DESCR") else (u, W))); mine[f"{nm} {k[:3]}"] = r; a = A[nm][k]
            st = {"loci": a["loci"], "genes": a["labelled_genes"], "differ": a["loci where the two picks differ"], "protocol right": a["of these: protocol right, nearest wrong"], "nearest right": a["of these: nearest right, protocol wrong"], "both wrong": a["of these: both wrong"], "word": "more" if "more often" in a["word"] else "less" if "less often" in a["word"] else "not distinguishable"}
            diffs += [f"{nm} {k[:3]}, {x}: analysis {v} / verify {r[x]}" for x, v in st.items() if v != r[x]]
            diffs += [f"{nm} {k[:3]}, {x}: analysis {a[y]['est']} / verify {r[x]}" for x, y in (("pick wrong", "W pick (protocol's best gene)"), ("nearest wrong", "W nearest gene"), ("difference", "difference pick - nearest")) if abs(a[y]["est"] - r[x]) > 0.05]
            if max(abs(x - y) for x, y in zip(a["difference pick - nearest"]["ci95"], r["ci95"])) > 1.0:
                diffs.append(f"{nm} {k[:3]}, interval: analysis {a['difference pick - nearest']['ci95']} / verify {r['ci95']}")
    r = mine["PRIMARY: new loci, GTEx 49 tissues, clean labels (a)"]; ref = json.load(open(R / "results/v162_disease_mr_gtex/analysis.json"))["PRIMARY: GTEx 49 tissues, pooled clean labels"][AB[0]]["difference pick - nearest"]["est"]
    w = "replicates" if r["ci95"][0] > 0 else "opposite sign" if r["ci95"][1] < 0 else "null, F88's estimate excluded" if r["ci95"][1] < ref else "undecided"
    if w != A["READING OF (a)"]:
        diffs.append(f"reading of (a): analysis {A['READING OF (a)']} / verify {w}")
    z1, z2 = kept.b_GWAS / kept.se_GWAS, kept.b_eQTL / kept.se_eQTL; lp = stats.chi2.logsf(z1 ** 2 * z2 ** 2 / (z1 ** 2 + z2 ** 2), 1) / np.log(10); z = (kept.p_SMR <= 0).to_numpy(); d_ = np.abs(lp[~z] - np.log10(kept.p_SMR[~z])); smr = {"rows": len(kept), "printed as 0": int(z.sum()), "max abs difference in log10 p_SMR": float(d_.max()), "off by more than 0.01": int((d_ > 0.01).sum())}
    nb = bad = miss = chk = off = 0
    for ts, g in kept.groupby("tissue"):
        x = besd_rows(ts, set(zip(g.g, g.topSNP)))
        for r in g.itertuples():
            b, s = x[(r.g, r.topSNP)]; nb += 1; bad += int(not (np.isclose(abs(b), abs(r.b_eQTL), rtol=1e-4) and np.isclose(s, r.se_eQTL, rtol=1e-4)))
    for st, g in kept.groupby("studyId"):
        raw = pd.read_csv(R / f"Data/smr_new_outcomes/regions/{st}.tsv.gz", sep="\t", dtype=str); old = "hm_rsid" in raw; rc = "hm_rsid" if old else "rsid"; raw = raw[raw[rc].isin(set(g.topSNP))]; num = lambda h, c: pd.to_numeric(h.get(c), errors="coerce")  # noqa: E731
        for r in g.itertuples():
            h = raw[raw[rc] == r.topSNP]
            if len(h) != 1:
                miss += 1; continue
            h = h.iloc[0]; b_ = num(h, "hm_beta" if old else "beta"); s_ = num(h, "standard_error"); chk += 1
            if b_ is None or not np.isfinite(b_):
                o_ = num(h, "hm_odds_ratio" if old else "odds_ratio"); b_ = np.log(o_) if o_ is not None else np.nan
            if not np.isfinite(b_):
                zz = next((num(h, c) for c in ("z-score", "z_score", "zscore", "z") if c in h), np.nan); ff, nn = num(h, "effect_allele_frequency"), num(h, "n"); b_ = zz / np.sqrt(2 * ff * (1 - ff) * (nn + zz ** 2))
            s_ = np.nan if s_ is None else s_; off += int(not (np.isfinite(b_) and abs(abs(b_) - abs(r.b_GWAS)) <= 1e-3 * max(1, abs(b_)) + 1e-4 and (not np.isfinite(s_) or abs(s_ - r.se_GWAS) <= 1e-3 * max(1, s_) + 1e-4)))
    if smr["off by more than 0.01"] or bad or off or miss:
        diffs.append("SMR statistic, exposure or outcome effect check failed")
    out = {"status": "VERIFIED" if not diffs else "NOT VERIFIED", "differences": diffs, "recomputed": mine, "reading of (a)": w, "smr_statistic_check (best genes, new loci)": smr, "exposure_check": {"best genes checked against the original BESD": nb, "differing": bad}, "raw_outcome_check": {"best genes checked": chk, "differing": off, "top SNP not found once": miss},
           "tolerances": "estimates 0.05 points, interval ends 1.0 point, counts and words equal; own seed, 20,000 draws"}
    json.dump(out, open(O / "verify.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
