"""v162_05 — separate recomputation of the main rows of v162_04, written without importing any v162, v153 or v149 module.
Rebuilt from raw tables: m and m per tissue (own reader of the binary GTEx lite BESD files: cis SNP of the probe's chromosome, P < 5e-8 from b and se, rs id in the LD reference .bim); pooled clean labels
(v129 panel rows, tau of v129 design.json, one gene per locus and label type, disagreement dropped); nearest gene (pick_body, ties by TSS distance from its own reading of the GENCODE v38 GTF); clusters (scipy
connected components: leads within 1 Mb, shared labelled genes); nominations, best genes, 'tested', right and wrong counts; shares with its own bootstrap (other seed, 20,000 draws).
Rows checked: primary (a) and (b), union with eQTLGen, the post hoc eQTLGen row, pooled labels with coincidental share <= 0.10, protein assays. Also, for the best gene of every pooled locus: P_SMR from the b and se
columns, the exposure effect of the top SNP against the original BESD values, and the outcome effect against the raw lines of the region extract (up to the sign of the coding).
Not recomputed: P_HEIDI itself (SMR's output; the same binary gave the same values with the uncut files, smr_selfcheck.json).
Writes results/v162_disease_mr_gtex/verify.json: VERIFIED or the list of differences. Tolerances: estimates 0.05 points, interval ends 1.0 point, counts and words equal.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v162_disease_mr_gtex/.
  Inputs: results/v129_true_value/{panel.parquet, design.json}; results/v153_disease_mr/{runs,smr_eqtlgen}.parquet; results/v149_mr_protocol/{assays.parquet, smr_genomewide_m.json};
  results/v162_disease_mr_gtex/{m.json, smr_gtex_disease.parquet, smr_gtex_protein.parquet, analysis.json}; Data/smr_disease_outcomes/regions; Data/smr_mr_protocol and Data/reference as unpacked in
  data_cache/v149_mr_protocol/{gtex,ld}; GENCODE v38 GTF (external root).
  Run: code/4_consequences/v162_disease_mr_gtex/run_build.sh verify (memory cap 5 GB, swap 1 GB).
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

R = Path(__file__).resolve().parents[3]; O = R / "results/v162_disease_mr_gtex"; V = R / "data_cache/v149_mr_protocol"; DRAWS = 20000; SEED = 99162
if not V.exists():  # scratch copy of the reproduction check: the unpacked exposure files stay in the original folder, beside the linked Data/
    V = (R / "Data").resolve().parent / "data_cache/v149_mr_protocol"
LITE = V / "gtex/GTEx_V8_cis_eqtl_summary_lite/eQTL_besd_lite"; GTF = Path(os.environ.get("NEWBIO_ROOT", str(R.parent / "New-Bio-analysis"))) / "data/external/ensembl/gencode.v38.annotation.gtf.gz"


def tss_table():
    t = {}
    with gzip.open(GTF, "rt") as fh:
        for ln in fh:
            if ln[0] != "#":
                f = ln.split("\t", 8)
                if f[2] == "gene" and 'gene_type "protein_coding"' in f[8]:
                    t.setdefault(re.search(r'gene_id "(ENSG\d+)', f[8]).group(1), int(f[3]) if f[6] == "+" else int(f[4]))
    return t


def besd(tissue):
    """Long table of one lite BESD: probe, snp, whether the SNP is on the probe's chromosome, chromosome, b, se."""
    f = str(LITE / f"{tissue}.lite"); e = pd.read_csv(f + ".esi", sep="\t", header=None, usecols=[0, 1], dtype=str); p = pd.read_csv(f + ".epi", sep="\t", header=None, usecols=[0, 1], dtype=str); raw = open(f + ".besd", "rb").read(); np_ = len(p)
    nv = int(np.frombuffer(raw, "<u8", 1, 64)[0]); off = np.frombuffer(raw, "<u8", 2 * np_ + 1, 72).astype(int); a = 72 + 8 * (2 * np_ + 1); ix = np.frombuffer(raw, "<u4", nv, a); x = np.frombuffer(raw, "<f4", nv, a + 4 * nv)
    nb = off[1::2] - off[:-1:2]; bi = np.concatenate([np.arange(s, t) for s, t in zip(off[:-1:2], off[1::2])]); si = np.concatenate([np.arange(s, t) for s, t in zip(off[1::2], off[2::2])]); assert (ix[bi] == ix[si]).all()
    pi = np.repeat(np.arange(np_), nb); return pd.DataFrame({"probe": p[1].to_numpy()[pi], "chr": p[0].to_numpy()[pi], "snp": e[1].to_numpy()[ix[bi]], "cis": e[0].to_numpy()[ix[bi]] == p[0].to_numpy()[pi], "b": x[bi].astype(float), "se": x[si].astype(float)})


def main():
    A = json.load(open(O / "analysis.json")); M = json.load(open(O / "m.json")); diffs = []; G = pd.read_parquet(O / "smr_gtex_disease.parquet").rename(columns={"probeID": "g"}); RUN = pd.read_parquet(R / "results/v153_disease_mr/runs.parquet")
    # labels, nearest gene, clusters
    P = pd.read_parquet(R / "results/v129_true_value/panel.parquet"); tau = json.load(open(R / "results/v129_true_value/design.json"))["tau"]; P = P[P.type != "crispri"]; P = P.assign(ratio=(P.trait_chance / P.trait_labels).clip(upper=1)); prim = P.type.isin(["metabolite", "mendelian"]); cl = P.ratio <= tau
    one = lambda d: d.groupby("id").gene.agg(lambda s: s.iloc[0] if s.nunique() == 1 else None).dropna()  # noqa: E731
    maps = [one(P[prim]), one(P[~prim]), one(P[prim & cl]), one(P[~prim & cl])]; pc, bc = maps[2], maps[3]; loc = P.drop_duplicates("id").set_index("id")[["studyId", "chromosome", "pos", "cand", "pick_body"]]; tss = tss_table()
    loc["near"] = [min(b, key=lambda g: (abs(tss.get(g, 10 ** 12) - p), g)) for b, p in zip(loc.pick_body, loc.pos)]
    Lc = loc.loc[sorted(set().union(*[set(x.index) for x in maps]))].reset_index().sort_values(["chromosome", "pos", "id"]).reset_index(drop=True); n = len(Lc); i = np.arange(n - 1)
    e = (Lc.chromosome.values[1:] == Lc.chromosome.values[:-1]) & (np.diff(Lc.pos.values) <= 1_000_000); gl = pd.concat([pd.DataFrame({"k": np.arange(n), "g": Lc.id.map(x)}) for x in maps]).dropna()
    rr = np.r_[i[e], gl.k]; cc = np.r_[i[e] + 1, gl.groupby("g").k.transform("min")]; clu = pd.Series(connected_components(sparse.coo_matrix((np.ones(len(rr)), (rr, cc)), shape=(n, n)), directed=False)[1], index=Lc.id)
    lab = {k: (pc[k] if k in pc.index else bc[k]) for k in set(pc.index) | set(bc.index) if not (k in pc.index and k in bc.index and pc[k] != bc[k])}
    q = loc.loc[sorted(lab)].reset_index(); q["lab"] = q.id.map(lab); q["clu"] = q.id.map(clu); rset = set(zip(RUN.studyId, RUN.chromosome)); q = q[[t in rset for t in zip(q.studyId, q.chromosome)]]
    mr = P[cl].groupby(["id", prim[cl]]).ratio.mean(); q["share"] = [mr[(k, k in pc.index)] for k in q.id]

    def boot(cluster_ids, seed):
        u = np.unique(cluster_ids); rng = np.random.default_rng(seed); W = np.zeros((DRAWS, len(u)), np.float32)
        for s in range(0, DRAWS, 1000):
            W[s:s + 1000] = rng.multinomial(len(u), np.full(len(u), 1 / len(u)), size=1000)
        return u, W

    def contrast(d, u, W):
        """d: lab, clu, pick, near. Shares with weight 1 per labelled gene; paired draws."""
        w = 1 / d.groupby("lab").lab.transform("size").to_numpy(float); k = np.searchsorted(u, d.clu); wp = (d.pick != d.lab).to_numpy(float); wn = (d.near != d.lab).to_numpy(float); t = np.bincount(k, w, len(u)); s = np.bincount(k, w * (wp - wn), len(u))
        with np.errstate(all="ignore"):
            z = 100 * (W @ s) / (W @ t)
        z = z[np.isfinite(z)]; lo, hi = np.quantile(z, [.025, .975]); x = d[d.pick != d.near]; rp, rn = x.pick == x.lab, x.near == x.lab
        return {"loci": len(d), "genes": int(d.lab.nunique()), "pick wrong": 100 * float(w @ wp) / w.sum(), "nearest wrong": 100 * float(w @ wn) / w.sum(), "difference": 100 * float(w @ (wp - wn)) / w.sum(), "ci95": [float(lo), float(hi)], "differ": len(x), "protocol right": int((rp & ~rn).sum()), "nearest right": int((rn & ~rp).sum()),
                "both wrong": int((~rp & ~rn).sum()), "wrong word": "more" if lo > 0 else "less" if hi < 0 else "not distinguishable"}

    def against(name, mine, a):
        f = lambda *ks: next(a[k] for k in ks if k in a)  # noqa: E731
        st = {"loci": f("loci", "assays"), "genes": f("labelled_genes", "encoding_genes"), "differ": f("loci where the two picks differ", "assays where the two picks differ"), "protocol right": a["of these: protocol right, nearest wrong"], "nearest right": a["of these: nearest right, protocol wrong"], "both wrong": a["of these: both wrong"],
              "wrong word": "more" if "more often" in a["word"] else "less" if "less often" in a["word"] else "not distinguishable"}
        diffs.extend(f"{name}, {k}: analysis {v} / verify {mine[k]}" for k, v in st.items() if v != mine[k])
        for k, s in (("pick wrong", a["W pick (protocol's best gene)"]["est"]), ("nearest wrong", a["W nearest gene"]["est"]), ("difference", a["difference pick - nearest"]["est"])):
            if abs(s - mine[k]) > 0.05:
                diffs.append(f"{name}, {k}: analysis {s} / verify {mine[k]}")
        if max(abs(x - y) for x, y in zip(a["difference pick - nearest"]["ci95"], mine["ci95"])) > 1.0:
            diffs.append(f"{name}, interval: analysis {a['difference pick - nearest']['ci95']} / verify {mine['ci95']}")

    # m from the binary files
    ref = set()
    for c in range(1, 23):
        ref |= {ln.split("\t")[1] for ln in open(V / f"ld/1000G_EUR_Phase3_plink/1000G.EUR.QC.{c}.bim")}
    th = 0.05 / M["m: of which with such a SNP in the LD reference"]; me = json.load(open(R / "results/v149_mr_protocol/smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]
    E = pd.read_parquet(R / "results/v153_disease_mr/smr_eqtlgen.parquet"); E["g"] = E.probeID.str.split(".").str[0]; E["tissue"] = "eQTLGen"; col = ["studyId", "chromosome", "g", "tissue", "topSNP", "p_SMR", "p_HEIDI", "b_GWAS", "se_GWAS", "b_eQTL", "se_eQTL"]
    x = q[["id", "studyId", "chromosome", "cand"]].explode("cand").rename(columns={"cand": "g"}); SG = x.merge(G[col], on=["studyId", "chromosome", "g"]); SE = x.merge(E[col], on=["studyId", "chromosome", "g"]); ok = lambda s, t: s[(s.p_SMR < t) & (s.p_HEIDI >= 0.01)]  # noqa: E731
    u, W = boot(clu.to_numpy(), SEED); AB = ("(a) all loci with a nomination", "(b) loci whose labelled gene was tested"); mine = {}; kept = None; qi = q.set_index("id")
    for nm, S, N, sub in (("PRIMARY: GTEx 49 tissues, pooled clean labels", SG, ok(SG, th), q), ("union of eQTLGen and GTEx nominations, pooled clean labels", pd.concat([SE, SG]), pd.concat([ok(SE, 0.05 / me), ok(SG, th)]), q),
                          ("GTEx, pooled labels with coincidental share <= 0.10", SG, ok(SG, th), q[q.share <= 0.10]), ("POST HOC: eQTLGen protocol of v153, pooled clean labels", SE, ok(SE, 0.05 / me), q)):
        best = N[N.id.isin(set(sub.id))].sort_values(["id", "p_SMR", "g", "tissue"]).groupby("id", as_index=False).head(1).copy(); best["pick"] = best.g
        for c in ("lab", "near", "clu"):
            best[c] = best.id.map(qi[c])
        te = {k for k, g in zip(S.id, S.g) if qi.lab[k] == g} if len(S) else set(); kept = best if kept is None else kept
        for k, d in zip(AB, (best, best[best.id.isin(te)])):
            mine[f"{nm} {k[:3]}"] = r = contrast(d, u, W); against(f"{nm} {k[:3]}", r, A[nm][k])
    # protein assays
    pa = pd.read_parquet(R / "results/v149_mr_protocol/assays.parquet").rename(columns={"gene": "lab", "nearest_index": "near", "cluster": "clu"})[["study", "assay", "lab", "near", "clu"]]; T = pd.read_parquet(O / "smr_gtex_protein.parquet").rename(columns={"probeID": "g"}); u2, W2 = boot(pa.clu.to_numpy(), SEED + 1)
    b = ok(T, th).sort_values(["study", "assay", "p_SMR", "g"]).groupby(["study", "assay"], as_index=False).head(1)[["study", "assay", "g"]].rename(columns={"g": "pick"}).merge(pa, on=["study", "assay"]); t = T[["study", "assay", "g"]].merge(pa, on=["study", "assay"]); t = t[t.g == t.lab][["study", "assay"]].drop_duplicates()
    for k, d in (("(a) all assays with a nomination", b), ("(b) assays whose encoding gene was tested", b.merge(t, on=["study", "assay"]))):
        mine[f"PROTEIN {k[:3]}"] = r = contrast(d, u2, W2); against(f"PROTEIN {k[:3]}", r, A["PROTEIN ASSAYS (v149): GTEx 49 tissues, encoding gene as truth"][k])
    # SMR statistic of the best genes from its own columns
    z1, z2 = kept.b_GWAS / kept.se_GWAS, kept.b_eQTL / kept.se_eQTL; lp = stats.chi2.logsf(z1 ** 2 * z2 ** 2 / (z1 ** 2 + z2 ** 2), 1) / np.log(10); z = (kept.p_SMR <= 0).to_numpy(); d_ = np.abs(lp[~z] - np.log10(kept.p_SMR[~z])); smr = {"rows": len(kept), "printed as 0": int(z.sum()), "max abs difference in log10 p_SMR": float(d_.max()), "off by more than 0.01": int((d_ > 0.01).sum())}
    # m, and exposure effects of the best genes against the binary files
    m = {}; nb = bad = 0
    for ts in sorted(M["m_per_tissue"]):
        D = besd(ts); s = D[D.cis & (np.abs(D.b / D.se) > 5.4) & (D.chr.isin([str(c) for c in range(1, 23)]))]; s = s[(stats.chi2.sf((s.b / s.se) ** 2, 1) < 5e-8) & s.snp.isin(ref)]; m[ts] = int(s.probe.nunique()); k = kept[kept.tissue == ts]
        j = k.merge(D.rename(columns={"probe": "g", "snp": "topSNP"}), on=["g", "topSNP"], how="left"); nb += len(k); bad += int((~(np.isclose(j.b.abs(), j.b_eQTL.abs(), rtol=1e-4) & np.isclose(j.se, j.se_eQTL, rtol=1e-4))).sum())
    md = {k: [v, m[k]] for k, v in M["m_per_tissue"].items() if v != m[k]}; tot = sum(m.values())
    if md or tot != M["m: of which with such a SNP in the LD reference"]:
        diffs.append(f"m: stored / recomputed {md}, total {tot}")
    # outcome effects against the raw extracts
    miss = chk = off = 0
    for st, g in kept.groupby("studyId"):
        raw = pd.read_csv(R / "Data/smr_disease_outcomes/regions" / f"{st}.tsv.gz", sep="\t", dtype=str); old = "hm_rsid" in raw; raw = raw[raw["hm_rsid" if old else "rsid"].isin(set(g.topSNP))]; num = lambda h, c: pd.to_numeric(h.get(c), errors="coerce")  # noqa: E731
        for r in g.itertuples():
            h = raw[raw["hm_rsid" if old else "rsid"] == r.topSNP]
            if len(h) != 1:
                miss += 1; continue
            h = h.iloc[0]; b_ = num(h, "hm_beta" if old else "beta"); b_ = b_ if np.isfinite(b_) else np.log(num(h, "hm_odds_ratio" if old else "odds_ratio")); s_ = num(h, "standard_error"); chk += 1
            if not np.isfinite(b_) and "z-score" in h:
                zz, ff, nn = num(h, "z-score"), num(h, "effect_allele_frequency"), num(h, "n"); b_ = zz / np.sqrt(2 * ff * (1 - ff) * (nn + zz ** 2))
            off += int(not (np.isfinite(b_) and abs(abs(b_) - abs(r.b_GWAS)) <= 1e-3 * max(1, abs(b_)) + 1e-4 and (not np.isfinite(s_) or abs(s_ - r.se_GWAS) <= 1e-3 * max(1, s_) + 1e-4)))
    if smr["off by more than 0.01"] or bad or off or miss:
        diffs.append("SMR statistic, exposure or outcome effect check failed")
    out = {"status": "VERIFIED" if not diffs else "NOT VERIFIED", "differences": diffs, "recomputed": mine, "m": {"recomputed": tot, "stored": M["m: of which with such a SNP in the LD reference"], "tissues differing (stored, recomputed)": md}, "smr_statistic_check (best genes, pooled loci)": smr,
           "exposure_check": {"best genes checked against the original BESD": nb, "differing": bad}, "raw_outcome_check": {"best genes checked": chk, "differing": off, "top SNP not found once": miss}, "tolerances": "estimates 0.05 points, interval ends 1.0 point, counts and words equal; own seed, 20,000 draws"}
    json.dump(out, open(O / "verify.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
