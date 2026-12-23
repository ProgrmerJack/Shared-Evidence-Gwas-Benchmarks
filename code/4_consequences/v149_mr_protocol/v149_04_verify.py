"""v149_04 — Amendment 57: separate recomputation of the primaries from the raw tables, written without importing v149_00 to v149_03.
Rebuilds: assays, encoding genes and several-gene EPIC assays (from v136/v138 loci and the EPIC targets file); index signal and nearest gene (v136/v138 cand); clusters (connected
components of leads within 1 Mb and of shared genes, scipy); candidate membership; nominations; replication; the shares; its own bootstrap (other seed, 2,000 draws).
Checks the SMR output itself: p_SMR from b/se of the outcome and the exposure (T = z1^2 z2^2 / (z1^2 + z2^2), 1 df) for every nominated row; and b_GWAS / se_GWAS of
nominated rows against the raw outcome files (eQTL Catalogue Sun 2018; EPIC Zenodo file), up to the sign of the allele coding.
Writes results/v149_mr_protocol/verify.json with VERIFIED or the list of differences. Tolerances fixed here: estimates 0.05 points, interval ends 1.0 point, words equal.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v149_mr_protocol/ (F74); amendments named in its code: Amendment 57.
  Inputs: results/v136_real_errors/{loci,cand}.parquet, results/v138_replication/{loci,cand}.parquet, results/v149_mr_protocol/{smr_eqtlgen,smr_gtex}.parquet, smr_genomewide_m.json,
  analysis.json; Data/pqtl_epic_norfolk_zenodo_7576293; Data/smr_mr_protocol/sun2018_eqtl_catalogue/QTD000584.all.tsv.gz.
  Run: code/4_consequences/v149_mr_protocol/run_after.sh (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components

R = Path(__file__).resolve().parents[3]; O = R / "results/v149_mr_protocol"; DRAWS = 2000; SEED = 99149


def tables():
    u = pd.read_parquet(R / "results/v136_real_errors/loci.parquet"); u = u[u.source == "Sun_2018"]
    s1 = pd.DataFrame({"sl": u.studyLocusId.values, "study": "Sun_2018", "assay": u.assay.values, "gene": u.gene.values, "chrom": u.chromosome.astype(str).values, "pos": u.position.astype(np.int64).values,
                       "strength": (-np.log10(u.pValueMantissa.astype(float)) - u.pValueExponent).values, "cod": u.cod_true.values})
    e = pd.read_parquet(R / "results/v138_replication/loci.parquet"); e = e[e.study == "EPIC"]
    tg = pd.read_csv(glob.glob(str(R / "Data/pqtl_epic_norfolk_zenodo_7576293/*protein_targets*"))[0], sep="\t", dtype=str)
    several = tg.groupby("OlinkID").ensembl_gene_id.nunique(); bad = set(tg.loc[tg.OlinkID.map(several) > 1, "pheno"]); e = e[~e.assay.isin(bad)]
    raw = pd.read_csv(glob.glob(str(R / "Data/pqtl_epic_norfolk_zenodo_7576293/*20230125.txt.gz"))[0], sep="\t", usecols=["pheno", "cs", "Pvalue"]); raw = raw[raw.cs.notna()]
    best = raw.assign(cs=raw.cs.astype(int)).groupby(["pheno", "cs"]).Pvalue.min()
    strength = [-np.log10(best.get((a, int(k)), np.nan)) if best.get((a, int(k)), np.nan) > 0 else np.inf for a, k in zip(e.assay, e.studyLocusId.str.rsplit("|", n=1).str[1])]
    s2 = pd.DataFrame({"sl": e.studyLocusId.values, "study": "EPIC", "assay": e.assay.values, "gene": e.gene.values, "chrom": e.chromosome.astype(str).values, "pos": e.position.astype(np.int64).values, "strength": strength, "cod": e.cod_true.values})
    S = pd.concat([s1, s2], ignore_index=True)
    # clusters: graph over signals; edge = consecutive leads on a chromosome within 1 Mb, or the same encoding gene
    S = S.sort_values(["chrom", "pos"]).reset_index(drop=True); n = len(S); i = np.arange(n - 1); near = (S.chrom.values[1:] == S.chrom.values[:-1]) & (np.diff(S.pos.values) <= 1_000_000)
    rows = list(i[near]); cols = list(i[near] + 1); first = S.groupby("gene").cumcount() == 0; head = S.index.to_series().groupby(S.gene).transform("first")
    rows += list(S.index[~first]); cols += list(head[~first]); g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)); S["clu"] = connected_components(g, directed=False)[1]
    K = pd.concat([pd.read_parquet(R / "results/v136_real_errors/cand.parquet"), pd.read_parquet(R / "results/v138_replication/cand.parquet")]); K = K[K.studyLocusId.isin(set(S.sl))]
    nearest = K[K["rank"] == 0].set_index("studyLocusId").gene; S["nearest"] = S.sl.map(nearest)
    idx = S.sort_values(["strength", "sl"], ascending=[False, True]).groupby(["study", "assay"]).head(1).set_index(["study", "assay"])  # ties: smallest studyLocusId
    cand = K.merge(S[["sl", "study", "assay"]], left_on="studyLocusId", right_on="sl"); paral = set(zip(cand.study[cand.para], cand.assay[cand.para], cand.gene[cand.para]))
    return S, idx, set(zip(cand.study, cand.assay, cand.gene)), paral


def summ(pt, reps):
    reps = reps[np.isfinite(reps)]; return {"est": float(pt), "ci95": [float(np.quantile(reps, .025)), float(np.quantile(reps, .975))]}


def main():
    S, idx, cand, paral = tables(); T = pd.read_parquet(O / "smr_eqtlgen.parquet"); G = pd.read_parquet(O / "smr_gtex.parquet"); m = json.load(open(O / "smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]
    T["g"] = T.probeID.str.replace(r"\..*$", "", regex=True); G["g"] = G.probeID.str.replace(r"\..*$", "", regex=True)
    keep = (T.p_SMR < 0.05 / m) & (T.p_HEIDI >= 0.01) & np.array([(s, a, g) in cand for s, a, g in zip(T.study, T.assay, T.g)])
    N = T[keep.fillna(False)].copy(); N = N[[(s, a) in idx.index for s, a in zip(N.study, N.assay)]]
    N["egene"] = [idx.gene[(s, a)] for s, a in zip(N.study, N.assay)]; N["clu"] = [idx.clu[(s, a)] for s, a in zip(N.study, N.assay)]; N["wrong"] = (N.g != N.egene).astype(float)
    ok = G[G.p_SMR < 0.05][["study", "assay", "g", "b_SMR"]].rename(columns={"b_SMR": "bg"}); x = N[["study", "assay", "g", "b_SMR"]].reset_index().merge(ok, on=["study", "assay", "g"])
    N["rep"] = N.index.isin(set(x["index"][np.sign(x.b_SMR) == np.sign(x.bg)]))
    clusters = np.unique(S.clu); ci_ = np.full(clusters.max() + 1, -1); ci_[clusters] = np.arange(len(clusters)); W = np.random.default_rng(SEED).multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=DRAWS).astype(float)
    a = N[["study", "assay", "egene", "clu"]].drop_duplicates(["study", "assay"]).copy(); a["nw"] = [float(idx.nearest[(s, q)] != idx.gene[(s, q)]) for s, q in zip(a.study, a.assay)]
    Wt = W  # draws x clusters
    def share(df, col):
        w = 1.0 / df.groupby("egene").egene.transform("size").to_numpy(float); c = ci_[df.clu.to_numpy()]; y = df[col].to_numpy(float)
        num = np.bincount(c, w * y, len(clusters)); den = np.bincount(c, w, len(clusters))
        with np.errstate(all="ignore"):
            return 100 * num.sum() / den.sum(), 100 * (Wt @ num) / (Wt @ den)
    wn = share(N, "wrong"); wq = share(a, "nw"); wr = share(N[N.rep], "wrong")
    mine = {"pairs": int(len(N)), "assays": int(len(a)), "encoding_genes": int(N.egene.nunique()), "replicated pairs": int(N.rep.sum()), "W_nom (P1)": summ(*wn), "W_near, index signal of the same assays": summ(*wq), "W_rep": summ(*wr),
            "gap W_nom - W_near": summ(wn[0] - wq[0], wn[1] - wq[1]), "replication drop W_nom - W_rep": summ(wn[0] - wr[0], wn[1] - wr[1]), "P2 D = 0.5 W_nom - W_rep + 0.5 W_near": summ(.5 * wn[0] - wr[0] + .5 * wq[0], .5 * wn[1] - wr[1] + .5 * wq[1])}
    lo, hi = mine["W_nom (P1)"]["ci95"]; mine["P1 word"] = "the protocol names the wrong gene often" if mine["W_nom (P1)"]["est"] >= 15 and lo >= 10 else "the protocol rarely names the wrong gene" if hi < 10 else "not settled"
    lo, hi = mine["P2 D = 0.5 W_nom - W_rep + 0.5 W_near"]["ci95"]; w = "replication does not protect (it closes less than half of the gap to the nearest-gene rule)" if hi < 0 else "replication protects (it closes at least half of the gap to the nearest-gene rule)" if lo > 0 else "undecided"
    mine["P2 word"] = w + ("" if mine["gap W_nom - W_near"]["ci95"][0] > 0 else "; NOTE: the gap itself is not shown (its interval reaches 0 or below)")
    # SMR statistic from its own columns
    z1 = N.b_GWAS / N.se_GWAS; z2 = N.b_eQTL / N.se_eQTL; t = z1 ** 2 * z2 ** 2 / (z1 ** 2 + z2 ** 2); lp = stats.chi2.logsf(t, 1) / np.log(10); zero = (N.p_SMR <= 0).to_numpy()
    rel = np.abs(lp[~zero] - np.log10(N.p_SMR[~zero])); z_ok = lp[zero] < -300  # SMR prints 0 below about 1e-308
    smr_check = {"rows": int(len(N)), "rows compared": int((~zero).sum()), "max abs difference in log10 p_SMR": float(rel.max()) if len(rel) else None, "rows off by more than 0.01 in log10": int((rel > 0.01).sum()),
                 "rows printed as p_SMR = 0": int(zero.sum()), "of which recomputed p above 1e-300": int((~z_ok).sum())}
    # outcome effects of nominated rows against the raw files
    sun = N[N.study == "Sun_2018"]; want = set(zip(sun.assay, sun.topSNP)); got = {}
    for ch in pd.read_csv(R / "Data/smr_mr_protocol/sun2018_eqtl_catalogue/QTD000584.all.tsv.gz", sep="\t", usecols=["molecular_trait_id", "rsid", "beta", "se"], chunksize=3_000_000):
        h = ch[[(q, r) in want for q, r in zip(ch.molecular_trait_id, ch.rsid)]]
        for q, r, b, s in zip(h.molecular_trait_id, h.rsid, h.beta, h.se):
            got.setdefault((q, r), []).append((b, s))
    ep = N[N.study == "EPIC"]; raw = pd.read_csv(glob.glob(str(R / "Data/pqtl_epic_norfolk_zenodo_7576293/*20230125.txt.gz"))[0], sep="\t", usecols=["pheno", "chr", "pos", "Allele1", "Allele2", "Effect", "StdErr"])
    raw = raw[raw.pheno.isin(set(ep.assay))]; byk = {}
    for q, c, p_, a1, a2, b, s in zip(raw.pheno, raw.chr, raw.pos, raw.Allele1.str.upper(), raw.Allele2.str.upper(), raw.Effect, raw.StdErr):
        byk.setdefault((q, str(c), int(p_), frozenset((a1, a2))), []).append((b, s))
    bad = 0; checked = 0; miss = 0
    for r in N.itertuples():
        v = got.get((r.assay, r.topSNP)) if r.study == "Sun_2018" else byk.get((r.assay, str(r.topSNP_chr), int(r.topSNP_bp), frozenset((str(r.A1).upper(), str(r.A2).upper()))))
        if not v or len(v) != 1:
            miss += 1; continue
        checked += 1; b, s = v[0]; bad += int(not (abs(abs(b) - abs(r.b_GWAS)) <= 1e-3 * max(1, abs(b)) + 1e-4 and abs(s - r.se_GWAS) <= 1e-3 * max(1, s) + 1e-4))
    raw_check = {"nominated rows checked against the raw outcome file": checked, "differing": bad, "not found once (multi-allelic or position not unique)": miss}
    A = json.load(open(O / "analysis.json"))["PRIMARY"]; diffs = []
    for k in ("pairs", "assays", "encoding_genes", "replicated pairs", "P1 word", "P2 word"):
        if A.get(k) != mine[k]:
            diffs.append(f"{k}: analysis {A.get(k)} / verify {mine[k]}")
    for k in ("W_nom (P1)", "W_near, index signal of the same assays", "W_rep", "gap W_nom - W_near", "replication drop W_nom - W_rep", "P2 D = 0.5 W_nom - W_rep + 0.5 W_near"):
        if abs(A[k]["est"] - mine[k]["est"]) > 0.05 or max(abs(x - y) for x, y in zip(A[k]["ci95"], mine[k]["ci95"])) > 1.0:
            diffs.append(f"{k}: analysis {A[k]} / verify {mine[k]}")
    if smr_check["rows off by more than 0.01 in log10"] or smr_check["of which recomputed p above 1e-300"] or bad:
        diffs.append("SMR or raw-outcome check failed")
    out = {"status": "VERIFIED" if not diffs else "NOT VERIFIED", "differences": diffs, "recomputed": mine, "smr_statistic_check": smr_check, "raw_outcome_check": raw_check, "tolerances": "estimates 0.05 points, interval ends 1.0 point, words equal; separate seed and 2,000 draws"}
    json.dump(out, open(O / "verify.json", "w"), indent=1); print(json.dumps({k: out[k] for k in ("status", "differences", "smr_statistic_check", "raw_outcome_check")}, indent=1))


if __name__ == "__main__":
    main()
