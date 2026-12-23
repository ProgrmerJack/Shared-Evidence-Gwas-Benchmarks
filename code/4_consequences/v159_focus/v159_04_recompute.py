"""v159_04 — recomputes FOCUS's TWAS z-scores and PIPs at the 20 go/no-go assays with code written here (numpy), not pyfocus: own reading of the weight
database (sqlite3), own allele alignment of outcome, LD reference and weights (same alleles or swapped, also on the other strand), LD as the correlation of
1000 Genomes EUR genotypes plus 0.1 on the diagonal (FOCUS's --ridge-term default), TWAS z = w'z / sqrt(w'Vw), predicted-expression correlation, the prior
effect variance z' C^+ z, Bayes factors of every gene set of up to 3 genes and the null (prior from regions.parquet), PIP = posterior sum over sets.
Genes with an outcome SNP missing for any of their weights are left out of the z comparison (FOCUS imputes those Z-scores; not rebuilt here), but PIPs
are recomputed from the rebuilt z where every weight SNP has an outcome Z and from FOCUS's printed z (3 significant digits) otherwise; PIPs are strict
only at assays where every gene's z was rebuilt (a printed z of 30 rounded by 0.05 moves a log Bayes factor by about 1.5). FOCUS prints 3 significant digits.
Writes results/v159_focus/recompute.json. Runs in tools/focus_env (pandas-plink reads the genotypes). Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v159_focus/.
  Inputs: results/v159_focus/{focus_gonogo.parquet, regions.parquet}; data_cache/v159_focus/{gwas,region,db}; LD reference of v149.
  Run: code/4_consequences/v159_focus/run_build.sh recompute (memory cap 5 GB).
End of reproduction notes.
"""
import json
import sqlite3
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from pandas_plink import read_plink

R = Path(__file__).resolve().parents[3]; OUT = R / "results/v159_focus"; C = R / "data_cache/v159_focus"; LD = R / "data_cache/v149_mr_protocol/ld/1000G_EUR_Phase3_plink"
COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}


def orient(a1, a2, r1, r2):
    """+1 if (a1, a2) is (r1, r2), -1 if swapped, also on the other strand; 0 if they do not match."""
    if (a1, a2) == (r1, r2) or (COMP.get(a1), COMP.get(a2)) == (r1, r2):
        return 1
    if (a1, a2) == (r2, r1) or (COMP.get(a1), COMP.get(a2)) == (r2, r1):
        return -1
    return 0


def pips(z, cor, prior, kmax=3):
    m = len(z); s, *_ = np.linalg.lstsq(cor, z, rcond=None); chi = float(z @ s); lnull = m * np.log(1 - prior); tot = lnull; acc = np.full(m, -np.inf)
    for k in range(1, min(kmax, m) + 1):
        for S in combinations(range(m), k):
            S = list(S); c = chi / k; sub = cor[np.ix_(S, S)]
            if k > 1:
                U, e, _ = np.linalg.svd(sub); q = (z[S] @ U) ** 2
            else:
                e = np.array([sub[0, 0]]); q = z[S] ** 2
            l = 0.5 * -np.sum(np.log(1 + c * e)) + 0.5 * np.sum(c / (1 + c * e) * q) + k * np.log(prior) + (m - k) * np.log(1 - prior)
            tot = np.logaddexp(tot, l)
            for i in S:
                acc[i] = np.logaddexp(acc[i], l)
    return np.exp(acc - tot), float(np.exp(lnull - tot))


def main():
    F = pd.read_parquet(OUT / "focus_gonogo.parquet"); Rg = pd.read_parquet(OUT / "regions.parquet").set_index(["study", "assay"]); db = sqlite3.connect(C / "db/blood.db")
    W = pd.read_sql("select w.snp, w.effect_allele, w.alt_allele, w.effect, f.ens_gene_id, r.tissue, r.ref_name, m.inference from weight w join model m on m.id = w.model_id join molecularfeature f on f.id = m.mol_id join refpanel r on r.id = m.ref_id", db)
    o = {}; zd = []; pdiff = []
    for (st, a), g in F.groupby(["study", "assay"]):
        rg = Rg.loc[(st, a)]; ch = rg.chromosome; s, e = rg.start, rg.stop
        gw = pd.read_csv(C / "gwas" / st / f"{a}.tsv.gz", sep="\t", dtype={"SNP": str}); gw = gw[(gw.BP >= s) & (gw.BP <= e)].set_index("SNP")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); bim, fam, bed = read_plink(str(LD / f"1000G.EUR.QC.{ch}"), verbose=False)
        bim = bim[(bim.pos >= s) & (bim.pos <= e)]; bim = bim[[x in COMP and y in COMP and x != y and COMP[x] != y for x, y in zip(bim.a1, bim.a0)]].drop_duplicates("snp", keep=False).set_index("snp")
        genes = g[g.ens_gene_id != "NULL.MODEL"].reset_index(drop=True); res = []; cols = []
        for r in genes.itertuples(index=False):
            w = W[(W.ens_gene_id == r.ens_gene_id) & (W.tissue == r.tissue) & (W.ref_name == r.ref_name) & (W.inference == r.inference_pop1)]
            w = w[w.snp.isin(bim.index)]; sgn = np.array([orient(x, y, bim.a1[sn], bim.a0[sn]) for sn, x, y in zip(w.snp, w.effect_allele, w.alt_allele)]); w = w[sgn != 0].assign(eff=w.effect.to_numpy()[sgn != 0] * sgn[sgn != 0])
            obs = w.snp.isin(gw.index); res.append((r.ens_gene_id, w, bool(obs.all())))
        snps = sorted(set().union(*[set(w.snp) for _, w, _ in res])) if res else []
        if not snps:
            continue
        G = bed[bim.loc[snps, "i"].to_numpy(), :].compute().T; G = np.where(np.isnan(G), np.nanmean(G, axis=0), G); V = np.corrcoef(G.T) + 0.1 * np.eye(len(snps)); ix = {sn: k for k, sn in enumerate(snps)}
        Wm = np.zeros((len(snps), len(res)))
        for j, (_, w, _) in enumerate(res):
            Wm[[ix[sn] for sn in w.snp], j] = w.eff.to_numpy()
        cov = Wm.T @ V @ Wm; sd = np.sqrt(np.diag(cov)); cor = cov / np.outer(sd, sd)
        zg = np.array([gw.Z[sn] * orient(gw.A1[sn], gw.A2[sn], bim.a1[sn], bim.a0[sn]) if sn in gw.index else np.nan for sn in snps])
        zu = genes.twas_z_pop1.to_numpy(float).copy(); allfull = all(full for _, _, full in res)
        for j, (gid, w, full) in enumerate(res):
            if full:
                k = [ix[sn] for sn in w.snp]; zt = float(Wm[k, j] @ zg[k] / sd[j]); zu[j] = zt; zd.append({"study": st, "assay": a, "gene": gid, "focus": float(genes.twas_z_pop1[j]), "here": zt})
        p, pn = pips(zu, cor, float(rg.prior)); nul = g[g.ens_gene_id == "NULL.MODEL"].pips_pop1
        for j in range(len(res)):
            pdiff.append({"study": st, "assay": a, "gene": res[j][0], "all_z_rebuilt": allfull, "focus": float(genes.pips_pop1[j]), "here": float(p[j])})
        pdiff.append({"study": st, "assay": a, "gene": "NULL.MODEL", "all_z_rebuilt": allfull, "focus": float(nul.iloc[0]), "here": pn})
    Z = pd.DataFrame(zd); P = pd.DataFrame(pdiff)
    rel = lambda x, y: np.abs(x - y) / np.maximum(np.abs(x), 1e-3)  # noqa: E731
    o = {"assays": int(P[["study", "assay"]].drop_duplicates().shape[0]) if len(P) else 0, "genes, TWAS z compared (no missing outcome SNP)": len(Z),
         "TWAS z: max relative difference": float(rel(Z.focus, Z.here).max()) if len(Z) else None, "TWAS z: rows off by more than 1% (FOCUS prints 3 digits)": int((rel(Z.focus, Z.here) > 0.01).sum()) if len(Z) else None,
         "PIP rows compared (genes and null)": len(P), "PIP rows at assays where every gene's TWAS z was rebuilt here": int(P.all_z_rebuilt.sum()),
         "PIP: max absolute difference, all z rebuilt": float((P.focus - P.here)[P.all_z_rebuilt].abs().max()) if P.all_z_rebuilt.any() else None,
         "PIP: rows off by more than 0.005, all z rebuilt": int(((P.focus - P.here).abs() > 0.005)[P.all_z_rebuilt].sum()),
         "PIP: max absolute difference, other assays (FOCUS's printed z for genes with imputed SNPs)": float((P.focus - P.here)[~P.all_z_rebuilt].abs().max()) if (~P.all_z_rebuilt).any() else None,
         "assays whose top row (gene or null) differs by more than 0.005 in PIP": int(sum(gp.focus.idxmax() != gp.here.idxmax() and abs(gp.focus.max() - gp.here.max()) > 0.005 for _, gp in P.groupby(["study", "assay"])))}
    o["verdict"] = "RECOMPUTED" if len(P) and o["PIP: rows off by more than 0.005, all z rebuilt"] == 0 and o["assays whose top row (gene or null) differs by more than 0.005 in PIP"] == 0 and (not len(Z) or o["TWAS z: rows off by more than 1% (FOCUS prints 3 digits)"] == 0) else "DIFFERENCES"
    o["rows_off"] = {"z": Z[rel(Z.focus, Z.here) > 0.01].to_dict("records") if len(Z) else [], "pip": P[(P.focus - P.here).abs() > 0.005].to_dict("records")}
    json.dump(o, open(OUT / "recompute.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
