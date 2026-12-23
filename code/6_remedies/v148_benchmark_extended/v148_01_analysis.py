"""v148_01 — Amendment 56. Uses the locus, pick and credit code of v146_01 on the extended tables of v148_00.
Families (28): L2G 25.12 refits, BASE (no pQTL features) minus 18 reduced arms; cS2G, published weights minus 10 reduced weight vectors (7 single strategies, both eQTL strategies, the three enhancer strategies, Exon + Promoter).
Sets: A1, A2 known truth (protein signals); B QTL-built GWAS labels; C little-shared GWAS labels; E CRISPR enhancer truth (cS2G families only).
PRIMARY: D = Spearman(A1, C) - Spearman(B, C) over the 28 families, joint block bootstrap (2,000). Replication with A2. Enhancer: E gains; COMBINED = A1 with the four enhancer families taken from E; D_comb.
pQTL: FULLP minus BASE on B, C, C metabolite (enzyme truth), C Mendelian; coincidence range g / (1 - c). Sensitivities: A reweighted to C's gene-class profile (location x tissue specificity x constraint) and to C's distance profile.
Run with python -P (--counts for label-free counts). Writes results/v148_benchmark_extended/analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v148_benchmark_extended/ (F72); amendments named in its code: Amendment 56, Amendment 54.
  Inputs from earlier results (paths written in this file or its imports): v122_second_method, v139_gwas_same_loci, v146_known_truth_benchmark.
  Raw inputs named in this file or its imports: Data/gnomad_v2_1_1_constraint/gnomad_constraint.tsv.gz, Data/gtex_v8_median_tpm/gene_median_tpm.gct.gz, Data/ot_25_12/target.
  Run: .venv/bin/python code/6_remedies/v148_benchmark_extended/v148_01_analysis.py  (logged runtime 12 s, logs/v148/v148_01c.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/36_v148/v148_01_analysis.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v148_benchmark_extended"; sys.path[:0] = [str(R / "code/6_remedies/v146_known_truth_benchmark"), str(R / "code/2_evidence_sharing/v122_second_method"), str(R / "code/1_core/v100_v104_corrected_pipeline")]
import v146_01_analysis as M  # noqa: E402
M.O = O; NB, SEED = 2000, 20261221; SETS = ("A1", "A2", "B", "C", "E")
LN = {"noE": "eQTL", "noS": "sQTL", "noES": "eQTL+sQTL", "noPOS": "position", "noVEP": "variant effect", "noDSENT": "distance to lead", "noDMEAN": "distance, credible-set mean", "noDTSS": "distance to TSS", "noDFOOT": "distance to gene body", "noDNEIGH": "distance relative to neighbours", "noDENS": "gene density", "noCONF": "credible-set confidence", "noVEPMAX": "variant effect maximum", "noVEPMEAN": "variant effect mean", "noEH4": "eQTL h4", "noECLPP": "eQTL CLPP", "noSH4": "sQTL h4", "noSCLPP": "sQTL CLPP"}
CS = {"Exon": ["Exon"], "Promoter": ["Promoter"], "GTEx": ["GTeX_Finemapped"], "eQTLGen": ["eQTLGen_Finemapped"], "EpiMap": ["EpiMap"], "ABC": ["ABC"], "Cicero": ["Cicero"], "both eQTL strategies": ["GTeX_Finemapped", "eQTLGen_Finemapped"], "enhancer strategies": ["EpiMap", "ABC", "Cicero"], "Exon + Promoter": ["Exon", "Promoter"]}; ENH = ["cS2G EpiMap", "cS2G ABC", "cS2G Cicero", "cS2G enhancer strategies"]
word = lambda c, a="the known-truth benchmark agrees better with little-shared labels", b="the QTL-built benchmark agrees better": a if c[0] > 0 else b if c[1] < 0 else "undecided"  # noqa: E731
pw = lambda c: "helps" if c[0] > 0 else "harms" if c[1] < 0 else "no material gain" if c[1] < 1 else "undecided"  # noqa: E731


def gene_classes(genes):
    import pyarrow.dataset as ds
    t = ds.dataset(R / "Data/ot_25_12/target").to_table(columns=["id", "subcellularLocations"]).to_pandas().set_index("id").subcellularLocations
    loc = {g: ("secreted" if any("secret" in str(x.get("location", "")).lower() or "extracellular" in str(x.get("location", "")).lower() for x in v) else "membrane" if any("membrane" in str(x.get("location", "")).lower() for x in v) else "intracellular") if isinstance(v, (list, np.ndarray)) and len(v) else "unknown" for g, v in t.reindex(list(genes)).items()}
    g = pd.read_csv(R / "Data/gtex_v8_median_tpm/gene_median_tpm.gct.gz", sep="\t", skiprows=2); g["id"] = g.Name.str.split(".").str[0]; x = np.log2(g.iloc[:, 2:-1].to_numpy(float) + 1); tau = np.where(x.max(1) > 0, (1 - x / np.maximum(x.max(1, keepdims=True), 1e-9)).sum(1) / (x.shape[1] - 1), np.nan); tau = pd.Series(tau, index=g.id).groupby(level=0).first()
    c = pd.read_csv(R / "Data/gnomad_v2_1_1_constraint/gnomad_constraint.tsv.gz", sep="\t", usecols=["gene_id", "oe_lof_upper"]); c = c.groupby("gene_id").oe_lof_upper.min()  # by-gene file: one transcript per gene
    return pd.DataFrame({"loc": pd.Series(loc), "tau": tau.reindex(list(genes)), "loeuf": c.reindex(list(genes))})


def main():
    D = M.Data(); L = D.L
    if "--counts" in sys.argv:
        z = np.load(O / "l2g.npz"); ok = D.top(z["scores"][0, 0], z["has"]) >= 0; n = {s: {"loci": int((L.S == s).sum()), "units": int(L[L.S == s].unit.nunique()), "blocks": int(L[L.S == s].block.nunique()), "L2G answers": int(ok[(L.S == s).to_numpy()].sum())} for s in SETS}; n["families"] = {"L2G": len(LN), "cS2G": len(CS), "total": len(LN) + len(CS)}; json.dump(n, open(O / "counts.json", "w"), indent=1); print(json.dumps(n, indent=1)); return
    z = np.load(O / "l2g.npz"); S, arms, has = z["scores"], list(z["arms"]), z["has"]; P = {a: [D.top(S[i, j], has) for j in range(S.shape[1])] for i, a in enumerate(arms)}; ok = np.all([p >= 0 for p in P["BASE"]], axis=0); cr = lambda a: np.mean([D.credit(p) for p in P[a]], axis=0)  # noqa: E731
    G = {f"L2G {n}": np.where(ok, cr("BASE") - cr(a), np.nan) for a, n in LN.items()}; picks, K = M.cs2g_scorer(D); full = D.credit(picks(np.ones(len(K))))
    for n, ks in CS.items():
        m = np.ones(len(K)); m[np.isin(K, ks)] = 0; G[f"cS2G {n}"] = full - D.credit(picks(m))
    gp = np.where(ok, cr("FULLP") - cr("BASE"), np.nan); fam = list(G); B = M.boot_sets(D, NB, SEED) if False else None
    rng = np.random.default_rng(SEED); BB = {}
    for s in SETS:
        k = np.nonzero(L.S.to_numpy() == s)[0]; u, b = np.unique(L.block.to_numpy()[k], return_inverse=True); BB[s] = (k, b, rng.multinomial(len(u), np.ones(len(u)) / len(u), NB).astype(np.float32))
    def mean(g, s, w=None, boot=False):  # noqa: E306
        k, b, W = BB[s]; wt = D.w[k] * (1 if w is None else w[k]); x = g[k]; m = ~np.isnan(x)
        if not m.any():
            return (np.full(NB, np.nan) if boot else np.nan)
        if boot:
            return 100 * (W @ np.bincount(b, np.where(m, x, 0) * wt, W.shape[1])) / np.maximum(W @ np.bincount(b, m * wt, W.shape[1]), 1e-12)
        return 100 * float((x[m] * wt[m]).sum() / wt[m].sum())
    e = {s: np.array([mean(G[f], s) for f in fam]) for s in SETS}; d = {s: np.column_stack([mean(G[f], s, boot=True) for f in fam]) for s in SETS}
    rho = lambda a, b: float(spearmanr(a, b, nan_policy="omit").statistic)  # noqa: E731
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    A = {"families": fam, "gains": {s: dict(zip(fam, map(float, e[s]))) for s in SETS}, "gain intervals": {s: {f: ci(d[s][:, i]) for i, f in enumerate(fam)} for s in SETS}}
    bc = {f"{a} vs C": np.array([rho(d[a][i], d["C"][i]) for i in range(NB)]) for a in ("A1", "A2", "B")}; A["rank correlation"] = {k: {"est": rho(e[k.split()[0]], e["C"]), "ci": ci(v)} for k, v in bc.items()}
    D1 = bc["A1 vs C"] - bc["B vs C"]; A["PRIMARY D"] = {"est": A["rank correlation"]["A1 vs C"]["est"] - A["rank correlation"]["B vs C"]["est"], "ci": ci(D1)}; A["PRIMARY word"] = word(A["PRIMARY D"]["ci"])
    D2 = bc["A2 vs C"] - bc["B vs C"]; A["replication A2"] = {"est": A["rank correlation"]["A2 vs C"]["est"] - A["rank correlation"]["B vs C"]["est"], "ci": ci(D2)}; A["replication A2"]["word"] = word(A["replication A2"]["ci"])
    ce = [fam.index(f) for f in fam if f.startswith("cS2G")]; A["enhancer truth (E), cS2G families"] = {fam[i]: {"est": float(e["E"][i]), "ci": ci(d["E"][:, i])} for i in ce}; A["rho(E, C) over cS2G families"] = {"est": rho(e["E"][ce], e["C"][ce]), "ci": ci([rho(d["E"][j, ce], d["C"][j, ce]) for j in range(NB)])}
    ix = [fam.index(f) for f in ENH]; comb = e["A1"].copy(); comb[ix] = e["E"][ix]; cb = d["A1"].copy(); cb[:, ix] = d["E"][:, ix]; dc = np.array([rho(cb[j], d["C"][j]) for j in range(NB)]) - bc["B vs C"]; A["combined (A1, enhancer families from E)"] = {"rho with C": rho(comb, e["C"]), "D": {"est": rho(comb, e["C"]) - A["rank correlation"]["B vs C"]["est"], "ci": ci(dc)}}; A["combined (A1, enhancer families from E)"]["word"] = word(A["combined (A1, enhancer families from E)"]["D"]["ci"])
    A["sign agreement with C"] = {s: int(np.sum(np.sign(e[s]) == np.sign(e["C"]))) for s in ("A1", "A2", "B")}
    # pQTL features
    sh = L.studyLocusId.map(pd.read_parquet(R / "results/v139_gwas_same_loci/loci.parquet").set_index("id").share); ty = L.studyLocusId.map(pd.read_parquet(R / "results/v139_gwas_same_loci/loci.parquet").set_index("id").type); pq_ = {}
    for nm, m in (("B", (L.S == "B").to_numpy()), ("C", (L.S == "C").to_numpy()), ("C metabolite (enzyme truth)", ((L.S == "C") & (ty == "metabolite")).to_numpy()), ("C mendelian", ((L.S == "C") & (ty == "mendelian")).to_numpy())):
        s0 = "B" if nm == "B" else "C"; k, b, W = BB[s0]; mm = m[k]; x = np.where(mm, gp[k], np.nan); g = np.full(len(L), np.nan); g[k] = x; est, bt = mean(g, s0), mean(g, s0, boot=True); c_ = float(sh[m].mean()) if nm != "B" else 0.0
        pq_[nm] = {"loci": int(m.sum()), "est": est, "ci": ci(bt), "word": pw(ci(bt)), "mean coincidental share": c_, "range if labels coincidental (share, 0.25)": [est / (1 - c_), est / 0.75]}
    A["pQTL features (FULLP minus BASE)"] = pq_
    # sensitivities
    gc = gene_classes(set(L.label)); lab = L.label; cell = (lab.map(gc["loc"]).fillna("unknown") + "|" + pd.qcut(lab.map(gc.tau), 3, labels=False, duplicates="drop").astype(str) + "|" + pd.qcut(lab.map(gc.loeuf), 3, labels=False, duplicates="drop").astype(str)); w = np.ones(len(L)); pC = cell[L.S == "C"].value_counts(normalize=True)
    for s in ("A1", "A2"):
        k = L.S == s; pA = cell[k].value_counts(normalize=True); w[k.to_numpy()] = (cell[k].map(pC).fillna(0) / cell[k].map(pA)).to_numpy()
    A["gene-class profile, share secreted / membrane / intracellular"] = {s: lab[L.S == s].drop_duplicates().map(gc["loc"]).value_counts(normalize=True).round(3).to_dict() for s in ("A1", "A2", "C")}
    wd = M.gwas_weights(D)
    for nm, ww in (("gene class", w), ("distance and candidates", wd)):
        ew = {s: np.array([mean(G[f], s, ww) for f in fam]) for s in ("A1", "A2")}; dw = {s: np.column_stack([mean(G[f], s, ww, True) for f in fam]) for s in ("A1",)}; dd = np.array([rho(dw["A1"][j], d["C"][j]) for j in range(NB)]) - bc["B vs C"]
        A[f"sensitivity, reweighted to GWAS {nm}"] = {"rho A1": rho(ew["A1"], e["C"]), "rho A2": rho(ew["A2"], e["C"]), "D A1": {"est": rho(ew["A1"], e["C"]) - A["rank correlation"]["B vs C"]["est"], "ci": ci(dd)}}
    json.dump(A, open(O / "analysis.json", "w"), indent=1, default=float); print(json.dumps({k: A[k] for k in ("PRIMARY D", "PRIMARY word", "rank correlation", "replication A2", "combined (A1, enhancer families from E)", "rho(E, C) over cS2G families")}, indent=1, default=float))


if __name__ == "__main__":
    main()
