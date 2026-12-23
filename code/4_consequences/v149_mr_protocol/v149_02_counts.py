"""v149_02 — Amendment 57: label-free counts and the decidability forecast. NO nominated gene is compared with the encoding gene or with the nearest gene here.
Nomination rules (Amendment 57): PRIMARY = eQTLGen SMR P < 0.05 / m (m = 15,693 probes a genome-wide run tests, smr_genomewide_m.json) and P_HEIDI >= 0.01 (HEIDI not run = not passed), gene among the
protein-coding candidates of the assay's signals (TSS within 500 kb of a lead). Replication = same sign of b_SMR and SMR P < 0.05 in at least one of 49 GTEx v8 tissues.
Forecast: the wrong/right status is drawn at random (shares 0.15 to 0.45); intervals from the gene-cluster bootstrap that the analysis uses. Writes results/v149_mr_protocol/counts.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v149_mr_protocol/ (F74); amendments named in its code: Amendment 57.
  Inputs: results/v149_mr_protocol/{assays,cand,smr_eqtlgen,smr_gtex}.parquet, smr_genomewide_m.json.
  Run: code/4_consequences/v149_mr_protocol/run_build.sh counts (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v149_mr_protocol"; NB = 5000; SEED = 20261857


def load():
    A = pd.read_parquet(OUT / "assays.parquet"); K = pd.read_parquet(OUT / "cand.parquet"); T = pd.read_parquet(OUT / "smr_eqtlgen.parquet"); G = pd.read_parquet(OUT / "smr_gtex.parquet")
    m = json.load(open(OUT / "smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]; T["probe"] = T.probeID.str.split(".").str[0]
    T["n_tested"] = T.groupby(["study", "assay"]).probe.transform("size"); cs = set(K.study + "|" + K.assay + "|" + K.gene); T["candidate"] = (T.study + "|" + T.assay + "|" + T.probe).isin(cs)
    G["probe"] = G.probeID.str.split(".").str[0]; return A, K, T, G, m


RULES = {  # name: (SMR threshold as a function of the row, HEIDI condition, candidates only)
    "PRIMARY: P_SMR < 0.05/m genome-wide, P_HEIDI >= 0.01, protein-coding candidate": ("bonf", "h01", True),
    "HEIDI not run counted as passed": ("bonf", "h01na", True),
    "Bonferroni over the probes tested for the assay": ("window", "h01", True),
    "loose: P_SMR < 0.05, P_HEIDI > 0.05 (as in several drug-target papers)": ("nominal", "h05", True),
    "all eQTLGen probes, not only protein-coding candidates": ("bonf", "h01", False),
}


def nominate(T, m, rule):
    s, h, cand = RULES[rule]; p = T.p_SMR; hp = T.p_HEIDI
    ok = (p < 0.05 / m) if s == "bonf" else (p < 0.05 / T.n_tested) if s == "window" else (p < 0.05)
    ok &= (hp >= 0.01) if h == "h01" else (hp.isna() | (hp >= 0.01)) if h == "h01na" else (hp > 0.05)
    if cand:
        ok &= T.candidate
    return T[ok.fillna(False)].copy()


def replicated(N, G, strict=False, tissue=None):
    """Same sign of b_SMR and P_SMR < 0.05 (strict: < 0.05/49) in at least one GTEx tissue (or the named tissue)."""
    g = G if tissue is None else G[G.tissue == tissue]; g = g[g.p_SMR < (0.05 / 49 if strict else 0.05)][["study", "assay", "probe", "b_SMR"]].rename(columns={"b_SMR": "b_gtex"})
    x = N[["study", "assay", "probe", "b_SMR"]].reset_index().merge(g, on=["study", "assay", "probe"]); x = x[np.sign(x.b_SMR) == np.sign(x.b_gtex)]; return N.index.isin(set(x["index"]))


class Boot:
    """Gene-cluster bootstrap: clusters = blocks of leads closer than 1 Mb, joined when they share an encoding gene; every encoding gene has total weight 1 within a set of rows."""
    def __init__(self, clusters):
        self.u = np.unique(clusters); k = len(self.u); self.W = np.random.default_rng(SEED).multinomial(k, np.full(k, 1 / k), size=NB).astype(np.float32)

    def share(self, gene, cluster, y):
        gene = np.asarray(gene); y = np.asarray(y, float); w = 1 / pd.Series(gene).map(pd.Series(gene).value_counts()).to_numpy(float); i = np.searchsorted(self.u, np.asarray(cluster))
        t = np.bincount(i, w * y, len(self.u)); n = np.bincount(i, w, len(self.u))
        with np.errstate(all="ignore"):
            return np.r_[100 * t.sum() / n.sum(), 100 * (self.W @ t) / (self.W @ n)]


def ci(v):
    x = np.asarray(v[1:], float); x = x[np.isfinite(x)]; return {"est": float(v[0]), "ci95": [float(a) for a in np.percentile(x, [2.5, 97.5])]}


def main():
    A, K, T, G, m = load(); cl = A.set_index(["study", "assay"]).cluster; B = Boot(A.cluster.unique()); C = {"m_genomewide": m, "assays_with_outcome_data": int((A.ma_snps > 0).sum()), "assays_tested": int(T.groupby(["study", "assay"]).ngroups), "probes_tested_per_assay_median": float(T.groupby(["study", "assay"]).size().median())}
    rng = np.random.default_rng(7); fc = {}
    for rule in RULES:
        N = nominate(T, m, rule); N["cluster"] = [cl[(s, a)] for s, a in zip(N.study, N.assay)]; N["egene"] = [A.set_index(["study", "assay"]).gene[(s, a)] for s, a in zip(N.study, N.assay)]
        loose = RULES[rule][0] == "nominal"; r = np.zeros(len(N), bool) if loose else replicated(N, G); rs = np.zeros(len(N), bool) if loose else replicated(N, G, strict=True); asy = N.groupby(["study", "assay"]).size()  # GTEx not run for the loose rule
        C[rule] = {"nominated_pairs": len(N), "assays_with_a_nomination": int(len(asy)), "encoding_genes_with_a_nomination": int(N.egene.nunique()), "clusters": int(N.cluster.nunique()), "by_study_pairs": N.study.value_counts().to_dict(),
                   "pairs_per_assay_mean": round(float(asy.mean()), 2) if len(asy) else None, "replicated_pairs": int(r.sum()), "replicated_pairs_strict": int(rs.sum()), "encoding_genes_with_a_replicated_nomination": int(N.egene[r].nunique())}
        if rule.startswith("PRIMARY") and len(N):
            hw = {}
            for p in (0.15, 0.30, 0.45):
                y = rng.random(len(N)) < p; v = ci(B.share(N.egene, N.cluster, y)); hw[f"P1 at {p:.2f}"] = round((v["ci95"][1] - v["ci95"][0]) / 2, 2)
                yn = rng.random(int(len(asy))) < 0.25; Aa = asy.reset_index(); g_a = [A.set_index(["study", "assay"]).gene[(s, a)] for s, a in zip(Aa.study, Aa.assay)]; c_a = [cl[(s, a)] for s, a in zip(Aa.study, Aa.assay)]
                wn = B.share(N.egene, N.cluster, y); wr = B.share(N.egene[r], N.cluster[r], y[r]) if r.any() else np.full(NB + 1, np.nan); wq = B.share(g_a, c_a, yn)
                d2 = ci(0.5 * wn - wr + 0.5 * wq); hw[f"P2 D at {p:.2f}, nearest 0.25"] = round((d2["ci95"][1] - d2["ci95"][0]) / 2, 2); r_ = ci(wn - wr); hw[f"replication drop at {p:.2f}"] = round((r_["ci95"][1] - r_["ci95"][0]) / 2, 2)
            fc = hw
    C["forecast_half_widths_random_status"] = fc
    if fc:
        h = fc["P1 at 0.15"]; C["decidability"] = {"P1: ratio 15 / half-width at 0.15": round(15 / h, 2), "P1: ratio 15 / half-width at 0.45": round(15 / fc["P1 at 0.45"], 2),
                                                   "P2: stored gap coloc vs nearest (F61 strongest 25.5 vs 23.6; all signals 37.9 vs 35.2) gives half-gap about 1 to 1.4 points; ratio half-gap / half-width of D": [round(1.0 / fc["P2 D at 0.30, nearest 0.25"], 2), round(1.4 / fc["P2 D at 0.30, nearest 0.25"], 2)]}
    json.dump(C, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(C, indent=1))


if __name__ == "__main__":
    main()
