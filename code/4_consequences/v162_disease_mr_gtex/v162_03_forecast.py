"""v162_03 — the fixed design of the test, its label-free counts and the forecast of its precision, written before any pick is compared with a label. Also holds the loaders that v162_04 imports.

Question: with GTEx v8 (49 tissues) as exposure instead of eQTLGen blood, is the one best gene of the Mendelian-randomisation protocol of drug-target papers (SMR, Bonferroni, HEIDI) wrong more often
than the nearest gene at disease and trait GWAS loci whose gene is known without QTL evidence, (a) at all such loci with a nomination, (b) at those where the labelled gene itself was tested?
Fixed before any label was read:
  Loci: the loci of v153's runs (loci.parquet, (study, chromosome) in runs.parquet). Nearest gene and resampling clusters as stored by v153_00.
  PRIMARY label (pooled clean labels): label_primary (metabolite or Mendelian, coincidental share <= v129's tau 0.25), else label_burden (same filter); loci where both exist and name different genes
    are dropped. Coincidental share of a pooled label = that of the label it comes from.
  Nomination: P_SMR < 0.05/m with m = all gene-tissue probes genome-wide with a cis SNP at P < 5e-8 in the LD reference (v162_01), P_HEIDI >= 0.01 (HEIDI not computed = not passed), gene among the
    locus's protein-coding candidates. Best gene of a locus = smallest P_SMR over genes and tissues (ties: gene id, as v153).
  Tested = the labelled gene has an SMR result in at least one tissue at the locus.
  PRIMARY contrasts: share of loci where the best gene is not the labelled gene minus the same share for the nearest gene, (a) and (b); each labelled gene weight 1; v149 Boot (5,000 draws of
    clusters); words of v153_04: 'wrong more often than the nearest gene' if the 95% interval is above 0, 'wrong less often' if below, else 'not distinguishable'.
  SECONDARY: union of eQTLGen (v153, its m = 15,693) and GTEx nominations, best gene = smallest P_SMR over both, tested = tested in either; m per tissue instead of over all tissues; metabolite and
    Mendelian, metabolite, Mendelian and burden labels alone (clean); pooled labels with coincidental share <= 0.10; HEIDI not computed counted as passed; the eQTLGen protocol at the pooled labels
    (POST HOC: these outcomes had been seen before this stage); the GTEx protocol at the plasma-protein assays of v149 (encoding gene as truth, contrast of F77).
  No threshold is changed after the outcomes are seen. The test is run whatever the forecast says.
Forecast: half-width of v153's one-pick intervals (metabolite and Mendelian labels; all loci and loci where the labelled gene was tested) times sqrt(v153 labelled genes / labelled genes here). Only counts
of labelled loci and genes are made here; no pick is compared with a label. Writes results/v162_disease_mr_gtex/forecast.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v162_disease_mr_gtex/.
  Inputs: results/v153_disease_mr/{loci,runs,smr_eqtlgen,smr_gtex}.parquet, analysis.json; results/v149_mr_protocol/{assays.parquet, smr_genomewide_m.json};
  results/v162_disease_mr_gtex/{m.json, smr_gtex_disease.parquet, smr_gtex_protein.parquet}; load of v153_04.
  Run: code/4_consequences/v162_disease_mr_gtex/run_build.sh forecast (memory cap 5 GB, swap 1 GB).
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v162_disease_mr_gtex"; V149_RES = REPO / "results/v149_mr_protocol"
sys.path[:0] = [str(REPO / "code/4_consequences/v153_disease_mr"), str(REPO / "code/4_consequences/v149_mr_protocol")]
KEEP = ["id", "probe", "tissue", "topSNP", "p_SMR", "p_HEIDI", "nsnp_HEIDI", "b_SMR"]


def load():
    """L: loci with the pooled label; E, G: SMR rows at candidate genes per locus for eQTLGen (v153) and GTEx; m of each, and m per tissue."""
    from v153_04_analysis import load as load153
    L, E, _, me = load153(); L = L[L.run].reset_index(drop=True); M = json.load(open(OUT / "m.json"))
    T = pd.read_parquet(OUT / "smr_gtex_disease.parquet").rename(columns={"probeID": "probe"}); x = L[["id", "studyId", "chromosome", "cand"]].explode("cand").rename(columns={"cand": "probe"}).dropna()
    G = x.merge(T, on=["studyId", "chromosome", "probe"])[KEEP]; E = E.assign(tissue="eQTLGen blood")[KEEP]
    both = L.label_primary.notna() & L.label_burden.notna() & (L.label_primary != L.label_burden); L["label_pooled"] = L.label_primary.where(L.label_primary.notna(), L.label_burden).where(~both)
    L["chance_pooled"] = L.chance_primary.where(L.label_primary.notna(), L.chance_burden).where(~both); L.attrs["dropped"] = int(both.sum())
    return L, E, G, {"eqtlgen": me, "gtex": M["m: of which with such a SNP in the LD reference"], "per_tissue": M["m_per_tissue"]}


def nominate(S, thr, heidi_missing_passes=False):
    """thr: a number, or one threshold per row."""
    h = (S.p_HEIDI >= 0.01) | (S.p_HEIDI.isna() if heidi_missing_passes else False); return S[(S.p_SMR < thr) & h].reset_index(drop=True)


def protein():
    A = pd.read_parquet(V149_RES / "assays.parquet"); T = pd.read_parquet(OUT / "smr_gtex_protein.parquet").rename(columns={"probeID": "probe"}); return A, T


def heidi_share(S, thr):
    p = S[S.p_SMR < thr]; n = p.p_HEIDI.isna(); o = {"rows": len(S), "share of rows without HEIDI": round(float(S.p_HEIDI.isna().mean()), 4), "rows with P_SMR below the threshold": len(p), "of these, share without HEIDI": round(float(n.mean()), 4),
                                                     "of these, share with P_HEIDI < 0.01": round(float((p.p_HEIDI < 0.01).mean()), 4), "of these, share nominated": round(float((p.p_HEIDI >= 0.01).mean()), 4),
                                                     "median SNPs used by HEIDI": float(S.nsnp_HEIDI.median())}
    return o


def counts(L, S, N, lab):
    q = L[L[lab].notna()]; s = S[S.id.isin(set(q.id))]; a = q[q.id.isin(set(N.id))]; y = s[["id", "probe"]].drop_duplicates().merge(q[["id", lab]], on="id"); tested = set(y.id[y.probe == y[lab]]); b = a[a.id.isin(tested)]
    return {"labelled loci run": len(q), "labelled genes": int(q[lab].nunique()), "loci with a tested candidate": int(s.id.nunique()), "loci whose labelled gene was tested": len(tested),
            "(a) loci with a nomination": len(a), "(a) labelled genes": int(a[lab].nunique()), "(a) clusters": int(a.cluster.nunique()), "(b) loci": len(b), "(b) labelled genes": int(b[lab].nunique()), "(b) clusters": int(b.cluster.nunique())}


def main():
    L, E, G, m = load(); thr = 0.05 / m["gtex"]; N = nominate(G, thr); C = counts(L, G, N, "label_pooled"); P = json.load(open(REPO / "results/v153_disease_mr/analysis.json"))["PRIMARY: metabolite and Mendelian labels"]; F = {}
    for k, nm, g in (("(a) all loci with a nomination", "ONE PICK", C["(a) labelled genes"]), ("(b) loci whose labelled gene was tested", "ONE PICK at loci where the labelled gene was tested", C["(b) labelled genes"])):
        lo, hi = P[nm]["difference pick - nearest"]["ci95"]; h0 = (hi - lo) / 2; hw = h0 * np.sqrt(P[nm]["labelled_genes"] / max(g, 1))
        F[k] = {"v153 half-width": round(h0, 2), "v153 labelled genes": P[nm]["labelled_genes"], "labelled genes here": g, "expected half-width": round(float(hw), 2), "ratio for a 10-point effect": round(float(10 / hw), 2), "ratio for a 20-point effect": round(float(20 / hw), 2)}
    A, T = protein(); NP = nominate(T, thr)
    o = {"written": "before any pick was compared with a label; the test is run whatever this forecast says", "m_gtex_all_tissues": m["gtex"], "P_SMR threshold": thr, "loci run": len(L), "loci dropped from the pooled set (clean labels disagree)": L.attrs["dropped"],
         "loci with a tested candidate, any label": int(G.id.nunique()), "loci with a nomination, any label": int(N.id.nunique()), "same, eQTLGen protocol": int(nominate(E, 0.05 / m["eqtlgen"]).id.nunique()), "HEIDI in GTEx lite, disease loci": heidi_share(G, thr),
         "HEIDI in eQTLGen (v153), same loci": heidi_share(E, 0.05 / m["eqtlgen"]), "pooled clean labels": C, "forecast, half-widths of pick minus nearest gene (points)": F,
         "protein assays (v149)": {"assays with a tested candidate": int(T.groupby(["study", "assay"]).ngroups), "assays with a nomination": int(NP.groupby(["study", "assay"]).ngroups), "HEIDI": heidi_share(T, thr)}}
    json.dump(o, open(OUT / "forecast.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
