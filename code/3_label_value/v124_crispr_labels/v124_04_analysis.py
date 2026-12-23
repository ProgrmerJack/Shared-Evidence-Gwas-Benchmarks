"""v124_04 - Amendment 31 analysis. (a) gain of L2G 25.12 from its QTL features; (b) released L2G 25.12 minus nearest gene body, on regulatory labels from CRISPRi screens outside the K562 set.
Primary estimate: every gene cluster counts once. Intervals: 4,000 replicates, gene clusters (and seeds for (a)) resampled together. Refuses to run unless the label files have the registered hashes.
--self-test: the decision words on constructed cases, no data. Writes results/v124_crispr_labels/analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v124_crispr_labels/ (F40); amendments named in its code: Amendment 31, Amendment 32.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v124_crispr_labels/v124_04_analysis.py  (log logs/v124_analysis.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/21_v124/v124_04_analysis.py
End of reproduction notes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v124_lib as X  # noqa: E402

PK, MARGIN, HASH = ["nearest1", "nearest_body"], 2.0, X.REPO / "audit/2026-12-11/LABEL_HASHES_CRISPR_PANEL.txt"


def word_a(c):
    return "QTL features add" if c[0] > 0 else "QTL features lower accuracy" if c[1] < 0 else "no material gain" if c[1] < MARGIN else "undecided"


def word_b(c):
    return "L2G better" if c[0] > 0 else "nearest gene body better" if c[1] < 0 else "no material gain" if c[1] < MARGIN else "undecided"


def self_test():
    g = np.random.default_rng(1); cl = np.repeat(np.arange(130), 4); out = {}
    for n, p in {"no effect, no change": (0, 0), "no effect, many changes": (.05, .05), "true gain 8": (.09, .01), "true loss 8": (.01, .09), "true gain 1": (.02, .01)}.items():
        u = g.random((len(cl), 1)); d = ((u < p[0]).astype(float) - (u > 1 - p[1]).astype(float))[:, :, None] * np.ones((1, 1, 2)); e = X.boot(d, cl, 1000)[0][0]; out[n] = (round(e["est"], 1), [round(q, 1) for q in e["ci95"]], word_a(e["ci95"]), word_b(e["ci95"]))
    print(json.dumps(out, indent=1)); return out


def arms(R, P):
    """rows x arms x seeds. a-arms: FULL minus each reduced model; b-arms: released L2G and refit against nearest gene body and TSS."""
    Y = X.model_credit(R, P); c = {k: X.credit(R, v)[:, None] * np.ones((1, Y.shape[2])) for k, v in (("L2G", "l2g_top"), ("body", "nearest_body"), ("TSS", "nearest1"))}
    d = {f"FULL-{m}": Y[:, 0] - Y[:, j] for j, m in enumerate(X.MODELS) if j}; d.update({"L2G-body": c["L2G"] - c["body"], "L2G-TSS": c["L2G"] - c["TSS"], "body-TSS": c["body"] - c["TSS"], "refit-body": Y[:, 0] - c["body"], "refit_NOQTL-body": Y[:, 1] - c["body"]})
    return d, {**{m: Y[:, j] for j, m in enumerate(X.MODELS)}, **c}


def run(R, P):
    cl = X.clusters(R, PK); d, acc = arms(R, P); e, r = X.boot(np.stack(list(d.values()), 1), cl); n = pd.Series(cl).map(pd.Series(cl).value_counts()).to_numpy(); w = 1 / n / len(set(cl))
    o = {**X.size(R, cl), "accuracy_equal_clusters_pct": {k: round(100 * float((v.mean(1) * w).sum()), 2) for k, v in acc.items()}, "accuracy_rows_pct": {k: round(100 * float(v.mean()), 2) for k, v in acc.items()}}
    for i, k in enumerate(d):
        f = word_a if k.startswith("FULL") else word_b; o[k] = {**e[i], "word": f(e[i]["ci95"]), "row_weighted": {**r[i], "word": f(r[i]["ci95"])}, "share_rows_with_changed_credit_pct": round(100 * float((np.abs(d[k]) > 1e-12).mean()), 2)}
    return o


def sets():
    from v107_01_matched import contam_set
    from v101_01_coverage import coding_variant_genes
    from v112_01_build import read_sets
    from v112_03_analysis import gold
    K = X.loci(); L = pd.read_parquet(X.OUT / "links.parquet"); L = L[L.coding]; pr = ~L.dataset.isin(X.OUT_OF_PRIMARY); ex = contam_set() | gold()[0]
    P = X.new_rows(K, L[pr & ~L.promoter]); z = pd.read_parquet(X.OUT / "labels.parquet")
    if not (P[["studyLocusId", "efo", "gene"]].to_numpy() == z[["studyLocusId", "efo", "gene"]].to_numpy()).all():
        raise RuntimeError("panel differs from the hashed labels")
    P["known"] = P.gene.isin(ex); M = pd.read_parquet(X.OUT / "map.parquet").merge(L[pr & ~L.promoter][["chrom", "start", "end", "gene"]].drop_duplicates(), on=["chrom", "start", "end"]).drop_duplicates(["studyLocusId", "gene", "variantId"])
    pip = M.groupby(["studyLocusId", "gene"]).pip.sum(); P["pip"] = [pip[(s, g)] for s, g in zip(P.studyLocusId, P.gene)]
    v = read_sets(set(P.studyLocusId)); cod = coding_variant_genes(set(v.variantId)); P["noncoding"] = ~P.studyLocusId.isin(set(v.studyLocusId[v.variantId.isin(cod)])); P["old"] = False
    O = K[(K.call_crispri.str.len() == 1) & (K.l2g_top.str.len() > 0)].copy(); O["gene"] = O.call_crispri.str[0]; O["known"] = O.gene.isin(ex); O = O.reset_index(drop=True)
    bg = {g for v_ in K.call_burden for g in v_} | {g for v_ in K.call_crispri for g in v_}; one = lambda t: P[P.screens.map(lambda s: t in s)]  # noqa: E731
    W = X.new_rows(K, L[pr]); W["known"] = W.gene.isin(ex); A = X.new_rows(K, L[~L.promoter]); A["known"] = A.gene.isin(ex); C = pd.concat([P, O], ignore_index=True)
    s = {"PRIMARY": P, "genes not known to L2G": P[~P.known], "trait fits the cell type": P[P.relevant], "no coding variant in the credible set": P[P.noncoding], "element holds >= 10% of the credible-set probability": P[P.pip >= .1],
         "elements at promoters included": W, "all screens": A, "without the colorectal screen": P[~P.screens.map(lambda x: x == ["CRC_HT29"])], "gene not named by burden or K562 anywhere": P[~P.gene.isin(bg)], "UKB and FinnGen loci": P[P.universe != "other"], "other cohorts": P[P.universe == "other"],
         "K562 labels (known before)": O, "new screens + K562": C, "new screens + K562, genes not known to L2G": C[~C.known], "elements at promoters included, genes not known to L2G": W[~W.known], "all screens, genes not known to L2G": A[~A.known],
         "no coding variant, genes not known to L2G": P[P.noncoding & ~P.known], "trait fits, genes not known to L2G": P[P.relevant & ~P.known], "probability >= 10%, genes not known to L2G": P[(P.pip >= .1) & ~P.known]}
    s.update({f"screen {t}": one(t) for t in ("CRC_HT29", "BREAST", "ASTRO_NHA", "CAD_SMC_TAP", "BMD_hFOB", "TCELL_emVar", "HFF1_stiffness")}); return s


def main():
    for l in open(HASH):
        h, f = l.split()[:2]
        if hashlib.sha256((X.REPO / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"HOLD: {f} differs from its registered hash")
    P = pd.read_parquet(X.OUT / "picks.parquet"); S = sets(); res = {"margin_pp": MARGIN, "seeds": X.SEEDS, "sets": {}}
    for k, R in S.items():
        R = R.reset_index(drop=True)
        if len(R):
            res["sets"][k] = run(R, P); print(k, res["sets"][k]["rows"], flush=True)
    p, b = res["sets"]["PRIMARY"], res["sets"]["genes not known to L2G"]
    res["decision"] = {"a_QTL_gain": {**p["FULL-NOQTL"], "set": "PRIMARY"}, "b_L2G_minus_body": {**b["L2G-body"], "set": "genes not known to L2G"}}
    json.dump(res, open(X.OUT / "analysis.json", "w"), indent=1); print(json.dumps(res["decision"], indent=1))


if __name__ == "__main__":
    self_test() if "--self-test" in sys.argv else main()
