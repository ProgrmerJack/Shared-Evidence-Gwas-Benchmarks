"""v121_03 — Amendment 28, drug outcome: relative success (RS, phase I to launch; Minikel 2024 definitions as in v104/v116) when the genes are named by the nearest
gene body everywhere, but only the fraction k of GWAS loci with the highest confidence counts as support. WHERE by L2G 22.09 (share of the top gene, as in Minikel) against
WHERE by geometry (v121_01 'geo' at the same lead). Same number of loci for both. Mean over k = 0.10 ... 0.90 of log RS. Loci: every placed locus of v116 where L2G, body
and TSS have a pick (238,595); sensitivity: those outside the 25.12-matched set. Run through v121_02 --drug [--counts-only]. Writes drug.json / drug_counts.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v121_where_which/ (F37, F38); amendments named in its code: Amendment 28.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v105, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/minikel2024, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target and 5 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v121_where_which/v121_03_drug.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v121/v121_03_drug.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v121_where_which"
sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests")]
NB, SEED, MARGIN, K = 2000, 20261229, 0.05, np.round(np.arange(0.1, 0.91, 0.1), 1)


def top(conf, k, tie):
    return np.lexsort((tie, -conf))[:int(round(k * len(conf)))]


def logrs(S, la, w):
    """S: pairs x columns (bool). Vectorised log relative success with pair weights."""
    ws, wn = w @ S, w.sum(); xs = (w * la) @ S; xn = (w * la).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log((xs / ws) / ((xn - xs) / (wn - ws)))


def main():
    import v116_01_rs as R
    import v121_01_build as B
    from v102_lib import boot_multiplicities
    co = "--counts-only" in sys.argv; L = pd.read_parquet(REPO / "results/v116_rs_confirm/loci.parquet")
    for c in ("mesh", "l2g", "tss_sym", "body_sym"):
        L[c] = L[c].map(R.lst)
    L = L[(L.l2g.str.len() > 0) & (L.body_sym.str.len() > 0) & (L.tss_sym.str.len() > 0)].reset_index(drop=True); G = B.genes_pc(); by = {c: g.sort_values("tss").reset_index(drop=True) for c, g in G.groupby("chrom")}; gm = {}
    for x in L.lead.unique():
        c, p = x.split("_")[:2]; g = B.geometry(by, c, int(p)); gm[x] = (g["geo"], -g["n_genes"]) if g else (0.0, -1)
    L["geo"] = [gm[x][0] for x in L.lead]; L["fewgenes"] = [gm[x][1] for x in L.lead]; pp, indic = R.load_common(); T = R.E.ti_universe(pp, indic); pairs = R.sim_lookup(); T = T[T.in_clinic].reset_index(drop=True); gene = pd.factorize(T.gene)[0]
    la = np.zeros(len(T)) if co else T.launched.to_numpy(float); T = T.drop(columns=["launched"]); tie = np.random.default_rng(SEED).random(len(L)); res = {"pairs_in_clinic": len(T), "coverage": K.tolist(), "sets": {}}
    for nm, m in (("all placed loci", np.ones(len(L), bool)), ("sens: loci outside the 25.12-matched set", ~L.matched.to_numpy())):
        X = L[m].reset_index(drop=True); t = tie[m]; cols, S = [], []
        for conf in ("share", "geo", "fewgenes"):
            for k in K:
                z = X.iloc[top(X[conf].to_numpy(float), k, t)]
                for rule in ("body_sym", "l2g") if conf != "fewgenes" else ("body_sym",):
                    cols.append((conf, float(k), rule)); S.append(R.support(T, z, rule, pairs)[0])
        for rule in ("body_sym", "l2g"):
            cols.append(("all", 1.0, rule)); S.append(R.support(T, X, rule, pairs)[0])
        S = np.column_stack(S).astype(float); ix = lambda c, r: [j for j, x in enumerate(cols) if x[0] == c and x[2] == r]  # noqa: E731
        e = {"loci": len(X), "supported_pairs": {f"{c}|{k}|{r}": int(v) for (c, k, r), v in zip(cols, S.sum(0))}, "spearman_share_geo": round(float(X.share.corr(X.geo, method="spearman")), 3)}

        def q(w):
            v = logrs(S, la, w); m_ = lambda c, r: v[ix(c, r)].mean(); a, l = v[ix("all", "body_sym")][0], v[ix("all", "l2g")][0]  # noqa: E731
            return {"gain_L2G": m_("share", "body_sym") - a, "gain_geo": m_("geo", "body_sym") - a, "gain_fewgenes": m_("fewgenes", "body_sym") - a, "D": m_("share", "body_sym") - m_("geo", "body_sym"), "which_at_L2G_loci": m_("share", "l2g") - m_("share", "body_sym"), "which_at_geo_loci": m_("geo", "l2g") - m_("geo", "body_sym"),
                    "which_everywhere": l - a, "Dmirror": m_("share", "l2g") - m_("geo", "l2g"), "log_rs_body_everywhere": a}
        if co:
            rng = np.random.default_rng(3); sim = []; jS, jG = ix("share", "body_sym"), ix("geo", "body_sym"); u = S[:, ix("all", "body_sym")[0]] > 0
            for _ in range(300):
                la = (rng.random(len(T)) < np.where(u, 0.24, 0.11)).astype(float); v = logrs(S, la, np.ones(len(T))); sim.append((v[jS].mean() - v[jG].mean(), v[jS].mean() - v[ix("all", "body_sym")][0]))
            e["forecast_half_width_D"], e["forecast_half_width_gain"] = (round(1.96 * float(x), 3) for x in np.std(sim, axis=0)); la = np.zeros(len(T))
        else:
            from v121_02_analysis import word
            pt = q(np.ones(len(T))); Bt = pd.DataFrame([q(w) for w in boot_multiplicities(gene, NB, SEED)]); e["bad_replicates"] = int(Bt.isna().any(axis=1).sum())
            e["est"] = {k: {"est": round(float(v), 4), "ci95": [round(float(np.nanpercentile(Bt[k], p)), 4) for p in (2.5, 97.5)]} for k, v in pt.items()}
            e["word"] = word(e["est"]["D"]["ci95"], e["est"]["gain_L2G"]["ci95"], MARGIN); v = logrs(S, la, np.ones(len(T))); e["rs"] = {f"{c}|{k}|{r}": round(float(np.exp(x)), 3) for (c, k, r), x in zip(cols, v)}
        res["sets"][nm] = e
    json.dump(res, open(OUT / ("drug_counts.json" if co else "drug.json"), "w"), indent=1); print(json.dumps({k: ({a: {x: y for x, y in b.items() if x not in ("supported_pairs", "rs")} for a, b in v.items()} if k == "sets" else v) for k, v in res.items()}, indent=1)); return 0
