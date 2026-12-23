"""v105_03 — P2 accuracy-utility test (Amendment 9). At OTG loci where the L2G pick (Minikel: OTG L2G share >= 0.5) and
the nearest-TSS pick share no gene, compare phase I -> launch success of T-I pairs supported ONLY by the L2G pick (L_only:
L2G pick at >= 1 discordant locus, no nearest-TSS support at any placed locus) with pairs supported ONLY by the nearest
pick (N_only: nearest pick at >= 1 discordant locus, no L2G support at any OTG locus). Minikel's T-I universe, similarity
>= 0.8 and success definition. D_obs = P(L_only) - P(N_only), 95% CI by T-I bootstrap (2,000, seed 20261214).
Prediction under the misassignment model: D_pred = (a_L|disc - a_N|disc) * Delta, Delta = (P_C - P_U) / a_conc, with
P_C = success of pairs supported only through concordant loci, P_U = success of unsupported pairs, accuracies from
v105_01 (registered pool: non-circular sources coding_ind, burden, crispri). Decision words fixed in Amendment 9.
Secondary pairs: L2G vs nearest gene body, L2G vs cS2G (lead variant). --counts-only prints group sizes without reading
any launch outcome. Writes results/v105/p2.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v105/ (F21); amendments named in its code: Amendment 9, Amendment 8.
  Inputs from earlier results (paths written in this file or its imports): v104.
  Raw inputs named in this file or its imports: Data/minikel2024.
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v105_03_p2.py  (logged runtime 8 s, logs/A21/v105_03.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v105_03_p2.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
import v104_lib as E  # noqa: E402
from v104_01_e1_validate import load_common, sim_lookup  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v105"
N_BOOT, SEED = 2000, 20261214
PAIRS = {"L2G_vs_TSS": ("tss", "tss_sym"), "L2G_vs_body": ("body", "body_sym"), "L2G_vs_cS2G": ("cs2g", "cs2g_sym")}
POOLS = {"NC": "registered: coding_ind, burden, crispri", "all5": "sensitivity: 5 positivity-ok sources", "S2": "sensitivity: pqtl_coloc, burden, crispri"}


def support(T, genes_col, mesh_col, pairs):
    by_gene = {}
    for genes, mesh in zip(genes_col, mesh_col):
        for g in genes:
            by_gene.setdefault(g, []).append(mesh)
    out = np.zeros(len(T), bool)
    for i, (g, ind) in enumerate(zip(T.gene, T.indication_mesh_id)):
        out[i] = any((ind, m) in pairs or ind == m for ms in by_gene.get(g, ()) for m in ms)
    return out


def groups(T, L, pairs, key):
    ens_col, sym_col = PAIRS[key]
    P = L[L.placed]
    has = (P.r0_id.str.len() > 0) & (P[ens_col].str.len() > 0)
    inter = np.array([len(set(a) & set(b)) > 0 for a, b in zip(P.r0_id, P[ens_col])])
    D, C = P[has & ~inter], P[has & inter]
    sL_disc = support(T, D.r0, D.mesh, pairs)
    sN_disc = support(T, D[sym_col], D.mesh, pairs)
    sN_all = support(T, P[sym_col], P.mesh, pairs)
    sL_all = support(T, L.r0, L.mesh, pairs)  # L2G support from every OTG locus, placed or not
    sC = support(T, C.r0, C.mesh, pairs)
    conc_gid = set(C.gid)
    nonC_all = L[~L.gid.isin(conc_gid)]
    nonC_placed = P[~P.gid.isin(conc_gid)]
    sL_nonconc = support(T, nonC_all.r0, nonC_all.mesh, pairs)       # L2G support at any non-concordant locus (incl. unplaced)
    sN_nonconc = support(T, nonC_placed[sym_col], nonC_placed.mesh, pairs)  # other-rule support at any non-concordant placed locus
    g = {"L_only": sL_disc & ~sN_all, "N_only": sN_disc & ~sL_all, "C_only": sC & ~sL_nonconc & ~sN_nonconc,
         "U": ~sL_all & ~sN_all}
    return g, {"disc_loci": int(len(D)), "conc_loci": int(len(C))}


def rate(gmask, T, mult=None):
    ic = T.in_clinic.to_numpy(); la = T.launched.to_numpy()
    w = np.ones(len(T)) if mult is None else mult
    n = float(w[gmask & ic].sum())
    return (float(w[gmask & ic & la].sum()) / n if n else np.nan), n


def main(counts_only=False):
    pp, indic = load_common()
    T = E.ti_universe(pp, indic)
    pairs = sim_lookup()
    L = pd.read_parquet(OUT / "p2_loci.parquet")
    for c in ("mesh", "r0", "r0_id", "tss", "body", "cs2g", "tss_sym", "body_sym", "cs2g_sym"):
        L[c] = L[c].apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    ic = T.in_clinic.to_numpy()
    G = {}
    res = {"n_ti_in_clinic": int(ic.sum()), "placed_loci": int(L.placed.sum()), "otg_loci": int(len(L)), "pairs": {}}
    for k in PAIRS:
        G[k], info = groups(T, L, pairs, k)
        res["pairs"][k] = {**info, "n_in_clinic": {g: int((m & ic).sum()) for g, m in G[k].items()}}
    if counts_only:
        print(json.dumps(res, indent=1)); return
    acc = json.load(open(OUT / "p2_accuracy.json")); R = np.load(OUT / "p2_accuracy_reps.npz")
    rng = np.random.default_rng(SEED); n = len(T)
    mults = [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(N_BOOT)]
    for k in PAIRS:
        g = G[k]; r = res["pairs"][k]
        pt = {x: rate(m, T)[0] for x, m in g.items()}
        bs = {x: np.array([rate(m, T, mu)[0] for mu in mults]) for x, m in g.items()}
        r["success"] = {x: {"p": round(pt[x], 4), "ci95": [round(float(np.nanpercentile(bs[x], 2.5)), 4), round(float(np.nanpercentile(bs[x], 97.5)), 4)],
                            "x_launched": int((g[x] & ic & T.launched.to_numpy()).sum())} for x in g}
        dobs = pt["L_only"] - pt["N_only"]; dbs = bs["L_only"] - bs["N_only"]
        ci = [float(np.nanpercentile(dbs, 2.5)), float(np.nanpercentile(dbs, 97.5))]
        r["D_obs"] = {"est": round(dobs, 4), "ci95": [round(c, 4) for c in ci]}
        r["RS_vs_U"] = {x: round(pt[x] / pt["U"], 3) for x in ("L_only", "N_only", "C_only")}
        r["prediction"] = {}
        for pool in POOLS:
            suf = "" if pool == "all5" else f"__{pool}"
            aL = acc[k]["disc" if pool == "all5" else f"disc_{pool}"]["acc_l2g_top"]
            aN = list(v for kk, v in acc[k]["disc" if pool == "all5" else f"disc_{pool}"].items() if kk.startswith("acc_") and kk != "acc_l2g_top")[0]
            aC = acc[k]["conc" if pool == "all5" else f"conc_{pool}"]["acc_l2g_top"]
            delta = (pt["C_only"] - pt["U"]) / aC
            dpred = (aL - aN) * delta
            raL, raN, raC = R[f"{k}__disc__a{suf}"], R[f"{k}__disc__b{suf}"], R[f"{k}__conc__a{suf}"]
            m = len(raL)
            dp_b = (raL - raN) * (bs["C_only"][:m] - bs["U"][:m]) / raC
            diff_b = dbs[:m] - dp_b
            hw = (ci[1] - ci[0]) / 2
            inside = ci[0] <= dpred <= ci[1]
            excl0 = ci[0] > 0 or ci[1] < 0
            # 'includes 0 or the opposite sign' relative to the sign of the prediction
            zero_or_opposite = (ci[0] <= 0) if dpred > 0 else (ci[1] >= 0)
            if (not inside) and zero_or_opposite:
                verdict = "paradox confirmed"
            elif inside and excl0:
                verdict = "misassignment model supported"
            else:
                verdict = "undetermined"
            r["prediction"][pool] = {"label": POOLS[pool], "a_L_disc": aL, "a_other_disc": aN, "a_conc": aC, "Delta": round(delta, 4),
                                     "D_pred": round(dpred, 4), "D_pred_ci95": [round(float(np.nanpercentile(dp_b, q)), 4) for q in (2.5, 97.5)],
                                     "D_obs_minus_D_pred_ci95": [round(float(np.nanpercentile(diff_b, q)), 4) for q in (2.5, 97.5)],
                                     "decidability_ratio_observed_hw": round(dpred / hw, 3) if hw > 0 else None, "verdict": verdict}
    res["verdict_primary"] = res["pairs"]["L2G_vs_TSS"]["prediction"]["NC"]["verdict"]
    json.dump(res, open(OUT / "p2.json", "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(counts_only="--counts-only" in sys.argv)
