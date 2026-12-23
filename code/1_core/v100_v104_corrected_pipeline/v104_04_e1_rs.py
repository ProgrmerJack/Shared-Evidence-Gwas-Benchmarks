"""v104_04 — E1 outcome (Amendment 8): RS_obs per gene-assignment rule on the matched OTG loci, misassignment-corrected
RS_true = 1 + (RS_obs - 1)/a_r, joint bootstrap (T-I resampling x accuracy replicates), registered consistency test
(Wald p > 0.05 and every rule inside the GLS-pooled CI), sensitivities S1-S4, implied misassigned share.
Inputs: results/v104/e1_loci.parquet (v104_02), e1_accuracy.json / e1_accuracy_reps.npz (v104_03), Data/minikel2024.
Writes results/v104/e1.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v104/ (F19, F20); amendments named in its code: Amendment 8, Amendment 5.
  Raw inputs named in this file or its imports: Data/minikel2024.
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v104_04_e1_rs.py  (logged runtime 5 s, logs/A21/v104_04.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v104_04_e1_rs.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v104_lib as E  # noqa: E402
from v104_01_e1_validate import load_common, sim_lookup  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v104"
RULES = ["r1", "r2", "r3", "r4"]
NAMES = {"r0": "OTG L2G share >= 0.5 (Minikel)", "r1": "nearest TSS", "r2": "nearest gene body", "r3": "L2G 25.12 top", "r4": "cS2G top"}
SEED_TI = 20261213


def support(T, loci, col, pairs):
    """gensup per T-I and, for supported pairs, the number of distinct loci supporting it."""
    by_gene = {}
    for genes, mesh in zip(loci[col], loci.mesh):
        for g in genes:
            by_gene.setdefault(g, []).append(set(mesh))
    gs = np.zeros(len(T), bool); k = np.zeros(len(T), int)
    for i, (g, ind) in enumerate(zip(T.gene, T.indication_mesh_id)):
        n = sum(1 for ms in by_gene.get(g, ()) if any((ind, m) in pairs or ind == m for m in ms))
        gs[i] = n > 0; k[i] = n
    return gs, k


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]


def consistency(theta, reps):
    cov = np.cov(reps.T, ddof=1)
    W, df, p = E.wald_equal(theta, cov)
    w = E.gls_weights(cov)
    pooled = float(w @ theta); pb = reps @ w
    c = ci(pb)
    inside = bool(all(c[0] <= t <= c[1] for t in theta))
    return {"wald": round(W, 3), "df": df, "p": p, "gls_weights": [round(float(x), 4) for x in w], "pooled": round(pooled, 4),
            "pooled_ci95": c, "all_inside_pooled_ci": inside,
            "verdict": "consistent" if (p > 0.05 and inside) else "simple misassignment model rejected"}


def main():
    pp, indic = load_common()
    T = E.ti_universe(pp, indic)
    pairs = sim_lookup()
    L = pd.read_parquet(OUT / "e1_loci.parquet")
    for c in ("mesh", "r0", "r1", "r2", "r3", "r4"):
        L[c] = L[c].apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    Lm = L[L.matched]
    acc = json.load(open(OUT / "e1_accuracy.json")); R = np.load(OUT / "e1_accuracy_reps.npz")
    res = {"n_ti_universe": int(len(T)), "n_ti_in_clinic": int(T.in_clinic.sum()), "otg_loci": int(len(L)), "matched_loci": int(len(Lm)),
           "rules": NAMES, "rs_obs": {}, "accuracy": {r: acc["pooled"][r] for r in RULES}}
    sup = {}
    gs0, _ = support(T, L, "r0", pairs)
    c0 = E.rs_counts(gs0, T.in_clinic, T.launched)
    res["rs_obs"]["r0_all_loci"] = {"x_yes": c0[0], "n_yes": c0[1], "x_no": c0[2], "n_no": c0[3], "rs_katz": E.katz_rs(*c0)}
    for r in ["r0"] + RULES:
        gs, k = support(T, Lm, r, pairs)
        sup[r] = (gs, k)
        c = E.rs_counts(gs, T.in_clinic, T.launched)
        res["rs_obs"][r] = {"x_yes": c[0], "n_yes": c[1], "x_no": c[2], "n_no": c[3], "rs_katz": E.katz_rs(*c),
                            "supported_pairs_in_clinic": int((gs & T.in_clinic.to_numpy()).sum())}
    # overlap of supported sets (in clinic) between rules
    ic = T.in_clinic.to_numpy()
    res["supported_overlap_jaccard"] = {f"{a}-{b}": round(float(((sup[a][0] & sup[b][0]) & ic).sum() / max(1, ((sup[a][0] | sup[b][0]) & ic).sum())), 3)
                                       for i, a in enumerate(["r0"] + RULES) for b in (["r0"] + RULES)[i + 1:]}
    # joint bootstrap
    rng = np.random.default_rng(SEED_TI)
    n = len(T); nb = len(R["pooled__r1"])
    obs_reps = {r: np.empty(nb) for r in ["r0"] + RULES}
    for b in range(nb):
        mult = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for r in obs_reps:
            obs_reps[r][b] = E.katz_rs(*E.rs_counts(sup[r][0], T.in_clinic, T.launched, mult))[0]
    for r in ["r0"] + RULES:
        res["rs_obs"][r]["bootstrap_ci95"] = ci(obs_reps[r])
    rs_obs = np.array([res["rs_obs"][r]["rs_katz"][0] for r in RULES])

    def corrected(a_full, a_reps, label, c_full=None, c_reps=None):
        theta = np.array([float(E.rs_true(rs_obs[i], a_full[i], 0 if c_full is None else c_full[i])) for i in range(4)])
        reps = np.column_stack([E.rs_true(obs_reps[r], a_reps[i], 0 if c_reps is None else c_reps[i]) for i, r in enumerate(RULES)])
        out = {"label": label, "a": {r: round(float(a_full[i]), 4) for i, r in enumerate(RULES)},
               "rs_true": {r: {"est": round(float(theta[i]), 4), "ci95": ci(reps[:, i])} for i, r in enumerate(RULES)}}
        ok = np.all(np.isfinite(reps), axis=1)
        out["consistency"] = consistency(theta, reps[ok]); out["consistency"]["n_reps_used"] = int(ok.sum())
        return out

    a_full = np.array([acc["pooled"][r]["est"] for r in RULES]); a_reps = [R[f"pooled__{r}"] for r in RULES]
    res["primary"] = corrected(a_full, a_reps, "registered: a pooled over the 5 positivity-ok UKB sources")
    res["primary"]["implied_misassigned_share"] = {r: {"est": round(1 - float(a_full[i]), 4), "ci95": ci(1 - a_reps[i])} for i, r in enumerate(RULES)}
    if res["primary"]["consistency"]["verdict"] == "consistent":
        tb = res["primary"]["consistency"]["pooled"]
        res["primary"]["secondary_implied_accuracy_r0"] = round((res["rs_obs"]["r0"]["rs_katz"][0] - 1) / (tb - 1), 4)
    # sensitivities
    sens = {}
    for s in acc["sources"]:
        sens[f"S1_{s}"] = corrected(np.array([acc["per_source"][s][r]["est"] for r in RULES]), [R[f"{s}__{r}"] for r in RULES],
                                    f"S1: a from source {s} only")
    sens["S2"] = corrected(np.array([acc["pooled_S2"][r]["est"] for r in RULES]), [R[f"pooled_S2__{r}"] for r in RULES],
                           "S2: a pooled over pqtl_coloc, burden, crispri")
    cmax = np.array([(1 - a_full[i]) * res["rs_obs"][r]["n_yes"] / res["rs_obs"][r]["n_no"] for i, r in enumerate(RULES)])
    cmax_reps = [(1 - a_reps[i]) * res["rs_obs"][r]["n_yes"] / res["rs_obs"][r]["n_no"] for i, r in enumerate(RULES)]
    sens["S3"] = corrected(a_full, a_reps, "S3: contamination bound c_max = (1-a) n_yes/n_no", cmax, cmax_reps)
    sens["S3"]["c_max"] = {r: round(float(cmax[i]), 5) for i, r in enumerate(RULES)}
    abar, abar_reps = [], []
    for i, r in enumerate(RULES):
        k = sup[r][1][sup[r][0] & ic]
        abar.append(float(np.mean(1 - (1 - a_full[i]) ** k)))
        abar_reps.append(np.array([np.mean(1 - (1 - a) ** k) for a in a_reps[i]]))
    sens["S4"] = corrected(np.array(abar), abar_reps, "S4: pair-level accuracy a-bar = mean 1 - prod(1 - a) over supporting loci")
    res["sensitivities"] = sens
    json.dump(res, open(OUT / "e1.json", "w"), indent=1, default=float)
    print(json.dumps({"rs_obs": {r: res["rs_obs"][r]["rs_katz"] for r in res["rs_obs"]}, "primary": res["primary"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
