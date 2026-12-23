"""v104_01 — E1 validation gate (Amendment 8): reproduce Minikel 2024 Table S5 'All OTG' (127/484 vs 1392/12538,
RS 2.3635) (a) from merge2.tsv.gz with a port of pipeline_best(associations='OTG') + advancement_rr, and (b) from
assoc.tsv.gz + sim.tsv.gz + pp.tsv, the route used for re-mapping. Writes results/v104/e1_validation.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v104/ (F19, F20); amendments named in its code: Amendment 8, Amendment 5.
  Raw inputs named in this file or its imports: Data/minikel2024.
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v104_01_e1_validate.py  (logged runtime 6 s, logs/v100/v104_01_e1_validate.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v104_01_e1_validate.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v104_lib as E  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
MK = REPO / "Data/minikel2024"
OUT = REPO / "results/v104"
TARGET = {"x_yes": 127, "n_yes": 484, "x_no": 1392, "n_no": 12538}


def load_common():
    pp = pd.read_csv(MK / "data/pp.tsv", sep="\t", low_memory=False)
    indic = pd.read_csv(MK / "data/indic.tsv", sep="\t", low_memory=False)
    return pp, indic


def route_merge2(indic):
    """Port of pipeline_best(merge2, phase='combined', basis='ti', associations=c('OTG')) for the OTG case."""
    m = pd.read_csv(MK / "data/merge2.tsv.gz", sep="\t", low_memory=False,
                    usecols=["ti_uid", "gene", "indication_mesh_id", "ccat", "assoc_source", "l2g_share", "assoc_year", "comb_norm",
                             "succ_1_2", "succ_2_3", "succ_3_a"])
    m = m[m.ccat != "Other"]
    m = m[m.gene.notna() & (m.gene != "") & m.indication_mesh_id.notna() & (m.indication_mesh_id != "")]
    ok_ind = set(indic.loc[indic.genetic_insight.fillna("none") != "none", "indication_mesh_id"])
    m = m[m.indication_mesh_id.isin(ok_ind)]
    m = m[m.assoc_source.isna() | (m.assoc_source == "OTG")]  # associations = c('OTG'): null rows + OTG rows
    otg = m.assoc_source == "OTG"
    m = m[~otg | (m.l2g_share.notna() & (m.l2g_share >= E.MIN_SHARE) & (m.l2g_share <= 1))]
    yrs = m.assoc_year.dropna()
    if len(yrs) and (E.YEARS[0] > yrs.min() or E.YEARS[1] < yrs.max()):
        otg = m.assoc_source == "OTG"
        m = m[~otg | ((m.assoc_year >= E.YEARS[0]) & (m.assoc_year <= E.YEARS[1]))]
    g = m.groupby("ti_uid")
    best = g.comb_norm.max()
    first = g[["succ_1_2", "succ_2_3", "succ_3_a"]].first()
    k = first.apply(lambda c: c.map({True: True, False: False, "TRUE": True, "FALSE": False}))
    t = pd.DataFrame({"gensup": (best >= E.SIM_THRESHOLD).to_numpy(), "in_clinic": k.notna().any(axis=1).to_numpy(),
                      "launched": (k.succ_3_a == True).to_numpy()}, index=best.index)  # noqa: E712
    return t


def otg_assoc():
    a = pd.read_csv(MK / "data/assoc.tsv.gz", sep="\t", low_memory=False)
    a = a[a.source == "OTG"].copy()
    a = a[a.year.between(*E.YEARS) | a.year.isna()]
    return a


def sim_lookup():
    s = pd.read_csv(MK / "data/sim.tsv.gz", sep="\t")
    s = s[s.comb_norm >= E.SIM_THRESHOLD]
    pairs = set(zip(s.meshcode_a, s.meshcode_b)) | set(zip(s.meshcode_b, s.meshcode_a))
    return pairs


def support_from_assoc(T, gene_mesh, pairs, identical_is_similar=True):
    """gensup per T-I: exists (gene, mesh) in gene_mesh with sim(indication, mesh) >= 0.8."""
    by_gene = {}
    for g, mesh in gene_mesh:
        by_gene.setdefault(g, set()).add(mesh)
    out = np.zeros(len(T), bool)
    for i, (g, ind) in enumerate(zip(T.gene, T.indication_mesh_id)):
        for mesh in by_gene.get(g, ()):
            if (ind, mesh) in pairs or (identical_is_similar and ind == mesh):
                out[i] = True
                break
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pp, indic = load_common()
    res = {"target_table_s05_all_otg": TARGET}
    t = route_merge2(indic)
    c = E.rs_counts(t.gensup, t.in_clinic, t.launched)
    res["merge2_port"] = {"x_yes": c[0], "n_yes": c[1], "x_no": c[2], "n_no": c[3], "rs_katz": E.katz_rs(*c), "n_ti": int(len(t))}
    T = E.ti_universe(pp, indic)
    a = otg_assoc()
    gm = set(zip(a.loc[a.l2g_share >= E.MIN_SHARE, "gene"], a.loc[a.l2g_share >= E.MIN_SHARE, "mesh_id"]))
    pairs = sim_lookup()
    for ident in (True, False):
        gs = support_from_assoc(T, gm, pairs, identical_is_similar=ident)
        c2 = E.rs_counts(gs, T.in_clinic, T.launched)
        res[f"assoc_route_identical_mesh_similar_{ident}"] = {"x_yes": c2[0], "n_yes": c2[1], "x_no": c2[2], "n_no": c2[3],
                                                             "rs_katz": E.katz_rs(*c2), "n_ti": int(len(T))}
    T2 = T.set_index("ti_uid")
    common = t.index.intersection(T2.index)
    res["ti_sets"] = {"merge2_port": int(len(t)), "pp_universe": int(len(T2)), "common": int(len(common)),
                      "in_clinic_merge2": int(t.in_clinic.sum()), "in_clinic_pp": int(T2.in_clinic.sum())}
    for k in ("merge2_port", "assoc_route_identical_mesh_similar_True", "assoc_route_identical_mesh_similar_False"):
        r = res[k]
        r["matches_target"] = all(r[f] == TARGET[f] for f in TARGET)
    json.dump(res, open(OUT / "e1_validation.json", "w"), indent=1)
    print(json.dumps(res, indent=1))




if __name__ == "__main__":
    main()
