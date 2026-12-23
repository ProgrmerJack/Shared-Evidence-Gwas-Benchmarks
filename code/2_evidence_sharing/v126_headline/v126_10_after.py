"""v126_10 — sensitivity checks chosen AFTER the corrected outcome of Amendment 33 was read; no decision word depends on them. Run with .venv_xgb341 (26.12 scorer imports).
(1) 26.12 on corrected labels; (2) the one spelling the protein rule missed (ALT 'transaminase'); (3) cS2G: how many reference picks change, and an interval that does not trust
a bootstrap of so few: Dirichlet(1/3) posterior of gained / same / lost per reference type; (4) loci with both label types, split by whether the labels name the same gene.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v114_l2g_matrix, v117_swap, v119_external, v122_second_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_26_12, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/ot_l2g_model_26_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv_xgb341/bin/python code/2_evidence_sharing/v126_headline/v126_10_after.py  (logged runtime 23 s, logs/v126/v126_10_after.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_10_after.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v126_08_corrected as C  # noqa: E402
import v126_05_l2g2612 as E  # noqa: E402

H = C.H


def main():
    R, Y, S = C.load(); o = {}; p = C.NEW / "picks_2612.npz"
    if not p.exists():
        p.symlink_to(Path("..") / "picks_2612.npz")
    E.OUT = C.NEW; E.score(); r = np.random.default_rng(33)
    trait = pd.read_parquet(C.OUT / "universe.parquet", columns=["studyLocusId", "efo", "trait"]).drop_duplicates(["studyLocusId", "efo"]); t = R[["studyLocusId", "efo"]].merge(trait, how="left", on=["studyLocusId", "efo"]).trait.astype(str).str.contains("transaminase", case=False).to_numpy()
    for s in ("strict_clean", "wide_clean"):
        m = S[s]; b = C.one_set(R, Y, m & ~t); q = R[m].reset_index(drop=True); lab = q.label.to_numpy(); B = H.Boot(q.cl.to_numpy()); x = {"without_transaminase": {"rows_removed": int((m & t).sum()), "words": b["words"], "L2G": b["L2G_and_raw_cS2G"]["L2G"]["all_QTL"]["overstatement"], "cS2G": b["cS2G"]["minus_random_label_expectation"]["overstatement"]}}
        f, n = q.cs_FULL.str.len().to_numpy() > 0, q.cs_noGTEX.str.len().to_numpy() > 0; ch = np.array([list(a) != list(c) for a, c in zip(q.cs_FULL, q.cs_noGTEX)]); d = H.credit(q.cs_FULL, q.gene) - H.credit(q.cs_noGTEX, q.gene); e = (f.astype(float) - n) / q.candidates.str.len().to_numpy(); ref = 0; cnt = {}
        for l, w in H.REF.items():
            k = f & (lab == l); g, b_ = float(np.clip(d[k], 0, None).sum()), float(np.clip(-d[k], 0, None).sum()); v = r.dirichlet([g + 1 / 3, b_ + 1 / 3, k.sum() - g - b_ + 1 / 3], size=H.N_BOOT); ref = ref + w * 100 * (v[:, 0] - v[:, 1] - e[k].mean()); cnt[l] = {"answered": int(k.sum()), "pick_changed": int((ch & k).sum()), "gained": g, "lost": b_}
        a = B.mean(d - e, f & (lab == "eqtl_gtex")); ov = a[1] - ref; x["cS2G_reference"] = {"counts": cnt, "overstatement_dirichlet_reference_ci95": H.T.ci(ov), "reference_ci95": H.T.ci(ref)}
        D = (Y["FULL"] - Y["NOQTL"])[m]; ky = q.studyLocusId + "|" + q.efo; sh, ns = np.isin(lab, C.QTL3), np.isin(lab, C.REFL); both = sorted(set(ky[sh]) & set(ky[ns])); gs, gn = q[sh].groupby(ky[sh]).gene.agg(set), q[ns].groupby(ky[ns]).gene.agg(set); cl = q.cl.groupby(ky).first()
        for nm, sel in (("labels_share_a_gene", [k for k in both if gs[k] & gn[k]]), ("labels_disagree", [k for k in both if not gs[k] & gn[k]])):
            u, w = pd.DataFrame(D[sh]).groupby(ky[sh].to_numpy()).mean().loc[sel].to_numpy(), pd.DataFrame(D[ns]).groupby(ky[ns].to_numpy()).mean().loc[sel].to_numpy(); Z = H.Boot(cl.loc[sel].to_numpy()); al = np.ones(len(sel), bool); x[nm] = {"loci": len(sel), "clusters": len(Z.u), "pick_changes_mean_over_seeds_pct": None, "gain_QTL_built": H.est(*Z.mean(u, al)), "gain_other": H.est(*Z.mean(w, al)), "difference": H.est(*Z.mean(u - w, al))}; x[nm].pop("pick_changes_mean_over_seeds_pct")
        o[s] = x; print(s, json.dumps(x), flush=True)
    json.dump(o, open(C.NEW / "after.json", "w"), indent=1)


if __name__ == "__main__":
    main()
