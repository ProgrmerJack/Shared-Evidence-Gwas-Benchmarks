"""v100_08 — Figure from deposited v100 outputs only (analysis notes, A8: no typed numbers).
(a) top-1 differences between split schemes (LOLO, LOTO, LOCO minus strict LOGO) per benchmark x model, 95% CI;
(b) reuse dose-response of the primary FinnGen model (A3). Writes figures/v100/fig_v100_leakage.{pdf,png}.
Colours: dataviz reference categorical slots 1-3 (validated; contrast relief = markers + legend + SUMMARY.md table).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v100_crispri_fix/ (F12, F15, F16, F18, F23, F26, F27); amendments named in its code: Amendment 18.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: V100_CRISPRI_FIX=1 .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v100_08_figure.py  (logged runtime 1 s, logs/A18/v100_08_figure.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v100_08_figure.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v100_data as D  # noqa: E402

FIG = D.OUT / "figures" if D.CRISPRI_FIX else D.REPO / "figures" / "v100"
COL = {"LOLO_minus_LOGO": "#257de0", "LOTO_minus_LOGO": "#f47230", "LOCO_minus_LOGO": "#00b894"}
MK = {"LOLO_minus_LOGO": "o", "LOTO_minus_LOGO": "s", "LOCO_minus_LOGO": "D"}
LAB = {"LOLO_minus_LOGO": "LOLO − LOGO", "LOTO_minus_LOGO": "LOTO − LOGO", "LOCO_minus_LOGO": "LOCO − LOGO"}
JOBS = [("finngen__L2G_int", "FinnGen\nL2G-int"), ("finngen__ABC_int", "FinnGen\nABC-int"), ("finngen__cS2G_int", "FinnGen\ncS2G-int"),
        ("e2g__XGB22", "ENCODE-rE2G"), ("flames__native", "FLAMES\nnative")]


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                         "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#222222"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.6, 1]})
    off = {"LOLO_minus_LOGO": -0.22, "LOTO_minus_LOGO": 0.0, "LOCO_minus_LOGO": 0.22}
    for i, (job, name) in enumerate(JOBS):
        s = json.load(open(D.OUT / f"stats_{job}.json"))["differences"]
        for k in COL:
            if k not in s:
                continue
            d = s[k]
            a.errorbar(i + off[k], d["est_pp"], yerr=[[d["est_pp"] - d["ci95_pp"][0]], [d["ci95_pp"][1] - d["est_pp"]]],
                       fmt=MK[k], ms=4.5, color=COL[k], ecolor=COL[k], elinewidth=1.2, capsize=0,
                       label=LAB[k] if i == 0 else None)
    a.axhline(0, color="#999999", lw=0.8)
    a.set_xticks(range(len(JOBS)), [n for _, n in JOBS])
    a.set_ylabel("Top-1 difference vs strict LOGO (pp)")
    a.grid(axis="y", color="#eeeeee", lw=0.6); a.set_axisbelow(True)
    a.legend(frameon=False, loc="upper right", fontsize=7)
    a.set_title("a  Split protocol vs gene-blocked CV (seeds 0–49, 95% CI)", loc="left", fontsize=8)
    r = json.load(open(D.OUT / "a3_reuse_dose_response.json"))
    ks = list(r["bins"])
    for j, k in enumerate(ks):
        v = r["bins"][k]["inflation"]
        b.errorbar(j, v["est_pp"], yerr=[[v["est_pp"] - v["ci95_pp"][0]], [v["ci95_pp"][1] - v["est_pp"]]],
                   fmt="o", ms=4.5, color=COL["LOLO_minus_LOGO"], elinewidth=1.2, capsize=0)
        b.annotate(f"n={r['bins'][k]['n_loci']}", (j, v["ci95_pp"][1]), textcoords="offset points", xytext=(0, 3),
                   ha="center", fontsize=6.5, color="#555555")
    b.axhline(0, color="#999999", lw=0.8)
    b.set_xticks(range(len(ks)), ks); b.set_xlabel("Reuse of the locus's positive gene (loci)")
    b.set_ylabel("LOLO − LOGO (pp)")
    b.grid(axis="y", color="#eeeeee", lw=0.6); b.set_axisbelow(True)
    rho = r["spearman_rho"]
    b.set_title("b  FinnGen reuse dose-response", loc="left", fontsize=8)
    b.text(0.02, 0.97, f"Spearman ρ = {rho['est']:.2f}\n[{rho['ci95_cluster_bootstrap'][0]:.2f}, {rho['ci95_cluster_bootstrap'][1]:.2f}]",
           transform=b.transAxes, va="top", fontsize=7, color="#333333")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_v100_leakage.{ext}", dpi=300)
    print(f"wrote {FIG}/fig_v100_leakage.(pdf|png)")


if __name__ == "__main__":
    main()
