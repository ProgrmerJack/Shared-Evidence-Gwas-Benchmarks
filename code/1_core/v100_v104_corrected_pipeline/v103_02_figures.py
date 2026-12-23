"""v103_02 — Figures 1-4 of manuscript/ng_v2, drawn only from deposited outputs (results/v102, v100_corrected, v103_ms).
Colours: dataviz reference categorical slots (validated; identity always also given by axis labels / legends).

Reproduction (see reproduce/manifest.yaml):
  Result: no result folder found for this file (helper or superseded step).
  Inputs from earlier results (paths written in this file or its imports): v102.
  Former path: scripts/10_corrected/v103_02_figures.py
End of reproduction notes.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
R = REPO / "results"
FIG = REPO / "manuscript/ng_v2/figures"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
GREY, INK = "#8a8a8a", "#222222"
SRC = ["pqtl_coloc", "coding_ind", "coding_own", "burden", "crispri", "clingen", "chembl"]
LAB = {"pqtl_coloc": "pQTL coloc.", "coding_ind": "coding (indep.)", "coding_own": "coding (own set)", "burden": "Genebass burden",
       "crispri": "CRISPRi", "clingen": "ClinGen", "chembl": "ChEMBL approved"}
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                     "axes.labelcolor": INK, "xtick.color": "#444444", "ytick.color": "#444444", "legend.frameon": False})


def J(rel):
    return json.load(open(R / rel))


def err(ax, x, est, ci, **kw):
    ax.errorbar(x, est, yerr=[[est - ci[0]], [ci[1] - est]], capsize=0, elinewidth=1.1, **kw)


def fig1():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.25, 1.25, 1]})
    for ax, u in zip(axes[:2], ("UKB", "FinnGen")):
        B = J(f"v102/B_{u}.json")
        pool = B["pooled_nearest1"]["ipw"]
        ax.axhspan(100 * pool["pooled_ci95"][0], 100 * pool["pooled_ci95"][1], color=BLUE, alpha=0.12, lw=0)
        ax.axhline(100 * pool["pooled"], color=BLUE, lw=0.8)
        el = B["eligible_sources"]  # registered eligibility (>= 50 single-call loci); non-eligible sources are not plotted
        xs = []
        for i, s in enumerate(el):
            e = B["sources"][s]
            viol = B["positivity"][s].get("positivity_violated", False)
            r, w = e["nearest1_raw"], e["nearest1_ipw"]
            err(ax, i - 0.15, 100 * r["est"], [100 * c for c in r["ci95"]], fmt="o", ms=3.5, mfc="white", color=ORANGE, label="raw" if i == 0 else None)
            err(ax, i + 0.15, 100 * w["est"], [100 * c for c in w["ci95"]], fmt="o", ms=3.5, color=GREY if viol else BLUE,
                label="selection-corrected" if i == 0 else None)
            xs.append(i)
        ax.set_xticks(range(len(el)), [LAB[s] + ("*" if B["positivity"][s].get("positivity_violated") else "") for s in el], rotation=50, ha="right")
        ax.set_xlim(-0.6, len(SRC) - 0.4)
        ax.set_ylim(0, 100); ax.set_ylabel("nearest gene = labelled gene (%)")
        ax.set_title(f"{'a' if u == 'UKB' else 'b'}  {u} ({B['n_loci']:,} loci)", loc="left", fontsize=7.5)
    axes[0].legend(loc="lower left", fontsize=6)
    axes[1].text(0.02, 0.02, "* positivity violated (grey)", transform=axes[1].transAxes, fontsize=6, color="#555555")
    ax = axes[2]
    lit = pd.read_csv(R / "v103_ms/literature_values.tsv", sep="\t")
    names = {"Weeks2023": "Weeks 2023\n(coding labels)", "Mountjoy2021": "Mountjoy 2021\n(OT gold std.)", "Stacey2019": "Stacey 2019\n(mQTL)",
             "Nasser2021TSS": "Nasser 2021\n(IBD, closest TSS)", "Zhu2016": "Zhu 2016\n(SMR picks)"}
    lit = lit.set_index("key").loc[list(names)]
    y = np.arange(len(lit))
    ax.scatter(100 * lit.nearest_gene_rate, y, color=INK, s=12, zorder=3)
    B = J("v102/B_UKB.json")
    for lab, blk, col in (("this study, TSS", "pooled_nearest1", BLUE), ("this study, gene body", "pooled_nearest_body", AQUA)):
        p = B[blk]["ipw"]; ax.axvspan(100 * p["pooled_ci95"][0], 100 * p["pooled_ci95"][1], color=col, alpha=0.18, lw=0)
        ax.axvline(100 * p["pooled"], color=col, lw=1, label=lab)
    ax.set_yticks(y, [names[k] for k in lit.index], fontsize=5.5, linespacing=0.95); ax.set_xlim(0, 100); ax.set_xlabel("nearest-gene rate (%)")
    ax.set_ylim(-0.6, len(lit) + 0.9)
    ax.legend(loc="upper center", fontsize=5.5, ncol=1, frameon=False); ax.set_title("c  published values", loc="left", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig1.pdf"); fig.savefig(FIG / "fig1.png", dpi=250); plt.close(fig)


def fig2():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    L = pd.read_parquet(R / "v102/loci_UKB.parquet", columns=["studyLocusId", "d_nearest_tss"] + [f"call_{s}" for s in SRC if s != "pqtl_coloc"])
    c = pd.read_parquet(R / "v102/coloc_calls_UKB.parquet")
    L = L.merge(c, on="studyLocusId", how="left")
    L["call_pqtl_coloc"] = L.call_pqtl_coloc.apply(lambda x: x if isinstance(x, (list, np.ndarray)) else [])
    bins = [-1, 5_000, 25_000, 100_000, 250_000, 10**9]; labs = ["<=5", "5-25", "25-100", "100-250", ">250"]
    b = pd.cut(L.d_nearest_tss, bins, labels=labs)
    ax = axes[0]
    for s, col in (("pqtl_coloc", BLUE), ("coding_own", ORANGE), ("coding_ind", AQUA), ("burden", MAGENTA)):
        f = L[f"call_{s}"].apply(len).gt(0).groupby(b, observed=False).mean() * 100
        ax.plot(range(5), f.values, marker="o", ms=3, color=col, label=LAB[s])
    anyc = np.column_stack([L[f"call_{s}"].apply(len).to_numpy() > 0 for s in SRC]).any(1)
    f = pd.Series(anyc).groupby(b.values, observed=False).mean() * 100
    ax.plot(range(5), f.values, marker="s", ms=3, color=INK, label="any source")
    ax.set_xticks(range(5), labs); ax.set_xlabel("lead to nearest TSS (kb)"); ax.set_ylabel("loci with a source call (%)")
    ax.legend(fontsize=5.5); ax.set_title("a  source calls concentrate near genes (UKB)", loc="left", fontsize=7.5)
    ax = axes[1]
    rows = []
    for nm, f in (("FinnGen CRISPRi", "v100_corrected/stats_finngen__L2G_int.json"), ("ENCODE-rE2G", "v100_corrected/stats_e2g__XGB22.json"),
                  ("FLAMES", "v100_corrected/stats_flames__native.json")):
        rows.append((f"{nm}\n({J(f)['reuse']['pct_positive_genes_reused_ge2']:.0f}% reuse)", f))
    for i, (lab, f) in enumerate(rows):
        d = J(f)["differences"]["LOLO_minus_LOGO"]; err(ax, i, d["est_pp"], d["ci95_pp"], fmt="o", ms=4, color=BLUE)
    ax.axhline(0, color=GREY, lw=0.7); ax.set_xticks(range(3), [r[0] for r in rows]); ax.set_ylabel("LOLO $-$ strict LOGO top-1 (pp)")
    ax.set_title("b  gene-label leakage", loc="left", fontsize=7.5)
    ax = axes[2]
    a3 = J("v100_corrected/a3_reuse_dose_response.json")
    for i, k in enumerate(a3["bins"]):
        v = a3["bins"][k]["inflation"]; err(ax, i, v["est_pp"], v["ci95_pp"], fmt="o", ms=4, color=BLUE)
    ax.axhline(0, color=GREY, lw=0.7); ax.set_xticks(range(len(a3["bins"])), list(a3["bins"])); ax.set_xlabel("loci sharing the positive gene")
    ax.set_ylabel("LOLO $-$ LOGO (pp)"); ax.set_title("c  leakage scales with gene reuse", loc="left", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig2.pdf"); fig.savefig(FIG / "fig2.png", dpi=250); plt.close(fig)


def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.6, 1]})
    A = J("v102/A.json")["UKB"]
    ax = axes[0]
    rows = [s for s in SRC] + ["POOLED", "POOLED_POSTHOC_excl_coding"]
    names = [LAB.get(s, s) for s in SRC] + ["pooled\n(registered)", "pooled without\ncoding labels\n(post hoc)"]
    for j, (m, col, lab) in enumerate((("l2g_top", BLUE, "L2G 25.12"), ("cs2g_top", ORANGE, "cS2G"))):
        for i, s in enumerate(rows):
            r = A[m].get(s, {})
            if "diff_pp" in r:
                err(ax, i + (j - 0.5) * 0.3, r["diff_pp"], r["ci95_pp"], fmt="o" if not s.startswith("POOLED") else "D", ms=3.5, color=col,
                    label=lab if i == 0 else None)
    ax.axhline(0, color=GREY, lw=0.7); ax.set_xticks(range(len(rows)), names, rotation=50, ha="right", fontsize=6)
    ax.set_ylabel("method $-$ nearest gene, top-1 (pp)"); ax.legend(fontsize=6, loc="upper right")
    ax.set_title("a  published methods vs nearest gene (UKB)", loc="left", fontsize=7.5)
    ax = axes[1]
    C = J("v102/C.json")
    items = list(C["per_source"].items()) + [("pooled", C["POOLED"])]
    for i, (k, r) in enumerate(items):
        err(ax, i, r["diff_pp"], r["ci95_pp"], fmt="D" if k == "pooled" else "o", ms=4, color=BLUE)
    ax.axhline(0, color=GREY, lw=0.7)
    ax.set_xticks(range(len(items)), [k.replace(" (", "\n(") for k, _ in items], rotation=30, ha="right", fontsize=6)
    ax.set_ylabel("PoPS top $-$ nearest gene (pp)"); ax.set_title("b  where PoPS and distance disagree", loc="left", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig3.pdf"); fig.savefig(FIG / "fig3.png", dpi=250); plt.close(fig)


def fig4():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    B = J("v102/B_UKB.json")
    elig = B["eligible_sources"]
    ax = axes[0]
    for k, (key, col, lab) in enumerate((("theta1", BLUE, "nearest"), ("theta2", ORANGE, "2nd nearest"), ("theta3", AQUA, "3rd nearest"))):
        ax.bar(np.arange(len(elig)) + (k - 1) * 0.27, [100 * B["placebo_decay"][s][key] for s in elig], 0.25, color=col, label=lab)
    ax.set_xticks(range(len(elig)), [LAB[s] for s in elig], rotation=50, ha="right"); ax.set_ylabel("selection-corrected rate (%)")
    ax.set_ylim(0, 100); ax.legend(fontsize=5, ncol=3, loc="upper right", columnspacing=0.8, handlelength=1.2); ax.set_title("a  placebo raters decay", loc="left", fontsize=7.5)
    ax = axes[1]
    for i, s in enumerate(elig):
        e = B["sources"][s]["random_candidate_ipw"]
        err(ax, i, 100 * e["est"], [100 * c for c in e["ci95"]], fmt="o", ms=3.5, color=BLUE, label="random candidate" if i == 0 else None)
        ax.scatter(i, 100 * B["negative_control"][s]["chance_level_ipw"], marker="_", s=120, color=INK, label="chance level" if i == 0 else None, zorder=3)
    ax.set_xticks(range(len(elig)), [LAB[s] for s in elig], rotation=50, ha="right"); ax.set_ylabel("rate (%)"); ax.legend(fontsize=5.5, loc="upper left")
    ax.set_title("b  random-candidate control", loc="left", fontsize=7.5)
    ax = axes[2]
    P = B["positivity"]
    vals = [P[s]["sum_inverse_propensity_uncapped"] / P[s]["universe_n"] for s in elig]
    ax.bar(range(len(elig)), vals, color=[GREY if P[s]["positivity_violated"] else BLUE for s in elig])
    ax.axhline(1, color=INK, lw=0.7, ls="--")
    ax.set_xticks(range(len(elig)), [LAB[s] for s in elig], rotation=50, ha="right"); ax.set_ylabel("sum of 1/propensity / loci")
    ax.set_title("c  positivity (grey = violated)", loc="left", fontsize=7.5)
    fig.tight_layout(); fig.savefig(FIG / "fig4.pdf"); fig.savefig(FIG / "fig4.png", dpi=250); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    fig1(); fig2(); fig3(); fig4()
    print("wrote", sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
