"""v152_01 — label-free counts and the decidability forecast. No gain is computed against any judge here.
Counts per set and pooled: eligible signals (GTEx and the other cohorts each name one gene), genes, blocks; signals where the two labels differ; signals where adding GTEx changes cS2G's pick; where it changes the pick AND the
other-cohort label differs from the encoding gene (the only signals that can move Delta_external); the same with the GTEx label (Delta_GTEx) and between the two labels (the share removed); tied picks.
Half-width forecasts: (1) the stored 95% half-widths of the overstatement (F61: 1,568 signals; F65: 2,221) scaled by the square root of the signal ratio, pooled by inverse variance (ignores the shared genes, so optimistic);
(2) a random-sign null: +1 or -1 at random on the signals that can move Delta_external, 0 elsewhere, with the gene-weighted block bootstrap of the analysis (200 draws; a row can move by 2, so the half-width with magnitude 2 is twice this).
Expected effect: 60-70% of the stored overstatement (+3.2 F61, +3.5 F65), about +2 points. Ratio = expected effect / half-width. Writes results/v152_second_source/counts.json.
Run: RUN_LOG_DIR=logs/v152 systemd-run --user --scope -p MemoryMax=5G -p MemorySwapMax=1G code/lib/run_logged.sh v152_01_counts .venv/bin/python code/4_consequences/v152_second_source/v152_01_counts.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v152_lib as V  # noqa: E402

A = V.A; EFFECT = 2.0; NDRAW = 200


def stored_halfwidths():
    a = json.load(open(V.S1 / "analysis.json"))["cells"]["cS2G, GTEx"]["new genes, all signals"]["single calls"]["overstatement"]; c = json.load(open(V.S2 / "corrected.json"))["CORRECTED PRIMARY: several-gene assays left out"]["silence filled by the nearest gene (fixed in advance)"]
    return {"F61": {"signals": 1568, "est": a["est"], "half_width": (a["ci95"][1] - a["ci95"][0]) / 2}, "F65": {"signals": c["single calls"], "est": c["overstatement"]["est"], "half_width": (c["overstatement"]["ci95"][1] - c["overstatement"]["ci95"][0]) / 2}}


def counts(D):
    ch = (D.f1 != D.f0).to_numpy(); return {"signals": len(D), "genes": int(D.gene.nunique()), "blocks": int(pd.Series(D.block).nunique()), "labels differ (GTEx call != other-cohort call)": int((D.rg != D.ro).sum()), "GTEx call != encoding gene": int((D.rg != D.rt).sum()), "other-cohort call != encoding gene": int((D.ro != D.rt).sum()),
            "cS2G pick changes with GTEx": int(ch.sum()), "pick changes AND other-cohort label != encoding gene (can move Delta_external)": int((ch & (D.ro != D.rt)).sum()), "pick changes AND GTEx label != encoding gene (can move Delta_GTEx)": int((ch & (D.rg != D.rt)).sum()),
            "pick changes AND the two labels differ (can move the share removed)": int((ch & (D.rg != D.ro)).sum()), "tied picks with GTEx, %": round(100 * float(D.tie1.mean()), 2), "tied picks without GTEx, %": round(100 * float(D.tie0.mean()), 2), "cS2G silent with / without GTEx, %": [round(100 * float((~D.a1.astype(bool)).mean()), 2), round(100 * float((~D.a0.astype(bool)).mean()), 2)]}


def random_sign(D):
    B = A.Boot(D); k = ((D.f1 != D.f0) & (D.ro != D.rt)).to_numpy(); g = np.random.default_rng(150); h = []
    for _ in range(NDRAW):
        x = np.where(k, g.choice([-1.0, 1.0], len(D)), 0.0); q = A.ci(B.m(x)); h.append((q["ci95"][1] - q["ci95"][0]) / 2)
    return {"half_width, magnitude 1 (mean over draws)": float(np.mean(h)), "half_width, magnitude 2": 2 * float(np.mean(h))}


def main():
    E = [V.eligible(w)[0] for w in (0, 1)]; P = pd.concat(E, ignore_index=True); P["gene"] = P.set + "|" + P.gene; P["block"] = V.pooled_blocks(P); sets = {V.SETS[0]: E[0], V.SETS[1]: E[1], "pooled": P}; S = stored_halfwidths(); res = {"label source": f"bulk eQTL projects other than GTEx, without {', '.join(V.EXCL)}", "expected effect (points)": EFFECT, "stored": S, "sets": {}}
    for nm, D in sets.items():
        res["sets"][nm] = {"counts": counts(D), "random-sign null": random_sign(D.reset_index(drop=True))}; print(nm, json.dumps(res["sets"][nm]), flush=True)
    hw = {}
    for nm, D, s in ((V.SETS[0], E[0], S["F61"]), (V.SETS[1], E[1], S["F65"])):
        hw[nm] = s["half_width"] * np.sqrt(s["signals"] / len(D))
    hw["pooled"] = float(1 / np.sqrt(sum(1 / h ** 2 for h in hw.values())))
    for nm in sets:
        r = res["sets"][nm]; r["half_width, stored interval scaled"] = float(hw[nm]); rs = r["random-sign null"]["half_width, magnitude 1 (mean over draws)"]; r["ratio, scaled stored half-width"] = EFFECT / hw[nm]; r["ratio, random-sign magnitude 1"] = EFFECT / rs; r["ratio, random-sign magnitude 2"] = EFFECT / (2 * rs)
    pr = res["sets"]["pooled"]; res["decidability"] = {"pooled ratio (scaled stored half-width)": pr["ratio, scaled stored half-width"], "pooled ratio range over the half-width estimates": [min(pr[k] for k in pr if k.startswith("ratio")), max(pr[k] for k in pr if k.startswith("ratio"))], "proceed by the ratio rule (>= 2)": bool(pr["ratio, scaled stored half-width"] >= 2)}
    V.OUT.mkdir(exist_ok=True); json.dump(res, open(V.OUT / "counts.json", "w"), indent=1); print(json.dumps(res["decidability"], indent=1))


if __name__ == "__main__":
    main()
