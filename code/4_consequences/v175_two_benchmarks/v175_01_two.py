"""v175_01 — which training set would a benchmark choose? The two models of F59 (L2G's features and published hyperparameters, trained on QTL-built labels or on labels of other kinds) judged by two benchmarks: labels built from QTL calls and labels
assigned without QTL evidence. F59 gave the cost on the second kind; the score on the first was stored without an interval (own_benchmark in cost_xgb.json: 90.7% against 65.2%). Here both are computed from the stored predictions at all GWAS loci
(v132_06: 20 fits, every locus scored by models that never saw its chromosome group).
Design: benchmark S = labels from eQTL, sQTL and pQTL calls naming one gene (the types the QTL-built training set was drawn from); benchmark I = burden, CRISPRi and metabolite labels, where the model trained without QTL-built labels is the one
trained on labels of the other kinds only (as in F59). Accuracy = share of loci whose labelled gene is picked, each labelled gene counting once; difference = QTL-trained minus QTL-free-trained; block bootstrap (1 Mb, 5,000 draws) and over fits.
'the shared benchmark prefers the model that is worse on independent labels' if the difference is above 0 on S and below 0 on I. That S favours the QTL-trained model is expected; its size, against the cost on I, is what a developer would see.
Writes results/v175_two_benchmarks/analysis.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v175_two_benchmarks/ (F100).
  Inputs: results/v132_training_cost/{rows.parquet,picks_all_loci_xgb_seeds.npz}; results/v112/loci.parquet (nearest gene by position); no raw data.
  Run: .venv/bin/python -P code/4_consequences/v175_two_benchmarks/v175_01_two.py (memory cap 5 GB; under a minute).
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3] / "results"; IN = R / "v132_training_cost"; OUT = R / "v175_two_benchmarks"; NB = 5000
SHARED, FREE = ["EQTL", "SQTL", "PQTL"], ["BURDEN", "CRISPRI", "METAB"]


def load():
    z = np.load(IN / "picks_all_loci_xgb_seeds.npz"); ids = pd.Index(z["studyLocusId"].astype(str)); D = pd.read_parquet(IN / "rows.parquet", columns=["studyLocusId", "chromosome", "position", "gene", "type", "body"]); D = D[D.type.isin(SHARED + FREE)]; D["l"] = ids.get_indexer(D.studyLocusId); D = D[D.l >= 0].reset_index(drop=True); arms = [str(a) for a in z["arms"]]; st, g, p = z["start"], z["gene"].astype(str), z["pick"]
    named = lambda a: g[st[D.l.to_numpy()][None, :] + p[:, arms.index(a)][:, D.l.to_numpy()]] == D.gene.to_numpy(str)[None, :]  # noqa: E731  fits x rows
    C = {"QTL": named("QTL"), "FREE_ALL": named("LITTLE_ALL")}; f = C["FREE_ALL"].copy()
    for t in FREE:
        k = (D.type == t).to_numpy(); f[:, k] = named(f"LITTLE_{t}")[:, k]
    C["FREE"] = f; return D, C


def main():
    D, C = load(); s = D.sort_values(["chromosome", "position"]); b = ((s.chromosome != s.chromosome.shift()) | (s.position - s.position.shift() >= 1_000_000)).cumsum() - 1; D["b"] = b.reindex(D.index); nb = int(D.b.max()) + 1; r = np.random.default_rng(175); W = r.multinomial(nb, np.ones(nb) / nb, NB).astype(np.float32); nf = C["QTL"].shape[0]; F = r.integers(nf, size=(NB, nf)); near = [x if isinstance(x, str) else (x[0] if len(x) else "") for x in D.body]; NG = (np.array(near) == D.gene.to_numpy(str))[None, :]

    def acc(v, k):
        x = D[k]; w = 1 / x.gene.map(x.gene.value_counts()).to_numpy(float); n = W @ np.bincount(x.b, w, nb); t = np.stack([W @ np.bincount(x.b, w * q[k], nb) for q in v], 1); d = 100 * (np.take_along_axis(t, F, 1).mean(1) if len(v) > 1 else t[:, 0]) / n; return 100 * float((v[:, k] * w).sum() / (len(v) * w.sum())), d
    q = lambda e, d: {"est": float(e), "ci95": [float(a) for a in np.percentile(d, [2.5, 97.5])]}; O = {}  # noqa: E731
    for nm, types in {"labels built from QTL calls": SHARED, "labels without QTL evidence": FREE, **{f"only {t}": [t] for t in SHARED + FREE}}.items():
        k = D.type.isin(types).to_numpy(); little = C["FREE_ALL"] if set(types) <= set(SHARED) else C["FREE"]; (a, da), (c, dc), (n, dn) = acc(C["QTL"], k), acc(little, k), acc(NG, k)
        O[nm] = {"loci (rows)": int(k.sum()), "genes": int(D.gene[k].nunique()), "trained on QTL-built labels": q(a, da), "trained on labels without QTL evidence": q(c, dc), "nearest gene": q(n, dn), "difference": q(a - c, da - dc)}
    s_, i_ = O["labels built from QTL calls"]["difference"], O["labels without QTL evidence"]["difference"]; O["difference between the two benchmarks"] = float(s_["est"] - i_["est"]); O["word"] = "the shared benchmark prefers the model that is worse on independent labels" if s_["ci95"][0] > 0 and i_["ci95"][1] < 0 else "not shown"
    OUT.mkdir(exist_ok=True); json.dump(O, open(OUT / "analysis.json", "w"), indent=1); f = lambda v: f"{v['est']:.1f} [{v['ci95'][0]:.1f}, {v['ci95'][1]:.1f}]"  # noqa: E731
    [print(k, v["loci (rows)"], v["genes"], "| QTL-trained", f(v["trained on QTL-built labels"]), "| QTL-free-trained", f(v["trained on labels without QTL evidence"]), "| nearest", f(v["nearest gene"]), "| diff", f(v["difference"])) for k, v in O.items() if isinstance(v, dict)]; print(O["word"]); print("finished")


if __name__ == "__main__":
    main()
