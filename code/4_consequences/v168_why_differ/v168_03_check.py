"""v168_03 — (a) the two L2G versions compared on the same loci and calls (paired draws); (b) how much each version moves its pick when QTL features are added; (c) the key cells of v168_02
recomputed with separate code (pandas ranking, own weights and block bootstrap, nothing imported). Writes results/v168_why_differ/check.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v168_why_differ/check.json. Inputs: as v168_02. Run: .venv/bin/python -P code/4_consequences/v168_why_differ/v168_03_check.py
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3] / "results"; O = R / "v168_why_differ"; F = pd.read_parquet(O / "features26.parquet", columns=["id", "gene", "rank", "set"]); Z = {m: np.load(O / f"scores{m}.npz") for m in ("25", "26")}
old = pd.read_parquet(O / "old_loci.parquet"); old = old[old.id26.notna()]; new = pd.read_parquet(R / "v164_new_loci/calls.parquet"); new = new[new.call_any.notna()]; stored = json.load(open(O / "analysis.json"))["grid"]
pos = pd.Series(range(len(F)), index=pd.MultiIndex.from_frame(F[["id", "gene"]]))
def rr(s):  # noqa: E302
    d = pd.DataFrame({"id": F.id, "s": np.where(np.isfinite(s), np.round(s.astype(float), 12), -9.0), "d": F["rank"]}).sort_values(["id", "s", "d"], ascending=[True, False, True], kind="stable"); d["r"] = d.groupby("id", sort=False).cumcount() + 1; return (1 / d.r).sort_index().to_numpy()
RK = {(m, a): np.stack([rr(s) for s in Z[m][a]]) for m in Z for a in ("FULL", "no_Q")}
def credit(m, a, ids, g, top):  # noqa: E302
    i = pos.reindex(pd.MultiIndex.from_arrays([ids, g])).to_numpy(); x = np.zeros((20, len(i))); k = ~np.isnan(i); v = RK[m, a][:, i[k].astype(int)]; x[:, k] = (v == 1) if top else v; return 100 * x
def boot(o, L, n=5000, seed=3):  # noqa: E302
    w = (1 / L.groupby("gene").gene.transform("size")).to_numpy(); b = pd.factorize(L.block)[0]; nb = b.max() + 1; W = np.bincount(b, w, nb); S = np.stack([np.bincount(b, w * r, nb) for r in o]); g = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = g.integers(nb, size=nb); s = g.integers(len(S), size=len(S)); d.append(S[s][:, i].sum() / len(S) / W[i].sum())
    return [round(float((o * w).sum() / w.sum() / len(o)), 2), *[round(float(x), 2) for x in np.percentile(d, [2.5, 97.5])]]
out, bad = {}, []
for nm, L, c, lab in (("earlier loci", old, "call_any", "calls 25.12"), ("new loci", new, "call_any", "calls 26.12")):
    for top, ms in ((True, "top-1 accuracy"), (False, "reciprocal rank x 100")):
        X = {}
        for m in ("25", "26"):
            g = lambda y: credit(m, "FULL", L.id, y, top) - credit(m, "no_Q", L.id, y, top)  # noqa: E731,B023
            X[m] = (g(L[c]), g(L.gene)); e = boot(X[m][0] - X[m][1], L); s = stored[f"{ms} | {nm}, L2G {m}.12, {lab}"]["O"]; out[f"{ms} | {nm} | L2G {m}.12 | O"] = e
            if abs(e[0] - s[0]) > 0.02 or max(abs(e[i] - s[i]) for i in (1, 2)) > 0.6:
                bad.append([ms, nm, m, e, s])
        out[f"{ms} | {nm} | L2G 25.12 minus 26.12, O"] = boot((X["25"][0] - X["25"][1]) - (X["26"][0] - X["26"][1]), L); out[f"{ms} | {nm} | L2G 25.12 minus 26.12, gain on the call-built label"] = boot(X["25"][0] - X["26"][0], L); out[f"{ms} | {nm} | L2G 25.12 minus 26.12, gain by the little-shared label"] = boot(X["25"][1] - X["26"][1], L)
    for m in ("25", "26"):
        p = {a: RK[m, a] == 1 for a in ("FULL", "no_Q")}; sel = F.id.isin(set(L.id)).to_numpy(); chg = [float((p["FULL"][j] & ~p["no_Q"][j] & sel).sum() / len(L)) for j in range(20)]; ci = pos.reindex(pd.MultiIndex.from_arrays([L.id, L[c]])).to_numpy(); k = ~np.isnan(ci); i = ci[k].astype(int)
        out[f"{nm} | L2G {m}.12 | pick changes when QTL features are added, % of loci"] = round(100 * float(np.mean(chg)), 1); out[f"{nm} | L2G {m}.12 | changes to / away from the called gene, % of loci"] = [round(100 * float((p["FULL"][:, i] & ~p["no_Q"][:, i]).sum() / 20 / len(L)), 1), round(100 * float((~p["FULL"][:, i] & p["no_Q"][:, i]).sum() / 20 / len(L)), 1)]
n2 = new[new.new_F63]
for top, ms in ((True, "top-1 accuracy"), (False, "reciprocal rank x 100")):
    out[f"{ms} | new loci whose gene did not carry F63 | L2G 25.12 | O"] = boot(credit("25", "FULL", n2.id, n2.call_any, top) - credit("25", "no_Q", n2.id, n2.call_any, top) - credit("25", "FULL", n2.id, n2.gene, top) + credit("25", "no_Q", n2.id, n2.gene, top), n2)
    u = new[~new.ukb]; out[f"{ms} | new loci of studies without UK Biobank | L2G 25.12 | O"] = boot(credit("25", "FULL", u.id, u.call_any, top) - credit("25", "no_Q", u.id, u.call_any, top) - credit("25", "FULL", u.id, u.gene, top) + credit("25", "no_Q", u.id, u.gene, top), u)
    o = (credit("25", "FULL", new.id, new.call_any, top) - credit("25", "no_Q", new.id, new.call_any, top) - credit("25", "FULL", new.id, new.gene, top) + credit("25", "no_Q", new.id, new.gene, top)); t = pd.Series(o.mean(0)).groupby(new.gene.to_numpy()).mean().sort_values(ascending=False); eps = 5 if top else .5
    out[f"{ms} | new loci | L2G 25.12 | genes that raise / lower O"] = [int((t > eps).sum()), int((t < -eps).sum())]; k5 = ~new.gene.isin(t.index[:5]); out[f"{ms} | new loci | L2G 25.12 | O without the 5 most favourable genes"] = boot(o[:, k5.to_numpy()], new[k5])
json.dump({"result": "VERIFIED" if not bad else "DIFFERENCES", "differences": bad, "values": out}, open(O / "check.json", "w"), indent=1); print("VERIFIED" if not bad else "DIFFERENCES", bad)
for k, v in out.items():
    print(k, v)
