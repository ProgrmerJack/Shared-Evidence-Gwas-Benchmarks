"""v159_05 — separate recomputation of v159_03, written without importing v159_03 or the v149 modules. Rebuilds from the tables: nominations
(P_SMR < 0.05/m, P_HEIDI >= 0.01, candidate) and the MR protocol's pick (smallest P_SMR), the FOCUS pick (own reading of the FOCUS rows: null highest ->
silent; best candidate by PIP, |z|, id), the GTEx single calls, the subset whose encoding gene has a FOCUS model, the gene-weighted shares and its own cluster bootstrap (other seed, 2,000 draws).
Also reads recompute.json (v159_04: FOCUS's TWAS z and PIPs rebuilt with independent code at the go/no-go assays).
Writes results/v159_focus/verify.json: VERIFIED or the list of differences. Tolerances: estimates 0.05 points, interval ends 1.0 point, counts and words equal.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v159_focus/.
  Inputs: results/v159_focus/{analysis.json, focus_*.parquet, recompute.json}; results/v149_mr_protocol/{assays,cand,smr_eqtlgen}.parquet, smr_genomewide_m.json;
  results/v136_real_errors/calls.parquet, results/v138_replication/calls.parquet.
  Run: code/4_consequences/v159_focus/v159_05_verify.py (memory cap 5 GB).
End of reproduction notes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[3]; O = R / "results/v159_focus"; V = R / "results/v149_mr_protocol"; DRAWS = 2000; SEED = 159005
A = pd.read_parquet(V / "assays.parquet"); K = pd.read_parquet(V / "cand.parquet"); T = pd.read_parquet(V / "smr_eqtlgen.parquet")
m = json.load(open(V / "smr_genomewide_m.json"))["of_which_with_such_a_snp_in_ld_reference"]; T["g"] = T.probeID.str.split(".").str[0]
cs = set(zip(K.study, K.assay, K.gene)); N = T[(T.p_SMR < 0.05 / m) & (T.p_HEIDI >= 0.01) & np.array([x in cs for x in zip(T.study, T.assay, T.g)])]
MR = N.loc[N.sort_values(["p_SMR", "g"]).groupby(["study", "assay"]).head(1).index].set_index(["study", "assay"]).g
cl = pd.concat([pd.read_parquet(R / "results/v136_real_errors/calls.parquet"), pd.read_parquet(R / "results/v138_replication/calls.parquet")])
GT = cl[(cl.source_e == "gtex") & (cl.genes.apply(len) == 1)].drop_duplicates("studyLocusId").set_index("studyLocusId").genes.str[0]
CAND = K.groupby(["study", "assay"]).gene.agg(set)
U = np.unique(A.cluster); WB = np.random.default_rng(SEED).multinomial(len(U), np.ones(len(U)) / len(U), size=DRAWS)


def pick(F):
    """FOCUS pick per assay, or None."""
    o = {}
    for (s, a), g in F.groupby(["study", "assay"]):
        nul = g[g.ens_gene_id == "NULL.MODEL"].pips_pop1; gg = g[g.ens_gene_id != "NULL.MODEL"].assign(gid=lambda d: d.ens_gene_id.str.split(".").str[0], az=lambda d: d.twas_z_pop1.abs())
        if len(nul) and (len(gg) == 0 or nul.iloc[0] >= gg.pips_pop1.max()):
            continue
        c = gg[gg.gid.isin(CAND.get((s, a), set()))]
        if len(c):
            o[(s, a)] = c.sort_values(["pips_pop1", "az", "gid"], ascending=[False, False, True]).gid.iloc[0]
    return o


def share(P, col, WB=WB):
    w = 1 / P.egene.map(P.egene.value_counts()).to_numpy(float); y = (P[col] != P.egene).to_numpy(float); i = np.searchsorted(U, P.cluster.to_numpy())
    t = np.bincount(i, w * y, len(U)); n = np.bincount(i, w, len(U)); return 100 * t.sum() / n.sum(), 100 * (WB @ t) / (WB @ n)


def comp(P, a, b, WB=WB):
    ea, ba = share(P, a, WB); eb, bb = share(P, b, WB); d = ba - bb; lo, hi = np.percentile(d, [2.5, 97.5]); dd = P[P[a] != P[b]]
    return {"n": len(P), "wa": ea, "wb": eb, "d": ea - eb, "lo": lo, "hi": hi, "differ": len(dd), "a_right": int((dd[a] == dd.egene).sum()), "b_right": int((dd[b] == dd.egene).sum()),
            "sign": "less" if hi < 0 else "more" if lo > 0 else "nd"}


def frame(mode, keep):
    F = pd.read_parquet(O / f"focus_{mode}.parquet"); pk = pick(F); P = A[[k in keep for k in zip(A.study, A.assay)]].copy()
    P["egene"] = P.gene; P["near"] = P.nearest_index; P["mr"] = [MR.get(k) for k in zip(P.study, P.assay)]; P["gtex"] = P.index_signal.map(GT)
    P["focus"] = [pk.get(k) for k in zip(P.study, P.assay)]; P["focus_f"] = P.focus.where(P.focus.notna(), P.near)
    has = set(zip(F.study, F.assay, F.ens_gene_id.str.split(".").str[0])); P["emodel"] = [(s, a, g) in has for s, a, g in zip(P.study, P.assay, P.egene)]; return P


def check(got, ref, name, diffs):
    W = ref; tags = {"wa": f"W {W['la']}", "wb": f"W {W['lb']}", "d": f"difference {W['la']} - {W['lb']}"}; r = W["r"]
    for k, t in tags.items():
        if abs(got[k] - r[t]["est"]) > 0.05:
            diffs.append(f"{name}: {t} {got[k]:.3f} vs {r[t]['est']:.3f}")
    for k, j in (("lo", 0), ("hi", 1)):
        if abs(got[k] - r[tags["d"]]["ci95"][j]) > 1.0:
            diffs.append(f"{name}: interval end {k} {got[k]:.2f} vs {r[tags['d']]['ci95'][j]:.2f}")
    for k, t in (("n", "assays"), ("differ", "assays where the two picks differ"), ("a_right", f"of these: {W['la']} right, {W['lb']} wrong"), ("b_right", f"of these: {W['lb']} right, {W['la']} wrong")):
        if got[k] != r[t]:
            diffs.append(f"{name}: {t} {got[k]} vs {r[t]}")
    want = r["word"]; s = "less" if "errs less" in want else "more" if "errs more" in want else "nd"
    if s != got["sign"]:
        diffs.append(f"{name}: word '{want}' but recomputed interval [{got['lo']:.2f}, {got['hi']:.2f}]")


def main():
    an = json.load(open(O / "analysis.json")); diffs = []; out = {}; FR = {}; nom = set(MR.index); tested = set(zip(T.study, T.assay))
    jobs = [("PRIMARY: nominated assays, blood database", "nominated", nom, None)]
    if "SECONDARY: nominated assays, liver-first database" in an:
        jobs.append(("SECONDARY: nominated assays, liver-first database", "liver", nom, None))
    for blk, mode, keep, _ in jobs:
        P = frame(mode, keep); S = P[P.focus.notna()]; g = P[P.gtex.notna()]; b = an[blk]
        if b["FOCUS silent"] != int(P.focus.isna().sum()):
            diffs.append(f"{blk}: silent {int(P.focus.isna().sum())} vs {b['FOCUS silent']}")
        for name, Q, a_, b_, la, lb in (("PRIMARY (silent -> nearest gene): FOCUS vs nearest gene", P, "focus_f", "near", "FOCUS", "the nearest gene"),
                                        ("SECONDARY (silent left out): FOCUS vs nearest gene", S, "focus", "near", "FOCUS", "the nearest gene"),
                                        ("PRIMARY (silent -> nearest gene): FOCUS vs MR protocol's pick", P, "focus_f", "mr", "FOCUS", "the MR protocol's pick"),
                                        ("SECONDARY (silent left out): FOCUS vs MR protocol's pick", S, "focus", "mr", "FOCUS", "the MR protocol's pick"),
                                        ("at assays with a single GTEx colocalisation call: FOCUS (silent -> nearest) vs GTEx call", g, "focus_f", "gtex", "FOCUS", "the GTEx colocalisation call")):
            got = comp(Q, a_, b_); FR[f"{blk} | {name}"] = (Q, a_, b_); out[f"{blk} | {name}"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in got.items()}
            check(got, {"r": b[name], "la": la, "lb": lb}, f"{blk} | {name}", diffs)
    blk = "encoding gene had a FOCUS model at the region (analogue of 'tested')"; P = frame("nominated", nom); P = P[P.emodel]
    for name, a_, b_, lb in (("PRIMARY (silent -> nearest gene): FOCUS vs nearest gene", "focus_f", "near", "the nearest gene"), ("PRIMARY (silent -> nearest gene): FOCUS vs MR protocol's pick", "focus_f", "mr", "the MR protocol's pick")):
        got = comp(P, a_, b_); FR[f"{blk} | {name}"] = (P, a_, b_); out[f"{blk} | {name}"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in got.items()}
        check(got, {"r": an[blk][name], "la": "FOCUS", "lb": lb}, f"{blk} | {name}", diffs)
    if "SECONDARY: all assays tested by SMR, blood database" in an:
        blk = "SECONDARY: all assays tested by SMR, blood database"; P = frame("tested", tested); got = comp(P, "focus_f", "near"); out[f"{blk} | FOCUS vs nearest"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in got.items()}
        check(got, {"r": an[blk]["PRIMARY (silent -> nearest gene): FOCUS vs nearest gene"], "la": "FOCUS", "lb": "the nearest gene"}, f"{blk} | FOCUS vs nearest", diffs)
    rc = json.load(open(O / "recompute.json")) if (O / "recompute.json").exists() else {"verdict": "not run"}
    if rc["verdict"] != "RECOMPUTED":
        diffs.append(f"recompute.json verdict {rc['verdict']}")
    mc = {}  # post hoc (added after the first verify run showed one interval end 1.03 points off): spread of this script's own interval over 5 other seeds
    for dname in sorted({x.split(": interval end")[0] for x in diffs if ": interval end" in x}):
        Q, a_, b_ = FR[dname]; ends = [comp(Q, a_, b_, np.random.default_rng(SEED + k).multinomial(len(U), np.ones(len(U)) / len(U), size=DRAWS)) for k in range(1, 6)]
        mc[dname] = {"interval low end, 5 other seeds": [round(e["lo"], 2) for e in ends], "interval high end, 5 other seeds": [round(e["hi"], 2) for e in ends]}
    o = {"verdict": "VERIFIED" if not diffs else "DIFFERENCES", "differences": diffs, "post hoc: bootstrap spread of the differing interval ends": mc, "recompute_of_FOCUS": {k: v for k, v in rc.items() if k != "rows_off"}, "recomputed": out}
    json.dump(o, open(O / "verify.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
