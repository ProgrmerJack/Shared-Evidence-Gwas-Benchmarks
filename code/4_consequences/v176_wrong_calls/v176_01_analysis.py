"""v176_01 -- what QTL evidence does at wrong calls, and the rates and gains of the published samples under both ways of scoring silent loci. Uses stored picks and calls; no model is fitted.
Parts (each writes one block of analysis.json):
  rates      the 3,789 signals where GTEx names one gene (1,568 of the first two studies, 2,221 of the three further ones): wrong calls, the nearest gene at the same signals, how often the other cohorts repeat a wrong or a right call,
             and the change from no to one supporting cohort.
  silence    cS2G: gain reported by labels built from the calls, gain by the encoding gene and overstatement, when the nearest gene answers at loci where cS2G is silent and when such loci earn no credit; the same with labels of other cohorts.
  wrong      QUESTION: at wrong calls, does the evidence lower the accuracy of a method while the benchmark built from the calls records a gain? L2G (eQTL features at eQTL calls, sQTL features at sQTL calls), cS2G and FLAMES (GTEx evidence
             at GTEx calls); first two studies, further studies (L2G: the signals of EPIC and MESA that it can score), both; all calls and strict truth (no protein-altering variant in either gene, called gene no paralogue).
  strength   is the number of supporting cohorts only a sign of a strong or broadly active eQTL? Wrong calls with four or more against at most one supporting cohort, within strata of the number of GTEx tissues in which the called gene
             colocalises, of its highest posterior, and of both; the number of tissues within strata of support; and the call against the nearest gene by the number of tissues.
  mr         Mendelian randomisation: the share of wrong and of right picks that colocalisation, replication and the druggable genome set aside, at protein assays and at disease and trait loci.
  shared     L2G at all GWAS loci with a call: overstatement when the strongest call supplies the label and when all called genes share the credit.
  models     the two models of v175 against the nearest gene on both benchmarks, and their accuracy on QTL-free labels by which genes of the locus carry a QTL call.
  mixture    accuracy on the benchmark built from QTL calls and on QTL-free labels, by the share of training genes with QTL-derived labels (stored credit of v132; regions and seeds resampled, models not refitted).
Every encoding gene counts once per set of studies; intervals from 5,000 draws of regions (and of seeds where models were fitted).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v176_wrong_calls/ (F101 to F103).
  Inputs: results/{v132_training_cost,v136_real_errors,v138_replication,v149_mr_protocol,v152_second_source,v153_disease_mr,v162_disease_mr_gtex,v164_new_loci,v168_why_differ,v169_several_calls,v171_agreement,v173_mr_steps}; Data/pqtl_epic_norfolk_zenodo_7576293 (assay list).
  Run: .venv/bin/python -P code/4_consequences/v176_wrong_calls/v176_01_analysis.py [part ...]  (default: all parts; memory cap 5 GB)
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; HERE = Path(__file__).resolve(); REPO = HERE.parents[3]; RES = REPO / "results"; OUT = RES / "v176_wrong_calls"
sys.path[:0] = [str(HERE.parents[1] / d) for d in ("v171_agreement", "v152_second_source")]
from v171_01_agreement import A, V, load  # noqa: E402

fmt = lambda q: f"{q['est']:+.2f} [{q['ci95'][0]:.2f}, {q['ci95'][1]:.2f}]"  # noqa: E731
FIRST, FURTHER = V.SETS


def keep(part, R):
    OUT.mkdir(exist_ok=True); f = OUT / "analysis.json"; d = json.load(open(f)) if f.exists() else {}; d[part] = R; json.dump(d, open(f, "w"), indent=1)


def rates():
    P = load(); oth = []
    for w in (0, 1):
        out, K, D = V.gtex_single(w); o = V.other_calls(out, K, ()); o = o[(o.source_e == "eother") & o.single].set_index("studyLocusId").called; oth.append(P[P.set == V.SETS[w]].studyLocusId.map(o))
    P["other"] = pd.concat(oth).reindex(P.index); B = A.Boot(P.assign(gene=P.g)); w = (P.called != P.gene).to_numpy(); n = (P.nearest != P.gene).to_numpy(); one = P.other.notna().to_numpy(); same = (P.other == P.called).to_numpy(); s = P.support.to_numpy(); R = {}
    for nm, k in (("all studies", np.ones(len(P), bool)), ("first two studies", (P.set == FIRST).to_numpy()), ("further studies", (P.set == FURTHER).to_numpy())):
        a, b = B.m(w, k), B.m(n, k); R[nm] = {"signals": int(k.sum()), "wrong": int((w & k).sum()), "wrong, %": A.ci(a), "nearest gene wrong, %": A.ci(b), "difference": A.ci(a - b),
            "wrong, others name one gene": int((w & k & one).sum()), "of these, the same wrong gene": int((w & k & one & same).sum()), "wrong call repeated where the others name one gene, %": A.ci(B.m(same, w & k & one)), "right call repeated where the others name one gene, %": A.ci(B.m(same, ~w & k & one)),
            "wrong calls that at least one other cohort supports": int((w & k & (s > 0)).sum()), "the same, %": A.ci(B.m(s > 0, w & k)), "right calls that at least one other cohort supports, %": A.ci(B.m(s > 0, ~w & k)), "wrong, no supporting cohort, %": A.ci(B.m(w, k & (s == 0))), "wrong, one supporting cohort, %": A.ci(B.m(w, k & (s == 1))), "change from none to one supporting cohort": A.ci(B.m(w, k & (s == 1)) - B.m(w, k & (s == 0)))}
    k = (P.set == FIRST).to_numpy() & (P.strongest == True).to_numpy(); a, b = B.m(w, k), B.m(n, k); R["first two studies, strongest signal of each protein"] = {"signals": int(k.sum()), "wrong, %": A.ci(a), "nearest gene wrong, %": A.ci(b), "difference": A.ci(a - b)}  # noqa: E712
    L = pd.read_parquet(V.S1 / "loci.parquet", columns=["gene", "seen"]); R["first two studies, signals of genes seen in the exploratory analysis (left out)"] = {"signals": int(L.seen.sum()), "genes": int(L.gene[L.seen].nunique())}
    for k, v in R.items():
        print(k, {a: (fmt(b) if isinstance(b, dict) else b) for a, b in v.items()})
    keep("rates", R)


def frame(which):
    """cS2G at the GTEx calls of one set: rows, picks, and the strict-truth flag."""
    out, K, D = V.gtex_single(which); Z = V.picks(out); L = pd.read_parquet(out / "loci.parquet", columns=["studyLocusId", "cod_true"]).drop_duplicates("studyLocusId").set_index("studyLocusId").cod_true; c = K.K.iloc[D.rc.to_numpy()]
    D["strict"] = (D.studyLocusId.map(L).to_numpy() <= .01) & (c.pip_alter.to_numpy() <= .01) & ~c.para.to_numpy(bool); D["set"] = V.SETS[which]; D["wrong"] = (D.rc != D.rt).to_numpy(); z = Z["cs2g"]; D["a1"], D["a0"] = z["FULL_answers"][D.li], z["noGTEX_answers"][D.li]; return D, Z, K


def silence():
    R = {}; cols = ["set", "gene", "chromosome", "position"]
    G = [frame(w)[:2] for w in (0, 1)]; D = pd.concat([d for d, _ in G], ignore_index=True); D["block"] = V.pooled_blocks(D); B = A.Boot(D.assign(gene=D.set + "|" + D.gene))
    g = [(A.gains(Z, d, V.CELL), d) for d, Z in G]; m = lambda c, z: np.concatenate([(x[c + "1"] * (d.a1.to_numpy()[:, None] if z else 1) - x[c + "0"] * (d.a0.to_numpy()[:, None] if z else 1)) for x, d in g])  # noqa: E731
    for nm, z in (("nearest gene answers at silent loci", False), ("silent loci earn no credit", True)):
        c, t = m("c", z), m("t", z); R[nm] = {}
        for s, k in (("all studies", np.ones(len(D), bool)), ("first two studies", (D.set == FIRST).to_numpy()), ("further studies", (D.set == FURTHER).to_numpy())):
            a, b = B.m(c, k), B.m(t, k); R[nm][s] = {"signals": int(k.sum()), "reported": A.ci(a), "by the encoding gene": A.ci(b), "overstatement": A.ci(a - b)}
    R["cS2G answers, % of signals, with and without GTEx evidence"] = [100 * float(D.a1.mean()), 100 * float(D.a0.mean())]; E = [V.eligible(w) for w in (0, 1)]; Q = pd.concat([d for d, _ in E], ignore_index=True); Q["block"] = V.pooled_blocks(Q); B = A.Boot(Q.assign(gene=Q.set + "|" + Q.gene))
    for nm, z in (("nearest gene answers at silent loci", True), ("silent loci earn no credit", False)):
        J = [V.judges(d, Z, z) for d, Z in E]; o, t = (np.concatenate([j[c] for j in J]) for c in ("O", "T")); a, b = B.m(o), B.m(t); R[nm]["labels of other cohorts"] = {"signals": len(Q), "reported": A.ci(a), "by the encoding gene": A.ci(b), "overstatement": A.ci(a - b)}
    for k, v in R.items():
        print(k, {a: {x: (fmt(y) if isinstance(y, dict) else y) for x, y in b.items()} for a, b in v.items()} if isinstance(v, dict) else v)
    keep("silence", R)


def l2g(which, src, arm):
    """L2G at the single calls of one source; which 0: first two studies (new genes), 1: EPIC and MESA signals that L2G can score, with the filters of the published replication sample."""
    out = V.S1 if which == 0 else V.S2; K = V.cand(out); L = pd.read_parquet(out / "loci.parquet"); D = pd.read_parquet(out / "calls.parquet"); D = D[(D.source_e == src) & D.single]; z = np.load(out / "picks_l2g.npz"); sl = z["sl"].astype(str)
    if which == 0:
        D = D.merge(L.loc[~L.seen, ["studyLocusId", "gene", "chromosome", "position", "cod_true"]], on="studyLocusId"); C = K.K; row = K.row
    else:
        L["multi"], pairs = V.multi_and_named(K, L); L = L[L.study.isin(V.ALL4) & ~L.multi]; D = D[D.studyLocusId.isin(set(sl))].merge(L[["studyLocusId", "gene", "chromosome", "position", "cod_true"]], on="studyLocusId"); D = D[[(a, b) not in pairs for a, b in zip(D.gene, D.called)]]; C = pd.read_parquet(out / "in_l2g/cand.parquet"); ix = pd.Series(np.arange(len(C)), index=pd.MultiIndex.from_arrays([C.studyLocusId, C.gene])); row = lambda s, g: ix.reindex(pd.MultiIndex.from_arrays([s, g])).fillna(-1).astype(int).to_numpy()  # noqa: E731
    D = D.reset_index(drop=True); D["li"] = pd.Series(np.arange(len(sl)), index=sl).loc[D.studyLocusId].to_numpy(); D["rt"], D["rc"] = row(D.studyLocusId, D.truth), row(D.studyLocusId, D.called); D = D[z["BASE|0"][D.li] >= 0].reset_index(drop=True); assert (D.rc >= 0).all() and (D.rt >= 0).all(); c = C.iloc[D.rc.to_numpy()]
    D["strict"] = (D.cod_true.to_numpy() <= .01) & (c.pip_alter.to_numpy() <= .01) & ~c.para.to_numpy(bool); D["set"] = V.SETS[which]; D["wrong"] = (D.rc != D.rt).to_numpy(); return D, A.gains({"l2g": {a: z[a] for a in z.files}}, D, ("l2g", "BASE", arm, src))


def flames():
    D, _, K = frame(0); z = np.load(V.S1 / "picks_flames.npz"); assert (z["sl"].astype(str) == K.sl).all(); D = D[z["FULL"][D.li] >= 0].reset_index(drop=True); return D, A.gains({"flames": {a: z[a] for a in z.files}}, D, ("flames", "FULL", "noGTEX", "gtex"))


def wrong():
    R = {}; M = {"L2G, eQTL features": [l2g(w, "eqtl", "noE") for w in (0, 1)], "L2G, sQTL features": [l2g(w, "sqtl", "noS") for w in (0, 1)], "cS2G, GTEx evidence": [(d, A.gains(Z, d, V.CELL)) for d, Z, _ in (frame(0), frame(1))], "FLAMES without MAGMA, GTEx evidence": [flames()]}
    for nm, parts in M.items():
        D = pd.concat([d for d, _ in parts], ignore_index=True); D["block"] = V.pooled_blocks(D); B = A.Boot(D.assign(gene=D.set + "|" + D.gene)); o = {k: np.concatenate([g[k] for _, g in parts]) for k in ("c1", "c0", "t1", "t0")}; C, T = o["c1"] - o["c0"], o["t1"] - o["t0"]; R[nm] = {}
        for s, k in (("all studies", np.ones(len(D), bool)), ("first two studies", (D.set == FIRST).to_numpy()), ("further studies", (D.set == FURTHER).to_numpy())):
            for t, q in (("", np.ones(len(D), bool)), (", strict truth", D.strict.to_numpy(bool))):
                x = k & q & D.wrong.to_numpy(bool); y = k & q & ~D.wrong.to_numpy(bool)
                if x.sum() < 20 or (nm.startswith("FLAMES") and s != "first two studies"):
                    continue
                a, b, r = B.m(C, x), B.m(T, x), B.m(T, y); e = R[nm][s + t] = {"signals with a single call": int((k & q).sum()), "wrong calls": int(x.sum()), "genes": int(D.gene[x].nunique()), "gain recorded by the label from the call": A.ci(a), "gain by the encoding gene": A.ci(b), "difference": A.ci(a - b), "names the called gene with the evidence, %": A.ci(B.m(o["c1"], x)), "names the called gene without it, %": A.ci(B.m(o["c0"], x)), "names the encoding gene with the evidence, %": A.ci(B.m(o["t1"], x)), "names the encoding gene without it, %": A.ci(B.m(o["t0"], x)), "gain at right calls": A.ci(r)}
                print(f"{nm:36s} {s + t:32s} wrong {e['wrong calls']:4d} genes {e['genes']:3d} | label from the call {fmt(e['gain recorded by the label from the call'])} | encoding gene {fmt(e['gain by the encoding gene'])} | right calls {fmt(e['gain at right calls'])}")
        if nm.startswith("cS2G"):  # the same when loci at which cS2G is silent earn no credit
            z = lambda c, a: o[c] * D[a].to_numpy(float)[:, None]; x = D.wrong.to_numpy(bool); R[nm]["all studies, silent loci earn no credit"] = {"gain recorded by the label from the call": A.ci(B.m(z("c1", "a1") - z("c0", "a0"), x)), "gain by the encoding gene": A.ci(B.m(z("t1", "a1") - z("t0", "a0"), x))}; print("   silent loci earn no credit", {k: fmt(v) for k, v in R[nm]["all studies, silent loci earn no credit"].items()})  # noqa: E731
    keep("wrong", R)


def strength():
    P = load(); g = []
    for out in (V.S1, V.S2):
        c = pd.read_parquet(out / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4", "tissue"]); c = c[(c.kind == "eqtl") & (c.project == "GTEx") & c.cis & (c.h4 >= .8)]; g.append(c.groupby(["studyLocusId", "geneId"]).agg(tissues=("tissue", "nunique"), h4=("h4", "max")))
    g = pd.concat(g); m = g.reindex(pd.MultiIndex.from_arrays([P.studyLocusId, P.called])); P["tissues"], P["h4"] = m.tissues.to_numpy(), m.h4.to_numpy(); assert P.tissues.notna().all(); B = A.Boot(P.assign(gene=P.g)); w = (P.called != P.gene).to_numpy(); s = P.support.to_numpy(); lo, hi = s <= 1, s >= 4
    P["by tissues"] = pd.cut(P.tissues, [0, 1, 3, 9, 99], labels=["1", "2-3", "4-9", "10 or more"]).astype(str); q = P.h4.quantile([.25, .5, .75]).tolist(); P["by posterior"] = pd.cut(P.h4, [0, *q, 1.01], labels=["lowest quarter", "second", "third", "highest quarter"]).astype(str); P["by both"] = P["by tissues"] + " | " + np.where(P.h4 >= P.h4.median(), "upper half", "lower half"); wt = 1 / P.g.map(P.g.value_counts()); R = {"quartiles of the highest posterior": q, "rank correlation of support with tissues and posterior": [float(P.support.corr(P[c], "spearman")) for c in ("tissues", "h4")]}

    def standard(col, a, b):
        """Difference in the share of wrong calls between rows b and rows a, within the strata of col, averaged with the strata's share of all calls (strata with at least 20 calls on both sides)."""
        tot = 0; W = 0; o = {}
        for v in sorted(P[col].unique()):
            k = (P[col] == v).to_numpy()
            if min((k & a).sum(), (k & b).sum()) < 20:
                o[v] = {"calls": [int((k & a).sum()), int((k & b).sum())]}; continue
            x, y = B.m(w, k & a), B.m(w, k & b); z = float(wt[k].sum()); tot = tot + z * (y - x); W += z; o[v] = {"calls": [int((k & a).sum()), int((k & b).sum())], "wrong, %": [A.ci(x), A.ci(y)], "difference": A.ci(y - x)}
        return {"strata": o, "share of all calls in the strata used": W / float(wt.sum()), "difference, averaged over the strata": A.ci(tot / W)}
    R["crude: four or more against at most one supporting cohort"] = A.ci(B.m(w, hi) - B.m(w, lo))
    for c in ("by tissues", "by posterior", "by both"):
        R["support " + c] = standard(c, lo, hi)
    P["by support"] = P.bin; t = P.tissues.to_numpy(); R["crude: four or more against one GTEx tissue"] = A.ci(B.m(w, t >= 4) - B.m(w, t == 1)); R["tissues by support"] = standard("by support", t == 1, t >= 4)
    n = (P.nearest != P.gene).to_numpy(); first = (P.set == FIRST).to_numpy(); R["call against the nearest gene, by GTEx tissues"] = N_ = {}
    for nm, k in (("1", t == 1), ("2-3", (t >= 2) & (t <= 3)), ("4-9", (t >= 4) & (t <= 9)), ("10 or more", t >= 10), ("4 or more", t >= 4), ("4 or more, first two studies", (t >= 4) & first), ("4 or more, further studies", (t >= 4) & ~first), ("4 or more, at most one supporting cohort", (t >= 4) & lo), ("4 or more, no supporting cohort", (t >= 4) & (s == 0)), ("4 or more, four or more supporting cohorts", (t >= 4) & hi), ("fewer than 4, four or more supporting cohorts", (t < 4) & hi)):
        a, b = B.m(w, k), B.m(n, k); N_[nm] = {"signals": int(k.sum()), "wrong, %": A.ci(a), "nearest gene wrong, %": A.ci(b), "call minus nearest gene": A.ci(a - b)}; print("  tissues", nm, int(k.sum()), fmt(N_[nm]["wrong, %"]), fmt(N_[nm]["nearest gene wrong, %"]), fmt(N_[nm]["call minus nearest gene"]))
    for k, v in R.items():
        if k == "call against the nearest gene, by GTEx tissues":
            continue
        print(k, fmt(v) if isinstance(v, dict) and "est" in v else v if not isinstance(v, dict) else (fmt(v["difference, averaged over the strata"]), round(v["share of all calls in the strata used"], 2), {a: (b["calls"], [round(x["est"], 1) for x in b["wrong, %"]], fmt(b["difference"])) if "difference" in b else b["calls"] for a, b in v["strata"].items()}))
    keep("strength", R)


def mr():
    sys.path.insert(0, str(HERE.parents[1] / "v173_mr_steps")); import v173_01_steps as S; import v173_03_disease as Q  # noqa: E401,E402
    R = {}

    def aside(B, x, lab, kept):
        """x: the picks of the protocol; kept: which rows the step keeps. Share of wrong and of right picks set aside, every gene once."""
        w = (x.pick != x[lab]).to_numpy(); d = ~np.asarray(kept, bool); a, b = B.share(x[lab][w], x.cluster[w], d[w]), B.share(x[lab][~w], x.cluster[~w], d[~w]); return {"picks": len(x), "wrong": int(w.sum()), "wrong, set aside": int((w & d).sum()), "right": int((~w).sum()), "right, set aside": int((~w & d).sum()), "wrong picks set aside, %": S.ci(a), "right picks set aside, %": S.ci(b), "difference": S.ci(a - b)}
    A_, N, _, P, _ = S.data(); B = S.Boot(A_.cluster.unique()); x = P["base (F77)"].reset_index(drop=True); key = list(zip(x.study, x.assay))
    for nm, s in (("colocalisation", "coloc"), ("replication in GTEx", "replicated"), ("colocalisation, rule of Storm et al.", "coloc, rule of Storm 2021"), ("druggable genes", "druggable"), ("all three steps", "all steps")):
        y = P[s].set_index(["study", "assay"]).pick; k = [i in y.index for i in key]; R["protein assays: " + nm] = aside(B, x, "egene", k); j = [i for i in range(len(x)) if k[i]]; R["protein assays: " + nm]["picks that change among those kept"] = int(sum(y[key[i]] != x.pick[i] for i in j)); R["protein assays: " + nm]["wrong among those kept, after the step"] = int(sum(y[key[i]] != x.egene[i] for i in j))
    L, N, _, _ = Q.data(); B = S.Boot(np.sort(pd.read_parquet(RES / "v153_disease_mr/loci.parquet", columns=["cluster"]).cluster.unique())); x, y = Q.pick(N, L).reset_index(drop=True), Q.pick(N[N.coloc], L).set_index("id").pick; k = x.id.isin(y.index).to_numpy(); R["disease and trait loci: colocalisation"] = aside(B, x, "lab", k); R["disease and trait loci: colocalisation"]["picks that change among those kept"] = int((x.id[k].map(y) != x.pick[k]).sum()); R["disease and trait loci: colocalisation"]["wrong among those kept, after the step"] = int((x.id[k].map(y) != x.lab[k]).sum())
    for k, v in R.items():
        print(k, {a: (fmt(b) if isinstance(b, dict) else b) for a, b in v.items()})
    keep("mr", R)


def shared():
    sys.path[:0] = [str(HERE.parents[1] / "v169_several_calls"), str(REPO / "code/1_core/v100_v104_corrected_pipeline")]; import v169_02_analysis as v; from v102_lib import gene_clusters  # noqa: E401,E402
    L = pd.read_parquet(v.OUT / "loci.parquet"); S = v.stored(v.OUT); N = v.native(set(L.id[L.set == "E"])); o = pd.read_parquet(RES / "v168_why_differ/old_loci.parquet").assign(set="O1"); n = pd.read_parquet(RES / "v164_new_loci/calls.parquet"); n = n[n.call_any.notna()].assign(set="N1"); L["called"] = [list(x) for x in L.called]; o = o.assign(callA=o.call_any, called=[[g] for g in o.call_any]); n = n.assign(callA=n.call_any, called=[[g] for g in n.call_any])
    c = ["id", "set", "chromosome", "pos", "gene", "callA", "called"]; T = pd.concat([L[c], o[c], n[c]], ignore_index=True); s = T.assign(i=range(len(T)), p=T.pos.astype(int)).sort_values(["chromosome", "p"]); b = (s.chromosome != s.chromosome.shift()) | (s.p - s.p.shift() >= 1_000_000); T.loc[s.i.to_numpy(), "bp"] = b.cumsum().to_numpy(); T["block"] = gene_clusters([[f"b{int(x)}", y, z] for x, y, z in zip(T.bp, T.gene, T.callA)]); S8 = v.stored(RES / "v168_why_differ")
    how = {"E": N, "N": S["25"], "O1": v.native(set(o.id)), "N1": S8["25"]}; R = {}; one = np.ones(len(T), bool); ci = lambda x: {"est": float(x[0]), "ci95": [float(x[1]), float(x[2])]}  # noqa: E731
    for m in v.MEAS:
        for nm, a in (("the strongest call supplies the label", ()), ("all called genes share the credit", ("called",))):
            p = v.gains(T, how, m, *a); e = v.est({"A": p[0], "B": p[1], "O": p[0] - p[1]}, T, one, 5000); R[f"{m}: {nm}"] = {"loci": len(T), "genes": int(T.gene.nunique()), "reported": ci(e["A"]), "by QTL-free labels": ci(e["B"]), "overstatement": ci(e["O"])}; print(m, nm, {k: fmt(x) if isinstance(x, dict) else x for k, x in R[f"{m}: {nm}"].items()})
    keep("shared", R)


def models():
    sys.path.insert(0, str(HERE.parents[1] / "v175_two_benchmarks")); import v175_01_two as v  # noqa: E402
    D, C = v.load(); s = D.sort_values(["chromosome", "position"]); b = ((s.chromosome != s.chromosome.shift()) | (s.position - s.position.shift() >= 1_000_000)).cumsum() - 1; D["b"] = b.reindex(D.index); nb = int(D.b.max()) + 1; r = np.random.default_rng(175); W = r.multinomial(nb, np.ones(nb) / nb, v.NB).astype(np.float32); nf = C["QTL"].shape[0]; F = r.integers(nf, size=(v.NB, nf)); near = [x if isinstance(x, str) else (x[0] if len(x) else "") for x in D.body]; NG = (np.array(near) == D.gene.to_numpy(str))[None, :]; R = {}

    def acc(q, k):
        x = D[k]; w = 1 / x.gene.map(x.gene.value_counts()).to_numpy(float); n = W @ np.bincount(x.b, w, nb); t = np.stack([W @ np.bincount(x.b, w * z[k], nb) for z in q], 1); return np.r_[100 * float((q[:, k] * w).sum() / (len(q) * w.sum())), 100 * (np.take_along_axis(t, F, 1).mean(1) if len(q) > 1 else t[:, 0]) / n]
    for nm, types in (("labels built from QTL calls", v.SHARED), ("QTL-free labels", v.FREE)):
        k = D.type.isin(types).to_numpy(); a, c, n = acc(C["QTL"], k), acc(C["FREE_ALL"] if types == v.SHARED else C["FREE"], k), acc(NG, k); R[nm] = {"loci (rows)": int(k.sum()), "trained on QTL-derived labels, minus nearest gene": A.ci(a - n), "trained on QTL-free labels, minus nearest gene": A.ci(c - n)}; print(nm, {x: fmt(y) if isinstance(y, dict) else y for x, y in R[nm].items()})
    z = np.load(RES / "v132_training_cost/data_l2g.npz", allow_pickle=True); f = [str(x) for x in z["feats"]]; call = z["X"][:, [f.index(x) for x in ("eQtlColocH4Maximum", "sQtlColocH4Maximum", "pQtlColocH4Maximum")]].max(1) >= .8; M = pd.DataFrame({"studyLocusId": np.repeat(z["sl"].astype(str), z["n"])[call], "gene": z["gene"].astype(str)[call]})  # genes with a QTL colocalisation at the locus
    pair = set(zip(M.studyLocusId, M.gene)); some = M.groupby("studyLocusId").gene.nunique(); free = D.type.isin(v.FREE).to_numpy(); assert D.studyLocusId[free].isin(set(z["sl"].astype(str))).all(); own = np.array([x in pair for x in zip(D.studyLocusId, D.gene)]); oth = (D.studyLocusId.map(some).fillna(0).to_numpy() - own) > 0; w = np.zeros(len(D)); w[free] = 1 / D.gene[free].map(D.gene[free].value_counts()).to_numpy(float)
    for nm, k in (("only the labelled gene has a QTL", own & ~oth), ("the labelled gene and others have a QTL", own & oth), ("only other genes have a QTL", ~own & oth), ("no gene has a QTL", ~own & ~oth)):
        k = k & free; a, c = acc(C["QTL"], k), acc(C["FREE"], k); R["QTL-free labels"][nm] = {"loci (rows)": int(k.sum()), "genes": int(D.gene[k].nunique()), "share of loci, every gene once, %": 100 * float(w[k].sum() / w.sum()), "trained on QTL-derived labels, %": A.ci(a), "trained on QTL-free labels, %": A.ci(c), "difference": A.ci(a - c)}; print("  ", nm, {x: fmt(y) if isinstance(y, dict) else y for x, y in R["QTL-free labels"][nm].items()})
    keep("models", R)


def mixture():
    d = RES / "v132_training_cost"; z = np.load(d / "unit_credit_xgb.npz", allow_pickle=True); E, arms, ev = z["E"], [str(a) for a in z["arms"]], [str(a) for a in z["ev"]]; U = pd.read_parquet(d / "units_l2g.parquet").iloc[z["unit"]].reset_index(drop=True); cl, i = np.unique(U.cl, return_inverse=True); g = np.random.default_rng(176); W = g.multinomial(len(cl), np.full(len(cl), 1 / len(cl)), 5000).astype(np.float32); S = g.multinomial(E.shape[0], np.full(E.shape[0], 1 / E.shape[0]), 5000) / E.shape[0]; R = {}; free = U.type.isin(["BURDEN", "CRISPRI", "METAB"]).to_numpy()
    for share, arm in ((0, "LITTLE"), (10, "MIX10"), (25, "MIX25"), (50, "MIX50"), (75, "MIX75"), (100, "QTL")):
        R[str(share)] = {}
        for nm, e, k in (("benchmark built from QTL calls", "own", ~free), ("QTL-free labels", "real", free)):
            x = E[:, arms.index(arm), ev.index(e)]; q = k & np.isfinite(x).all(0); t = np.stack([np.bincount(i[q], v[q], len(cl)) for v in x], 1); n = np.bincount(i[q], minlength=len(cl)); R[str(share)][nm] = A.ci(np.r_[100 * x[:, q].mean(), 100 * ((W @ t) * S).sum(1) / (W @ n)]) | {"gene and label pairs": int(q.sum()), "genes": int(U.gene[q].nunique())}
        print(share, {a: (fmt(b), b["gene and label pairs"], b["genes"]) for a, b in R[str(share)].items()})
    keep("mixture", R)


if __name__ == "__main__":
    for p in sys.argv[1:] or ("rates", "silence", "wrong", "strength", "mr", "shared", "models", "mixture"):
        print("==", p); globals()[p]()
    print("finished")
