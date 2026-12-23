"""v177_01 -- two checks of the results at protein signals. Uses stored calls and picks; no model is fitted.
donors   F97 counts the eQTL Catalogue projects that support a GTEx call, but some projects share donors. QUESTION: does a call backed by four or more cohorts still beat the nearest gene when projects that share donors, or that recruited
         at the same biobank or centre and so may share them, count once? Same signals, weights, bins and bootstrap as F97; also the comparison within strata of breadth and strength (F102) and the labels kept by support (F97, part 2).
         Counts against the published sentence: an interval of 'call minus nearest gene' at four or more groups that reaches zero.
credit   F101 gives the gain that a benchmark built from the calls records at wrong calls, and the gain at right calls. QUESTION: is the evidence credited with more where the call is wrong than where it is right? Difference of the two, with interval; for cS2G under both rules for loci at which it
         names no gene (the nearest gene answers, or such loci earn no credit).

Groups, read in the papers of the projects (PMIDs in GROUPS): HipSci lines are used by Alasoo_2018 and Schwartzentruber_2018 ('obtained from the HipSci project'); HipSci and BLUEPRINT recruited through the NIHR Cambridge BioResource and
Bossini-Castillo_2019 through NHS Blood and Transplant in Cambridge and Oxford; Kasela_2017 and Lepik_2017 are samples of the Estonian Biobank; Fairfax_2012, Fairfax_2014, Naranbhai_2015 ('substudy of our previously reported work',
Oxford Biobank) and Gilchrist_2021 come from one group in Oxford; BrainSeq and the NIMH part of CommonMind took brains from the medical examiners of the District of Columbia and northern Virginia; Aygun_2021 and Walker_2019 use prenatal
cortex. 'Documented' keeps only the pairs whose papers or biobank show shared donors (HipSci lines, Estonian Biobank, the Oxford studies). GTEx recruited deceased donors of its own; no other project reports GTEx donors.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v177_donor_groups/ (F105).
  Inputs: results/{v136_real_errors,v138_replication,v171_agreement}; Data/pqtl_epic_norfolk_zenodo_7576293 (assay list).
  Run: .venv/bin/python -P code/4_consequences/v177_donor_groups/v177_01_analysis.py [donors] [credit]  (default: both; memory cap 5 GB)
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; HERE = Path(__file__).resolve(); REPO = HERE.parents[3]; OUT = REPO / "results/v177_donor_groups"
sys.path[:0] = [str(HERE.parents[1] / d) for d in ("v176_wrong_calls", "v171_agreement", "v152_second_source")]
import v176_01_analysis as W6  # noqa: E402
from v171_01_agreement import A, EDGES, V, load  # noqa: E402

GROUPS = {
    "Cambridge volunteers": {"HipSci": 28489815, "Alasoo_2018": 29379200, "Schwartzentruber_2018": 29229984, "BLUEPRINT": 27863251, "Bossini-Castillo_2019": 35591976},
    "Oxford volunteers": {"Fairfax_2012": 22446964, "Fairfax_2014": 24604202, "Naranbhai_2015": 26151758, "Gilchrist_2021": 35835762},
    "Estonian Biobank": {"Kasela_2017": 28248954, "Lepik_2017": 28922377},
    "brains from medical examiners in Washington and Virginia": {"BrainSeq": 30050107, "CommonMind": 31551426},
    "prenatal cortex": {"Aygun_2021": 34416157, "Walker_2019": 31626773},
}
DOCUMENTED = {"HipSci lines": ["HipSci", "Alasoo_2018", "Schwartzentruber_2018"], "Oxford volunteers": list(GROUPS["Oxford volunteers"]), "Estonian Biobank": list(GROUPS["Estonian Biobank"])}
STRICT = {p: g for g, m in GROUPS.items() for p in m}; DOC = {p: g for g, m in DOCUMENTED.items() for p in m}; fmt = W6.fmt


def keep(part, R):
    OUT.mkdir(exist_ok=True); f = OUT / "analysis.json"; d = json.load(open(f)) if f.exists() else {}; d[part] = R; json.dump(d, open(f, "w"), indent=1)


def naming(P):
    """Long table: signal, other bulk project that names the called gene (rule of every call of the project), and the GTEx breadth and strength of the call."""
    s, g = [], []
    for out in (V.S1, V.S2):
        c = pd.read_parquet(out / "coloc.parquet", columns=["studyLocusId", "geneId", "kind", "project", "cis", "h4", "tissue"]); c = c[(c.kind == "eqtl") & c.cis & (c.h4 >= .8)]; c = c.merge(P[["studyLocusId", "called"]], left_on=["studyLocusId", "geneId"], right_on=["studyLocusId", "called"])
        s.append(c.loc[c.project != "GTEx", ["studyLocusId", "project"]].drop_duplicates()); g.append(c[c.project == "GTEx"].groupby("studyLocusId").agg(tissues=("tissue", "nunique"), h4=("h4", "max")))
    return pd.concat(s, ignore_index=True), pd.concat(g)


def donors():
    P = load(); s, g = naming(P); allp = sorted(set().union(*[set(pd.read_parquet(o / "coloc.parquet", columns=["project", "kind"]).query("kind == 'eqtl'").project) for o in (V.S1, V.S2)]) - {"GTEx"}); assert len(allp) == 34 and set(STRICT) <= set(allp)
    count = lambda m: P.studyLocusId.map(s.assign(x=s.project.map(m).fillna(s.project)).groupby("studyLocusId").x.nunique()).fillna(0).astype(int).to_numpy()  # noqa: E731
    N = {"projects": P.support.to_numpy(), "donor groups": count(STRICT), "documented sharing only": count(DOC)}; assert (count({}) == N["projects"]).all()
    B = A.Boot(P.assign(gene=P.g)); w, n = (P.called != P.gene).to_numpy(), (P.nearest != P.gene).to_numpy(); first = (P.set == V.SETS[0]).to_numpy(); al = np.ones(len(P), bool)
    m = g.reindex(P.studyLocusId); t, h = m.tissues.to_numpy(), m.h4.to_numpy(); assert np.isfinite(t).all(); st = pd.cut(t, [0, 1, 3, 9, 99], labels=["1", "2-3", "4-9", "10 or more"]).astype(str) + np.where(h >= np.median(h), " | upper half", " | lower half"); wt = (1 / P.g.map(P.g.value_counts())).to_numpy()
    R = {"cohorts": {"projects": 34, "donor groups": len({STRICT.get(p, p) for p in allp}), "documented sharing only": len({DOC.get(p, p) for p in allp})}, "groups": {a: list(b) for a, b in GROUPS.items()}, "signals": len(P), "calls with four or more supporting projects": int((N["projects"] >= 4).sum()), "of these, four or more donor groups": int(((N["projects"] >= 4) & (N["donor groups"] >= 4)).sum())}

    def row(k):
        a, b = B.m(w, k), B.m(n, k); return {"signals": int(k.sum()), "genes": int(P.g[k].nunique()), "wrong, %": A.ci(a), "nearest gene wrong, %": A.ci(b), "call minus nearest gene": A.ci(a - b)}

    def strata(lo, hi):
        tot, W = 0, 0.
        for v in np.unique(st):
            k = st == v
            if min((k & lo).sum(), (k & hi).sum()) >= 20:
                z = float(wt[k].sum()); tot = tot + z * (B.m(w, k & hi) - B.m(w, k & lo)); W += z
        return {"share of calls used, %": 100 * W / float(wt.sum()), "difference": A.ci(tot / W)}
    for nm, x in N.items():
        q = R[nm] = {b: row((x >= lo) & (x <= hi)) for lo, hi, b in EDGES} | {"4 or more": row(x >= 4), "4 or more, first two studies": row((x >= 4) & first), "4 or more, further studies": row((x >= 4) & ~first)}
        q["four or more against at most one, within strata of breadth and strength"] = strata(x <= 1, x >= 4); q["change from one to eight or more"] = A.ci(B.m(w, x >= 8) - B.m(w, x == 1)); print(nm, R["cohorts"][nm])
        for b, v in q.items():
            print("   ", b, "|", f"{v['signals']} signals, wrong {fmt(v['wrong, %'])}, nearest {fmt(v['nearest gene wrong, %'])}, call minus nearest {fmt(v['call minus nearest gene'])}" if "signals" in v else fmt(v.get("difference", v)))
    # labels kept by support: overstatement of GTEx evidence in cS2G (F97, part 2), with donor groups; the same signals and order as v171_03
    D, X = [], []
    for i in (0, 1):
        out, K, d = V.gtex_single(i); Z = V.picks(out); a, b = (A.gains(Z, d.assign(rc=d[c]), V.CELL) for c in ("rc", "rt")); d["set"] = V.SETS[i]; D.append(d); X.append((a["c1"] - a["c0"]) - (b["c1"] - b["c0"]))
    D = pd.concat(D, ignore_index=True); D["gene"] = D.set + "|" + D.gene; D["block"] = V.pooled_blocks(D); BL = A.Boot(D); o = np.concatenate(X); assert (D.studyLocusId.to_numpy() == P.studyLocusId.to_numpy()).all()
    for nm, x in N.items():
        R[nm]["overstatement in cS2G, labels backed by eight or more"] = {"signals": int((x >= 8).sum())} | A.ci(BL.m(o, x >= 8)); print(nm, "labels backed by 8 or more", fmt(R[nm]["overstatement in cS2G, labels backed by eight or more"]))
    print({k: R[k] for k in ("cohorts", "signals", "calls with four or more supporting projects", "of these, four or more donor groups")}, "all", al.sum()); keep("donors", R)


def credit():
    M = {"L2G, eQTL features": [W6.l2g(i, "eqtl", "noE") for i in (0, 1)], "L2G, sQTL features": [W6.l2g(i, "sqtl", "noS") for i in (0, 1)], "cS2G, GTEx evidence": [(d, A.gains(Z, d, V.CELL)) for d, Z, _ in (W6.frame(0), W6.frame(1))], "FLAMES without MAGMA, GTEx evidence": [W6.flames()]}; R = {}
    for nm, parts in M.items():
        D = pd.concat([d for d, _ in parts], ignore_index=True); D["block"] = V.pooled_blocks(D); B = A.Boot(D.assign(gene=D.set + "|" + D.gene)); x = D.wrong.to_numpy(bool); one = lambda d: np.ones((len(d), 1))  # noqa: E731
        for rule, u, v in (("", one, one),) + ((("; silent loci earn no credit", lambda d: d.a1.to_numpy(float)[:, None], lambda d: d.a0.to_numpy(float)[:, None]),) if nm.startswith("cS2G") else ()):
            C = np.concatenate([g["c1"] * u(d) - g["c0"] * v(d) for d, g in parts]); a, r = B.m(C, x), B.m(C, ~x)
            q = R[nm + rule] = {"wrong calls": int(x.sum()), "right calls": int((~x).sum()), "gain recorded at wrong calls": A.ci(a), "gain recorded at right calls": A.ci(r), "difference": A.ci(a - r)}; print(nm + rule, {k: fmt(w) if isinstance(w, dict) else w for k, w in q.items()})
    keep("credit", R)


if __name__ == "__main__":
    for p in sys.argv[1:] or ("donors", "credit"):
        print("==", p); globals()[p]()
    print("finished")
