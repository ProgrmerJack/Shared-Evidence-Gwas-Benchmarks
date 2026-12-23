"""v126_11 — POST HOC (the outcome of Amendment 33 had been read): can coincidental burden and metabolite labels in the reference explain the headline? Rules of v129 (Amendment 36).
c per trait = sum over the trait's loci in the set of P(a random gene set of the same size names exactly one candidate) / labels observed. (i) FILTER: traits with c <= 0.25 only.
(ii) CORRECTION per type: (gain - c x placebo) / (1 - c); placebo = same contrast on a candidate taken from another trait's gene set (10 draws). CRISPRi has no estimate: c = 0.
(iii) both. Also the c at which the lower bound of the headline reaches 0. Run on the registered labels and on those of Note 33a. Writes corrected/coincidence.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v114_l2g_matrix, v117_swap, v121_where_which, v122_second_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet, Data/ot_gold_standards, Data/ot_l2g_model_25_12, Data/rhea_metabolite_labels.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_11_coincidence.py  (logged runtime 3 min, logs/v126/v126_11_run.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_11_coincidence.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "1_core/v112_independent_labels"), str(Path(__file__).resolve().parents[2] / "3_label_value/v121_where_which")]
import v126_08_corrected as C  # noqa: E402
import v121_00_metabolite_labels as M  # noqa: E402
import v112_01_build as B112  # noqa: E402

H = C.H; NG, TAU = 19_878, 0.25


def gene_sets(U):
    """Per universe row: burden gene set of the trait, metabolite gene set of the trait name (<= 50 genes), and the trait key of each."""
    bu = B112.burden_pairs()[0]; names, ph, chem = M.metabolite_genes(); met = {t: M.trait_name(t) for t in U.trait.dropna().unique()}; g = {}
    for n in set(met.values()) - {None}:
        ids = names.get(n, set()) | names.get("l-" + n, set()); x = set().union(*[chem.get(ph.get(i, i), set()) | chem.get(i, set()) for i in ids]) if ids else set(); g[n] = x if 0 < len(x) <= M.CAP else set()
    return {"burden": (U.efo.to_numpy(), bu), "metabolite": (U.trait.map(met).fillna("").to_numpy(), g)}


def shares(U, keep, GS):
    """trait key -> (expected by chance, observed single-candidate labels) over the loci kept."""
    o = {}; n = U.candidates.str.len().to_numpy(); f = n / NG
    for l, (key, g) in GS.items():
        k = keep if l == "burden" else keep & ~U.studyLocusId.duplicated().to_numpy(); i = np.nonzero(k & np.array([len(g.get(t, ())) > 0 for t in key]))[0]; e = [len(g[key[j]]) * f[j] * (1 - f[j]) ** (len(g[key[j]]) - 1) for j in i]; ob = [len(g[key[j]] & set(U.candidates.iat[j])) == 1 for j in i]
        o[l] = pd.DataFrame({"t": key[i], "e": e, "o": ob}).groupby("t").sum().astype(float)
    return o


def versions(R, Y, keep, sh, GS, tkey, kinds):
    q = R[keep].reset_index(drop=True); lab = q.label.to_numpy(); B = H.Boot(q.cl.to_numpy()); al = np.ones(len(q), bool); c = np.zeros(len(q)); r = np.random.default_rng(77)
    for l in GS:
        i = np.nonzero(lab == l)[0]; t = [tkey[l][(a, b)] for a, b in zip(q.studyLocusId[i], q.efo[i])]; s = sh[l]; c[i] = [min(1.0, s.e[x] / s.o[x]) if x in s.index and s.o[x] > 0 else np.nan for x in t]
    miss = int(np.isnan(c).sum()); c = np.nan_to_num(c, nan=1.0); every = {l: sorted(set().union(*g.values())) for l, (_, g) in GS.items()}; P = []
    for _ in range(10):
        g = q.gene.tolist()
        for l, (_, G) in GS.items():
            E = set(every[l])
            for i in np.nonzero(lab == l)[0]:
                w = [x for x in q.candidates[i] if x in E and x not in G.get(tkey[l][(q.studyLocusId[i], q.efo[i])], ())]; w = w or [x for x in q.candidates[i] if x != q.gene[i]] or [q.gene[i]]; g[i] = w[r.integers(len(w))]
        P.append(g)
    full, red = q.cs_FULL.str.len().to_numpy() > 0, q.cs_noGTEX.str.len().to_numpy() > 0; ex = (full.astype(float) - red) / q.candidates.str.len().to_numpy(); o = {"rows_without_estimate_set_to_1": miss, "chance_share": {l: round(float(c[lab == l].mean()), 3) for l in GS}, "rows_kept_by_filter": {l: [int(((lab == l) & (c <= TAU)).sum()), int((lab == l).sum())] for l in H.REF}}; f = c <= TAU
    nl = np.isin(lab, C.REFL); ky = (q.studyLocusId + "|" + q.efo).to_numpy(); kk = {}
    for nm, ok in (("all", al), ("reference_rows_passing_filter", ~nl | f)):  # same loci, two labels: is the difference made by coincidental reference labels?
        gs = q[np.isin(lab, C.QTL3)].groupby(ky[np.isin(lab, C.QTL3)]).gene.agg(set); gn = q[nl & ok].groupby(ky[nl & ok]).gene.agg(set); b = [x for x in gs.index if x in gn.index]; kk[nm] = {}
        for t_, sel in (("every", b), ("share_a_gene", [x for x in b if gs[x] & gn[x]]), ("disagree", [x for x in b if not gs[x] & gn[x]])):
            z = R[keep].reset_index(drop=True); m_ = np.isin(ky, sel) & (np.isin(lab, C.QTL3) | (nl & ok)); kk[nm][t_] = H.both(z[m_].reset_index(drop=True), {a: v[keep][m_] for a, v in Y.items()}, np.ones(int(m_.sum()), bool))
    o["same_loci"] = kk
    for nm in kinds:
        if nm == "L2G":
            z = np.load(C.OUT / "picks.npz"); D = (Y["FULL"] - Y["NOQTL"])[keep]; sl, code, gene = z["sl"], z["code"], z["gene"]; pos = pd.Series(np.arange(len(code)), index=pd.MultiIndex.from_arrays([sl[code], gene])); ix = pd.Series(np.arange(len(sl)), index=sl).loc[q.studyLocusId].to_numpy(); hit = {}
            for a in ("FULL", "NOQTL"):
                T = np.zeros((len(code), len(H.SEEDS)), np.float32)
                for j, s in enumerate(H.SEEDS):
                    h = z[f"{a}|{s}"]; T[h, j] = 1 / np.bincount(code[h], minlength=len(sl))[code[h]]
                hit[a] = T
            pl = np.zeros_like(D)
            for g in P:
                p = pos.reindex(pd.MultiIndex.from_arrays([q.studyLocusId, g])).fillna(-1).astype(int).to_numpy(); pl += np.where((p >= 0)[:, None], hit["FULL"][np.maximum(p, 0)] - hit["NOQTL"][np.maximum(p, 0)], 0) / len(P)
            mask, own = al, H.SH
        else:
            D = H.credit(q.cs_FULL, q.gene) - H.credit(q.cs_noGTEX, q.gene) - ex; pl = sum(H.credit(q.cs_FULL, g) - H.credit(q.cs_noGTEX, g) - ex for g in P) / len(P); mask, own = full, {"eqtl_gtex": 1}
        s = H.combine(B, D, lab, mask, own)
        def ref(m, correct):  # noqa: E306
            a, b, d = 0.0, 0.0, {}
            for l, w in H.REF.items():
                k = m & (lab == l)
                if k.sum() < 10:
                    return None, {"too_few": l, "rows": int(k.sum())}
                x = B.mean(D, k); ck = float(c[k].mean()) if correct and l in GS else 0.0; y = B.mean(pl, k); v = [(x[i] - ck * y[i]) / (1 - ck) for i in (0, 1)] if ck < 1 else [np.nan, x[1] * np.nan]; d[l] = {**H.est(*v), "c": round(ck, 3), "placebo": round(float(y[0]), 2), "rows": int(k.sum())}; a, b = a + w * v[0], b + w * v[1]
            return (a, b), d
        e = {}
        for v, m, k in (("plain", mask, False), ("filter", mask & f, False), ("correction", mask, True), ("filter_and_correction", mask & f, True)):
            t, d = ref(m, k); e[v] = {"by_type": d}
            if t:
                e[v].update(non_shared=H.est(*t), overstatement=H.est(s[0] - t[0], s[1] - t[1])); e[v]["word"] = H.word(e[v]["overstatement"])
        for cc in np.arange(0, .96, .01):  # same share in burden and metabolite, placebo gain 0: where does the claim stop?
            t = [sum(w * x[i] / (1 - (cc if l in GS else 0)) for l, w, x in [(l, w, B.mean(D, mask & (lab == l))) for l, w in H.REF.items()]) for i in (0, 1)]; lo = H.T.ci(s[1] - t[1])[0]
            if lo <= 0:
                e["share_at_which_lower_bound_reaches_0"] = round(float(cc), 2); break
        o[nm] = e
    return o


def main():
    U = pd.read_parquet(C.OUT / "universe.parquet", columns=["studyLocusId", "efo", "trait", "pubmedId", "biobank", "strict", "candidates"]); GS = gene_sets(U); tkey = {l: dict(zip(zip(U.studyLocusId, U.efo), k)) for l, (k, _) in GS.items()}; res = {}; t = U.trait.astype(str); pa = ((U.pubmedId.isin(C.PAPERS) | t.str.contains(C.NAMED)) & ~t.str.contains(C.NOT)).to_numpy()
    for tag in ("note33a_labels", "registered_labels"):
        if tag == "note33a_labels":
            R, Y, S = C.load(); u = ~pa; bb = U.biobank.where(~U.pubmedId.isin(C.UKB_CONTROLS), "known")
        else:
            H.OUT = C.OUT; R, Y, S = H.load(); u = np.ones(len(U), bool); bb = U.biobank
        st, cl = U.strict.to_numpy(), (bb == "none").to_numpy(); res[tag] = {}
        for s, k in (("strict_clean", st & cl), ("wide_clean", cl), ("strict", st), ("wide", np.ones(len(U), bool))):
            res[tag][s] = versions(R, Y, S[s], shares(U, k & u, GS), GS, tkey, ("L2G", "cS2G_random_expectation_removed")); print(tag, s, json.dumps(res[tag][s]), flush=True)
    json.dump(res, open(C.NEW / "coincidence.json", "w"), indent=1)


if __name__ == "__main__":
    main()
