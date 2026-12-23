"""v125_02 — Amendment 32: do QTL features raise L2G's accuracy on labels this project had never used (v121: protein and metabolite loci)?
Top-1 accuracy with every locus answered (tied picks share the credit). A contrast = model with a family minus the same model without it, mean over 20 paired seeds;
95% intervals resample gene clusters and seeds together (as v117). The base model has no pQTL features on protein loci, where they share evidence with the label.
Modes: --selftest; --counts-only (how often a pick changes; no label is read for it); default. Writes results/v125_qtl_new_labels/{counts,analysis}.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v125_qtl_new_labels/ (F38, F39, F43); amendments named in its code: Amendment 32, Amendment 37.
  Run: .venv/bin/python code/3_label_value/v125_qtl_new_labels/v125_02_analysis.py  (logged runtime 2 s, logs/v125/v125_02.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/19_v125/v125_02_analysis.py
End of reproduction notes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v125_qtl_new_labels"; sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline"))
import v102_lib as V  # noqa: E402

NB, SEED, MARGIN = 5000, 20261232, 2.0
# contrast -> (model with, model without), by kind of locus. 'm' = metabolite, 'p' = protein
CON = {"ALL": {"m": ("FULL", "no_Q"), "p": ("no_P", "no_Q")},          # every QTL family that is not shared with the label
       "EQTL": {"m": ("FULL", "no_E"), "p": ("no_P", "no_PE")}, "SQTL": {"m": ("FULL", "no_S"), "p": ("no_P", "no_PS")},
       "PQTL": {"m": ("FULL", "no_P"), "p": ("FULL", "no_P")},            # clean for metabolites, SHARED for proteins
       "ALL_with_pQTL": {"m": ("FULL", "no_Q"), "p": ("FULL", "no_Q")}, "EQTL_next_to_pQTL": {"m": ("FULL", "no_E"), "p": ("FULL", "no_E")}, "SQTL_next_to_pQTL": {"m": ("FULL", "no_S"), "p": ("FULL", "no_S")},
       "L2G - body": {"m": ("FULL", "body"), "p": ("no_P", "body")}, "no QTL - body": {"m": ("no_Q", "body"), "p": ("no_Q", "body")}, "GEOMVEP - body": {"m": ("GEOMVEP", "body"), "p": ("GEOMVEP", "body")}, "GEOM - body": {"m": ("GEOM", "body"), "p": ("GEOM", "body")},
       "L2G - GEOMVEP": {"m": ("FULL", "GEOMVEP"), "p": ("no_P", "GEOMVEP")}}
QTL = ("ALL", "EQTL", "SQTL", "PQTL", "ALL_with_pQTL", "EQTL_next_to_pQTL", "SQTL_next_to_pQTL")
SETS = {"pooled": ("protein", "metabolite"), "metabolite": ("metabolite",), "protein": ("protein",), "metabolite_ext": ("metabolite_ext",)}


def word(ci):
    if ci[0] > 0:
        return "QTL features add" + (", by less than the margin" if ci[1] < MARGIN else "")
    return "no material gain" if ci[1] < MARGIN else "undecided"


def boot(D, cl, w, nb=NB, seed=SEED):
    """D loci x contrasts x seeds. Clusters and seeds resampled together. Returns estimate, interval per contrast (points)."""
    inv = np.unique(cl, return_inverse=True)[1]; C, K = inv.max() + 1, D.shape[2]; S = np.zeros((C, D.shape[1], K)); N = np.zeros(C); np.add.at(S, inv, D * w[:, None, None]); np.add.at(N, inv, w); rng = np.random.default_rng(seed); R = np.empty((nb, D.shape[1]))
    for b in range(nb):
        m = np.bincount(rng.integers(0, C, C), minlength=C).astype(float); s = np.bincount(rng.integers(0, K, K), minlength=K) / K; R[b] = np.tensordot(m, S, 1) @ s / (m @ N)
    return 100 * (D.mean(2) * w[:, None]).sum(0) / w.sum(), 100 * np.percentile(R, [2.5, 97.5], axis=0).T


def load():
    P = pd.read_parquet(OUT / "panel.parquet"); z = np.load(OUT / "picks.npz"); sc, code = z["scores"], z["code"]; sl = z["sl"]; gene = z["gene"]; an = list(z["arms"]); n = len(sl); start = np.r_[np.nonzero(np.diff(code, prepend=-1))[0], len(code)]
    if not (np.diff(code) >= 0).all():
        raise RuntimeError("rows are not sorted by credible set")
    hit = np.empty(sc.shape, bool)
    for i in range(n):
        x = sc[:, :, start[i]:start[i + 1]]; hit[:, :, start[i]:start[i + 1]] = x == x.max(2, keepdims=True)
    P["pick_body"] = P.pick_body.map(list); P["i"] = P.studyLocusId.map({s: i for i, s in enumerate(sl)}); P["kind"] = np.where(P["set"] == "protein", "p", "m"); return P, hit, start, gene, an, sc


def credit(P, hit, start, gene, an):
    """arm -> loci x seeds, 1/number of tied picks if the labelled gene is among them."""
    Y = {a: np.zeros((len(P), hit.shape[1])) for a in an}
    for r, (i, g) in enumerate(zip(P.i, P.gene)):
        h = hit[:, :, start[i]:start[i + 1]]; j = np.nonzero(gene[start[i]:start[i + 1]] == g)[0]
        if len(j):
            v = h[:, :, j[0]] / h.sum(2)
            for k, a in enumerate(an):
                Y[a][r] = v[k]
    Y["body"] = np.repeat(V.correctness(P.pick_body.tolist(), P.gene.tolist())[:, None], hit.shape[1], 1); return Y


def diffs(P, Y, names):
    """loci x contrasts x seeds"""
    k = P.kind.to_numpy(); out = []
    for c in names:
        d = np.zeros_like(Y["body"])
        for q in ("m", "p"):
            a, b = CON[c][q]; m = k == q; d[m] = Y[a][m] - Y[b][m]
        out.append(d)
    return np.stack(out, 1)


def clus(P, hit, start, gene):
    """Loci linked by the labelled gene, the nearest gene or any gene that any model picks in most seeds."""
    s = []
    for i, g, b in zip(P.i, P.gene, P.pick_body):
        h = hit[:, :, start[i]:start[i + 1]].mean(1) > 0.5; s.append(sorted({g, *b, *gene[start[i]:start[i + 1]][h.any(0)].tolist()}))
    return V.gene_clusters(s)


def counts():
    P, hit, start, gene, an, _ = load(); ch = {}
    for c in QTL:
        u = np.empty(len(P))
        for r, (i, q) in enumerate(zip(P.i, P.kind)):
            a, b = (hit[an.index(x), :, start[i]:start[i + 1]] for x in CON[c][q]); u[r] = (a != b).any(1).mean()
        ch[c] = u
    out = {}
    for s, parts in SETS.items():
        m = P["set"].isin(parts).to_numpy(); cl = clus(P[m], hit, start, gene); inv = np.unique(cl, return_inverse=True)[1]; e = {"loci": int(m.sum()), "genes": int(P.gene[m].nunique()), "clusters": int(inv.max() + 1), "coding": int((P.coding_in_set[m] == True).sum()),  # noqa: E712
                                                                                                                 **{f"has_{k}": round(float(P[f"has_{k}"][m].mean()), 3) for k in "PES"}, "families": {}}
        for c in QTL:
            t = np.bincount(inv, ch[c][m]); w = 196 * float(np.sqrt((t ** 2).sum())) / m.sum(); e["families"][c] = {"share_of_loci_changed": round(float(ch[c][m].mean()), 4), "loci_changed_in_most_seeds": int((ch[c][m] > 0.5).sum()), "worst_case_half_width_pp": round(w, 2), "half_width_if_60pct_informative_pp": round(w * np.sqrt(0.6), 2), "margin_over_that": round(MARGIN / (w * np.sqrt(0.6)), 2) if w else None, "largest_possible_gain_pp": round(100 * float(ch[c][m].mean()), 1)}
        out[s] = e
    json.dump(out, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(out, indent=1)); return 0


def selftest():
    rng = np.random.default_rng(4); n, K = 700, 20; cl = np.arange(n) // 1; res = {}
    for nm, up, down, want in (("no effect, few picks change", .01, .01, "no material gain"), ("true gain 4 points", .05, .01, "QTL features add"), ("no effect, many picks change", .15, .15, "undecided"), ("small gain", .012, .0, "QTL features add, by less than the margin"), ("harm", .0, .04, "no material gain")):
        u = rng.random(n); b = np.where(u < up, 1.0, np.where(u > 1 - down, -1.0, 0.0)); D = np.repeat(b[:, None, None], K, 2); e, ci = boot(D, cl, np.ones(n), 1000); res[nm] = word(ci[0]); print(nm, round(float(e[0]), 2), ci[0].round(2), "->", res[nm], "" if res[nm] == want else f"EXPECTED {want}")
        if res[nm] != want:
            print("selftest FAILED"); return 1
    print("selftest passed"); return 0


def main():
    if "--selftest" in sys.argv:
        return selftest()
    if "--counts-only" in sys.argv:
        return counts()
    P, hit, start, gene, an, sc = load(); Y = credit(P, hit, start, gene, an); names = list(CON); D = diffs(P, Y, names); res = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "n_boot": NB, "seed": SEED, "margin": MARGIN, "sets": {}}
    # ensemble version: scores averaged over the 20 seeds, one pick per model
    Z = sc.mean(1, keepdims=True); h1 = np.empty(Z.shape, bool)
    for i in range(len(start) - 1):
        x = Z[:, :, start[i]:start[i + 1]]; h1[:, :, start[i]:start[i + 1]] = x == x.max(2, keepdims=True)
    D1 = diffs(P, credit(P, h1, start, gene, an), names)
    for s, parts in SETS.items():
        m0 = P["set"].isin(parts).to_numpy(); cl_ = np.full(len(P), -1); cl_[m0] = clus(P[m0], hit, start, gene); g = P.gene.map(P.gene[m0].value_counts()).fillna(1).to_numpy(); cod = (P.coding_in_set == True).to_numpy(); tp = P.l2g_training_positive.to_numpy(bool); e = {}  # noqa: E712
        ver = {"all loci": (m0, np.ones(len(P)), D), "each gene once": (m0, 1 / g, D), "scores averaged over seeds": (m0, np.ones(len(P)), D1), "coding variant in the set": (m0 & cod, np.ones(len(P)), D), "no coding variant": (m0 & ~cod, np.ones(len(P)), D), "gene not a training positive": (m0 & ~tp, np.ones(len(P)), D)}
        if s == "metabolite_ext":
            ver["SuSiE loci only"] = (m0 & (P.susie == True).to_numpy(), np.ones(len(P)), D)  # noqa: E712
        for v, (m, w, d) in ver.items():
            p, ci = boot(d[m], cl_[m], w[m]); e[v] = {"loci": int(m.sum()), "clusters": int(len(np.unique(cl_[m]))), **{c: {"est": round(float(p[j]), 2), "ci95": ci[j].round(2).tolist(), **({"word": word(ci[j])} if c in QTL else {})} for j, c in enumerate(names)}}
            if v == "all loci":
                e[v]["accuracy"] = {a: round(100 * float(Y[a][m].mean()), 2) for a in Y}; e[v]["per_seed_ALL_sd"] = round(100 * float(D[m][:, 0].mean(0).std(ddof=1)), 2)
        res["sets"][s] = e; print(s, {c: (e["all loci"][c]["est"], e["all loci"][c]["ci95"], e["all loci"][c]["word"]) for c in QTL}, flush=True)
    r = D[:, names.index("ALL")].mean(1); t = P.assign(d=r)[P["set"].isin(("protein", "metabolite")) & (np.abs(r) > 0.5)]; res["loci_that_decide_ALL"] = t[["set", "studyLocusId", "gene", "coding_in_set", "has_E", "has_S", "d"]].round(2).to_dict("records")
    json.dump(res, open(OUT / "analysis.json", "w"), indent=1); return 0


if __name__ == "__main__":
    sys.exit(main())
