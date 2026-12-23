"""v121_02 — Amendment 28: is the value of L2G's confidence (WHERE a gene can be named) larger than that of geometry, at equal coverage?
acc_N(k; C) = share of correct genes among the fraction k of loci with the highest confidence C, genes named by rule N (ties in C: expected value; tied picks: 1/number).
Naming fixed at the nearest gene body (B). Over k = 0.10, 0.15, ..., 0.90 (mean, never a chosen point):
  gain_C  = mean acc_B(k; C) - acc_B(1)                     what knowing WHERE is worth with confidence C
  D       = gain_L2G - gain_geo                             registered contrast
  which_C = mean [acc_M(k; C) - acc_B(k; C)]                what M's naming (WHICH) adds at the same loci
  total   = mean acc_M(k; M's confidence) - acc_B(1) = gain + which
Modes: --selftest, --counts-only (no label is compared with a pick; noise forecast with simulated outcomes), default. --drug for the launch outcome.
Run with python -I. Writes results/v121_where_which/{counts,analysis,drug}.json, curves.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v121_where_which/ (F37, F38); amendments named in its code: Amendment 28.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v105, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/minikel2024, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target and 5 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/3_label_value/v121_where_which/v121_02_analysis.py  (logged runtime 83 s, logs/v121/v121_02.log)
  Run: .venv/bin/python code/3_label_value/v121_where_which/v121_02_analysis.py --drug  (logged runtime 27 s, logs/v121/v121_03.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v121/v121_02_analysis.py
End of reproduction notes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v121_where_which"
sys.path[:0] = [str(REPO / "code" / d) for d in ("1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests")]
import v102_lib as V  # noqa: E402

K = np.round(np.arange(0.10, 0.901, 0.05), 2); KC = np.round(np.arange(0.05, 1.001, 0.05), 2)
NB, SEED, MARGIN = 5000, 20261228, 3.0
CONF = {"geo": "geo", "gap": "gap", "fewgenes": "fewgenes", "FULL": "conf_FULL", "no_PQTL": "conf_no_PQTL", "GEOM": "conf_GEOM", "GEOMVEP": "conf_GEOMVEP", "rel": "conf_rel", "cs2g": "conf_cs2g", "fair": "conf_fair", "near": "conf_near", "FLAMES": "conf_FLAMES"}
NAME = {"FULL": "pick_FULL", "no_PQTL": "pick_no_PQTL", "GEOM": "pick_GEOM", "GEOMVEP": "pick_GEOMVEP", "rel": "pick_rel", "cs2g": "pick_cs2g", "fair": "pick_fair", "FLAMES": "pick_FLAMES"}


class Curve:
    """Accuracy at coverage k for one confidence score; locus weights can change (bootstrap) without re-sorting."""

    def __init__(self, conf):
        c = np.asarray(conf, float); self.o = np.argsort(-c, kind="stable"); s = c[self.o]; self.end = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]

    def acc(self, y, w, k):
        cw, cy = np.cumsum(w[self.o])[self.end], np.cumsum((w * y)[self.o])[self.end]; t = np.asarray(k) * cw[-1]
        return np.interp(t, np.r_[0, cw], np.r_[0, cy]) / t


def quantities(Y, C, w, main, geo="geo"):
    """Y: naming rule -> correctness; C: confidence -> Curve. All in accuracy units."""
    one = float((w * Y["body"]).sum() / w.sum()); r = {"body_everywhere": one}
    for c, cv in C.items():
        r[f"gain_{c}"] = float(cv.acc(Y["body"], w, K).mean() - one)
    for c in C:
        cv = C[c]
        if c in Y:
            r[f"which_{c}"] = float((cv.acc(Y[c], w, K) - cv.acc(Y["body"], w, K)).mean()); r[f"total_{c}"] = r[f"gain_{c}"] + r[f"which_{c}"]
            r[f"which_everywhere_{c}"] = float((w * Y[c]).sum() / w.sum() - one); r[f"which_{c}_at_geo_loci"] = float((C[geo].acc(Y[c], w, K) - C[geo].acc(Y["body"], w, K)).mean())
        if c != geo:
            r[f"D_{c}"] = r[f"gain_{c}"] - r[f"gain_{geo}"]
    for c in ("GEOM", "GEOMVEP"):
        if c in C and main in C:
            r[f"D_{main}_vs_{c}"] = r[f"gain_{main}"] - r[f"gain_{c}"]
    if main in Y:  # mirror image: names fixed at L2G's gene, only the choice of loci differs
        r[f"Dmirror_{main}"] = float((C[main].acc(Y[main], w, K) - C[geo].acc(Y[main], w, K)).mean())
    for kk in (0.3, 0.6):
        r[f"D60_{main}" if kk == 0.6 else f"D30_{main}"] = float(C[main].acc(Y["body"], w, [kk])[0] - C[geo].acc(Y["body"], w, [kk])[0])
    return r


def word(D, gain, margin=MARGIN):
    """Order fixed in Amendment 28. D, gain: 95% intervals in points."""
    if gain[0] <= 0:
        return "no test: L2G's confidence itself shows no gain here"
    if D[0] > 0:
        return "L2G's confidence adds over geometry" + (", by less than the margin" if D[1] < margin else "")
    return "geometry does as well" if D[1] < margin else "undecided"


def run(Y, C, cl, w, main, nb=NB, seed=SEED):
    pt = quantities(Y, C, w, main); ks = list(pt); B = np.array([[x[q] for q in ks] for x in (quantities(Y, C, w * m, main) for m in V.boot_multiplicities(cl, nb, seed))])
    e = {q: {"est": round(100 * pt[q], 2), "ci95": [round(100 * float(np.percentile(B[:, j], p)), 2) for p in (2.5, 97.5)]} for j, q in enumerate(ks)}
    for c in C:
        if c in Y:
            g, t = B[:, ks.index(f"gain_{c}")], B[:, ks.index(f"total_{c}")]; e[f"share_where_{c}"] = {"est": round(100 * pt[f"gain_{c}"] / pt[f"total_{c}"], 1) if pt[f"total_{c}"] > 0 else None, "ci95": [round(100 * float(np.percentile(g / t, p)), 1) for p in (2.5, 97.5)] if np.percentile(t, 2.5) > 0 else None}
    g, h = B[:, ks.index("gain_geo")], B[:, ks.index(f"gain_{main}")]; e["geo_share_of_L2G_gain"] = {"est": round(100 * pt["gain_geo"] / pt[f"gain_{main}"], 1) if pt[f"gain_{main}"] > 0 else None, "ci95": [round(100 * float(np.percentile(g / h, p)), 1) for p in (2.5, 97.5)] if np.percentile(h, 2.5) > 0 else None}
    if "near" in C:
        e["word_near"] = word(e["D_near"]["ci95"], e["gain_near"]["ci95"])
    if f"Dmirror_{main}" in e:
        e["word_mirror"] = word(e[f"Dmirror_{main}"]["ci95"], e[f"gain_{main}"]["ci95"])
    e["word"] = word(e[f"D_{main}"]["ci95"], e[f"gain_{main}"]["ci95"]); e["word_vs_GEOM"] = word(e[f"D_{main}_vs_GEOM"]["ci95"], e[f"gain_{main}"]["ci95"]) if f"D_{main}_vs_GEOM" in e else None
    return e


def once(g):
    g = pd.Series(np.asarray(g)); return 1.0 / g.map(g.value_counts()).to_numpy(float)


def strat(x, s):
    """Rank of the confidence inside strata of the number of candidate genes: gene density cannot then drive the choice of loci."""
    return pd.Series(np.asarray(x, float)).groupby(np.asarray(s)).rank(pct=True).to_numpy()


# ---------- sets ----------
def load():
    D = pd.read_parquet(OUT / "loci.parquet")
    for c in [c for c in D if c.startswith("pick_")]:
        D[c] = D[c].map(list)
    D["conf_near"] = np.where(D["set"] == "protein", D.conf_no_PQTL_near, np.where(D["set"] == "heldout", D.conf_rel_near, D.conf_FULL_near))
    D["conf_fair"] = np.where(D["set"] == "protein", D.conf_no_PQTL, D.conf_FULL); D["pick_fair"] = [a if s == "protein" else b for s, a, b in zip(D["set"], D.pick_no_PQTL, D.pick_FULL)]
    F = pd.read_parquet(OUT / "flames.parquet").assign(set="flames", l2g_training_positive=False, coding_in_set=None); F["conf_near"] = F.conf_rel_near
    for c in [c for c in F if c.startswith("pick_")]:
        F[c] = F[c].map(list)
    D = pd.concat([D, F], ignore_index=True)
    return D


def view(D, name):
    """(rows, main L2G arm, confidences). 'fair' = LOCO refit, for protein loci without the pQTL features the label is made of."""
    R = ["geo", "gap", "fewgenes", "GEOM", "GEOMVEP", "fair", "near", "FULL", "rel", "cs2g"]
    if name == "PRIMARY new outcomes":
        return D[D["set"].isin(["protein", "metabolite"])], "fair", R
    if name == "POOLED new + burcri":
        return D[D["set"].isin(["protein", "metabolite", "burcri"])], "fair", R
    if name == "flames":
        return D[D["set"] == "flames"], "rel", ["geo", "gap", "fewgenes", "rel", "near", "FLAMES"]
    if name in ("protein", "metabolite", "burcri", "burcri_all"):
        return D[D["set"] == name], "fair", R
    if name == "heldout":
        return D[D["set"] == "heldout"], "rel", ["geo", "gap", "fewgenes", "rel", "near"]
    raise KeyError(name)


def arrays(x, conf):
    cols, nm = CONF, NAME; called = x.gene.tolist()
    Y = {"body": V.correctness(x.pick_body.tolist(), called)}
    for c in conf:
        if c in nm:
            Y[c] = np.nan_to_num(V.correctness(x[nm[c]].tolist(), called), nan=0.0)
    return Y, {c: Curve(x[cols[c]]) for c in conf}


def clus(x, conf):
    nm = NAME; return V.gene_clusters([sorted({g}.union(b, *p)) for g, b, p in zip(x.gene, x.pick_body, zip(*[x[nm[c]] for c in conf if c in nm]))])


SETS = ("PRIMARY new outcomes", "burcri", "POOLED new + burcri", "protein", "metabolite", "burcri_all", "heldout", "flames")


def forecast(x, main, conf, cl, n=300):
    """Half-width of D and of the gain without outcomes: correctness of the nearest gene simulated at 0.6, the same for a share of the loci of a gene cluster."""
    rng = np.random.default_rng(1); C = {c: Curve(x[CONF[c]]) for c in (main, "geo")}; u, inv = np.unique(cl, return_inverse=True); d, g = [], []
    for _ in range(n):
        a = rng.random(len(u)) < 0.6; b = np.where(rng.random(len(x)) < 0.5, a[inv], rng.random(len(x)) < 0.6).astype(float); w = np.ones(len(x)); t = C[main].acc(b, w, K).mean(); d.append(t - C["geo"].acc(b, w, K).mean()); g.append(t - b.mean())
    return round(196 * float(np.std(d)), 2), round(196 * float(np.std(g)), 2)


def counts():
    D = load(); out = {}
    for s in SETS:
        x, main, conf = view(D, s); cl = clus(x, conf); c = np.bincount(np.unique(cl, return_inverse=True)[1]).astype(float); h = forecast(x, main, conf, cl); k = int(round(0.6 * len(x))); top = lambda v: set(np.argsort(-x[v].to_numpy(float), kind="stable")[:k])  # noqa: E731
        m = CONF[main]
        out[s] = {"loci": len(x), "genes": int(x.gene.nunique()), "clusters": len(c), "effective_clusters": round(float(c.sum() ** 2 / (c ** 2).sum()), 1), "noncoding_loci": int((x.coding_in_set == False).sum()) if s not in ("heldout", "flames") else None,  # noqa: E712
                  "training_positive_gene": int(x.l2g_training_positive.sum()), "forecast_half_width_D_pp": h[0], "forecast_half_width_gain_pp": h[1], "margin_over_half_width": round(MARGIN / h[0], 2),
                  "spearman_L2G_geo": round(float(x[m].corr(x.geo, method="spearman")), 2), "same_loci_at_60pct": round(len(top(m) & top("geo")) / k, 2), "spearman_geo_ngenes": round(float(x.geo.corr(x.n_genes, method="spearman")), 2), "cs2g_has_link": round(float((x.conf_cs2g > 0).mean()), 2) if s not in ("heldout", "flames") else None}
    json.dump(out, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(out, indent=1)); return 0


def selftest():
    rng = np.random.default_rng(2); n = 6000; cl = np.arange(n) // 2; q = rng.random(n); res = {}

    def case(a, b, nm, naming=0.0):
        """Nearest gene right with probability 0.35 + 0.5 q. L2G's confidence sees q with noise a, geometry with noise b; naming adds to L2G's picks."""
        y = (rng.random(n) < 0.35 + 0.5 * q).astype(float); l = np.where(rng.random(n) < naming, 1.0, y); Y = {"body": y, "fair": l}
        C = {"fair": Curve(q + a * rng.normal(size=n)), "geo": Curve(q + b * rng.normal(size=n)), "GEOM": Curve(q + b * rng.normal(size=n))}; res[nm] = run(Y, C, cl, np.ones(n), "fair", nb=400)
    case(.2, .2, "same information"); case(.2, 5, "geometry uninformative"); case(1e9, 1e9, "neither informative"); case(.5, .1, "geometry better"); case(.2, .2, "same information, L2G names better", .3)
    want = {"same information": "geometry does as well", "geometry uninformative": "L2G's confidence adds over geometry", "neither informative": "no test: L2G's confidence itself shows no gain here", "geometry better": "geometry does as well", "same information, L2G names better": "geometry does as well"}
    for k, e in res.items():
        print(f"{k}: gain L2G {e['gain_fair']} geo {e['gain_geo']} D {e['D_fair']} which {e['which_fair']} -> {e['word']}")
    y = np.array([1, 0, 1, 1.]); c = Curve([.9, .5, .5, .1]); assert np.allclose(c.acc(y, np.ones(4), [.25, .5, .75, 1]), [1, .75, 2 / 3, .75])  # ties: expected value
    bad = [k for k, v in want.items() if res[k]["word"] != v]; print("selftest", f"FAILED {bad}" if bad else "passed"); return bool(bad)


def main():
    if "--selftest" in sys.argv:
        return selftest()
    if "--drug" in sys.argv:
        import v121_03_drug as X
        return X.main()
    if "--counts-only" in sys.argv:
        return counts()
    D = load(); res = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "n_boot": NB, "seed": SEED, "margin": MARGIN, "sets": {}}; cur = {}
    for s in SETS:
        x, main_, conf = view(D, s); Y, C = arrays(x, conf); cl = clus(x, conf); o = np.ones(len(x)); e = {"loci": len(x), "clusters": int(len(np.unique(cl))), "main_arm": main_, "all": run(Y, C, cl, o, main_), "gene_once": run(Y, C, cl, once(x.gene), main_)}
        cols = CONF; ng = pd.qcut(x.n_genes, 3, labels=False, duplicates="drop").to_numpy(); e["density_matched"] = run(Y, {c: Curve(strat(x[cols[c]], ng)) for c in conf}, cl, o, main_)
        subs = {} if s in ("heldout", "flames") else {"noncoding": (x.coding_in_set == False).to_numpy(), "lead_outside_genes": ~x.inbody.to_numpy(), "no_training_gene": ~x.l2g_training_positive.to_numpy()}  # noqa: E712
        if s == "burcri":
            subs.update(burden=(x.source == "burden").to_numpy(), crispri=(x.source == "crispri").to_numpy())
        for k, m in subs.items():
            if 60 <= m.sum() < len(x):
                y2, c2 = arrays(x[m], conf); e[k] = {"loci": int(m.sum()), "clusters": int(len(np.unique(cl[m]))), **run(y2, c2, cl[m], o[m], main_, nb=2000)}
        res["sets"][s] = e; cur[s] = {f"body|{c}": C[c].acc(Y["body"], o, KC).round(4).tolist() for c in conf} | {f"{c}|{c}": C[c].acc(Y[c], o, KC).round(4).tolist() for c in conf if c in Y}
        print(s, e["loci"], "gain L2G", e["all"][f"gain_{main_}"], "geo", e["all"]["gain_geo"], "D", e["all"][f"D_{main_}"], "->", e["all"]["word"], flush=True)
    json.dump(res, open(OUT / "analysis.json", "w"), indent=1); json.dump({"coverage": KC.tolist(), "sets": cur}, open(OUT / "curves.json", "w"), indent=1); return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.exit(main())
