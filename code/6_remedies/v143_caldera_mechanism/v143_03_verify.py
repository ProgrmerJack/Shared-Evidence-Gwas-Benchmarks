"""v143_03 — separate recomputation of Amendment 51's primaries, written after the registration and before any outcome of
v143_01 / v143_02 was read. Shares with the main code only the published tables (CALDERA training frame and S1 Table, as
parsed in v140), the frozen label file, the separated-locus table and its feature files (v143_00), and the gene positions.
Own pair building and matching, own swaps, sklearn's logistic regression (C = 1 on standardised features = ridge 1),
xgboost's sklearn interface, one own chromosome split (chromosomes in numeric order, i mod 7), own sampling, own bootstrap.
Usage: v143_03_verify.py <theta|accuracy|sep>. Writes results/v143_caldera_mechanism/verify_<part>.json. Run with .venv.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v143_caldera_mechanism/ (F68); amendments named in its code: Amendment 51, Amendment 39.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v132_training_cost, v140_coding_sharing.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v143_caldera_mechanism/v143_03_verify.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v143/v143_03_verify.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v143_caldera_mechanism"; V140 = REPO / "results/v140_coding_sharing"; NBT = 500


def gene_window():
    sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline")); from v100_10_b1_benchmarks import genes_pc
    g = genes_pc().drop_duplicates("gene"); return dict(zip(g.gene, g.chrom.astype(str) + "/" + (g.start // 2_000_000).astype(str)))


def logit_slopes(X, y, w):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    s = StandardScaler().fit(X, sample_weight=w); m = LogisticRegression(C=1.0, max_iter=5000, tol=1e-10).fit(s.transform(X), y, sample_weight=w); return m.coef_[0] / s.scale_


# --------------------------------------------------------------------------------------------------- CALDERA pairs
def pairs():
    """list of dicts per pair: authors' rows (A: features, y, log distance) and coding-signal rows (N: same), matched."""
    T = pd.read_parquet(V140 / "caldera_train.parquet"); d = pd.read_parquet(V140 / "caldera_loci.parquet")
    T["key"] = T.trait + "|" + T.region + "|" + T.cs_id.astype(int).astype(str); pos = T[T.causal == 1]
    cod = d[(d.coding > 0.5) & (d.cs <= 5)]; out = []
    for _, r in pos.sort_values(["trait", "ensgid"]).iterrows():
        c = cod[(cod.trait == r.trait) & (cod.ensgid == r.ensgid)]
        if c.empty:
            continue
        loc = c.sort_values(["cs", "locus"]).locus.iloc[0]; a = T[T.key == r.key]; n = d[d.locus == loc]
        fa = np.c_[a.pops_glo, a.dist_gene_glo, a.coding_glo, a.prior_n_genes_locus]; ya = (a.causal == 1).to_numpy(float); la = np.log10(a.distance_genebody.to_numpy(float) + 1e3)
        fn = np.c_[n.pops, -np.log10(n.dist + 1e3), n.coding, np.where(n.n_genes < 2, np.log10(3.0), -np.log10(np.maximum(n.n_genes, 2) - 1))]; yn = (n.ensgid == r.ensgid).to_numpy(float); ln = np.log10(n.dist.to_numpy(float) + 1e3)
        ka, kn = trim(la, ya, ln, yn); out.append({"gene": r.ensgid, "chrom": str(int(r.chromosome)), "A": (fa[ka], ya[ka]), "N": (fn[kn], yn[kn])})
    return out


def trim(la, ya, ln, yn):
    """keep the positive of each side and match negatives one to one on log distance: the side with more negatives keeps, for
    each negative of the other side taken from nearest to farthest, its closest unused negative."""
    ia, inn = np.flatnonzero(ya == 0), np.flatnonzero(yn == 0)
    if len(inn) > len(ia):
        keep_n, keep_a = pick(ln[inn], la[ia], inn), ia
    elif len(ia) > len(inn):
        keep_a, keep_n = pick(la[ia], ln[inn], ia), inn
    else:
        keep_a, keep_n = ia, inn
    return np.r_[np.flatnonzero(ya == 1), keep_a], np.r_[np.flatnonzero(yn == 1), keep_n]


def pick(big, small, idx):
    avail = list(range(len(big))); chosen = []
    for v in sorted(small):
        j = min(avail, key=lambda t: (abs(big[t] - v), t)); avail.remove(j); chosen.append(idx[j])
    return np.array(sorted(chosen), int)


def ranked_swap(f, y, rank):
    """move the positive's distance value (column 1) to the gene at the given nearness rank (1 = nearest), by exchange."""
    f = f.copy(); order = np.argsort(-f[:, 1], kind="mergesort"); t = order[min(rank, len(order)) - 1]; h = int(np.flatnonzero(y == 1)[0]); f[[h, t], 1] = f[[t, h], 1]; return f


def build_arms(P, mix_rng=None):
    A = {"SAMEm": [], "NAIVEm": [], "NAIVEm_RP": [], "SAMEm_NEAR": [], "MIX50": []}; take = set(mix_rng.permutation(len(P))[:int(round(len(P) / 2))]) if mix_rng is not None else set()
    for i, p in enumerate(P):
        fa, ya = p["A"]; fn, yn = p["N"]; r = 1 + int((fa[:, 1] > fa[ya == 1, 1][0]).sum())  # authors' nearness rank of the labelled gene (ties count as rank of the first)
        A["SAMEm"].append((fa, ya)); A["NAIVEm"].append((fn, yn)); A["NAIVEm_RP"].append((ranked_swap(fn, yn, r), yn)); A["SAMEm_NEAR"].append((ranked_swap(fa, ya, 1), ya)); A["MIX50"].append((fn, yn) if i in take else (fa, ya))
    return A


def stack(rows, w):
    X = np.vstack([f for f, _ in rows]); y = np.concatenate([v for _, v in rows]); ww = np.concatenate([np.full(len(v), w[i]) for i, (_, v) in enumerate(rows)]); k = ww > 0; return X[k], y[k], ww[k]


def theta_of(b):
    return float(np.degrees(np.arctan2(b[1], b[0])))


def part_theta():
    P = pairs(); A = build_arms(P); wm = gene_window(); win = np.array([wm.get(p["gene"], p["gene"]) for p in P]); wu, wi = np.unique(win, return_inverse=True); rng = np.random.default_rng(2051)
    res = {a: [] for a in ("SAMEm", "NAIVEm", "NAIVEm_RP", "SAMEm_NEAR")}
    for r in range(NBT + 1):
        w = np.ones(len(P)) if r == 0 else rng.multinomial(len(wu), np.full(len(wu), 1 / len(wu)))[wi].astype(float)
        for a in res:
            res[a].append(theta_of(logit_slopes(*stack(A[a], w))))
    R = {a: np.array(v) for a, v in res.items()}; F = (R["NAIVEm"] - R["NAIVEm_RP"]) / (R["NAIVEm"] - R["SAMEm"]); G = (R["SAMEm_NEAR"] - R["SAMEm"]) / (R["NAIVEm"] - R["SAMEm"])
    o = {"pairs": len(P), "theta": {a: {"point": float(v[0]), "ci95": [float(t) for t in np.percentile(v[1:], [2.5, 97.5])]} for a, v in R.items()},
         "F_nec": {"point": float(F[0]), "ci95": [float(t) for t in np.percentile(F[1:], [2.5, 97.5])]}, "G_suf": {"point": float(G[0]), "ci95": [float(t) for t in np.percentile(G[1:], [2.5, 97.5])]}}
    for k in ("F_nec", "G_suf"):
        lo, hi = o[k]["ci95"]; o[k]["word"] = "explains most of the shift" if lo > .5 else "explains little of the shift" if hi < .5 else "undecided"
    json.dump(o, open(OUT / "verify_theta.json", "w"), indent=1); print(json.dumps(o, indent=1))


# --------------------------------------------------------------------------------------------------- CALDERA accuracy
def part_accuracy():
    P = pairs(); d = pd.read_parquet(V140 / "caldera_loci.parquet"); L = pd.read_parquet(V140 / "caldera_labels.parquet")
    L = L[(L.chance <= .25) & (L.type != "CRISPRI")].replace({"type": {"CRISPRI_ANY": "CRISPRI"}}); L = L[L.type.isin(["CRISPRI", "METAB", "MENDEL", "BURDEN"])].drop_duplicates(["type", "locus"])
    nc = d.groupby("locus").coding.max() == 0; L = L[L.locus.map(nc)].reset_index(drop=True)
    chroms = sorted(d.chrom.astype(str).unique(), key=lambda c: (not c.isdigit(), int(c) if c.isdigit() else 99, c)); grp = {c: i % 7 for i, c in enumerate(chroms)}
    loc_chrom = d.groupby("locus").chrom.first().astype(str); L["g"] = L.locus.map(loc_chrom).map(grp); L = L[[g in set(d[d.locus == l].ensgid) for l, g in zip(L.locus, L.gene)]].reset_index(drop=True)
    by = {l: q for l, q in d.groupby("locus")}; wm = gene_window(); pwin = np.array([wm.get(p["gene"], p["gene"]) for p in P]); lwin = L.gene.map(lambda g: wm.get(g, g)).to_numpy()
    wins = np.unique(np.r_[pwin, lwin]); wix = {w: i for i, w in enumerate(wins)}; pw = np.array([wix[w] for w in pwin]); lw = np.array([wix[w] for w in lwin]); pg = np.array([grp[p["chrom"]] for p in P])
    feats = {l: (np.c_[q.pops, -np.log10(q.dist + 1e3), q.coding, np.where(q.n_genes < 2, np.log10(3.0), -np.log10(np.maximum(q.n_genes, 2) - 1))], q.ensgid.to_numpy(), q.dist.to_numpy(float)) for l, q in by.items() if l in set(L.locus)}
    unit = L.groupby(["type", "gene"]).ngroup().to_numpy(); arms = ["SAMEm", "NAIVEm", "NAIVEm_RP", "SAMEm_NEAR", "MIX50"]; rng = np.random.default_rng(2052); acc = {s: {a: [] for a in arms} for s in ("NONCODING with burden", "NONCODING")}
    for r in range(20 + NBT):
        ww = np.ones(len(wins)) if r < 20 else rng.multinomial(len(wins), np.full(len(wins), 1 / len(wins))).astype(float); A = build_arms(P, np.random.default_rng([2053, r])); hit = {a: np.zeros(len(L)) for a in arms}
        for g in range(7):
            te = np.flatnonzero(L.g.to_numpy() == g)
            if not len(te):
                continue
            w = np.where(pg != g, ww[pw], 0.0)
            for a in arms:
                b = logit_slopes(*stack(A[a], w))
                for i in te:
                    f, genes, dist = feats[L.locus[i]]; s = f @ b; top = np.flatnonzero(s == s.max()); best = top[np.argmin(dist[top])]; hit[a][i] = genes[best] == L.gene[i]
        for s, ty in (("NONCODING with burden", ["CRISPRI", "METAB", "MENDEL", "BURDEN"]), ("NONCODING", ["CRISPRI", "METAB", "MENDEL"])):
            k = L.type.isin(ty).to_numpy(); uu = unit[k]; wt = pd.Series(ww[lw[k]]).groupby(uu).first().to_numpy()
            for a in arms:
                v = pd.Series(hit[a][k]).groupby(uu).mean().to_numpy(); acc[s][a].append(100 * float((wt * v).sum() / wt.sum()))
    o = {}
    for s, D in acc.items():
        D = {a: np.array(v) for a, v in D.items()}; o[s] = {"accuracy": {a: float(v[:20].mean()) for a, v in D.items()}, "contrasts": {}}
        for c, x in (("cost (matched)", D["SAMEm"] - D["NAIVEm"]), ("cost left after randomising position", D["SAMEm"] - D["NAIVEm_RP"]), ("cost created by the nearest label", D["SAMEm"] - D["SAMEm_NEAR"]), ("b: curvature", D["MIX50"] - (D["SAMEm"] + D["NAIVEm"]) / 2)):
            o[s]["contrasts"][c] = {"est": float(x[:20].mean()), "ci95": [float(t) for t in np.percentile(x[20:], [2.5, 97.5])]}
    json.dump(o, open(OUT / "verify_accuracy.json", "w"), indent=1); print(json.dumps(o, indent=1))


# --------------------------------------------------------------------------------------------------- e: QTL separation
def part_sep():
    import xgboost as xgb
    z = np.load(REPO / "results/v132_training_cost/data_l2g.npz", allow_pickle=False); U = pd.read_parquet(REPO / "results/v132_training_cost/units_l2g.parquet"); Xt, st, nn, tb = z["X"], z["start"], z["n"], z["tb"]
    T = pd.DataFrame({"u": z["r_u"], "l": z["r_locus"], "h": z["r_hit"]}); T = T[T.h >= 0]; T["type"] = U.type.to_numpy()[T.u]; T = T[T.type.isin(["BURDEN", "CRISPRI", "METAB"])].reset_index(drop=True); T["gene"] = U.gene.to_numpy()[T.u]; T["chrom"] = U.chrom.to_numpy()[T.u].astype(str)
    chroms = sorted(set(T.chrom) | set(U.chrom.astype(str)), key=lambda c: (not c.isdigit(), int(c) if c.isdigit() else 99, c)); grp = {c: i % 7 for i, c in enumerate(chroms)}; T["g"] = T.chrom.map(grp)
    S = pd.read_parquet(OUT / "sep_loci.parquet"); S = S[S.type != "CODING_OWN"].reset_index(drop=True); S["g"] = S.chromosome.astype(str).map(grp); S["unit"] = S.type + "|" + S.gene
    F = {}
    for nm in ("own", "sep"):
        f = np.load(OUT / f"{nm}_features.npz", allow_pickle=False); F[nm] = (f["X"], {s: (a, b) for s, a, b in zip(f["sl"], f["start"], f["n"])}, f["gene"])
    def rows(nm, sl, gene):  # noqa: E306
        X, ix, gn = F[nm]; a, b = ix[sl]; y = (gn[a:a + b] == gene).astype(float); return X[a:a + b], y
    wm = gene_window(); allw = np.unique(np.r_[[wm.get(g, g) for g in T.gene], [wm.get(g, g) for g in S.gene]]); wix = {w: i for i, w in enumerate(allw)}; tw = np.array([wix[wm.get(g, g)] for g in T.gene]); sw = np.array([wix[wm.get(g, g)] for g in S.gene])
    unit = T.groupby(["type", "gene"]).ngroup().to_numpy(); prm = dict(n_estimators=100, learning_rate=.05, max_depth=5, min_child_weight=10, subsample=.8, colsample_bytree=.8, reg_alpha=1, reg_lambda=1, scale_pos_weight=.8, n_jobs=4, tree_method="hist")
    out = {"own": [], "sep": []}; NS, NBS = 5, 300; rng = np.random.default_rng(2054)
    for r in range(NS + NBS):
        ww = np.ones(len(allw)) if r < NS else rng.multinomial(len(allw), np.full(len(allw), 1 / len(allw))).astype(float); rr = np.random.default_rng([2055, r]); hit = {"own": np.zeros(len(T)), "sep": np.zeros(len(T))}
        for g in range(7):
            te = np.flatnonzero(T.g.to_numpy() == g)
            if not len(te):
                continue
            q = S[(S.g != g) & (ww[sw] > 0)]; units = rr.permutation(q.unit.unique())[:240]; sel = [i for u in units for i in rr.permutation(q.index[q.unit == u].to_numpy())[:5]]
            Z = np.vstack([Xt[st[l]:st[l] + nn[l]] for l in T.l.to_numpy()[te]])
            for nm, col in (("own", "own_locus"), ("sep", "sep_locus")):
                parts = [rows(nm, S[col][i], S.gene[i]) for i in sel]; parts = [(x, y, np.full(len(y), ww[sw[i]])) for (x, y), i in zip(parts, sel) if y.sum() == 1]
                m = xgb.XGBClassifier(**prm, random_state=r).fit(np.vstack([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), sample_weight=np.concatenate([p[2] for p in parts])); s = m.predict_proba(Z)[:, 1]; o = 0
                for i in te:
                    l = T.l[i]; v = s[o:o + nn[l]]; o += nn[l]; tt = np.flatnonzero(v == v.max()); best = st[l] + tt[np.argmin(tb[st[l] + tt])]; hit[nm][i] = best == T.h[i]
        wt = pd.Series(ww[tw]).groupby(unit).first().to_numpy()
        for nm in out:
            out[nm].append(100 * float((wt * pd.Series(hit[nm]).groupby(unit).mean().to_numpy()).sum() / wt.sum()))
        if r % 50 == 0:
            print("replicate", r, flush=True)
    a, b = np.array(out["sep"]), np.array(out["own"]); d = a - b
    o = {"accuracy": {"QTLown": float(b[:NS].mean()), "QTLsep": float(a[:NS].mean())}, "QTL: separation gain (QTLsep minus QTLown), all loci": {"est": float(d[:NS].mean()), "ci95": [float(t) for t in np.percentile(d[NS:], [2.5, 97.5])]}}
    json.dump(o, open(OUT / "verify_sep.json", "w"), indent=1); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    {"theta": part_theta, "accuracy": part_accuracy, "sep": part_sep}[sys.argv[1]]()
