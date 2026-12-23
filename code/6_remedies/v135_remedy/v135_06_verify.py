"""v135_06 — separate recomputation of Amendment 42, parts 1 to 3. Imports nothing of v135_*; shared: the move maps (v131_lib), file locations and the released training table. (1) Picks from scratch for seed and move j = 4: L2G models PUB, noQ, blend 0.3 with true and moved evidence, GTEx-only and UKB-PPP-only models at weight 3 (own
colocalisation features, native xgboost); cS2G weights 0, 7.5, 1000 (dictionaries). Decoy training: own random decoys, own fits (3 seeds), reward and accuracy within 1 point of the first code. (2) All estimates from the stored picks with own label rows, cohorts, weights, choices and bootstrap. Writes results/v135_remedy/verify.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v135_remedy/ (F55, F56); amendments named in its code: Amendment 42, Amendment 43.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v127_selection_cost, v131_false_evidence, v132_training_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/6_remedies/v135_remedy/v135_06_verify.py  (no logged run)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/28_v135/v135_06_verify.py
End of reproduction notes.
"""
import glob
import json
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import xgboost as xgb
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

warnings.filterwarnings("ignore"); R = Path(__file__).resolve().parents[3]; O = R / "results/v135_remedy"; sys.path[:0] = [str(R / "code" / p) for p in ("4_consequences/v131_false_evidence", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v105_v117_frozen_label_tests", "1_core/v100_v104_corrected_pipeline")]
from v131_lib import Mover  # noqa: E402
import v113_lib as T  # noqa: E402
J = json.load(open(O / "analysis.json")); res = {"picks": {}}; LIT = ["BURDEN", "CRISPRI", "METAB", "MENDEL"]; NB = 2000; rg = np.random.default_rng(55221)
# ---- labels and cohorts
rw = pd.read_parquet(R / "results/v132_training_cost/rows.parquet"); rw = rw[rw.type.isin(LIT + ["PQTL", "EQTL", "SQTL", "XP", "XE", "XS"])][["studyLocusId", "chromosome", "gene", "type", "body"]]; co = pd.read_parquet(R / "results/v127_selection_cost/rows.parquet").query("type == 'CODING_OWN'")[rw.columns]; lb = pd.read_parquet(R / "results/v131_false_evidence/labels.parquet").query("u == 'UKB'"); two = []
for a, b, n in (("gtex", "eother", "G2"), ("pqtl", "sun", "P2")):
    x = lb[lb.label == a].groupby("studyLocusId").first(); y = lb[lb.label == b].groupby("studyLocusId").first(); k = x.index.intersection(y.index); two.append(pd.DataFrame({"studyLocusId": k, "chromosome": x.chrom[k].astype(str).values, "gene": x.called[k].values, "other": y.called[k].values, "body": x.body[k].values, "type": n}))
P = pd.concat([rw, co, *two], ignore_index=True); P["chromosome"] = P.chromosome.astype(str); grp = pd.read_parquet(R / "results/v132_training_cost/units_l2g.parquet").groupby("chrom").group.first().to_dict(); P["g8"] = P.chromosome.map(grp).fillna(0).astype(int)
cs = ds.dataset(sorted(glob.glob(str(T.M.OT / "credible_set_25.12/*.parquet")))).to_table(columns=["studyLocusId", "studyId"], filter=pc.field("studyLocusId").isin(sorted(set(P[P.type.isin(LIT + ["XP", "XE", "XS"])].studyLocusId)))).to_pandas().set_index("studyLocusId").studyId; st = ds.dataset(sorted(glob.glob(str(T.M.OT / "study_25.12/*.parquet")))).to_table(columns=["studyId", "cohorts", "pubmedId"]).to_pandas().drop_duplicates("studyId").set_index("studyId")
sid = P.studyLocusId.map(cs); cl = sid.map(st.cohorts).map(lambda v: [str(x).strip() for x in v] if isinstance(v, (list, np.ndarray)) else []); P["ukb"] = [any(re.match(r"(?i)(ukb|uk ?biobank)", x) for x in v) for v in cl] | sid.isna().to_numpy(); P["mvp"] = [any(x.upper() == "MVP" for x in v) for v in cl] | (sid.map(st.pubmedId).astype(str) == "39024449").to_numpy()


def master(loc):
    return Mover(pd.concat([pd.read_parquet(R / f"results/{d}/master.parquet", filters=[("studyLocusId", "in", sorted(loc))]) for d in ("v131_false_evidence", "v132_training_cost")]).drop_duplicates(["studyLocusId", "gene"]).sort_values(["studyLocusId", "gene"]).reset_index(drop=True))


ZS, VS, RS = {}, {}, {}
for m in ("l2g", "flames", "cs2g"):
    VS[m] = master(set(pd.read_parquet(O / f"loci_{m}.parquet").studyLocusId)); ZS[m] = np.load(O / f"picks_{m}.npz"); q = P[P.studyLocusId.isin(set(VS[m].sl))].copy(); q["r"] = VS[m].row(q.studyLocusId, q.gene); RS[m] = q[q.r >= 0].reset_index(drop=True)
first = lambda V, s, ok: (lambda d: dict(zip(d.l, d.i)))(pd.DataFrame({"l": V.code[ok], "s": s[ok], "k": V.rank[ok], "i": np.nonzero(ok)[0]}).sort_values(["l", "s", "k"], ascending=[True, False, True]).drop_duplicates("l"))  # noqa: E731


def same(m, key, d, fill=None):
    z = ZS[m][key]; o = np.full(len(z), -1) if fill is None else fill.copy(); o[list(d)] = list(d.values()); res["picks"][f"{m} {key}"] = int((o != z).sum()); print(m, key, "different:", int((o != z).sum()), "of", len(z), flush=True)


# ---- cS2G picks
V = VS["cs2g"]; W = {"Exon": 100, "Promoter": 100, "GTeX_Finemapped": 7.5, "eQTLGen_Finemapped": 25, "EpiMap": 1.9, "ABC": 1, "Cicero": 1}; L = pd.concat([pd.read_parquet(R / f"results/{d}/links.parquet", filters=[("studyLocusId", "in", list(V.sl))]) for d in ("v122_second_method", "v132_training_cost")]).drop_duplicates(["studyLocusId", "vid", "snp", "gene"]); own = V.row(L.studyLocusId, L.gene.fillna("")); near = np.full(len(V.sl), -1); near[V.code[V.rank == 0]] = np.nonzero(V.rank == 0)[0]; dm = V.dest("bystander", "gtex", 4); arr = [L[c].to_numpy(float) for c in W]
for wt, mv in ((0.0, 0), (7.5, 0), (7.5, 1), (1000.0, 0), (1000.0, 1)):
    v, tot, pp = defaultdict(float), defaultdict(float), {}
    for i, (s, vid, snp, p, r) in enumerate(zip(L.studyLocusId, L.vid, L.snp, L.pip, own)):
        k = (s, vid, snp); b = sum(w * a[i] for (c, w), a in zip(W.items(), arr) if c != "GTeX_Finemapped"); g = wt * arr[2][i]; me = r if r >= 0 else -5 - i; to = dm[r] if mv and r >= 0 else me
        if b > 0:
            v[(k, me)] += b; tot[k] += b; pp[k] = p
        if g > 0:
            v[(k, to)] += g; tot[k] += g; pp[k] = p
    y = np.zeros(V.n)
    for (k, g), x in v.items():
        if g >= 0:
            y[g] += pp[k] * np.round(x / max(tot[k], 1.0), 3)
    same("cs2g", f"g{wt}|A|4" if mv else f"g{wt}|real", first(V, np.round(y, 12), y > 1e-12), near)
# ---- L2G picks
V = VS["l2g"]; par, F, _ = T.M.published_model(); fm = pd.concat([ds.dataset(f).to_table(columns=["studyLocusId", "geneId", *F], filter=pc.field("studyLocusId").isin(list(V.sl)) & (pc.field("isProteinCoding") == 1)).to_pandas() for f in sorted(glob.glob(str(T.M.FM_DIR / "*.parquet")))]).reset_index(drop=True); a = V.row(fm.studyLocusId, fm.geneId); X = np.zeros((V.n, len(F)), np.float32); X[a[a >= 0]] = fm[F].fillna(0).to_numpy(np.float32)[a >= 0]; here = np.zeros(V.n, bool); here[a[a >= 0]] = True
tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet").reset_index(drop=True); trf = T.M.load_fm(set(tr.studyLocusId), [F[0]])[["studyLocusId", "geneId"]]; tc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy(str); y = tr.goldStandardSet.to_numpy(); ch = pd.read_parquet(O / "loci_l2g.parquet").chromosome.to_numpy(str)[V.code]; nat = {k: par[k] for k in ("objective", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda", "gamma", "scale_pos_weight", "learning_rate", "eta") if par.get(k) is not None}; nr = int(par.get("n_estimators") or 100); C = pd.concat([pd.read_parquet(R / "results/v117_swap/coloc_max.parquet"), pd.read_parquet(O / "coloc_extra.parquet")]).query("source == 'A'"); qt = [i for i, f in enumerate(F) if "Coloc" in f]; src = {}


def own_source(base, keys, kind, pre):
    """Features of one source: highest value per gene, and divided by the highest in the locus (all protein-coding genes of the feature matrix)."""
    c = C[C.kind == kind].groupby(["studyLocusId", "geneId"])[["clpp", "h4"]].max(); k = keys.join(c, on=["studyLocusId", "geneId"]).fillna(0.0); o = {}
    for v, n in (("clpp", "Clpp"), ("h4", "H4")):
        hi = k.groupby("studyLocusId")[v].transform("max"); o[f"{pre}Coloc{n}Maximum"] = k[v].to_numpy(); o[f"{pre}Coloc{n}MaximumNeighbourhood"] = np.where(hi > 0, k[v] / hi.where(hi > 0, 1), 0.0)
    return pd.DataFrame(o)


for nm, kind, pre in (("eA", "eqtl", "eQtl"), ("pA", "pqtl", "pQtl")):
    f = own_source(None, fm[["studyLocusId", "geneId"]], kind, pre); X2 = X.copy(); g = own_source(None, trf, kind, pre); g.index = pd.MultiIndex.from_frame(trf); g = g.reindex(pd.MultiIndex.from_frame(tr[["studyLocusId", "geneId"]])); Z2 = tr[F].to_numpy(np.float32)
    for c in f:
        X2[a[a >= 0], F.index(c)] = f[c].to_numpy(np.float32)[a >= 0]; Z2[:, F.index(c)] = g[c].to_numpy(np.float32)
    src[nm] = (Z2, X2, [F.index(c) for c in f])
Xt = tr[F].to_numpy(np.float32); lg = lambda p: np.log(np.clip(p.astype(float), 1e-7, 1 - 1e-7)) - np.log(1 - np.clip(p.astype(float), 1e-7, 1 - 1e-7))  # noqa: E731


def run(Z, feats, seed, tests):
    o = [np.full(V.n, -np.inf) for _ in tests]; p = dict(nat, seed=seed, nthread=8)
    for c in np.unique(ch[here]):
        t = np.nonzero(here & (ch == c))[0]; b = xgb.train(p, xgb.DMatrix(Z[tc != c][:, feats], label=y[tc != c]), nr)
        for s, Q in zip(o, tests):
            s[t] = b.predict(xgb.DMatrix(Q[t][:, feats]))
    return o


def moved(Q, cols, kind, j):
    d = V.dest("bystander", kind, j); E = Q.copy(); E[np.ix_(d, cols)] = Q[:, cols]; return E


al = list(range(len(F))); no = lambda c: [i for i in al if i not in c]; mix = lambda p, q, l: np.where(here, lg(np.where(here, q, .5)) * (1 - l) + l * lg(np.where(here, p, .5)), -np.inf)  # noqa: E731
p1, p2 = run(Xt, al, 105, [X, moved(X, qt, "any", 4)]); q0, = run(Xt, no(qt), 105, [X]); same("l2g", "PUB|real|4", first(V, p1, here)); same("l2g", "PUB|all|4", first(V, p2, here)); same("l2g", "noQ|real|4", first(V, q0, here)); same("l2g", "mix0.3|real|4", first(V, mix(p1, q0, .3), here)); same("l2g", "mix0.3|all|4", first(V, mix(p2, q0, .3), here))
for nm, kind in (("eA", "gtex"), ("pA", "pqtl")):
    Z2, X2, c = src[nm]; s1, s2 = run(Z2, al, 105, [X2, moved(X2, c, kind, 4)]); s0, = run(Xt, no(c), 105, [X]); same("l2g", f"{nm}3.0|real|4", first(V, mix(s1, s0, 3.0), here)); same("l2g", f"{nm}3.0|A|4", first(V, mix(s2, s0, 3.0), here))


# ---- estimates from the stored picks
def boot(q, types=False):
    n = len(q); al_ = {g: i for i, g in enumerate(sorted({x for b in q.body for x in b} | set(q.gene)))}; e = [(i, n + al_[x]) for i, (g, b) in enumerate(zip(q.gene, q.body)) for x in {g, *b}]; i, k = zip(*e); c = pd.factorize(connected_components(coo_matrix((np.ones(len(i)), (i, k)), shape=(n + len(al_),) * 2), directed=False)[1][:n])[0]; m = c.max() + 1; return c, rg.multinomial(m, np.full(m, 1 / m), NB).astype(float), rg.multinomial(20, np.full(20, .05), NB) / 20


def hit(m, q, key, rows):
    l = VS[m].code[q.r.to_numpy()]; return np.column_stack([ZS[m][k if (k := f"{key}|{j}") in ZS[m].files else key][l] == (rows if rows.ndim == 1 else rows[:, j]) for j in range(20)]).astype(float)


def est(q, Y, bt, w=None):
    c, U, S = bt; w = 1 / q.groupby("gene").gene.transform("size").to_numpy() if w is None else w; t = np.zeros((U.shape[1], 20)); np.add.at(t, c, Y * w[:, None]); n = np.bincount(c, w, U.shape[1]); return np.r_[100 * t.sum() / 20 / n.sum(), 100 * ((U @ t) * S).sum(1) / (U @ n)]


cmp_ = []


def check(nm, v, ref, level=.05, k="ci95"):
    ci = np.quantile(v[1:], [level / 2, 1 - level / 2]); cmp_.append((nm, abs(v[0] - ref["est"]), float(np.abs(ci - ref[k]).max()), np.sign(ci[0]) == np.sign(ref[k][0]) or min(abs(ci[0]), abs(ref[k][0])) < .15)); return {"est": float(v[0]), k: ci.tolist()}


def dest(m, kind, r):
    D = np.column_stack([VS[m].dest("bystander", kind, j)[r] for j in range(20)]); return D, (D != r[:, None]).all(1)


GRID = {"cs2g": (0.0, 1.0, 2.5, 5.0, 7.5, 15.0, 30.0, 60.0, 120.0, 1000.0), "l2g": (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)}
for nm, m, t, kind, pre in (("cS2G, weight of GTEx (published 7.5)", "cs2g", "G2", "gtex", "g"), ("L2G, weight of GTEx eQTL features", "l2g", "G2", "gtex", "eA"), ("L2G, weight of UKB-PPP pQTL features", "l2g", "P2", "pqtl", "pA")):
    q = RS[m]; tu = q[q.type == t].reset_index(drop=True); tu["o"] = VS[m].row(tu.studyLocusId, tu.other); D, ok = dest(m, kind, tu.r.to_numpy()); ok &= tu.o.to_numpy() >= 0; loci = set(tu.studyLocusId); tu, D = tu[ok].reset_index(drop=True), D[ok]; te0 = q[q.type.isin(LIT) & ~q.studyLocusId.isin(loci)].reset_index(drop=True); e = VS[m].elig[kind]; car = np.bincount(VS[m].code[e], minlength=len(VS[m].sl)); grid = GRID[m]
    for world, fl in (("false evidence", True), ("true evidence", False)):
        te = te0[car[VS[m].code[te0.r]] >= 2].reset_index(drop=True) if fl else te0; key = lambda g: (f"g{g}|A" if fl and g else f"g{g}|real") if m == "cs2g" else f"{pre}{g}|{'A' if fl else 'real'}"; Hs = {"shared": [hit(m, tu, key(g), D if fl else tu.r.to_numpy()) for g in grid], "cross": [hit(m, tu, key(g), tu.o.to_numpy()) for g in grid]}; Ht = np.stack([hit(m, te, key(g), te.r.to_numpy()) for g in grid]); gid, gn = pd.factorize(tu.gene); wt = 1 / np.bincount(gid)[gid]; U = np.vstack([np.ones(len(gn)), rg.multinomial(len(gn), np.full(len(gn), 1 / len(gn)), NB)]); c, Ub, S = boot(te); w = 1 / te.groupby("gene").gene.transform("size").to_numpy(); Ub = np.vstack([np.ones(Ub.shape[1]), Ub]); S = np.vstack([np.full(20, .05), S]); acc = {}  # noqa: E731
        for who, Hq in Hs.items():
            A_ = np.stack([np.stack([np.bincount(gid, h[:, j] * wt, len(gn)) for j in range(20)], 1) for h in Hq]); num = 0
            for g8 in range(8):
                u = (tu.groupby(gid).g8.first() != g8).to_numpy(); sc = np.stack([U[:, u] @ A_[i][u] for i in range(len(grid))]); best = (sc >= sc.max(0) - 1e-9).argmax(0); z = (te.g8 == g8).to_numpy(); tt = np.stack([np.stack([np.bincount(c[z], Ht[i][z, j] * w[z], Ub.shape[1]) for j in range(20)], 1) for i in range(len(grid))]); val = np.stack([Ub @ tt[i] for i in range(len(grid))]); num = num + np.take_along_axis(val, best[None], 0)[0]
            acc[who] = 100 * (num * S).sum(1) / (Ub @ np.bincount(c, w, Ub.shape[1]))
        zero = 100 * ((np.stack([Ub @ np.stack([np.bincount(c, Ht[0][:, j] * w, Ub.shape[1]) for j in range(20)], 1)])[0] * S).sum(1)) / (Ub @ np.bincount(c, w, Ub.shape[1])); r = J["A"][nm][world]; check(f"A {nm} {world} cross-shared", acc["cross"] - acc["shared"], r["cross - shared"]); check(f"A {nm} {world} cross-none", acc["cross"] - zero, r["cross - no weight"])
for nm, m, ev in (("L2G 25.12", "l2g", ["XP", "XE", "XS"]), ("FLAMES framework (secondary)", "flames", ["PQTL", "EQTL", "SQTL"])):
    r = J["B"][nm]; q = RS[m]; te = q[q.type.isin(LIT) & ~q.ukb].reset_index(drop=True); bt = boot(te); rr = te.r.to_numpy(); Ac = lambda k: hit(m, te, f"{k}|real", rr); e = q[q.type.isin(ev) & ((~q.ukb & ~q.mvp) if m == "l2g" else True)].reset_index(drop=True); D, ok = dest(m, "any", e.r.to_numpy()); e, D = e[ok].reset_index(drop=True), D[ok]; be = boot(e); wt = 1 / e.groupby(["type", "gene"]).gene.transform("size").to_numpy()  # noqa: E731

    def rew(k):
        Y = hit(m, e, f"{k}|all", D) - hit(m, e, "noQ|real", D); o = 0
        for ty in ev:
            o = o + est(e, Y, be, np.where(e.type == ty, wt, 0)) / 3
        return o
    check(f"B {nm} reward published", rew("PUB"), r["confirm"]["reward published"]); check(f"B {nm} drop", est(te, Ac("noQ") - Ac("PUB"), bt), r["confirm"]["drop all QTL features - published"])
    for fam in ("decoy training", "blend"):
        s = r[fam]["setting"]; h = check(f"B {nm} {fam} half", rew(s) - rew("PUB") / 2, r[fam]["reward - half of published"], .025, "ci975"); c = check(f"B {nm} {fam} cost", est(te, Ac(s) - Ac("PUB"), bt), r[fam]["accuracy - published"], .025, "ci975"); b = check(f"B {nm} {fam} beats", est(te, Ac(s) - Ac("noQ"), bt), r[fam]["accuracy - dropping"], .025, "ci975"); hh, cc, bb = h["ci975"][1] < 0, c["ci975"][0] > -1, b["ci975"][0] > 0; w = "works, and beats dropping the features" if hh and cc and bb else "works, but is not shown to beat dropping the features" if hh and cc else "fails: reward not halved" if not hh and h["ci975"][0] > 0 else "fails: costs more than 1 point" if c["ci975"][1] < -1 else "undecided"; res.setdefault("words", {})[f"{nm} {fam}"] = [w, r[fam]["word"], w == r[fam]["word"]]
for nm, m, full, none, ty in (("L2G, pQTL", "l2g", "PUB", "noP", "PQTL"), ("L2G, eQTL", "l2g", "PUB", "noE", "EQTL"), ("L2G, sQTL", "l2g", "PUB", "noS", "SQTL"), ("L2G, coding", "l2g", "PUB", "noC", "CODING_OWN"), ("FLAMES framework, eQTL", "flames", "PUB", "noE", "EQTL"), ("FLAMES framework, transcript QTL", "flames", "PUB", "noS", "SQTL"), ("cS2G, GTEx", "cs2g", "g7.5", "g0.0", "G2"), ("cS2G, coding", "cs2g", "g7.5", "noC", "CODING_OWN")):
    q = RS[m]; r = J["C"]["cells"][nm]
    for tys, k in ((LIT[1:] if "coding" in nm else LIT, "little-shared"), ([ty], "shared benchmark")):
        x = q[q.type.isin(tys)]; x = (x.drop_duplicates("studyLocusId") if k != "little-shared" else x).reset_index(drop=True); check(f"C {nm} {k}", est(x, hit(m, x, f"{full}|real", x.r.to_numpy()) - hit(m, x, f"{none}|real", x.r.to_numpy()), boot(x)), r[k]["gain"])
# ---- decoy training repeated with own decoys (3 seeds), L2G setting of the design
s = int(J["B"]["L2G 25.12"]["decoy training"]["setting"][1:]); m = "l2g"; q = RS[m]; te = q[q.type.isin(LIT) & ~q.ukb].reset_index(drop=True); e = q[q.type.isin(["XP", "XE", "XS"]) & ~q.ukb & ~q.mvp].reset_index(drop=True); D, ok = dest(m, "any", e.r.to_numpy()); e, D = e[ok].reset_index(drop=True), D[ok]; acc, rew_ = [], []
for j in (0, 1, 2):
    g = tr.groupby("studyLocusId").indices; Z = Xt.copy()
    for l in rg.permutation(list(g))[:round(len(g) * s / 100)]:
        i = rg.permutation(g[l]); Z[np.ix_(i, qt)] = Xt[np.ix_(np.roll(i, 1), qt)]
    s1, s2 = run(Z, al, 900 + j, [X, moved(X, qt, "any", j)]); n0 = ZS[m][f"noQ|real|{j}"]; pk = [np.full(len(V.sl), -1) for _ in range(2)]
    for o, sc in zip(pk, (s1, s2)):
        d = first(V, sc, here); o[list(d)] = list(d.values())
    w = 1 / te.groupby("gene").gene.transform("size"); acc.append(100 * np.average(pk[0][V.code[te.r]] == te.r, weights=w)); w = 1 / e.groupby(["type", "gene"]).gene.transform("size"); le = V.code[e.r]; rew_.append(np.mean([100 * np.average(((pk[1][le] == D[:, j]) * 1.0 - (n0[le] == D[:, j]))[e.type == t], weights=w[e.type == t]) for t in ("XP", "XE", "XS")]))
fr = J["B"]["L2G 25.12"]; res["decoy_training_own"] = {"accuracy": [float(np.mean(acc)), fr["confirm"]["accuracy"][f"D{s}"]["est"]], "reward": [float(np.mean(rew_)), fr["decoy training"]["reward"]["est"]]}; okd = all(abs(a - b) <= 1 for a, b in res["decoy_training_own"].values()); T_ = pd.DataFrame(cmp_, columns=["what", "d_est", "d_ci", "sign_ok"]); res.update(estimates=len(T_), max_diff_estimate=float(T_.d_est.max()), max_diff_interval=float(T_.d_ci.max()), where_interval=T_.what[T_.d_ci.idxmax()], signs_ok=bool(T_.sign_ok.all()), all_match=bool(not any(res["picks"].values()) and T_.d_est.max() < 1e-6 and T_.d_ci.max() < .6 and T_.sign_ok.all() and all(w[2] for w in res["words"].values()) and okd)); json.dump(res, open(O / "verify.json", "w"), indent=1); print(json.dumps(res, indent=1)); print(T_.sort_values("d_est").tail(3).to_string()); raise SystemExit(0 if res["all_match"] else 1)
