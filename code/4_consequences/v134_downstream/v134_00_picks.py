"""v134_00 — Amendment 41: which gene does every setting of the F49 design spaces name at the loci used downstream? No outcome and no drug, disease or CRISPRi label is read here, except the tuning labels of v127 (l2g22).
 l2g25  L2G 25.12: the 228 settings of v127_02 (same feature sets, regularisations, seeds, leave-one-chromosome-out fits) at all v112 credible sets and at the OTG loci matched to a 25.12 credible set.
 l2g22  L2G 22.09: blends of its three published single-evidence models (distance, pathogenicity, molecular QTL; out of fold by chromosome), weights in steps of 0.1, at every OTG locus of v116. Setting 0 = the published full model.
        The chromatin-interaction model is left out, as F49 has no such part. Tuning labels: the v127 rows whose lead variant is an OTG lead.
 cs2g   the seven published strategies at the OTG lead variant (rule of v105_02) and at the credible sets of the disease-gene and validated loci; settings are scored later, only those chosen.
TIES (second check of v127): settings without position evidence give many genes the same score where no QTL exists. Every score gets 1e-4 x the published position-only score (25.12: the model on position features; 22.09: the distance model) before genes
are ranked, for choosing settings and for naming genes alike; what is still tied is broken at random (seeded). Credits for choosing: main labels of v127 and its filtered labels (coincidental share at most 25% by the upper estimate). Writes results/v134_downstream/{picks_l2g25.npz,picks_l2g22.npz,links_cs2g.parquet,...}. Usage: v134_00_picks.py <l2g25|l2g22|cs2g>. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v134_downstream/ (F53); amendments named in its code: Amendment 41, Amendment 39.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm, v121_where_which, v127_selection_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_25_12/target, Data/ot_25_12_study/study.parquet and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v134_downstream/v134_00_picks.py l2g22  (logged runtime 78 s, logs/v134/v134_00_l2g22.log)
  Run: .venv/bin/python code/4_consequences/v134_downstream/v134_00_picks.py l2g25  (logged runtime 10 min, logs/v134/v134_00_l2g25.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v134/v134_00_picks.py
End of reproduction notes.
"""
import collections
import glob
import gzip
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v134_downstream"; V127 = REPO / "results/v127_selection_cost"; sys.path[:0] = [str(REPO / "code" / d) for d in ("2_evidence_sharing/v122_second_method", "3_label_value/v121_where_which", "1_core/v100_v104_corrected_pipeline", "1_core/v105_v117_frozen_label_tests", "2_evidence_sharing/v108_v119_l2g_refits", "1_core/v112_independent_labels")]
SEEDS, REG = (101, 102, 103), {"published": {}, "light": {"max_depth": 8, "min_child_weight": 2, "reg_alpha": 0, "reg_lambda": 0.5}, "strong": {"max_depth": 2, "min_child_weight": 50, "reg_alpha": 5, "reg_lambda": 10}}
lst = lambda x: list(x) if isinstance(x, (list, np.ndarray)) else []  # noqa: E731
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).astype(np.float32)  # noqa: E731


class Top:
    """Best row per locus; rows sorted by locus. A tie (as in v127_02: within 1e-12 of the maximum, relative) is broken by a fixed random number."""

    def __init__(self, code, seed):
        self.st = np.r_[0, np.nonzero(code[1:] != code[:-1])[0] + 1]; self.ln = np.diff(np.r_[self.st, len(code)]); self.u = np.random.default_rng(seed).random(len(code)).astype(np.float32) + 1e-3; self.i = np.arange(len(code))

    def hits(self, s):
        m = np.maximum.reduceat(s, self.st); return s >= np.repeat(m - np.abs(m) * 1e-12, self.ln)

    def pick(self, s):
        h = self.hits(s); x = np.where(h, self.u, 0); b = x == np.repeat(np.maximum.reduceat(x, self.st), self.ln); p = np.full(len(self.st), -1); w = np.nonzero(b)[0][::-1]; p[np.repeat(np.arange(len(self.st)), self.ln)[w]] = w; return (p - self.st).astype(np.int16), np.add.reduceat(h.astype(np.int32), self.st)


def l2g25():
    import v113_lib as T
    import v121_01_build as B
    K = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "chromosome", "position", "candidates"]).drop_duplicates("studyLocusId"); e = pd.read_parquet(REPO / "results/v104/e1_loci.parquet", columns=["studyLocusId", "matched"]); more = sorted(set(e.studyLocusId[e.matched]) - set(K.studyLocusId)); cs = B.pds(B.OT / "credible_set_25.12", ["studyLocusId", "chromosome", "position"], pc.field("studyLocusId").isin(pa.array(more))).drop_duplicates("studyLocusId"); by = {c: g.sort_values("tss").reset_index(drop=True) for c, g in B.genes_pc().groupby("chrom")}
    cs["candidates"] = [(B.geometry(by, str(c), int(p)) or {"cand": []})["cand"] for c, p in zip(cs.chromosome, cs.position)]; K = pd.concat([K, cs[cs.candidates.str.len() > 0]], ignore_index=True); K["chromosome"] = K.chromosome.astype(str); cand = {s: set(c) for s, c in zip(K.studyLocusId, K.candidates)}; params, feats, _ = T.M.published_model(); T.check_families(feats); tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats); tc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome).astype(str); want = pa.array(sorted(cand)); fm = []
    for f in sorted(glob.glob(str(T.M.FM_DIR / "*.parquet"))):
        x = pq.read_table(f, columns=["studyLocusId", "geneId", *feats], filters=pc.field("studyLocusId").isin(want)).to_pandas().astype({c: "float32" for c in feats}); fm.append(x[[g in cand[s] for s, g in zip(x.studyLocusId, x.geneId)]])
    fm = pd.concat(fm, ignore_index=True).sort_values(["studyLocusId", "geneId"], ignore_index=True); print("credible sets", len(cand), "with features", fm.studyLocusId.nunique(), "rows", len(fm), flush=True); sl, code = np.unique(fm.studyLocusId.to_numpy(str), return_inverse=True); gene = fm.geneId.to_numpy("U15"); X = fm[feats].to_numpy(np.float32); del fm; chm = dict(zip(K.studyLocusId, K.chromosome)); lc = np.array([chm[s] for s in sl]); ch = lc[code]; Xtr = tr[feats].apply(pd.to_numeric).to_numpy(np.float32); ytr, ctr = tr.goldStandardSet.to_numpy(), tc.to_numpy(str)
    F = T.FAMILIES; geo, qtl, vep = F["DIST"] + F["CONTEXT"], F["PQTL"] + F["EQTL"] + F["SQTL"], F["VEP"]; sets = {"ALL": geo + vep + qtl, "POS": geo, "VEP": vep, "QTL": qtl, "POS+VEP": geo + vep, "POS+QTL": geo + qtl, "VEP+QTL": vep + qtl, "ALL-pQTL": geo + vep + F["EQTL"] + F["SQTL"], "ALL-eQTL": geo + vep + F["PQTL"] + F["SQTL"], "ALL-sQTL": geo + vep + F["PQTL"] + F["EQTL"]}; sets = {k: [feats.index(f) for f in feats if f in set(v)] for k, v in sets.items()}; G = pd.read_parquet(V127 / "grid_l2g.parquet"); cs_ = np.unique(ch)

    def job(a):
        n, g, s, c = a; k, t = ctr != c, np.nonzero(ch == c)[0]; return a, t, T.M.xgb.XGBClassifier(**dict(params, random_state=s, **REG[g]), n_jobs=1).fit(Xtr[k][:, sets[n]], ytr[k]).predict_proba(X[t][:, sets[n]])[:, 1]
    pr = {(n, g): np.zeros(len(X), np.float32) for n in sets for g in REG}; done = 0
    with ThreadPoolExecutor(5) as ex:
        for (n, g, s, c), t, p in ex.map(job, [(n, g, s, c) for n in sets for g in REG for s in SEEDS for c in cs_]):
            pr[(n, g)][t] += p / len(SEEDS); done += 1
            if done % 300 == 0:
                print("fits", done, flush=True)
    lo = {k: logit(v) for k, v in pr.items()}; del pr, X; t = Top(code, 41); TB = 1e-4 * lo[("POS", "published")].astype(float); sc = lambda r: lo[(r.features, r.reg)].astype(float) if r.kind == "joint" else r.w_position * lo[("POS", r.reg)].astype(float) + r.w_variant_effect * lo[("VEP", r.reg)] + r.w_qtl * lo[("QTL", r.reg)]  # noqa: E731
    pick, ties = np.empty((len(sl), len(G)), np.int16), np.empty((len(sl), len(G)), np.int16)
    for j, r in enumerate(G.itertuples(index=False)):
        s = sc(r); ties[:, j] = np.add.reduceat(t.hits(s).astype(np.int32), t.st); pick[:, j], _ = t.pick(s + TB)
    # gate: credit of every setting on the v127 rows, recomputed from these scores
    R = pd.read_parquet(V127 / "unit_rows_l2g.parquet"); R = R[R.type != "PLACEBO"]; C = np.load(V127 / "credit_l2g.npz")["C"]; ix = pd.Index(sl).get_indexer(R.studyLocusId); R, ix = R[ix >= 0], ix[ix >= 0]; pos = {(a, b): i for i, (a, b) in enumerate(zip(sl[code], gene))}; w = np.array([pos.get(k, -1) for k in zip(R.studyLocusId, R.gene)]); worst = 0.0; full = R.groupby("ui").size(); n0 = pd.read_parquet(V127 / "units_l2g.parquet").n; ok = full.index[full.to_numpy() == n0.loc[full.index].to_numpy()]
    for j in (0, 3, 40, 120, 200):
        s = sc(G.iloc[j]); h = t.hits(s); c = np.where(w >= 0, h[w], 0) / ties[ix, j]; m = pd.Series(c).groupby(R.ui.to_numpy()).mean(); worst = max(worst, float(np.abs(m.loc[ok].to_numpy() - C[ok, j]).max()))
    import v102_lib as V
    for nm, d in (("main", V127), ("filtered", V127 / "filtered")):  # tie-broken credit per gene and label type, for choosing
        Z = pd.read_parquet(d / "rows.parquet", columns=["studyLocusId", "gene", "type", "chromosome", "body"]); Z = Z[Z.type.isin(["BURDEN", "CRISPRI", "METAB", "CODING_IND", "EQTL", "SQTL", "PQTL"])]; zi = pd.Index(sl).get_indexer(Z.studyLocusId); Z, zi = Z[zi >= 0].reset_index(drop=True), zi[zi >= 0]; zw = np.array([pos.get(k, -1) for k in zip(Z.studyLocusId, Z.gene)]); Z["unit"] = Z.type + "|" + Z.gene; Z["cl"] = V.gene_clusters([sorted({a, *lst(b)}) for a, b in zip(Z.gene, Z.body)]); U = Z.groupby("unit", sort=True).agg(type=("type", "first"), gene=("gene", "first"), chrom=("chromosome", "first"), n=("gene", "size"), cl=("cl", "first")); ui = pd.Index(U.index).get_indexer(Z.unit); D = np.empty((len(U), len(G)), np.float32)
        for j, r in enumerate(G.itertuples(index=False)):
            h = t.hits(sc(r) + TB); D[:, j] = np.bincount(ui, np.where(zw >= 0, h[zw], 0) / np.add.reduceat(h.astype(np.int32), t.st)[zi], len(U)) / np.bincount(ui)
        U.reset_index().to_parquet(OUT / f"units_l2g25_{nm}.parquet", index=False); np.savez_compressed(OUT / f"credit_l2g25_{nm}.npz", C=D); print(nm, "tuning genes", U.type.value_counts().to_dict(), flush=True)
    print("gate, largest difference in credit per gene from v127 (ties shared, as there):", worst, "genes", len(ok), flush=True); np.savez_compressed(OUT / "picks_l2g25.npz", sl=sl, chrom=lc, start=np.r_[t.st, len(code)], gene=gene, pick=pick, ties=ties); json.dump({"credible_sets": len(sl), "gate_max_diff": worst, "gate_genes": len(ok)}, open(OUT / "build_l2g25.json", "w"))
    if worst > 0.02:
        raise SystemExit("GATE FAILED")


def l2g22():
    from v100_10_b1_benchmarks import genes_pc
    L = pd.read_parquet(REPO / "results/v116_rs_confirm/loci.parquet"); L = L[(L.l2g.str.len() > 0) & (L.body_sym.str.len() > 0) & (L.tss_sym.str.len() > 0)].reset_index(drop=True); L["key"] = L.study + "|" + L.lead; want, st = set(L.key), pa.array(sorted(set(L.study))); g = genes_pc().set_index("gene"); PART = ["y_proba_logi_distance", "y_proba_logi_pathogenicity", "y_proba_logi_molecularQTL"]; out = []
    for f in sorted(glob.glob(str(REPO / "Data/otg_22_09/l2g/*.parquet"))):
        t = pq.read_table(f, columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", "y_proba_full_model", *PART], filters=pc.field("study_id").isin(st)).to_pandas(); t["key"] = t.study_id + "|" + t.chrom.astype(str) + "_" + t.pos.astype(str) + "_" + t.ref + "_" + t.alt; t = t[t.key.isin(want)]; d = (t.gene_id.map(g.tss) - t.pos).abs(); t = t[(t.gene_id.map(g.chrom) == t.chrom.astype(str)) & (d <= 500_000)]; out.append(t[["key", "gene_id", "y_proba_full_model", *PART]])
    t = pd.concat(out, ignore_index=True).sort_values(["key", "gene_id"], ignore_index=True); key, code = np.unique(t.key.to_numpy(str), return_inverse=True); tp = Top(code, 42); full = t.y_proba_full_model.to_numpy(); D, P, Q = (logit(t[c].to_numpy()).astype(float) for c in PART); W = [(a / 10, b / 10, (10 - a - b) / 10) for a, b in itertools.product(range(11), repeat=2) if a + b <= 10]; raw = lambda j: full.astype(float) if j == 0 else W[j - 1][0] * D + W[j - 1][1] * P + W[j - 1][2] * Q; score = lambda j: raw(j) + 1e-4 * D  # noqa: E731
    R = pd.read_parquet(V127 / "rows.parquet", columns=["studyLocusId", "gene", "type", "chromosome", "body"]); v = pd.read_parquet(REPO / "results/v112/loci.parquet", columns=["studyLocusId", "variantId"]).drop_duplicates("studyLocusId").set_index("studyLocusId").variantId; R["lead"] = R.studyLocusId.map(v); first = {}
    for i, k in enumerate(key):
        first.setdefault(k.split("|")[1], i)
    R["li"] = R.lead.map(first); R = R.dropna(subset=["li"]); R["li"] = R.li.astype(int); ge = t.gene_id.to_numpy("U15"); pos = {(a, b): i for i, (a, b) in enumerate(zip(code, ge))}; R["row"] = [pos.get(k, -1) for k in zip(R.li, R.gene)]; R = R[R.row >= 0].drop_duplicates(["type", "gene", "li"]).reset_index(drop=True); R["unit"] = R.type + "|" + R.gene
    import v102_lib as V
    R["cl"] = V.gene_clusters([sorted({a, *lst(b)}) for a, b in zip(R.gene, R.body)]); U = R.groupby("unit", sort=True).agg(type=("type", "first"), gene=("gene", "first"), chrom=("chromosome", "first"), n=("gene", "size"), cl=("cl", "first")); ui = pd.Index(U.index).get_indexer(R.unit); C = np.empty((len(U), len(W) + 1), np.float32); pick, ties = np.empty((len(key), len(W) + 1), np.int16), np.empty((len(key), len(W) + 1), np.int16)
    for j in range(len(W) + 1):
        ties[:, j] = np.add.reduceat(tp.hits(raw(j)).astype(np.int32), tp.st); s = score(j); pick[:, j], k = tp.pick(s); C[:, j] = np.bincount(ui, tp.hits(s)[R.row] / k[R.li], len(U)) / np.bincount(ui)
    sym = g.symbol.to_dict(); o = L.drop_duplicates("key").set_index("key").loc[key]; h = tp.hits(full); m = [sorted({sym[x] for x in ge[a:b][h[a:b]]}) == sorted(y) for a, b, y in zip(tp.st, np.r_[tp.st[1:], len(code)], o.l2g)]; print("loci", len(key), "gate, published pick equals v116:", np.mean(m), "| tuning genes", U.type.value_counts().to_dict(), flush=True)
    if np.mean(m) < 1:
        raise SystemExit("GATE FAILED")
    U.reset_index().to_parquet(OUT / "units_l2g22.parquet", index=False); np.savez_compressed(OUT / "credit_l2g22.npz", C=C); pd.DataFrame(W, columns=["w_position", "w_variant_effect", "w_qtl"]).to_parquet(OUT / "grid_l2g22.parquet", index=False); np.savez_compressed(OUT / "picks_l2g22.npz", key=key, start=np.r_[tp.st, len(code)], gene=ge, pick=pick, ties=ties); json.dump({"loci": len(key), "gate_published_pick": float(np.mean(m)), "tuning_genes": U.type.value_counts().to_dict()}, open(OUT / "build_l2g22.json", "w"))


if __name__ == "__main__":
    {"l2g25": l2g25, "l2g22": l2g22}[sys.argv[1]]()
