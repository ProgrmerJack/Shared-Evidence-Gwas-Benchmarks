"""v113_01 — drug-target labels in L2G training (analysis notes (L2G_drug_labels)). Writes results/v113_l2g_drug/{drug.json, picks_*.parquet}.
--dry: random called genes and shuffled trial outcomes, few replicates, scratch output (code test; no real outcome).

Reproduction (see reproduce/manifest.yaml):
  Result: results/v113_l2g_drug/ (F8); amendments named in its code: Amendment 20.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v108_v119_l2g_refits/v113_01_drug.py  (logged runtime 28 min, logs/v113/v113_01_drug.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/12_v108/v113_01_drug.py
End of reproduction notes.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v113_lib as T  # noqa: E402
import v104_lib as E  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v104_01_e1_validate import load_common, sim_lookup  # noqa: E402
from v104_04_e1_rs import support  # noqa: E402

DRY = "--dry" in sys.argv
OUT = Path(os.environ["V113_DRY_OUT"]) if DRY else T.REPO / "results/v113_l2g_drug"
SRC = T.REPO / "results/v113_l2g_drug"
N_BOOT, N_DRAW, SEEDS = (50, 2, [1]) if DRY else (2000, 20, [1, 2, 3, 4, 5])
DRAW_SEED, BSEED = 20261233, 20261234
W = 500_000


def masks(tr, pos, n_draw, ambiguous_as_nondrug=False):
    """Training-row keep masks of every arm. A dropped credible set loses all its rows (positives and negatives)."""
    pos = pos.copy()
    if ambiguous_as_nondrug:
        amb = (pos.cls == "drug_only") & ~pos.chembl_p34 & ~pos.legacy_chembl & ~pos.gene_has_chembl_drug
        pos.loc[amb, "cls"] = "nondrug_only"
    d = set(pos[pos.cls == "drug_only"].studyLocusId); lost = int(pos.studyLocusId.isin(d).sum())
    pure = pos.groupby("studyLocusId").cls.agg(lambda x: set(x) == {"nondrug_only"}); pool = np.array(sorted(pure.index[pure]))
    npos = pos.groupby("studyLocusId").size(); sl = tr.studyLocusId
    keep = {"FULL": np.ones(len(tr), bool), "NODRUG": ~sl.isin(d).to_numpy(), "NODRUGANY": ~sl.isin(set(pos[pos.cls != "nondrug_only"].studyLocusId)).to_numpy()}
    rng = np.random.default_rng(DRAW_SEED); removed = {"NODRUG": lost}; dropped = {}
    pp = pos[pos.studyLocusId.isin(set(pool))]; by_gene = pp.groupby("geneId").studyLocusId.agg(set); genes = np.array(sorted(by_gene.index))
    for j in range(n_draw):
        o = rng.permutation(pool); k = int(np.searchsorted(np.cumsum(npos[o].to_numpy()), lost)) + 1
        dropped[f"RAND_{j}"] = sorted(o[:k].tolist())
        keep[f"RAND_{j}"] = ~sl.isin(set(o[:k])).to_numpy(); removed[f"RAND_{j}"] = int(npos[o[:k]].sum())
        drop, n = set(), 0
        for g in rng.permutation(genes):  # whole genes that still fit; the rest is filled with single random sets, so sizes match
            new = by_gene[g] - drop; add = int(npos[sorted(new)].sum())
            if n + add <= lost:
                drop |= new; n += add
        for s in rng.permutation(np.array(sorted(set(pool) - drop))):
            if n >= lost:
                break
            drop.add(s); n += int(npos[s])
        dropped[f"RGENE_{j}"] = sorted(drop)
        keep[f"RGENE_{j}"] = ~sl.isin(drop).to_numpy(); removed[f"RGENE_{j}"] = int(npos[sorted(drop)].sum())
    if tr.goldStandardSet[~keep["NODRUG"]].sum() != lost:
        raise RuntimeError("positives removed do not match the source table")
    return keep, removed, dropped


def evaluate(P, panels, n_draw):
    """Arm accuracies and registered contrasts for each panel (boolean masks over P), joint cluster bootstrap."""
    y = lambda a: T.V.correctness(P[f"pick_{a}"], P.called.tolist())  # noqa: E731
    cols = {"body": y("body"), "L2G": y("L2G")}
    for m in ("REL", "LOCO"):
        for a in ("FULL", "NODRUG", "NODRUGANY"):
            cols[f"{a}_{m}"] = y(f"{a}_{m}")
        for r in ("RAND", "RGENE"):
            cols[f"{r}_{m}"] = np.mean([y(f"{r}_{j}_{m}") for j in range(n_draw)], axis=0)
    names = list(cols); Y = np.column_stack(list(cols.values())); ix = {k: i for i, k in enumerate(names)}
    if np.isnan(Y).any():
        raise RuntimeError("row without a pick")
    cl = T.clusters(P, ["TSS", "body", "L2G", "cS2G"] + [f"{a}_{m}" for m in ("REL", "LOCO") for a in ("FULL", "NODRUG", "NODRUGANY")])
    con = {"A": ("FULL_REL", "body"), "E": ("RAND_REL", "NODRUG_REL"), "raw_drop": ("FULL_REL", "NODRUG_REL"), "E_gene": ("RGENE_REL", "NODRUG_REL"),
           "size_loss": ("FULL_REL", "RAND_REL"), "any_drop": ("FULL_REL", "NODRUGANY_REL"), "I": ("FULL_REL", "FULL_LOCO"), "A_loco": ("FULL_LOCO", "body"),
           "E_loco": ("RAND_LOCO", "NODRUG_LOCO"), "E_gene_loco": ("RGENE_LOCO", "NODRUG_LOCO"), "raw_drop_loco": ("FULL_LOCO", "NODRUG_LOCO"),
           "NODRUG_vs_body": ("NODRUG_REL", "body"), "NODRUG_vs_body_loco": ("NODRUG_LOCO", "body")}
    out = {}
    for name, mask in panels.items():
        mask = np.asarray(mask)
        if mask.sum() < 10:
            out[name] = {"n": int(mask.sum())}; continue
        rep = T.boot_means(Y[mask], np.zeros(mask.sum(), int), 1, cl[mask], N_BOOT, BSEED)[:, 0]; pt = Y[mask].mean(0)
        e = {"n": int(mask.sum()), "n_clusters": int(len(np.unique(cl[mask]))), "acc": {k: 100 * float(pt[i]) for k, i in ix.items()}}
        for k, (a, b) in con.items():
            e[k] = {"est": 100 * float(pt[ix[a]] - pt[ix[b]]), "ci95": T.ci(100 * (rep[:, ix[a]] - rep[:, ix[b]]))}
        e["draws_with_drop_ge_NODRUG"] = {m: int(sum(100 * (pt[ix[f"FULL_{m}"]] - y(f"RAND_{j}_{m}")[mask].mean()) >= 100 * (pt[ix[f"FULL_{m}"]] - pt[ix[f"NODRUG_{m}"]]) - 1e-9
                                              for j in range(n_draw))) for m in ("REL", "LOCO")}
        e["share"] = e["E"]["est"] / e["A"]["est"] if e["A"]["est"] > 0 else None
        e["share_loco"] = e["E_loco"]["est"] / e["A_loco"]["est"] if e["A_loco"]["est"] > 0 else None
        out[name] = e
    return out


def drug_counts(P):
    d, c = P[P.panel == "drug"], P[P.panel == "control"]
    return {"drug_UKB": int((d.u == "UKB").sum()), "drug_FinnGen": int((d.u == "FinnGen").sum()), "drug_gene_training_positive": int(d.gene_training_positive.sum()),
            "drug_in_training_rows": int(d.in_training_positive.sum()), "control": int((~c.excluded_gene).sum()), "control_no_exclusions": int(len(c))}


def decide(d, control):
    if d["share"] is None:
        v = "undecided"
    elif d["E"]["ci95"][0] > 0:
        v = "mainly from drug labels" if d["share"] >= 0.5 else "partly from drug labels"
    elif d["E"]["ci95"][1] < 0.5 * d["A"]["est"]:
        v = "not mainly from drug labels"
    else:
        v = "undecided"
    ok = control["E"]["ci95"][0] > -2 and control["E"]["ci95"][1] < 2
    return v + ("" if ok else " (not specific)")


def relative_success(feats, params, tr, trc, keep, rng_dry):
    L = pd.read_parquet(T.REPO / "results/v104/e1_loci.parquet"); L = L[L.matched].reset_index(drop=True)
    for c in ("mesh", "r2", "r3"):
        L[c] = L[c].apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    m = T.credible_meta(set(L.studyLocusId), ("chromosome", "position")); g = genes_pc()
    sym = g.set_index("gene")["symbol"].to_dict(); by = {c: x.sort_values("tss") for c, x in g.groupby("chrom")}
    cand = {}
    for s, c, p in zip(m.index, m.chromosome.astype(str), m.position):
        if c in by:
            t = by[c].tss.to_numpy(); q = by[c].gene.to_numpy()[np.searchsorted(t, p - W):np.searchsorted(t, p + W, side="right")]
            if len(q):
                cand[s] = set(q)
    fm = T.M.load_fm(set(cand), feats)
    have = set(fm.studyLocusId[[x in cand[s] for s, x in zip(fm.studyLocusId, fm.geneId)]])
    fm = fm[fm.studyLocusId.isin(have)]  # a credible set whose feature-matrix genes are all outside the v104 candidates gives no support
    S = T.Scorer(fm, {s: c for s, c in cand.items() if s in have}, feats, params, tr, trc); S.set_chrom(m.chromosome.astype(str).to_dict()); del fm

    def genes_of(arm, mode):
        sc = S.score(feats, 777, mode, keep[arm]); t = S.tops(sc); mx = np.full(len(S.sl), -np.inf); np.maximum.at(mx, S.code, sc); ok = dict(zip(S.sl, mx >= 0.05))
        return [sorted({sym.get(x, x) for x in t[s]}) if s in t and ok[s] else [] for s in L.studyLocusId]
    pp, indic = load_common(); TI = E.ti_universe(pp, indic); pairs = sim_lookup()
    if rng_dry is not None:
        o = rng_dry.permutation(len(TI)); TI["launched"] = TI.launched.to_numpy()[o]; TI["in_clinic"] = TI.in_clinic.to_numpy()[o]
    sup = {"body": support(TI, L, "r2", pairs)[0]}
    L["FULL_REL"] = genes_of("FULL", "insample")
    gate = float(np.mean([a == sorted(b) for a, b in zip(L.FULL_REL, L.r3)]))
    if gate != 1.0:
        raise RuntimeError(f"RS gate failed: {gate:.5f} of loci reproduce v104 L2G picks")
    arms = [("NODRUG", "REL"), ("NODRUGANY", "REL"), ("FULL", "LOCO"), ("NODRUG", "LOCO"), ("NODRUGANY", "LOCO")] + [(f"{r}_{j}", md) for r in ("RAND", "RGENE") for j in range(N_DRAW) for md in ("REL", "LOCO")]
    for a, md in arms:
        L[f"{a}_{md}"] = genes_of(a, "insample" if md == "REL" else "loco")
    for k in ["FULL_REL"] + [f"{a}_{md}" for a, md in arms]:
        sup[k] = support(TI, L, k, pairs)[0]
    ic, la = TI.in_clinic.to_numpy(), TI.launched.to_numpy()
    full = {k: E.rs_counts(v, ic, la) for k, v in sup.items()}; rs = {k: E.katz_rs(*c) for k, c in full.items()}
    rng = np.random.default_rng(BSEED); R = {k: np.empty(N_BOOT) for k in sup}
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, len(TI), len(TI)), minlength=len(TI)).astype(float)
        for k in sup:
            R[k][b] = E.katz_rs(*E.rs_counts(sup[k], ic, la, w))[0]
    lg = {k: np.log(v) for k, v in R.items()}; rk = [f"RAND_{j}_REL" for j in range(N_DRAW)]
    lr = np.mean([lg[k] for k in rk], axis=0); l0 = float(np.mean([np.log(rs[k][0]) for k in rk])); ln = lambda k: float(np.log(rs[k][0]))  # noqa: E731
    grp = {f"{r}_{md}": [f"{r}_{j}_{md}" for j in range(N_DRAW)] for r in ("RAND", "RGENE") for md in ("REL", "LOCO")}
    gm = {k: {"rs": float(np.exp(np.mean([np.log(rs[a][0]) for a in v]))), "ci95_boot": [float(np.exp(q)) for q in T.ci(np.mean([lg[a] for a in v], axis=0))]} for k, v in grp.items()}
    res = {"loci": len(L), "random_arms_geomean": gm, "gate_fraction_identical_to_v104": gate, "arms": {k: {"counts": full[k], "rs": rs[k][0], "ci95_boot": T.ci(R[k])} for k in sup if not k.startswith("R")},
           "top_gene_changed_FULL_vs_NODRUG": int(sum(a != b for a, b in zip(L.FULL_REL, L.NODRUG_REL))),
           "log_ratio": {"FULL-NODRUG": {"est": ln("FULL_REL") - ln("NODRUG_REL"), "ci95": T.ci(lg["FULL_REL"] - lg["NODRUG_REL"])},
                         "RAND-NODRUG": {"est": l0 - ln("NODRUG_REL"), "ci95": T.ci(lr - lg["NODRUG_REL"])},
                         "FULL-FULL_LOCO": {"est": ln("FULL_REL") - ln("FULL_LOCO"), "ci95": T.ci(lg["FULL_REL"] - lg["FULL_LOCO"])},
                         "FULL-body": {"est": ln("FULL_REL") - ln("body"), "ci95": T.ci(lg["FULL_REL"] - lg["body"])},
                         "NODRUG-body": {"est": ln("NODRUG_REL") - ln("body"), "ci95": T.ci(lg["NODRUG_REL"] - lg["body"])}}}
    if not DRY:
        ref = json.load(open(T.REPO / "results/v104/e1.json"))["rs_obs"]["r3"]["rs_katz"][0]
        if abs(ref - rs["FULL_REL"][0]) > 1e-9:
            raise RuntimeError("RS of the released arm differs from v104")
    L[["gid", "studyLocusId", "FULL_REL", "NODRUG_REL", "FULL_LOCO", "NODRUG_LOCO"]].to_parquet(OUT / "picks_rs.parquet", index=False)
    return res


def main():
    if not DRY:
        T.require_frozen("drug", None)
    OUT.mkdir(parents=True, exist_ok=True)
    if not json.load(open(SRC / "sources.json"))["gate"]["passes"]:
        raise RuntimeError("source gate not passed")
    params, feats, _ = T.M.published_model()
    tr = pd.read_parquet(T.M.MODEL_DIR / "train.parquet"); T.M.check_training(tr, feats)
    trc = tr.studyLocusId.map(T.credible_meta(set(tr.studyLocusId)).chromosome.astype(str)).to_numpy()
    pos = pd.read_parquet(SRC / "positives.parquet")
    keep, removed, dropped = masks(tr, pos, N_DRAW)
    cg = T.M.contam_set(); parts = []
    for u in ("UKB", "FinnGen"):
        parts += [T.make_panel(u, ["chembl"], None).assign(panel="drug"), T.make_panel(u, ["coding_ind", "burden"], None).assign(panel="control")]
    P = pd.concat(parts, ignore_index=True); P["excluded_gene"] = P.called.isin(cg)
    pk = set(zip(pos.studyLocusId, pos.geneId)); P["in_training_positive"] = [k in pk for k in zip(P.studyLocusId, P.called)]
    P["gene_training_positive"] = P.called.isin(set(pos.geneId))
    if not DRY:
        T.require_frozen("drug", drug_counts(P))
    if DRY:
        r = np.random.default_rng(0); P["called"] = [c[r.integers(len(c))] for c in P.cands]
    cand = {}
    for s, c in zip(P.studyLocusId, P.cands):
        if cand.setdefault(s, set(c)) != set(c):
            raise RuntimeError("one credible set with two candidate sets")
    S = T.Scorer(T.M.load_fm(set(cand), feats), cand, feats, params, tr, trc); S.set_chrom(dict(zip(P.studyLocusId, P.chrom)))

    def add(Q, kp, seed, modes):
        new = {}
        for a, k in kp.items():
            for md, mode in modes:
                t = S.tops(S.score(feats, seed, mode, k)); new[f"pick_{a}_{md}"] = [t[s] for s in Q.studyLocusId]
        return pd.concat([Q.drop(columns=[c for c in new if c in Q]), pd.DataFrame(new, index=Q.index)], axis=1)
    both = [("REL", "insample"), ("LOCO", "loco")]
    P = add(P, keep, 777, both)
    if not all(a == b for a, b in zip(P.pick_FULL_REL, P.pick_L2G)):
        raise RuntimeError("released picks not reproduced")
    dr, ct = (P.panel == "drug").to_numpy(), (P.panel == "control").to_numpy(); exc = P.excluded_gene.to_numpy()
    tp, it = P.gene_training_positive.to_numpy(), P.in_training_positive.to_numpy()
    panels = {"drug": dr, "control": ct & ~exc, "control_no_exclusions": ct, "drug_UKB": dr & (P.u == "UKB"), "drug_FinnGen": dr & (P.u == "FinnGen"),
              "drug_gene_is_training_positive": dr & tp, "drug_gene_not_training_positive": dr & ~tp, "drug_without_in_training_rows": dr & ~it,
              "control_coding_ind": ct & ~exc & (P.source == "coding_ind"), "control_burden": ct & ~exc & (P.source == "burden")}
    res = {"dry": DRY, "removed_positives": removed, "n_train_rows_kept": {k: int(v.sum()) for k, v in keep.items() if not k.startswith("R")},
           "input_sha256": {str(p.relative_to(T.REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                            [T.REPO / f"results/v102/{k}_{u}.parquet" for k in ("loci", "coloc_calls", "cs2g_picks") for u in ("UKB", "FinnGen")]
                            + [SRC / "positives.parquet", T.REPO / "results/v104/e1_loci.parquet", T.M.MODEL_DIR / "train.parquet"]},
           "panels": evaluate(P, panels, N_DRAW)}
    res["decision"] = decide(res["panels"]["drug"], res["panels"]["control"])
    print("main done", flush=True)
    k2, rem2, _ = masks(tr, pos, N_DRAW, True); A = evaluate(add(P, k2, 777, both), {"drug": dr, "control": ct & ~exc}, N_DRAW)
    res["sensitivity_ambiguous_as_nondrug"] = {"removed": rem2["NODRUG"], "decision": decide(A["drug"], A["control"]), **{k: A["drug"][k] for k in ("A", "E", "raw_drop", "share")}}
    res["seeds"] = {}
    for sd in SEEDS:
        B = evaluate(add(P, keep, sd, [("REL", "insample")]), {"drug": dr, "control": ct & ~exc}, N_DRAW)
        res["seeds"][sd] = {"decision": decide(B["drug"], B["control"]), **{k: B["drug"][k] for k in ("A", "E", "raw_drop", "share")}, "control_E": B["control"]["E"]}
    res["seed_disagreements"] = sum(v["decision"].replace(" (not specific)", "") != res["decision"].replace(" (not specific)", "") for v in res["seeds"].values()); res["seed_unstable"] = res["seed_disagreements"] >= 2
    P.drop(columns=["cands"] + [c for c in P if c.startswith("pick_RGENE")]).to_parquet(OUT / "picks_panel.parquet", index=False)
    del S
    json.dump(dropped, open(OUT / "random_draws.json", "w"))
    json.dump(res, open(OUT / "drug_partial.json", "w"), indent=1)  # kept if the relative-success stage fails
    res["relative_success"] = relative_success(feats, params, tr, trc, keep, np.random.default_rng(0) if DRY else None)
    res["registered_decision"] = res["decision"] + (" (SEED-UNSTABLE)" if res["seed_unstable"] else "")
    json.dump(res, open(OUT / "drug.json", "w"), indent=1)
    print("finished (dry)" if DRY else f"DECISION: {res['registered_decision']}", flush=True)


if __name__ == "__main__":
    main()
