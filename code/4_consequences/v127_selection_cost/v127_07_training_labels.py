"""v127_07 — POST HOC for Amendment 34 (asked for after registration, suggested by F44): do the labels a method is tuned on decide how much weight it gives to QTL evidence?
Each tuning set is ONE label type (250 genes, other chromosomes, 400 draws). Outcome, label-free: how often the chosen setting follows the gene that the shared evidence alone names, at loci of types not used for tuning here (CRISPRi, metabolite, independent coding; each gene once, only loci where another gene could be named).
Words: "raises" / "lowers" = 95% interval of the difference from the reference above / below 0; else "undecided". References: the published setting, and PLACEBO tuning (random nameable genes). cS2G also: the loss on held-out GTEX labels when the GTEx weight of the chosen setting is put to 0.
FLAMES is not used: it suggested the question. Writes results/v127_selection_cost/training_labels.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v127_selection_cost/ (F49, F51); amendments named in its code: Amendment 34, Amendment 7.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v122_second_method.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v127_selection_cost/v127_07_training_labels.py  (log logs/v127_07.log; runtime not recorded)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v127/v127_07_training_labels.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v127_02_credit as Q2  # noqa: E402
import v127_03_select as S  # noqa: E402

AT = ["CRISPRI", "METAB", "CODING_IND"]; TUNE = {"cs2g": ["GTEX", "EQTL_OTHER", "BURDEN", "CODING_OWN", "PLACEBO"], "l2g": ["EQTL", "SQTL", "PQTL", "BURDEN", "CODING_OWN", "PLACEBO"]}


def gtex_removed(U):
    """Credit of every setting on GTEX rows after its GTEx weight is set to 0 (units x settings)."""
    from v122_lib import K, Locus
    X = pd.read_parquet(S.OUT / "links.parquet"); P = pd.read_parquet(S.OUT / "unit_rows_cs2g.parquet"); P = P[P.type == "GTEX"].reset_index(drop=True); X = X[X.studyLocusId.isin(set(P.studyLocusId))].reset_index(drop=True); R = pd.read_parquet(S.OUT / "rows.parquet", columns=["studyLocusId", "cands"]).drop_duplicates("studyLocusId").rename(columns={"cands": "candidates"}); L = Locus(X); ok = L.mask(R); o = np.lexsort((L.ge, L.sl)); o = o[ok[o]]; q = Q2.Pick(L.sl[o], L.ge[o], P); G = np.load(S.OUT / "grid_cs2g.npz", allow_pickle=False)["G"].copy(); G[:, K.index("GTeX_Finemapped")] = 0; n = np.bincount(P.ui, minlength=len(U)); C = np.zeros((len(U), len(G)), np.float32)
    for j, w in enumerate(G):
        s = L.scores(w)[o]; C[:, j] = np.bincount(P.ui, q.credit(np.where(s > 1e-12, s, -np.inf)), len(U)) / np.maximum(n, 1)
    return C


def main():
    out = {}
    for fam in ("l2g", "cs2g"):
        z, g, U, ex = S.load(fam); C = z["C"]; name = "follow_GTeX_Finemapped" if fam == "cs2g" else "follow_QTL"; F, el = ex[name]; w_el = (el > 0).astype(float); ty, ch = U.type.to_numpy(), U.chrom.to_numpy(); cl, inv = np.unique(U.cl, return_inverse=True); rng = np.random.default_rng(20261399); B = S.R; wb = np.array([np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl))[inv] for _ in range(B)]).astype(np.int32); one = np.ones(len(U), np.int32); D = S.Draws(U, fam, rng); arms = [*TUNE[fam], "PUBLISHED"]; loss = fam == "cs2g"; C0 = gtex_removed(U) if loss else None
        num = np.zeros((2, B, len(arms))); den = np.zeros((2, B)); pt = np.zeros((2, len(arms))); pd_ = np.zeros(2); conf = np.zeros((len(arms), C.shape[1]))
        for c in sorted(set(ch[np.isin(ty, AT)])):
            te = np.nonzero(np.isin(ty, AT) & (ch == c) & (w_el > 0))[0]; tl = np.nonzero((ty == "GTEX") & (ch == c))[0] if loss else np.zeros(0, int)
            for i, a in enumerate(arms):
                if a == "PUBLISHED":
                    t0 = np.zeros((1, C.shape[1]), np.float32); t0[0, 0] = 1; tb = np.repeat(t0, B, 0)
                else:
                    p = D.pool([a], c); t0 = S.choose(C, np.array([D.take(p, one, S.M) for _ in range(S.K0)])).mean(0, keepdims=True); tb = S.choose(C, np.array([D.take(p, wb[r], S.M) for r in range(B) for _ in range(S.KB)])).reshape(B, S.KB, -1).mean(1)
                conf[i] += t0[0]; pt[0, i] += (F[te] @ t0[0]).sum(); num[0, :, i] += ((tb @ F[te].T) * wb[:, te]).sum(1)
                if loss:
                    d = C[tl] - C0[tl]; pt[1, i] += (d @ t0[0]).sum(); num[1, :, i] += ((tb @ d.T) * wb[:, tl]).sum(1)
            pd_ += [len(te), len(tl)]; den[0] += wb[:, te].sum(1); den[1] += wb[:, tl].sum(1)
        conf /= conf.sum(1, keepdims=True); o = out[fam] = {"loci_genes": int(pd_[0])}
        for m, n in enumerate(["follow", "loss_on_GTEX_when_removed"][:1 + loss]):
            v = 100 * pt[m] / pd_[m]; b = 100 * num[m] / den[m][:, None]; r = o[n] = {"value": {a: {"est": float(v[i]), "ci95": [float(x) for x in np.percentile(b[:, i], [2.5, 97.5])]} for i, a in enumerate(arms)}}
            for ref in ("PUBLISHED", "PLACEBO", "BURDEN"):
                k = arms.index(ref); r[f"minus {ref}"] = {a: {"est": float(v[i] - v[k]), "ci95": (q := [float(x) for x in np.percentile(b[:, i] - b[:, k], [2.5, 97.5])]), "word": "raises" if q[0] > 0 else "lowers" if q[1] < 0 else "undecided"} for i, a in enumerate(arms) if a != ref}
        if fam == "cs2g":
            o["mean_weights"] = {a: dict(zip(g["names"].tolist(), map(float, 10 ** (conf[i] @ np.log10(np.maximum(g["G"], 0.03)))))) for i, a in enumerate(arms)}
        else:
            G = pd.read_parquet(S.OUT / "grid_l2g.parquet"); bl = (G.kind == "blend").to_numpy(); o["mean_qtl_weight_in_blends"] = {a: float((conf[i][bl] * G.w_qtl[bl]).sum() / max(conf[i][bl].sum(), 1e-9)) for i, a in enumerate(arms)}
        print(fam, json.dumps(o, indent=1), flush=True)
    json.dump(out, open(S.OUT / "training_labels.json", "w"), indent=1)


if __name__ == "__main__":
    main()
