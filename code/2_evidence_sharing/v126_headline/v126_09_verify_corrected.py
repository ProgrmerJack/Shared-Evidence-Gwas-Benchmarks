"""v126_09 — independent recomputation of the corrected Amendment 33 numbers (Note 33a), on the machinery of v126_06 (own labels from raw tables, native xgboost, separate cS2G
parser); nothing is imported from v126_00-05 or v126_08. The text of the protein-assay rule is the same rule, retyped. Writes corrected/verify.json; exit 1 on mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v106, v107, v108_l2g_retrain, v112, v113_l2g_drug, v114_l2g_matrix, v117_swap, v122_second_method, v124_crispr_labels, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_06/evidence/sourceId=, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/disease, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input, Data/ot_gold_standards and 3 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_09_verify_corrected.py  (logged runtime 8 min, logs/v126/v126_09_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_09_verify_corrected.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import re

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

import v126_06_verify as V

Z, C2, G, REF, SH = V.Z, V.C2, V.G, V.REF, V.SH; NEW = V.OUT / "corrected"
PM = {"36349687", "21873549", "24578125", "27329260", "28887542", "30206230", "34002480", "34260947", "34542150", "35028426", "35396452", "35446786", "35459240", "36792583", "37286573", "37352370", "37859345", "37989062", "38116117", "38714679", "38815977", "39013416", "39067062", "39251807", "39747951"}
WORDS = ["protein level", "protein quantitative", "cystatin", "alkaline phosphatase", "aminotransferase", "glutamyltransferase", "glutamyl transferase", "apolipoprotein", "c-reactive protein", "thyroid stimulating hormone", "thyroid-stimulating hormone", "thyrotropin", "fibrinogen", "amylase", "creatine kinase", "lactate dehydrogenase", "sex hormone binding", "sex hormone-binding", "prostate-specific antigen", "prostate specific antigen", "ferritin", "tau protein", "troponin", "natriuretic", "insulin-like growth factor", "interleukin", "adiponectin", "leptin", "uromodulin"]


def named(t, p):
    l = t.lower()
    if "metabolite level" in l or "non-albumin" in l or "response to" in l:
        return False
    alb = re.search(r"\balbumin\b", l) and not ("creatinine" in l.split("albumin", 1)[1] or "globulin" in l.split("albumin", 1)[1]); return bool(p in PM or any(w in l for w in WORDS) or l.startswith(("level of protein", "levels of protein")) or re.search(r"\(x\d+\.\d+\)", l) or alb or re.search(r"\blipase\b|\big[agme]\b|transferrin(?! sat)|alpha.?1.?(anti|glyco|feto)", l))


def main():
    M = json.load(open(NEW / "headline.json")); R = V.labels(named, {"33649486"}); print("rows", R.groupby("l").size().to_dict(), flush=True); one = R.drop_duplicates("sl"); c = one[["sl", "chrom", "candidates"]].explode("candidates").rename(columns={"sl": "studyLocusId", "candidates": "geneId"})
    F = ds.dataset(sorted(map(str, (V.REPO / "Data/ot_25_12/l2g_feature_matrix").glob("*.parquet"))), format="parquet").to_table(columns=["studyLocusId", "geneId", *Z.FEATS], filter=pc.field("studyLocusId").isin(pa.array(sorted(set(one.sl)))) & (pc.field("isProteinCoding") == 1)).to_pandas().merge(c, on=["studyLocusId", "geneId"], validate="one_to_one"); code, sl = pd.factorize(F.studyLocusId); pos = {k: i for i, k in enumerate(zip(F.studyLocusId, F.geneId))}
    G["d"] = (Z.TR[Z.FEATS].to_numpy(np.float32), F[Z.FEATS].to_numpy(np.float32), Z.TR.goldStandardSet.to_numpy(), Z.TR.chrom.to_numpy(str), F.chrom.to_numpy(str), code, len(sl)); G["arm"] = {"FULL": list(range(27)), "NOQTL": [i for i, f in enumerate(Z.FEATS) if "Qtl" not in f]}; H = {}; seeds = list(range(401, 421))
    have = set(sl); R = R[R.sl.isin(have)].reset_index(drop=True); ps = np.array([pos.get(k, -1) for k in zip(R.sl, R.g)]); cd = pd.Series(np.arange(len(sl)), index=sl).loc[R.sl].to_numpy()
    with mp.get_context("fork").Pool(4) as p:
        for k, v in p.imap_unordered(V.job, [(a, s) for a in G["arm"] for s in seeds]):
            b = np.full(len(sl), -np.inf); np.maximum.at(b, code, v); t = v == b[code]; H[k] = np.where(ps >= 0, t[np.maximum(ps, 0)], False) / np.bincount(code[t], minlength=len(sl))[cd]
    D = np.stack([H[("FULL", s)] - H[("NOQTL", s)] for s in seeds], 1); fl = F.groupby("studyLocusId")[["pQtlColocH4Maximum", "eQtlColocH4Maximum", "sQtlColocH4Maximum"]].max().ge(.8); p4 = fl.iloc[:, 0].loc[R.sl].to_numpy(); anyq = fl.any(axis=1).loc[R.sl].to_numpy(); print("fits done", flush=True)
    x = C2.links(sorted(have)); cc = c.rename(columns={"studyLocusId": "sl", "geneId": "g"})[["sl", "g"]]; pk = {a: C2.picks(x, {s: 0 if s in off else w for s, w in C2.S7.items()}, cc).to_dict() for a, off in (("F", ()), ("N", ("GTeX_Finemapped",)))}; cr = {a: np.array([(g in t[s]) / len(t[s]) if s in t else 0. for s, g in zip(R.sl, R.g)]) for a, t in pk.items()}; an = {a: np.array([s in t for s in R.sl]) for a, t in pk.items()}; d0 = cr["F"] - cr["N"]; d1 = d0 - (an["F"].astype(int) - an["N"].astype(int)) / np.array([len(v) for v in R.candidates]); ky = R["index"].to_numpy(); out = {}
    for nm, keep in (("strict_clean", R.strict.to_numpy()), ("wide_clean", np.ones(len(R), bool))):
        q = R[keep].reset_index(drop=True); l = q.l.to_numpy(); cl = pd.factorize(Z.comps(q.assign(called=q.g, b=[list(v) for v in q.nearest_body], t=[list(v) for v in q.nearest1]), ["b", "t"]))[0]; K = cl.max() + 1; g = np.random.default_rng(424242); W = g.multinomial(K, np.full(K, 1 / K), size=5000).astype(float); S = g.multinomial(20, np.full(20, .05), size=5000) / 20
        def mn(A, m, cl=cl, W=W):
            A = A if A.ndim == 2 else np.repeat(A[:, None], 20, 1); u = np.zeros((W.shape[1], 20)); np.add.at(u, cl[m], A[m]); n = np.bincount(cl[m], minlength=W.shape[1])
            with np.errstate(all="ignore"):
                return np.array([100 * A[m].mean(), *(100 * ((W @ u) * S).sum(1) / (W @ n))])
        ref = lambda A, m: sum(w * mn(A, m & (l == a)) for a, w in REF.items()); al = np.ones(len(q), bool); d, c1, c0, f, n_ = D[keep], d1[keep], d0[keep], an["F"][keep], an["N"][keep]; p_, a_ = p4[keep], anyq[keep]; rr = np.isin(l, list(REF)); sh = sum(mn(d, l == a) for a in SH) / 3  # noqa: E731
        pi = sum(mn(p_.astype(float), a_ & (l == a)) for a in SH) / 300; mt = sum(mn(d, a_ & (l == a)) for a in SH) / 3 - pi * mn(d, a_ & rr & p_) - (1 - pi) * mn(d, a_ & rr & ~p_)
        own = {"L2G": sh - ref(d, al), "L2G shared": sh, "L2G non_shared": ref(d, al), "cS2G": mn(c1, f & (l == "eqtl_gtex")) - ref(c1, f), "cS2G both answer": mn(c0, f & n_ & (l == "eqtl_gtex")) - ref(c0, f & n_), "L2G matched": mt}; k = ky[keep]; T = pd.DataFrame(d).groupby([k, np.where(np.isin(l, SH), "s", np.where(rr, "n", "x"))]).mean().unstack(); loci = T.index[T[(0, "s")].notna() & T[(0, "n")].notna()]; df = np.stack([T.loc[loci, (j, "s")] - T.loc[loci, (j, "n")] for j in range(20)], 1); u = pd.factorize(pd.Series(cl).groupby(k).first().loc[loci])[0]; W2 = g.multinomial(u.max() + 1, np.full(u.max() + 1, 1 / (u.max() + 1)), size=5000).astype(float); own["same loci"] = mn(df, np.ones(len(df), bool), u, W2)
        t = M[nm]; m = {"L2G": t["L2G_and_raw_cS2G"]["L2G"]["all_QTL"]["overstatement"], "L2G shared": t["L2G_and_raw_cS2G"]["L2G"]["all_QTL"]["shared"], "L2G non_shared": t["L2G_and_raw_cS2G"]["L2G"]["all_QTL"]["non_shared"], "cS2G": t["cS2G"]["minus_random_label_expectation"]["overstatement"], "cS2G both answer": t["cS2G"]["both_versions_answer"]["overstatement"], "L2G matched": t["L2G_opportunity_matched"]["overstatement"], "same loci": t["both_label_types"]["difference"]}
        e = {a: {"est": float(v[0]), "ci95": [float(y) for y in np.nanquantile(v[1:], [.025, .975])]} for a, v in own.items()}; n = {a: int(v) for a, v in q.groupby("l").size().items()}; hw = {a: max(abs(y - w) for y, w in zip(e[a]["ci95"], m[a]["ci95"])) / ((m[a]["ci95"][1] - m[a]["ci95"][0]) / 2) for a in e}; nd = {a: abs(e[a]["est"] - m[a]["est"]) for a in e}
        out[nm] = {"n": n, "n_match": all(t["L2G_and_raw_cS2G"]["n"].get(a) == v for a, v in n.items()), "same_loci": [len(loci), t["both_label_types"]["loci"]], "own": e, "abs_diff": nd, "ci_diff_in_half_widths": hw}; out[nm]["all_match"] = bool(out[nm]["n_match"] and len(loci) == t["both_label_types"]["loci"] and max(nd.values()) < 1e-9 and max(hw.values()) < .25); print(nm, json.dumps(out[nm]), flush=True)
    ok = all(o["all_match"] for o in out.values()); out["all_match"] = ok; json.dump(out, open(NEW / "verify.json", "w"), indent=1); print("VERIFIED" if ok else "VERIFICATION FAILED"); raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
