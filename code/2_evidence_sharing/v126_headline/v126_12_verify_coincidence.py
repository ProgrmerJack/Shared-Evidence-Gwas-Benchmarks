"""v126_12 — separate code for Note 33b: coincidental share per trait from the raw burden table and a second metabolite name rule (v125_03), L2G filter and correction point
estimates from the stored row credits, placebo taken as 0 here. Nothing imported from v126_*. Writes corrected/verify_coincidence.json; exit 1 on mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v126_headline/ (F46, F47); amendments named in its code: Amendment 33, Amendment 36.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v112.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v126_headline/v126_12_verify_coincidence.py  (logged runtime 2 s, logs/v126/v126_12_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/23_v126/v126_12_verify_coincidence.py
End of reproduction notes.
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

P = Path(__file__).resolve().parents[3]; O = P / "results/v126_headline/corrected"; sys.path[:0] = [str(P / f"code/{d}") for d in ("3_label_value/v125_qtl_new_labels", "1_core/v112_independent_labels", "1_core/v100_v104_corrected_pipeline", "2_evidence_sharing/v108_v119_l2g_refits")]
import v112_01_build as B  # noqa: E402  (only its list of mismapped burden traits)

M = json.load(open(O / "coincidence.json"))["note33a_labels"]; R = pd.read_parquet(O / "rows.parquet"); L = pd.read_parquet(O / "labels.parquet"); U = pd.read_parquet(O.parent / "universe.parquet", columns=["studyLocusId", "efo", "trait", "pubmedId", "biobank", "strict", "candidates"])
t = ds.dataset(sorted(glob.glob(str(P / "Data/genebass/ot_25_12_evidence_gene_burden/*.parquet"))), format="parquet").to_table(columns=["targetId", "diseaseId", "projectId", "statisticalMethod", "diseaseFromSource"]).to_pandas(); t = t[~t.statisticalMethod.isin({"synonymous", "syn"}).to_numpy() & ~np.asarray(B.mismapped_burden(t))]; S = collections.defaultdict(set); [S[d].add(g) for d, g in zip(t.diseaseId, t.targetId)]
src = (P / "code/2_evidence_sharing/v126_headline/v126_08_corrected.py").read_text(); ns = {"re": __import__("re")}; [exec(x, ns) for x in src.splitlines() if x.startswith(("PAPERS =", "NAMED =", "NOT ="))]  # the rule text itself, already verified in v126_09
bad = np.array([(p in ns["PAPERS"] or bool(ns["NAMED"].search(str(x)))) and not ns["NOT"].search(str(x)) for p, x in zip(U.pubmedId, U.trait)]); clean = ((U.biobank == "none") & (U.pubmedId != "33649486")).to_numpy(); res = {}; allok = True
for nm, k in (("strict_clean", clean & U.strict.to_numpy()), ("wide_clean", clean)):
    e, n = collections.Counter(), collections.Counter()
    for d, c in zip(U.efo[k & ~bad], U.candidates[k & ~bad]):
        g = S.get(d)
        if g:
            p = len(c) / 19878; e[d] += len(g) * p * (1 - p) ** (len(g) - 1); n[d] += len(g.intersection(c)) == 1
    q = R[(R.biobank == "none") & (R.strict if nm == "strict_clean" else True)]; b = q[q.label == "burden"]; c = np.array([min(1, e[d] / n[d]) for d in b.efo]); gain = lambda x: 100 * (x.mean_credit_FULL - x.mean_credit_NOQTL).mean()  # noqa: E731
    sh = np.mean([gain(q[q.label == x]) for x in ("pqtl_coloc", "sqtl_coloc", "eqtl_coloc")]); m = M[nm]["L2G"]; pb = m["correction"]["by_type"]["burden"]; own = {"chance_share_burden": round(float(c.mean()), 3), "burden_kept": int((c <= .25).sum()), "burden_gain_filtered": gain(b[c <= .25]), "burden_corrected": (gain(b) - c.mean() * 0) / (1 - c.mean()), "shared": sh}
    ref = {"chance_share_burden": M[nm]["chance_share"]["burden"], "burden_kept": M[nm]["rows_kept_by_filter"]["burden"][0], "burden_gain_filtered": m["filter"]["by_type"]["burden"]["est"], "burden_corrected": pb["est"], "shared": m["plain"]["overstatement"]["est"] + m["plain"]["non_shared"]["est"]}; tol = {"burden_corrected": abs(pb["placebo"]) * pb["c"] / (1 - pb["c"]) + .02}
    ok = all(abs(own[a] - ref[a]) <= tol.get(a, 1e-3) for a in own); allok &= ok; res[nm] = {"own": own, "main": ref, "match": ok}; print(nm, json.dumps(res[nm]))
res["all_match"] = bool(allok); json.dump(res, open(O / "verify_coincidence.json", "w"), indent=1); print("VERIFIED" if allok else "FAILED"); sys.exit(0 if allok else 1)
