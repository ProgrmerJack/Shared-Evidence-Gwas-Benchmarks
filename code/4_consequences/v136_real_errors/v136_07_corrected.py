"""v136_07 — Note 44a: additions asked for by the code review, fixed before any outcome was opened. The registered script and its output stay as they are; functions are taken from it.
(1) Shared errors decided on ALL new signals, with a filter that looks only at the encoding gene beside it. (2) Overall value of the evidence at ALL new loci, with or without a colocalisation call. (3) Wrong-call rates with the strongest signal
per gene first, and a filter that does not depend on the call. (4) Sensitivity of A and B: encoding gene without an altering variant in ANY of its signals; signals that are also trans signals of another protein left out; strongest signals by rank.
Writes results/v136_real_errors/corrected.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v136_real_errors/ (F61, F62); amendments named in its code: Amendment 44.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v117_swap, v122_second_method, v125_qtl_new_labels.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/colocalisation, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/target, Data/ot_25_12/variant, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v136_real_errors/v136_07_corrected.py  (logged runtime 8 s, logs/v136/v136_07_corrected.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/30_v136/v136_07_corrected.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.argv = sys.argv[:1]
import v136_05_analysis as A  # noqa: E402
from v136_00_loci import CS  # noqa: E402

OUT = A.OUT; K = A.Cand(); L = pd.read_parquet(OUT / "loci.parquet"); D = pd.read_parquet(OUT / "calls.parquet"); Z = {"cs2g": np.load(OUT / "picks_cs2g.npz"), "l2g": np.load(OUT / "picks_l2g.npz")}; Z = {k: {a: v[a] for a in v.files} for k, v in Z.items()}; L["li"] = np.searchsorted(K.sl, L.studyLocusId.to_numpy(str)); L["rt"] = K.row(L.studyLocusId, L.gene); L["rc"] = -9; L["gene_clean"] = ~L.gene.isin(set(L.gene[L.cod_true > .01])); L["sig"] = L.groupby(["source", "gene"]).credibleSetlog10BF.rank(ascending=False, method="first"); L["dist_true"] = K.K.dbody.to_numpy()[L.rt]
V = pd.read_parquet(OUT / "var.parquet"); V = V[V.studyLocusId.isin(set(L.studyLocusId))]; T = set(pd.concat([ds.dataset(f, format="parquet").to_table(columns=["variantId"], filter=(pc.field("studyType") == "pqtl") & pc.field("isTransQtl")).to_pandas() for f in CS]).variantId); L["pleio"] = L.studyLocusId.isin(set(V.studyLocusId[V.variantId.isin(T)])); D = D.merge(L[["studyLocusId", "gene", "first", "seen", "block", "cod_true", "rank_true", "source", "gene_clean", "sig", "pleio", "li", "rt", "dist_true"]], on="studyLocusId"); D["rc"] = np.where(D.single, K.row(D.studyLocusId, D.called.fillna("")), -9); c = K.K.iloc[np.maximum(D.rc, 0)]; D["rank_called"] = np.where(D.single, c["rank"].to_numpy(), -1); D["call_alter"] = np.where(D.single, c.pip_alter.to_numpy(), 0); D["call_para"] = np.where(D.single, c.para.to_numpy(), False).astype(bool); new = ~D.seen; clean = (D.cod_true <= .01) & (D.call_alter <= .01) & ~D.call_para; CE = {k: v for k, v in A.CELLS.items() if v[0] != "flames"}; res = {"shared": {}, "value at all loci": {}, "errors": {}, "sensitivity": {}}
for n, k in (("all new signals (DECIDES)", new), ("no altering variant in the encoding gene", new & (D.cod_true <= .01)), ("strongest signal per gene", new & D["first"])):
    w, _ = A.shared(D[k]); gw = w["GTEx wrong, % of loci"]["ci95"]; w["highest lower bound the shared share can reach"] = gw[0]; w["word"] = A.shared_word(w["both name the same WRONG gene, % of loci"]); res["shared"][n] = w
for nm, ce in CE.items():
    o = {}
    for n, k in (("all new signals", ~L.seen), ("strongest signal per gene", ~L.seen & L["first"]), ("all new signals, no altering variant in the encoding gene", ~L.seen & (L.cod_true <= .01))):
        Q = L[k].reset_index(drop=True); B = A.Boot(Q); g = A.gains(Z, Q, ce); t = g["t1"] - g["t0"]; has = Q.studyLocusId.isin(set(D.studyLocusId[D.source_e == ce[3]])).to_numpy(); v = A.ci(B.m(t)); o[n] = {"loci": len(Q), "gain by the true gene": v, "word": A.value(v), "accuracy without E": A.ci(B.m(g["t0"])), "accuracy with E": A.ci(B.m(g["t1"])), "nearest gene body": A.ci(B.m((Q.rank_true == 0).to_numpy())), "loci with a call": {"loci": int(has.sum()), "gain": A.ci(B.m(t, has))}, "loci without a call": {"loci": int((~has).sum()), "gain": A.ci(B.m(t, ~has))}}
    res["value at all loci"][nm] = o
LN = L[~L.seen]
for n, k, l in (("strongest signal per gene (LEADS)", new & D["first"], LN[LN["first"]]), ("all new signals", new, LN), ("no altering variant in the encoding gene", new & (D.cod_true <= .01), LN[LN.cod_true <= .01])):
    res["errors"][n] = A.errors(D[k], K, l)
res["wrong GTEx calls by signal rank"] = {s: {str(int(r)): [int(x.single.sum()), round(100 * float(x.wrong.sum() / max(x.single.sum(), 1)), 1)] for r, x in D[new & (D.source_e == "gtex") & (D.source == s)].groupby(D.sig.clip(upper=6))} for s in ("UKB_PPP_EUR", "Sun_2018")}
for nm, ce in CE.items():
    o = {}
    for n, k in (("clean, and no altering variant in any signal of the encoding gene", new & clean & D.gene_clean), ("clean, not a trans signal of another protein", new & clean & ~D.pleio), ("clean, first or second signal of the protein", new & clean & (D.sig <= 2)), ("clean, third or later signal", new & clean & (D.sig > 2)), ("clean, nearest gene is the true one", new & clean & (D.rank_true == 0)), ("clean, nearest gene is not the true one", new & clean & (D.rank_true != 0))):
        x = A.cell(Z, D[k & (D.source_e == ce[3])].reset_index(drop=True), ce); o[n] = {"wrong rows": x["rows"]["wrong"], "genes": x["genes"]["wrong"], "A": x["wrong"]["gain on the label built from the call"], "B": x["wrong"]["gain by the true gene"], "word": x["word"]}
    res["sensitivity"][nm] = o
json.dump(res, open(OUT / "corrected.json", "w"), indent=1); print("finished")
