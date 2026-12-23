"""v142_02 — separate code for Amendment 50: re-reads the three supplements with pandas.read_excel, re-matches to the truth credible sets (own normalisation, own liftover call), maps symbols with the project gene table plus the OT target table read again, recomputes P1, S1, S2; checks that every raw cell quoted in table.parquet occurs in the source workbook. Writes verify.json. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v142_published_claims/ (F66); amendments named in its code: Amendment 50.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v124_crispr_labels, v125_qtl_new_labels, v126_headline, v129_true_value.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/5_published_claims/v142_published_claims/v142_02_verify.py  (logged runtime 21 s, logs/v142/v142_02.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/33_v142/v142_02_verify.py
End of reproduction notes.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v142_published_claims"; D = R / "Data"; sys.path[:0] = [str(R / "code/2_evidence_sharing/v126_headline"), str(R / "code/1_core/v100_v104_corrected_pipeline")]
from v126_00_universe import variants  # noqa: E402  (credible-set variants only)
from pyliftover import LiftOver  # noqa: E402

P = pd.read_parquet(R / "results/v129_true_value/panel.parquet"); P = P[(P.type == "metabolite") & P.susie.astype(bool) & (P.trait_chance / P.trait_labels <= .25)]; P = P[P.groupby(["id", "trait"]).gene.transform("nunique") == 1].drop_duplicates(["id", "traitFromSource"])
key = lambda s: "".join(ch for ch in re.sub(r"^(cerebrospinal fluid|urine|plasma) | levels( in chronic kidney disease)?$", "", str(s).lower().strip()) if ch.isalnum())  # noqa: E731
V = variants(set(P.id)).to_pandas(); lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); h38, h19 = {}, {}
for i, v in zip(V.studyLocusId, V.variantId):
    c, p = v.split("_")[:2]; h38.setdefault(i, set()).add((c, int(p))); r = lo.convert_coordinate("chr" + c, int(p)); h19.setdefault(i, set()).add((c, int(r[0][1]))) if r else None
x = pd.read_excel(D / "chen2023_metab_supp/MOESM4.xlsx", sheet_name="ST5", header=2).dropna(subset=["CHR", "Metabolite"]); y = pd.read_excel(D / "schlosser2023_supp/MOESM6.xlsx", sheet_name="ST11", header=2).dropna(subset=["Index SNP"]); z = pd.read_excel(D / "wang2024_csf_supp/MOESM4.xlsx", sheet_name="ST5", header=1).dropna(subset=["effector_gene"])
cols = list(x.columns); E_, B_, F_ = (next(c for c in cols if c.strip().startswith(s)) for s in ("Expression relevant", "Biological relevant", "Effector genes")); split = lambda s: [g for g in re.split(r"[;, /]+", str(s)) if g and g not in ("NA", "nan", "-", "None")]  # noqa: E731
rows = []
for t in P.itertuples(index=False):
    k, urine = key(t.traitFromSource), t.traitFromSource.lower().startswith("urine")
    if t.pubmedId == "36635386":
        for r in x[x.Metabolite.map(key) == k].itertuples(index=False):
            if (str(int(r.CHR)), int(r[6])) in h38.get(t.id, ()):
                rows.append((t.id, t.gene, split(getattr(r, F_) if False else r[cols.index(F_)]), split(r[cols.index(E_)]), True))
    if t.pubmedId == "37277652":
        for r in y[(y.Biochemical.map(key) == k) & (y.Matrix.str.lower() == ("urine" if urine else "plasma"))].itertuples(index=False):
            if (str(int(r.Chromosome)), int(r[5])) in h19.get(t.id, ()):
                sc = dict(re.findall(r"([^;()]+)\(([^)]*)\)", str(r[7]))); a = str(r[1]); rows.append((t.id, t.gene, [a], [g for g, c in sc.items() if "E" in c], "E" in sc.get(a, "")))
    if t.pubmedId == "39528826":
        for r in z[z.Metabolite.map(key) == k].to_dict("records"):
            if (str(int(r["chr"])), int(r["pos_GRCh38"])) in h38.get(t.id, ()):
                rows.append((t.id, t.gene, [str(r["effector_gene"])], [], str(r["eQTL_sum"]).strip() not in ("0", "nan", "None", "NA", "")))
G = pd.DataFrame(rows, columns=["id", "truth", "named", "qlist", "qtl"]); tg = ds.dataset(D / "ot_25_12/target").to_table(columns=["id", "approvedSymbol", "obsoleteSymbols", "symbolSynonyms"]).to_pandas(); sym = {}
for r in tg.itertuples(index=False):
    sym.setdefault(r.approvedSymbol.upper(), set()).add(r.id)
for r in tg.itertuples(index=False):
    for c in (r.obsoleteSymbols, r.symbolSynonyms):
        for q in (c if c is not None else []):
            s = (q["label"] if isinstance(q, dict) else str(q)).upper()
            if s not in sym or c is r.obsoleteSymbols:
                sym.setdefault(s, set()).add(r.id)
ens = lambda l: set().union(*[{g} if g.startswith("ENSG") else sym.get(g.upper(), set()) for g in l]) if l else set()  # noqa: E731
G["hit"] = [t in ens(n) for t, n in zip(G.truth, G.named)]; G["lhit"] = [t in ens(n) for t, n in zip(G.truth, G.qlist)]; q = G[(G.named.str.len() > 0) & G.qtl]; l = G[G.qlist.str.len() > 0]; m = l[~l.lhit]
o = {"matched": len(G), "P1": [int((~q.hit).sum()), len(q)], "S1": [int((~l.lhit).sum()), len(l)], "S1 single": [int((~l[l.qlist.str.len() == 1].lhit).sum()), int((l.qlist.str.len() == 1).sum())], "S2": [int((m.named.str.len() > 0).sum()), int(((m.named.str.len() > 0) & m.hit).sum()), len(m)]}
a = json.load(open(O / "analysis.json")); first = {"matched": a["claims"], "P1": [a["P1 QTL-supported causal claims: name a gene other than the truth"]["count"], a["P1 QTL-supported causal claims: name a gene other than the truth"]["n"]], "S1": [a["S1 colocalisation-only lists: miss the truth"]["count"], a["S1 colocalisation-only lists: miss the truth"]["n"]], "S1 single": [a["S1 lists of exactly one gene: wrong"]["count"], a["S1 lists of exactly one gene: wrong"]["n"]], "S2": a["S2 where the list misses the truth: claims made / claims naming the truth"]}
o["first"] = first; o["equal"] = {k: o[k] == first[k] for k in first}
T = pd.read_parquet(O / "table.parquet"); src = {"36635386": " ".join(map(str, x.astype(str).values.ravel())), "37277652": " ".join(map(str, y.astype(str).values.ravel())), "39528826": " ".join(map(str, z.astype(str).values.ravel()))}; bad = []
for r in T.itertuples(index=False):
    for part in re.findall(r"=([^;]+?)(?=;\s*\w[\w ()]*=|$)", str(r.raw)):
        if part.strip() and part.strip() not in ("NA", "None") and part.strip() not in src[r.paper]:
            bad.append((r.paper, part.strip()[:60]))
o["raw cells not found verbatim"] = bad[:20]; o["all_match"] = all(o["equal"].values()) and not bad; json.dump(o, open(O / "verify.json", "w"), indent=1); print(json.dumps(o, indent=1))
