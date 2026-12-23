"""v144_01 — Amendment 52. Counts first (--counts: no claim is compared with a truth gene), then:
F (no truth needed): how often a published causal claim equals the gene named by colocalisation alone, where colocalisation names exactly one gene. Every association of the tables, not only truth loci.
  Aragam 2022 (CAD): most likely causal gene vs the eQTL predictor (GTEx and STARNET genes of Table S31), also with the eQTL vote removed from the consensus.
  Chen 2023: effector gene vs 'Expression relevant genes (colocalized)'. Schlosser 2023: assigned gene vs genes with code E. Wang 2024: effector gene vs nothing (no per-gene list) - not used.
D (descriptive, no rate): Route A, Aragam claims at CAD loci with a burden or Mendelian label (v129, unfiltered, coincidental share per label shown); Route B, Chen loci whose own biology list lacked the now-known gene.
Intervals: 10,000 draws over associations grouped by 1 Mb blocks. Writes results/v144_no_biology_check/. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v144_no_biology_check/ (F67); amendments named in its code: Amendment 52.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v106, v107, v108_l2g_retrain, v112, v124_crispr_labels, v125_qtl_new_labels, v126_headline, v129_true_value, v142_published_claims.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_25_12/l2g_feature_matrix, Data/ot_gold_standards, Data/ot_l2g_model_25_12.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/5_published_claims/v144_no_biology_check/v144_01_analysis.py  (logged runtime 21 s, logs/v144/v144_01_analysis.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/34_v144/v144_01_analysis.py
End of reproduction notes.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v144_no_biology_check"; D = R / "Data"; NB, SEED = 10000, 20261219; sys.path[:0] = [str(R / "code/2_evidence_sharing/v126_headline"), str(R / "code/2_evidence_sharing/v108_v119_l2g_refits"), str(R / "code/1_core/v100_v104_corrected_pipeline")]


def names(*cells):
    s = set()
    for c in cells:
        if isinstance(c, str):
            s |= {a.strip(" *\n") for a in re.split(r"[,;/]", re.sub(r"\([^)]*\)", "", c))}
    return {a for a in s if a and a not in ("-", "NA", "nan")}


def blocks(ch, pos):
    o = np.lexsort((pos, ch)); b = np.zeros(len(ch), int); u = -1; last = (None, -10**12)
    for i in o:
        u += not (ch[i] == last[0] and pos[i] - last[1] < 1_000_000); b[i] = u; last = (ch[i], pos[i])
    return b


def rate(v, b):
    v = np.asarray(v, float); u, bi = np.unique(b, return_inverse=True); W = np.random.default_rng(SEED).multinomial(len(u), np.ones(len(u)) / len(u), NB); d = (W @ np.bincount(bi, v, len(u))) / (W @ np.bincount(bi, minlength=len(u)))
    return {"n": len(v), "blocks": len(u), "est": float(v.mean()), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "count": int(v.sum())}


def aragam():
    d = pd.read_excel(D / "aragam2022_supp/MOESM4.xlsx", sheet_name="ST31", header=None).iloc[4:]; d = d[d[7].notna()].reset_index(drop=True); P = ["nearest", "wes", "monogenic", "drug_mr", "pav", "pops", "eqtl", "mouse"]; cols = {"nearest": [7], "wes": [8], "monogenic": [9], "drug_mr": [10], "pav": [11], "pops": [12, 13], "eqtl": [14, 15, 16, 17], "mouse": [18]}
    A = pd.DataFrame([{**{k: names(*[r[i] for i in v]) for k, v in cols.items()}, "published": names(r[19]), "rsid": r[1], "chrom": str(r[2]).split(":")[0], "pos": int(re.split(r"[:_]", str(r[2]))[1]), "raw": f"most_likely={r[19]}; n_predictors={r[20]}; GTEx top={r[14]}; GTEx other={r[15]}; STARNET top={r[16]}; STARNET other={r[17]}"} for r in d.itertuples(index=False)])
    def cons(r, use):  # noqa: E306
        c = {}
        for k in use:
            for g in r[k]:
                c[g] = c.get(g, 0) + 1
        m = max(c.values(), default=0); return {g for g, n in c.items() if n == m} if m >= 2 else set()
    A["without_eqtl"] = [cons(r, [p for p in P if p != "eqtl"]) for r in A.to_dict("records")]; return A


def main():
    O.mkdir(parents=True, exist_ok=True); A = aragam(); out = {}
    c = pd.read_excel(D / "chen2023_metab_supp/MOESM4.xlsx", sheet_name="ST5", header=2).dropna(subset=["CHR", "Metabolite"]); cl = list(c.columns); E_, F_ = (next(x for x in cl if x.strip().startswith(s)) for s in ("Expression relevant", "Effector genes")); sp = lambda s: {g for g in re.split(r"[;, /]+", str(s)) if g and g not in ("NA", "nan", "-", "None")}  # noqa: E731
    C = pd.DataFrame({"chrom": c.CHR.astype(int).astype(str), "pos": c[cl[6]].astype(int), "q": c[E_].map(sp), "claim": c[F_].map(sp)})
    s = pd.read_excel(D / "schlosser2023_supp/MOESM6.xlsx", sheet_name="ST11", header=2).dropna(subset=["Index SNP"]); sc = s.iloc[:, 7].astype(str).map(lambda x: dict(re.findall(r"([^;()]+)\(([^)]*)\)", x)))
    S = pd.DataFrame({"chrom": s.Chromosome.astype(int).astype(str), "pos": s.iloc[:, 5].astype(int), "q": [{g for g, k in d.items() if "E" in k} for d in sc], "claim": s.iloc[:, 1].astype(str).map(lambda x: {x})})
    one = lambda T: T[T.q.str.len() == 1]  # noqa: E731
    n = {"Aragam: associations": len(A), "Aragam: eQTL names one gene": int((A.eqtl.str.len() == 1).sum()), "Aragam: ... and a consensus gene exists": int(((A.eqtl.str.len() == 1) & (A.published.str.len() > 0)).sum()), "Chen: colocalisation names one gene": len(one(C)), "Chen: ... and an effector gene is named": int((one(C).claim.str.len() > 0).sum()), "Schlosser: colocalisation (E) names one gene": len(one(S))}
    json.dump(n, open(O / "counts.json", "w"), indent=1); print(json.dumps(n, indent=1))
    if "--counts" in sys.argv:
        return
    a = A[(A.eqtl.str.len() == 1) & (A.published.str.len() > 0)]; b = blocks(a.chrom.to_numpy(), a.pos.to_numpy()); out["F Aragam: consensus includes the single eQTL gene"] = rate([bool(e & p) for e, p in zip(a.eqtl, a.published)], b)
    a2 = A[(A.eqtl.str.len() == 1) & (A.without_eqtl.str.len() > 0)]; out["F Aragam: consensus without the eQTL vote includes the eQTL gene"] = rate([bool(e & p) for e, p in zip(a2.eqtl, a2.without_eqtl)], blocks(a2.chrom.to_numpy(), a2.pos.to_numpy()))
    for nm, T in (("Chen", C), ("Schlosser", S)):
        t = one(T); t = t[t.claim.str.len() > 0]; out[f"F {nm}: claim equals the single colocalised gene"] = rate([bool(q & k) for q, k in zip(t.q, t.claim)], blocks(t.chrom.to_numpy(), t.pos.to_numpy()))
    # descriptive tables, truth read here
    from pyliftover import LiftOver
    from v126_00_universe import variants
    P = pd.read_parquet(R / "results/v129_true_value/panel.parquet"); P["share"] = P.trait_chance.astype(float) / P.trait_labels.astype(float); cad = P[P.trait_name.str.contains("coronary", case=False) & P.type.isin(["burden", "mendelian"])]
    V = variants(set(cad.id)).to_pandas(); lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); V["k"] = [(lambda r: (v.split("_")[0], int(r[0][1])) if r else None)(lo.convert_coordinate("chr" + v.split("_")[0], int(v.split("_")[1]))) for v in V.variantId]; sets = {i: set(g.k) for i, g in V.groupby("studyLocusId")}
    from v100_10_b1_benchmarks import genes_pc
    sy = genes_pc().drop_duplicates("gene").set_index("gene").symbol.to_dict(); rows = []
    for r in cad.itertuples(index=False):
        for x in A[[(c_, p_) in sets.get(r.id, ()) for c_, p_ in zip(A.chrom, A.pos)]].itertuples(index=False):
            rows.append({"route": "A", "trait": r.trait_name, "label type": r.type, "coincidental share": round(r.share, 2), "truth": sy.get(r.gene, r.gene), "lead": x.rsid, "claim": sorted(x.published), "eQTL gene(s)": sorted(x.eqtl), "nearest": sorted(x.nearest), "claim names truth": sy.get(r.gene) in x.published, "eQTL names truth": sy.get(r.gene) in x.eqtl, "authors' entry": x.raw})
    m = pd.read_parquet(R / "results/v142_published_claims/table.parquet"); m = m[m.paper == "36635386"].copy(); m["ts"] = m.truth.map(sy)
    for r in m.itertuples(index=False):
        bio = re.search(r"biological=(.*?); closest=", r.raw); bl = set(re.split(r"[;, ]+", bio.group(1).strip())) if bio else set()
        if r.ts not in bl:
            rows.append({"route": "B", "trait": r.trait, "label type": "enzyme", "coincidental share": None, "truth": r.ts, "lead": r.lead, "claim": list(r.named), "eQTL gene(s)": list(r.qtl_list), "nearest": [], "claim names truth": r.ts in set(r.named), "eQTL names truth": r.ts in set(r.qtl_list), "authors' entry": r.raw})
    T = pd.DataFrame(rows); T.to_parquet(O / "descriptive.parquet", index=False); out["D counts"] = T.groupby("route").size().to_dict(); out["D route A: label coincidental share, min / mean / max"] = [float(T[T.route == "A"]["coincidental share"].min()), float(T[T.route == "A"]["coincidental share"].mean()), float(T[T.route == "A"]["coincidental share"].max())]
    json.dump(out, open(O / "analysis.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
