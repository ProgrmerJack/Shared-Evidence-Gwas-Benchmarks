"""v104_02 — E1 re-mapping build (Amendment 8; no RS computed here). OTG associations of Minikel 2024 (assoc.tsv.gz,
source OTG, years 2005-2022) are grouped into loci by (study, pval, af_gnomad_nfe, beta, odds_ratio) and matched to
OT 25.12 credible sets: same study id, exactly one credible set with |log10 p diff| <= 0.05 and, where both are
available, |lead gnomAD NFE AF - af_gnomad_nfe| <= 0.01. No gene information is used for matching. On matched loci the
gene is reassigned by r1 nearest protein-coding TSS, r2 nearest gene body, r3 OT L2G 25.12 top, r4 cS2G top (candidates:
GENCODE v38 protein-coding, TSS within +-500 kb of the 25.12 lead); r0 = Minikel's rule (OTG L2G share >= 0.5).
Writes results/v104/e1_loci.parquet and e1_remap_meta.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v104/ (F19, F20); amendments named in its code: Amendment 8, Amendment 5.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v100_v104_corrected_pipeline/v104_02_e1_remap.py  (logged runtime 84 s, logs/v100/v104_02_e1_remap.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/10_corrected/v104_02_e1_remap.py
End of reproduction notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v104_lib as E  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import OT, OTL, W, pds  # noqa: E402
from v102_01_build import cs2g_idpos, cs2g_table  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
MK = REPO / "Data/minikel2024"
OUT = REPO / "results/v104"
DLOGP, DAF = 0.05, 0.01


def lead_af(variant_ids, pop="nfe_adj"):
    out = {}
    vids = list(variant_ids)
    for i in range(0, len(vids), 200_000):
        t = pds(OTL / "variant", ["variantId", "alleleFrequencies"], pc.field("variantId").isin(vids[i:i + 200_000]))
        for r in t.itertuples(index=False):
            for a in (r.alleleFrequencies if r.alleleFrequencies is not None else []):
                if a["populationName"] == pop and a["alleleFrequency"] is not None:
                    out[r.variantId] = float(a["alleleFrequency"])
    return out


def otg_loci():
    a = pd.read_csv(MK / "data/assoc.tsv.gz", sep="\t", low_memory=False)
    a = a[(a.source == "OTG") & (a.year.between(*E.YEARS) | a.year.isna())].copy()
    a["study"] = a.original_link.str.rsplit("/", n=1).str[-1]
    key = ["study", "pval", "af_gnomad_nfe", "beta", "odds_ratio"]
    a["gid"] = a.groupby(key, dropna=False).ngroup()
    g = a.groupby("gid")
    L = pd.DataFrame({"study": g.study.first(), "pval": g.pval.first(), "af": g.af_gnomad_nfe.first(), "year": g.year.min(),
                      "mesh": g.mesh_id.apply(lambda s: sorted(set(s.dropna()))),
                      "r0": g.apply(lambda d: sorted(set(d.loc[d.l2g_share >= E.MIN_SHARE, "gene"])), include_groups=False)})
    return L.reset_index(), int(len(a))


def match(L, cs):
    cs = cs.copy()
    cs["log10p"] = np.log10(cs.pValueMantissa.astype(float).clip(lower=1e-300)) + cs.pValueExponent.astype(float)
    by = {k: g for k, g in cs.groupby("studyId")}
    out, why = [], {"study_absent": 0, "no_p_match": 0, "af_mismatch": 0, "ambiguous": 0, "matched": 0}
    for r in L.itertuples(index=False):
        g = by.get(r.study)
        if g is None:
            out.append(None); why["study_absent"] += 1; continue
        lp = np.log10(max(float(r.pval), 1e-300))
        c = g[np.abs(g.log10p.to_numpy() - lp) <= DLOGP]
        if len(c) == 0:
            out.append(None); why["no_p_match"] += 1; continue
        if pd.notna(r.af):
            afc = c.lead_af.to_numpy()
            keep = np.isnan(afc) | (np.abs(afc - float(r.af)) <= DAF)
            c = c[keep]
        if len(c) == 0:
            out.append(None); why["af_mismatch"] += 1
        elif len(c) > 1:
            out.append(None); why["ambiguous"] += 1
        else:
            out.append(c.studyLocusId.iat[0]); why["matched"] += 1
    return out, why


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L, n_rows = otg_loci()
    st = set(pds(OT / "study_25.12", ["studyId"]).studyId)
    studies = sorted(set(L.study) & st)
    cs = pds(OT / "credible_set_25.12", ["studyLocusId", "studyId", "variantId", "chromosome", "position", "pValueMantissa",
                                          "pValueExponent", "confidence", "locus"], pc.field("studyId").isin(studies))
    af = lead_af(set(cs.variantId))
    cs["lead_af"] = cs.variantId.map(af).astype(float)
    L["studyLocusId"], why = match(L, cs)
    M = L[L.studyLocusId.notna()].merge(cs, on="studyLocusId", how="left")
    genes = genes_pc()
    g2s = genes.set_index("gene")["symbol"].to_dict(); sym2g = genes.drop_duplicates("symbol").set_index("symbol")["gene"].to_dict()
    by_chr = {c: g.sort_values("tss").reset_index(drop=True) for c, g in genes.groupby("chrom")}
    l2g = pds(OT, ["studyLocusId", "geneId", "score"], pc.field("studyLocusId").isin(list(M.studyLocusId)))
    l2g_by = {k: dict(zip(g.geneId, g.score)) for k, g in l2g.groupby("studyLocusId")}
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover" / "hg38ToHg19.over.chain.gz"))
    M["vars"] = M["locus"].apply(lambda x: [(v["variantId"], float(v["posteriorProbability"] or 0)) for v in x] if x is not None else [])
    need19, lifted = {}, {}
    for r in M.itertuples(index=False):
        for v, _ in r.vars:
            if v not in lifted:
                ch, ps = v.split("_")[0], v.split("_")[1]
                if not ps.isdigit():  # variants on alt / unplaced contigs (e.g. KI270857v1) cannot be lifted: no cS2G score
                    lifted[v] = None
                    continue
                q = lo.convert_coordinate(f"chr{ch}", int(ps))
                lifted[v] = (ch, int(q[0][1])) if q else None
                if q:
                    need19.setdefault(ch, set()).add(int(q[0][1]))
    c2g = cs2g_table(need19, cs2g_idpos(need19))
    rec = []
    for r in M.itertuples(index=False):
        ch, pos = str(r.chromosome), int(r.position)
        cand = by_chr.get(ch)
        out = {"gid": r.gid, "r1": [], "r2": [], "r3": [], "r4": [], "n_candidates": 0}
        if cand is not None:
            t = cand.tss.to_numpy()
            sub = cand.iloc[np.searchsorted(t, pos - W):np.searchsorted(t, pos + W, side="right")]
            if len(sub):
                C = list(sub.gene); Cs = set(C)
                dt = np.abs(sub.tss.to_numpy() - pos)
                out["r1"] = [C[j] for j in np.nonzero(dt == dt.min())[0]]
                gb = np.where((sub.start.to_numpy() <= pos) & (pos <= sub.end.to_numpy()), 0,
                              np.minimum(np.abs(sub.start.to_numpy() - pos), np.abs(sub.end.to_numpy() - pos)))
                out["r2"] = [C[j] for j in np.nonzero(gb == gb.min())[0]]
                sc = {g: s for g, s in l2g_by.get(r.studyLocusId, {}).items() if g in Cs}
                out["r3"] = sorted(g for g, s in sc.items() if s == max(sc.values())) if sc else []
                cscore = {}
                for v, p in r.vars:
                    q = lifted.get(v)
                    if not q:
                        continue
                    for sym, s in c2g.get(q, []):
                        g = sym2g.get(sym)
                        if g in Cs:
                            cscore[g] = cscore.get(g, 0.0) + p * s
                out["r4"] = sorted(g for g, s in cscore.items() if s == max(cscore.values()) and s > 0) if cscore else []
                out["n_candidates"] = len(C)
        for k in ("r1", "r2", "r3", "r4"):
            out[k] = sorted({g2s.get(g, g) for g in out[k]})
        rec.append(out)
    R = pd.DataFrame(rec)
    L = L.merge(R, on="gid", how="left")
    for k in ("r1", "r2", "r3", "r4"):
        L[k] = L[k].apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    L["matched"] = L.studyLocusId.notna()
    L.drop(columns=[]).to_parquet(OUT / "e1_loci.parquet", index=False)
    meta = {"otg_rows_after_year_filter": n_rows, "otg_loci": int(len(L)), "loci_in_25_12_studies": int(L.study.isin(st).sum()),
            "match": why, "matched_loci_with_pick": {k: int((L.matched & (L[k].str.len() > 0)).sum()) for k in ("r0", "r1", "r2", "r3", "r4")},
            "matched_loci_confidence": M.confidence.value_counts().to_dict(),
            "lead_af_available_25_12": int(M.lead_af.notna().sum())}
    json.dump(meta, open(OUT / "e1_remap_meta.json", "w"), indent=1, default=int)
    print(json.dumps(meta, indent=1, default=int))


if __name__ == "__main__":
    main()
