"""v105_02 — P2 build (Amendment 9; no drug-development outcome is read here). Places every Minikel 2024 OTG locus
(assoc.tsv.gz, source OTG, years 2005-2022, grouped as in v104 by study, pval, af_gnomad_nfe, beta, odds_ratio) on its
lead variant using the Open Targets Genetics 22.09 'manhattan' table (Minikel built OTG associations from OTG 22.09):
same study id, |log10 p - log10 p_OTG| <= 0.01, and beta or odds ratio equal within 0.1% where both present; unique
match required (no gene information used). On placed loci: r0 = Minikel's own L2G-share >= 0.5 gene (symbol from assoc;
Ensembl id via the OTG 22.09 l2g table at the placed lead, share = y_proba_full_model / sum over genes at that study-
locus, as a consistency check); nearest protein-coding TSS and nearest gene body to the lead (GENCODE v38, within
+-500 kb); cS2G top gene at the lead variant (cS2G_UKBB score, hg38 -> hg19). Writes results/v105/p2_loci.parquet and
p2_build_meta.json.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v105/ (F21); amendments named in its code: Amendment 9, Amendment 8.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024, Data/minikel2024/data/assoc.tsv.gz, Data/ot_25_12, Data/ot_gold_standards, Data/otg_22_09.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v105_02_p2_build.py  (logged runtime 2 min, logs/v100/v105_02_p2_build.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v105_02_p2_build.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "1_core/v100_v104_corrected_pipeline"))
import v104_lib as E  # noqa: E402
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import W  # noqa: E402
from v102_01_build import cs2g_idpos, cs2g_table  # noqa: E402
from v104_02_e1_remap import otg_loci  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OTG = REPO / "Data/otg_22_09"
OUT = REPO / "results/v105"
DLOGP, REL = 0.01, 1e-3


def place(L, M):
    M = M.copy()
    M["log10p"] = np.log10(M.pval_mantissa.astype(float).clip(lower=1e-300)) + M.pval_exponent.astype(float)
    by = {k: g for k, g in M.groupby("study")}
    out, why = [], {"study_absent": 0, "no_p_match": 0, "effect_mismatch": 0, "ambiguous": 0, "placed": 0}
    for r in L.itertuples(index=False):
        g = by.get(r.study)
        if g is None:
            out.append(None); why["study_absent"] += 1; continue
        lp = np.log10(max(float(r.pval), 1e-300))
        c = g[np.abs(g.log10p.to_numpy() - lp) <= DLOGP]
        if len(c) == 0:
            out.append(None); why["no_p_match"] += 1; continue
        keep = np.ones(len(c), bool)
        if pd.notna(r.beta):
            b = c.beta.to_numpy(float)
            keep &= np.isnan(b) | (np.abs(b - r.beta) <= REL * np.maximum(np.abs(b), 1e-12))
        if pd.notna(r.odds_ratio):
            o = c.odds.to_numpy(float)
            keep &= np.isnan(o) | (np.abs(o - r.odds_ratio) <= REL * np.maximum(np.abs(o), 1e-12))
        c = c[keep]
        if len(c) == 0:
            out.append(None); why["effect_mismatch"] += 1
        elif len(c) > 1:
            out.append([(str(x.chrom), int(x.pos), x.ref, x.alt) for x in c.itertuples(index=False)]); why["ambiguous"] += 1
        else:
            x = c.iloc[0]; out.append((str(x.chrom), int(x.pos), x.ref, x.alt)); why["placed"] += 1
    return out, why


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L, n_rows = otg_loci()
    a = pd.read_csv(REPO / "Data/minikel2024/data/assoc.tsv.gz", sep="\t", low_memory=False, usecols=["source", "original_link", "pval",
                    "af_gnomad_nfe", "beta", "odds_ratio", "year"])
    a = a[(a.source == "OTG") & (a.year.between(*E.YEARS) | a.year.isna())].copy()
    a["study"] = a.original_link.str.rsplit("/", n=1).str[-1]
    # effects per locus (the grouping key of otg_loci includes beta and odds_ratio; recover them in the same order)
    key = ["study", "pval", "af_gnomad_nfe", "beta", "odds_ratio"]
    a["gid"] = a.groupby(key, dropna=False).ngroup()
    ge = a.groupby("gid")[["beta", "odds_ratio"]].first()
    L = L.join(ge, on="gid")
    M = pd.concat([pd.read_parquet(f, columns=["study", "chrom", "pos", "ref", "alt", "pval_mantissa", "pval_exponent", "beta", "odds"])
                   for f in sorted(glob.glob(str(OTG / "manhattan/*.parquet")))], ignore_index=True)
    placed, why = place(L, M)
    # ambiguous loci (several leads of the study with the same p and effect): resolve by the record fingerprint, i.e. the
    # candidate whose OTG 22.09 rank-1 L2G gene (max share) is Minikel's rank-1 gene for that association (identifies
    # Minikel's own record; nearest-gene picks are computed afterwards from the identified lead)
    a2 = pd.read_csv(REPO / "Data/minikel2024/data/assoc.tsv.gz", sep="\t", low_memory=False,
                     usecols=["source", "original_link", "pval", "af_gnomad_nfe", "beta", "odds_ratio", "year", "gene", "l2g_rank"])
    a2 = a2[(a2.source == "OTG") & (a2.year.between(*E.YEARS) | a2.year.isna())].copy()
    a2["study"] = a2.original_link.str.rsplit("/", n=1).str[-1]
    a2["gid"] = a2.groupby(key, dropna=False).ngroup()
    rank1 = a2[a2.l2g_rank == 1].groupby("gid").gene.apply(set).to_dict()
    amb = {i: c for i, c in enumerate(placed) if isinstance(c, list)}
    cand_keys = {(L.study.iat[i],) + k for i, c in amb.items() for k in c}
    l2g_amb = []
    for f in sorted(glob.glob(str(OTG / "l2g/*.parquet"))):
        t = pd.read_parquet(f, columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", "y_proba_full_model"])
        t = t[[k in cand_keys for k in zip(t.study_id, t.chrom.astype(str), t.pos, t.ref, t.alt)]]
        l2g_amb.append(t)
    l2g_amb = pd.concat(l2g_amb, ignore_index=True)
    g2s0 = genes_pc().set_index("gene")["symbol"].to_dict()
    best = l2g_amb.loc[l2g_amb.groupby(["study_id", "chrom", "pos", "ref", "alt"]).y_proba_full_model.idxmax()]
    top1 = {(r.study_id, str(r.chrom), int(r.pos), r.ref, r.alt): g2s0.get(r.gene_id, r.gene_id) for r in best.itertuples(index=False)}
    why["ambiguous_resolved_by_fingerprint"] = 0
    for i, c in amb.items():
        want = rank1.get(int(L.gid.iat[i]), set())
        hit = [k for k in c if top1.get((L.study.iat[i],) + k) in want]
        placed[i] = hit[0] if len(hit) == 1 else None
        why["ambiguous_resolved_by_fingerprint"] += int(len(hit) == 1)
    L["placed_by"] = ["fingerprint" if i in amb and placed[i] is not None else ("p_effect" if placed[i] is not None else None) for i in range(len(L))]
    why["placed_total"] = int(sum(x is not None for x in placed))
    L["lead"] = placed
    P = L[L.lead.notna()].copy()
    P["chrom"] = P.lead.str[0]; P["pos"] = P.lead.str[1].astype(int); P["ref"] = P.lead.str[2]; P["alt"] = P.lead.str[3]
    genes = genes_pc()
    g2s = genes.set_index("gene")["symbol"].to_dict()
    by_chr = {c: g.sort_values("tss").reset_index(drop=True) for c, g in genes.groupby("chrom")}
    # OTG 22.09 l2g shares at the placed leads (consistency check of r0)
    keys = set(zip(P.study, P.chrom, P.pos, P.ref, P.alt))
    l2g = []
    for f in sorted(glob.glob(str(OTG / "l2g/*.parquet"))):
        t = pd.read_parquet(f, columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", "y_proba_full_model"])
        t = t[[k in keys for k in zip(t.study_id, t.chrom.astype(str), t.pos, t.ref, t.alt)]]
        l2g.append(t)
    l2g = pd.concat(l2g, ignore_index=True)
    l2g["share"] = l2g.y_proba_full_model / l2g.groupby(["study_id", "chrom", "pos", "ref", "alt"]).y_proba_full_model.transform("sum")
    top = l2g[l2g.share >= E.MIN_SHARE].groupby(["study_id", "chrom", "pos", "ref", "alt"]).gene_id.apply(list).to_dict()
    from pyliftover import LiftOver
    lo = LiftOver(str(Path.home() / ".pyliftover" / "hg38ToHg19.over.chain.gz"))
    need19, lifted = {}, {}
    for ch, pos in zip(P.chrom, P.pos):
        q = lo.convert_coordinate(f"chr{ch}", int(pos))
        lifted[(ch, pos)] = (ch, int(q[0][1])) if q else None
        if q:
            need19.setdefault(ch, set()).add(int(q[0][1]))
    c2g = cs2g_table(need19, cs2g_idpos(need19))
    sym2g = genes.drop_duplicates("symbol").set_index("symbol")["gene"].to_dict()
    rows = []
    for r in P.itertuples(index=False):
        cand = by_chr.get(r.chrom)
        o = {"gid": r.gid, "tss": [], "body": [], "cs2g": [], "r0_ensg_otg2209": top.get((r.study, r.chrom, r.pos, r.ref, r.alt), [])}
        if cand is not None:
            t = cand.tss.to_numpy()
            sub = cand.iloc[np.searchsorted(t, r.pos - W):np.searchsorted(t, r.pos + W, side="right")]
            if len(sub):
                C = list(sub.gene); Cs = set(C)
                dt = np.abs(sub.tss.to_numpy() - r.pos)
                o["tss"] = [C[j] for j in np.nonzero(dt == dt.min())[0]]
                gb = np.where((sub.start.to_numpy() <= r.pos) & (r.pos <= sub.end.to_numpy()), 0,
                              np.minimum(np.abs(sub.start.to_numpy() - r.pos), np.abs(sub.end.to_numpy() - r.pos)))
                o["body"] = [C[j] for j in np.nonzero(gb == gb.min())[0]]
                sc = {}
                q = lifted.get((r.chrom, r.pos))
                for sym, s in (c2g.get(q, []) if q else []):
                    g = sym2g.get(sym)
                    if g in Cs:
                        sc[g] = max(sc.get(g, 0.0), s)
                o["cs2g"] = sorted(g for g, s in sc.items() if s == max(sc.values()) and s > 0) if sc else []
        rows.append(o)
    R = pd.DataFrame(rows)
    L = L.merge(R, on="gid", how="left")
    for c in ("tss", "body", "cs2g", "r0_ensg_otg2209"):
        L[c] = L[c].apply(lambda x: list(x) if isinstance(x, (list, np.ndarray)) else [])
    L["placed"] = L.lead.notna()
    L["r0_ensg"] = L.r0.apply(lambda s: [sym2g[x] for x in s if x in sym2g])
    L["tss_sym"] = L.tss.apply(lambda s: sorted({g2s.get(x, x) for x in s}))
    L["body_sym"] = L.body.apply(lambda s: sorted({g2s.get(x, x) for x in s}))
    L["cs2g_sym"] = L.cs2g.apply(lambda s: sorted({g2s.get(x, x) for x in s}))
    # r0 Ensembl id: OTG 22.09 l2g (share >= 0.5) when available, else Minikel symbol via GENCODE v38
    L["r0_id"] = [x if len(x) else y for x, y in zip(L.r0_ensg_otg2209, L.r0_ensg)]
    L["lead"] = L.lead.apply(lambda x: "_".join(map(str, x)) if x is not None else None)
    L.to_parquet(OUT / "p2_loci.parquet", index=False)
    Pp = L[L.placed]
    has_r0 = Pp.r0.str.len() > 0
    sym_ok = [set(g2s.get(x, x) for x in e) == set(s) for e, s in zip(Pp.r0_ensg_otg2209, Pp.r0)]
    meta = {"otg_loci": int(len(L)), "otg_rows": n_rows, "placement": why, "placed_with_r0": int(has_r0.sum()),
            "r0_symbol_equals_otg2209_l2g_share_gene": float(np.mean(np.array(sym_ok)[has_r0.to_numpy()])),
            "placed_with_tss": int((Pp.tss.str.len() > 0).sum()), "placed_with_cs2g": int((Pp.cs2g.str.len() > 0).sum())}
    json.dump(meta, open(OUT / "p2_build_meta.json", "w"), indent=1, default=int)
    print(json.dumps(meta, indent=1, default=int))


if __name__ == "__main__":
    main()
