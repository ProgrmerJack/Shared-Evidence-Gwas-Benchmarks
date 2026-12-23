"""v116_02 — independent recomputation of the Amendment 22 primary and the two main sensitivities. Imports none of v104_lib,
v104_01, v104_04, v105_02 or v116_01. Re-derived from raw files: gene coordinates (GENCODE v38 GTF), picks of L2G, nearest body and
nearest TSS at every placed lead, MeSH terms of each locus (assoc.tsv.gz), the trial-pair universe (pp.tsv, indic.tsv), similarity
(sim.tsv.gz), support, RS, and gene-bootstrap intervals with another seed. Taken as given: which lead each locus is placed on (v105_02,
verified in v105_04) and which loci are 25.12-matched (v104_02). Writes results/v116_rs_confirm/verify.json; exit 1 on mismatch.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v116_rs_confirm/ (F9); amendments named in its code: Amendment 22.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v104, v105.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/minikel2024/data, Data/ot_gold_standards, Data/otg_22_09/l2g.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/1_core/v105_v117_frozen_label_tests/v116_02_verify.py  (logged runtime 55 s, logs/v116/v116_02_verify.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/11_v105/v116_02_verify.py
End of reproduction notes.
"""
import glob
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results/v116_rs_confirm"; MK = REPO / "Data/minikel2024/data"
GTF = next(iter(sorted((REPO / "Data").rglob("gencode.v38*.gtf.gz"))), None)


def main():
    global GTF
    if GTF is None:
        sys.path.insert(0, str(REPO / "code/1_core/v100_v104_corrected_pipeline")); from v100_10_b1_benchmarks import GTF as G0; GTF = G0  # path only
    G = []
    for line in gzip.open(GTF, "rt"):
        f = line.split("\t")
        if line[0] != "#" and f[2] == "gene" and 'gene_type "protein_coding"' in f[8]:
            G.append((re.search(r'gene_id "(ENSG\d+)', f[8])[1], re.search(r'gene_name "([^"]+)', f[8])[1], f[0][3:], int(f[3]), int(f[4]), int(f[3]) if f[6] == "+" else int(f[4])))
    G = pd.DataFrame(G, columns=["id", "sym", "c", "s", "e", "t"]).drop_duplicates("id"); by = {c: x for c, x in G.groupby("c")}
    L = pd.read_parquet(REPO / "results/v105/p2_loci.parquet", columns=["gid", "study", "pval", "af", "beta", "odds_ratio", "lead", "placed"])
    L = L.merge(pd.read_parquet(REPO / "results/v104/e1_loci.parquet", columns=["gid", "matched"]), on="gid"); L = L[L.placed & ~L.matched]
    a = pd.read_csv(MK / "assoc.tsv.gz", sep="\t", low_memory=False, usecols=["source", "original_link", "pval", "af_gnomad_nfe", "beta", "odds_ratio", "year", "mesh_id"])
    a = a[(a.source == "OTG") & ~((a.year < 2005) | (a.year > 2022))]; k = lambda s, *v: (s,) + tuple("" if x != x else repr(float(x)) for x in v)  # noqa: E731
    mesh = defaultdict(set)
    for s, p, f, b, o, m in zip(a.original_link, a.pval, a.af_gnomad_nfe, a.beta, a.odds_ratio, a.mesh_id):
        if m == m:
            mesh[k(s.split("/")[-1], p, f, b, o)].add(m)
    score = defaultdict(list); want = set(zip(L.study, L.lead)); studies = {s for s, _ in want}
    for fn in glob.glob(str(REPO / "Data/otg_22_09/l2g/*.parquet")):
        t = pq.read_table(fn, columns=["study_id", "chrom", "pos", "ref", "alt", "gene_id", "y_proba_full_model"]).to_pandas(); t = t[t.study_id.isin(studies)]
        for s, c, p, r, v, g, y in t.itertuples(index=False):
            if (s, f"{c}_{p}_{r}_{v}") in want:
                score[(s, f"{c}_{p}_{r}_{v}")].append((g, y))
    memo = {}

    def geo(lead):
        if lead not in memo:
            c, p = lead.split("_")[:2]; p = int(p); x = by.get(c); x = x[(x.t - p).abs() <= 500_000] if x is not None else G[:0]
            if len(x):
                d = np.maximum(0, np.maximum(x.s - p, p - x.e)); q = (x.t - p).abs(); memo[lead] = (dict(zip(x.id, x.sym)), set(x.sym[d == d.min()]), set(x.sym[q == q.min()]))
            else:
                memo[lead] = ({}, set(), set())
        return memo[lead]
    H = {v: {r: defaultdict(set) for r in ("L2G", "body", "TSS")} for v in ("primary", "share>=0.5 loci", "as used")}; n = {v: 0 for v in H}
    for r in L.itertuples(index=False):
        cand, bo, ts = geo(r.lead); sc = score.get((r.study, r.lead), []); y = {g: v for g, v in sc if g in cand}
        if not y or not bo:
            continue
        mx = max(y.values()); l2 = {cand[g] for g, v in y.items() if v == mx}; hi = mx / sum(v for _, v in sc) >= 0.5; ms = mesh[k(r.study, r.pval, r.af, r.beta, r.odds_ratio)]
        for v, use, la in (("primary", True, True), ("share>=0.5 loci", hi, True), ("as used", True, hi)):
            if use:
                n[v] += 1
                for nm, gs in (("L2G", l2 if la else ()), ("body", bo), ("TSS", ts)):
                    for g in gs:
                        H[v][nm][g] |= ms
    sim = defaultdict(set); s = pd.read_csv(MK / "sim.tsv.gz", sep="\t"); s = s[s.comb_norm >= 0.8]
    for x, y in zip(s.meshcode_a, s.meshcode_b):
        sim[x].add(y); sim[y].add(x)
    ind = pd.read_csv(MK / "indic.tsv", sep="\t", low_memory=False); ok = set(ind.indication_mesh_id[ind.genetic_insight.notna() & (ind.genetic_insight != "none")])
    pp = pd.read_csv(MK / "pp.tsv", sep="\t", low_memory=False); pp = pp[pp.ccat.isin(["Preclinical", "Phase I", "Phase II", "Phase III", "Launched"]) & pp.gene.notna() & pp.indication_mesh_id.isin(ok)]
    rank = {"Preclinical": 0, "Phase I": 1, "Phase II": 2, "Phase III": 3, "Launched": 4}; pp = pp.loc[pp.assign(r=pp.ccat.map(rank)).sort_values("r", kind="stable").groupby("ti_uid").tail(1).index]
    tf = pp[["succ_1_2", "succ_2_3", "succ_3_a"]].astype(str).apply(lambda c: c.str.upper()); pp = pp[tf.isin(["TRUE", "FALSE"]).any(axis=1)]; la = (tf.loc[pp.index, "succ_3_a"] == "TRUE").to_numpy()
    J = json.load(open(OUT / "rs.json")); out = {"pairs_in_clinic": [len(pp), J["pairs_in_clinic"]]}; good = len(pp) == J["pairs_in_clinic"]; U, code = np.unique(pp.gene, return_inverse=True)
    names = {"primary": "PRIMARY: unmatched loci", "share>=0.5 loci": "sens: unmatched, L2G share >= 0.5 applied to the loci (all raters)", "as used": "sens: unmatched, as used by Minikel (L2G silent below share 0.5; body at every locus; NOT the same loci)"}
    for v, nm in names.items():
        S = {r: np.array([bool(h.get(g, set()) & (sim[i] | {i})) for g, i in zip(pp.gene, pp.indication_mesh_id)]) for r, h in H[v].items()}; st = J["sets"][nm]
        rs = lambda q, w: (w[q & la].sum() / w[q].sum()) / (w[~q & la].sum() / w[~q].sum())  # noqa: E731
        one = np.ones(len(pp)); est = np.log(rs(S["L2G"], one) / rs(S["body"], one)); rng = np.random.default_rng(99); B = []
        for _ in range(3000):
            w = np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U))[code].astype(float); B.append(np.log(rs(S["L2G"], w) / rs(S["body"], w)))
        ci = np.percentile(B, [2.5, 97.5]); cnt = {r: [int((q & la).sum()), int(q.sum())] for r, q in S.items()}
        wd = "L2G better" if ci[0] > 0 else "nearest gene body at least as good" if ci[1] < 0.05 else "undecided"
        out[v] = {"loci": [n[v], st["loci"]], "launched_supported": {r: [cnt[r], st["rs"][r]["launched_supported"]] for r in cnt}, "log_rs_diff": [float(est), st["L2G-body"]["log_rs_diff"]], "ci95": [ci.tolist(), st["L2G-body"]["ci95"]], "word_from_own_interval": wd}
        good &= n[v] == st["loci"] and all(cnt[r] == st["rs"][r]["launched_supported"] for r in cnt) and abs(est - st["L2G-body"]["log_rs_diff"]) < 1e-9 and np.abs(ci - st["L2G-body"]["ci95"]).max() < 0.015
    good &= out["primary"]["word_from_own_interval"] == J["decision"]; out["all_match"] = bool(good); json.dump(out, open(OUT / "verify.json", "w"), indent=1); print(json.dumps(out, indent=1)); sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
