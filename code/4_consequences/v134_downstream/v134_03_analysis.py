"""v134_03 — Amendment 41: what the shared-benchmark choice changes downstream. Families: L2G 25.12 with free weights (228 settings), L2G 25.12 among jointly fitted models that keep the position features (21 settings), cS2G (6,002 weight vectors). Ties broken by position.
 disease  approved drug targets and monogenic disease genes of the same or a closely related disease (v134_02): share of loci where the named gene is the disease gene, each gene once; also as enrichment over a random candidate.
 crispri  accuracy on CRISPRi labels and its inverse, the number of follow-up experiments per true gene (arithmetic); the LITTLE arm is then tuned on burden, coding and metabolite labels only.
 reach    share of GWAS loci where arms name different genes, all and by therapeutic area, with the difference between two developers of the same arm as the floor.
 loci     the validated loci of Gazal 2022, Table S12: share of draws in which each arm names the validated gene.
 drug     discordant target-indication pairs for L2G 25.12 at matched loci and for cS2G (counts only; relative success is not computed, see Amendment 41).
Point values are means over 200 draws; intervals resample gene clusters in tuning and test and draw the tuning genes again. Modes: --counts-only (no label is compared with a pick), --selftest. Writes results/v134_downstream/{counts,analysis}.json. Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v134_downstream/ (F53); amendments named in its code: Amendment 41, Amendment 39.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102, v104, v105, v106, v107, v108_l2g_retrain, v112, v116_rs_confirm, v121_where_which, v122_second_method, v127_selection_cost.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/encode_re2g_crispr, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/flames/paper_analyses/benchmarking_results, Data/genebass/ot_25_12_evidence_gene_burden, Data/hpm_zenodo_23736960/data, Data/minikel2024, Data/ot_25_12, Data/ot_25_12/disease, Data/ot_25_12/l2g_feature_matrix, Data/ot_25_12/l2g_gold_standard_input and 6 more.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/4_consequences/v134_downstream/v134_03_analysis.py --counts-only  (logged runtime 4 min, logs/v134/v134_03_counts.log)
  Run: .venv/bin/python code/4_consequences/v134_downstream/v134_03_analysis.py  (logged runtime 28 min, logs/v134/v134_03.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/27_v134/v134_03_analysis.py
End of reproduction notes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v134_lib as B  # noqa: E402

NB, SEED, MARGIN = 1000, 20261341, 2.0; ARMS = ("SHARED", "LITTLE", "PUBLISHED", "BODY"); CON = (("LITTLE", "SHARED"), ("PUBLISHED", "SHARED"), ("BODY", "SHARED"), ("PUBLISHED", "LITTLE"), ("LITTLE", "BODY")); CI = {c: i for i, c in enumerate(B.CH)}
JOINT = ["ALL", "POS", "POS+VEP", "POS+QTL", "ALL-pQTL", "ALL-eQTL", "ALL-sQTL"]


def word(ci):
    """for LITTLE - SHARED: positive = the shared choice does worse"""
    if ci[0] > 0:
        return "shared choice worse" + ("" if ci[1] >= MARGIN else ", by less than the margin")
    return "shared choice better" if ci[1] < 0 else "no material difference" if ci[1] < MARGIN and ci[0] > -MARGIN else "undecided"


def q(x):
    x = np.asarray(x, float); return [round(float(v), 2) for v in np.nanpercentile(x, [2.5, 97.5])]


class L2G:
    name = "L2G 25.12, free weights"; fam = "l2g"; grid = None

    def __init__(self, joint=False):
        z = np.load(B.OUT / "picks_l2g25.npz"); self.sl, self.ch, self.st, self.ge, self.pick = z["sl"], z["chrom"], z["start"], z["gene"], z["pick"]; self.ix = {s: i for i, s in enumerate(self.sl)}; self.U = pd.read_parquet(B.OUT / "units_l2g25_main.parquet"); self.C = np.load(B.OUT / "credit_l2g25_main.npz")["C"]
        if joint:
            G = pd.read_parquet(B.V127 / "grid_l2g.parquet"); self.grid = np.nonzero(((G.kind == "joint") & G.features.isin(JOINT)).to_numpy())[0]; self.name = "L2G 25.12, jointly fitted, position kept"

    def prepare(self, choices):
        pass

    def named(self, i, setting):
        """gene index (row) named at locus i (array) under setting (array); -1 = none"""
        return self.st[i] + self.pick[i, setting]

    def locus(self, sl):
        return np.array([self.ix.get(s, -1) for s in sl])


class CS2G(L2G):
    name = "cS2G"; fam = "cs2g"; grid = None

    def __init__(self, links, sets=None):
        """links: table as v122; a gene must be a candidate (TSS within 500 kb of the lead). Scores as v122_lib.Locus; ties go to the gene whose body is nearest."""
        from v122_lib import Locus
        self.U = pd.read_parquet(B.V127 / "units_cs2g.parquet"); self.C = np.load(B.V127 / "credit_cs2g.npz")["C"]; self.G = np.load(B.V127 / "grid_cs2g.npz")["G"]; self.S = Locus(links); self.sets = sets; k = np.array([(g in sets[s]) for s, g in zip(self.S.sl, self.S.ge)]); o = np.lexsort((self.S.ge, self.S.sl)); self.o = o[k[o]]; s = self.S.sl[self.o]; self.ge = self.S.ge[self.o]; self.st0 = np.r_[0, np.nonzero(s[1:] != s[:-1])[0] + 1]; self.ln = np.diff(np.r_[self.st0, len(s)]); self.sl = s[self.st0]; self.ix = {a: i for i, a in enumerate(self.sl)}; self.st = np.r_[self.st0, len(s)]; self.d = np.array([sets[a][g] for a, g in zip(s, self.ge)], float); self.col = {}; self.pick = np.empty((len(self.sl), 0), np.int16)

    def prepare(self, choices):
        new = sorted(set(np.unique(choices)) - set(self.col)); P = np.empty((len(self.sl), len(new)), np.int16); tb = 1 - self.d / (self.d + 1e4)
        for j, g in enumerate(new):
            s = self.S.scores(self.G[g])[self.o]; m = np.maximum.reduceat(s, self.st0); h = (s >= np.repeat(m, self.ln) * (1 - 1e-12)) & (s > 1e-12); x = np.where(h, 1 + tb, 0); b = x == np.repeat(np.maximum.reduceat(x, self.st0), self.ln); w = np.nonzero(b)[0][::-1]; p = np.zeros(len(self.sl), int); p[np.repeat(np.arange(len(self.sl)), self.ln)[w]] = w; P[:, j] = np.where(m > 1e-12, p - self.st0, -1)
        self.col.update({g: self.pick.shape[1] + j for j, g in enumerate(new)}); self.pick = np.hstack([self.pick, P])

    def named(self, i, setting):
        s = np.vectorize(self.col.__getitem__)(setting); p = self.pick[i, s]; return np.where(p >= 0, self.st[i] + p, -1)


def sets_of(rows):
    """{locus: {candidate gene: distance to its body}}"""
    import v121_01_build as Z
    by = {c: g.sort_values("tss") for c, g in Z.genes_pc().groupby("chrom")}; o = {}
    for s, c, p in rows:
        g = by.get(str(c))
        if g is None or s in o:
            continue
        t = g.tss.to_numpy(); x = g.iloc[np.searchsorted(t, p - 500_000):np.searchsorted(t, p + 500_000, side="right")]; a, b = x.start.to_numpy(), x.end.to_numpy(); o[s] = dict(zip(x.gene, np.where((a <= p) & (p <= b), 0, np.minimum(np.abs(a - p), np.abs(b - p)))))
    return o


def credit(F, T, choice):
    """draws x rows: 1 if the gene named at the row's locus is the labelled one. choice: draws x chromosomes."""
    i = F.locus(T.studyLocusId); ok = i >= 0; o = np.zeros((len(choice), len(T)), np.float32); s = choice[:, [CI[c] for c in T.chrom[ok]]]; n = F.named(np.repeat(i[ok][None], len(choice), 0).ravel(), s.ravel()); g = np.where(n >= 0, F.ge[np.maximum(n, 0)], ""); o[:, ok] = (g.reshape(s.shape) == T.gene.to_numpy()[ok][None]); return o


def boot_choice(F, types_little, rng, n, wt):
    L0 = B.LITTLE; B.LITTLE = types_little
    try:
        return B.choose(F.C, F.U, F.fam, rng, n, weights=wt, grid=F.grid)
    finally:
        B.LITTLE = L0


def test(F, T, little, label_free=False):
    """T: studyLocusId, chrom, gene, body (list), n (candidates). Each gene once."""
    T = T[F.locus(T.studyLocusId) >= 0].reset_index(drop=True); import v102_lib as V
    w = 1 / T.gene.map(T.gene.value_counts()).to_numpy(); W = w.sum(); cl = np.unique(V.gene_clusters([sorted({g, *b}) for g, b in zip(T.gene, T.body)]), return_inverse=True)[1]; rng = np.random.default_rng(SEED); ch = boot_choice(F, little, rng, B.ND, None); F.prepare(np.r_[ch["SHARED"].ravel(), ch["LITTLE"].ravel(), 0]); pub = np.zeros((1, len(B.CH)), int); r = {"rows": len(T), "genes": int(T.gene.nunique()), "clusters": int(cl.max() + 1)}
    if label_free:
        i = F.locus(T.studyLocusId); c = [CI[x] for x in T.chrom]; nm = lambda a: F.named(np.repeat(i[None], len(a), 0).ravel(), a[:, c].ravel()).reshape(len(a), -1)  # noqa: E731
        A = {k: nm(ch[k][:60]) for k in ch}; P = nm(pub); d = {"LITTLE - SHARED": (A["LITTLE"] != A["SHARED"]).mean(0), "PUBLISHED - SHARED": (P != A["SHARED"]).mean(0), "LITTLE - LITTLE (two draws)": (A["LITTLE"][:30] != A["LITTLE"][30:]).mean(0), "SHARED - SHARED (two draws)": (A["SHARED"][:30] != A["SHARED"][30:]).mean(0)}; out = {}
        for k, v in d.items():
            t = np.bincount(cl, w * v); hw = 196 * float(np.sqrt((t ** 2).sum() * .6)) / W; out[k] = {"genes_named_differently_pct": round(100 * float((w * v).sum() / W), 1), "half_width": round(hw, 1), "ratio_for_3.8_points": round(3.8 / hw, 2) if hw else None}
        return {**r, "label_free": out}
    Y = {k: credit(F, T, ch[k]) for k in ch}; Y["PUBLISHED"] = credit(F, T, pub); Y["BODY"] = np.array([[(g in set(b)) / len(b) for g, b in zip(T.gene, T.body)]], np.float32); acc = {a: 100 * float((Y[a].mean(0) * w).sum() / W) for a in ARMS}; chance = 100 * float((w / T.n).sum() / W); r["accuracy"] = {a: round(v, 1) for a, v in acc.items()}; r["chance"] = round(chance, 1); R = {a: np.empty(NB) for a in ARMS}; en = np.empty(NB); Ucl = np.unique(F.U.cl, return_inverse=True)[1]; K, KU = cl.max() + 1, Ucl.max() + 1
    draws = [boot_choice(F, little, rng, 1, np.bincount(rng.integers(0, KU, KU), minlength=KU)[Ucl]) for _ in range(NB)]; F.prepare(np.array([[d["SHARED"][0], d["LITTLE"][0]] for d in draws]).ravel()); X = {k: credit(F, T, np.array([d[k][0] for d in draws])) for k in ("SHARED", "LITTLE")}
    for b in range(NB):
        m = np.bincount(rng.integers(0, K, K), minlength=K)[cl] * w; s = m.sum(); en[b] = (m / T.n).sum() / s
        for a in ARMS:
            R[a][b] = 100 * float(((X[a][b] if a in X else Y[a][0]) * m).sum() / s)
    r["accuracy_ci95"] = {a: q(R[a]) for a in ARMS}; r["enrichment_over_random_candidate"] = {a: {"est": round(acc[a] / chance, 1), "ci95": [round(v, 1) for v in np.percentile(R[a] / (100 * en), [2.5, 97.5])]} for a in ARMS}; r["contrasts"] = {f"{a} - {b}": {"est": round(acc[a] - acc[b], 2), "ci95": q(R[a] - R[b]), **({"word": word(q(R[a] - R[b]))} if (a, b) == ("LITTLE", "SHARED") else {})} for a, b in CON}
    r["experiments_per_true_gene"] = {a: {"est": round(100 / acc[a], 2), "ci95": [round(v, 2) for v in np.percentile(100 / R[a], [2.5, 97.5])]} for a in ARMS}; x = 100 / R["SHARED"] - 100 / R["LITTLE"]; r["experiments_shared_minus_little"] = {"est": round(100 / acc["SHARED"] - 100 / acc["LITTLE"], 2), "ci95": q(x)}; return r


def reach(F, K, area):
    """K: one row per locus (studyLocusId, efo, chrom, body_gene). Expected over pairs of draws; range over draws, not a sampling interval."""
    i = F.locus(K.studyLocusId); K = K[i >= 0].reset_index(drop=True); i = i[i >= 0]; c = np.array([CI[x] for x in K.chrom]); rng = np.random.default_rng(SEED + 1); ch = B.choose(F.C, F.U, F.fam, rng, 100, grid=F.grid); F.prepare(np.r_[ch["SHARED"].ravel(), ch["LITTLE"].ravel(), 0]); n = 50; D = {k: np.zeros(len(K)) for k in ("SHARED - LITTLE", "SHARED - PUBLISHED", "LITTLE - PUBLISHED", "two SHARED developers", "two LITTLE developers")}; per = {k: [] for k in D}; pb = F.named(i, np.zeros(len(i), int))
    for d in range(n):
        s, l, s2, l2 = (F.named(i, ch[a][j][c]) for a, j in (("SHARED", d), ("LITTLE", d), ("SHARED", d + n), ("LITTLE", d + n)))
        for k, x, y in (("SHARED - LITTLE", s, l), ("SHARED - PUBLISHED", s, pb), ("LITTLE - PUBLISHED", l, pb), ("two SHARED developers", s, s2), ("two LITTLE developers", l, l2)):
            z = x != y; D[k] += z / n; per[k].append(100 * z.mean())
    A = np.array([area.get(e, "none") for e in K.efo]); tab = pd.DataFrame({"area": A, **D}); g = tab.groupby("area").agg(loci=("area", "size"), **{k: (k, "mean") for k in D}); g = g[g.loci >= 200].sort_values("loci", ascending=False)
    return {"loci": len(K), "credible_sets": int(K.studyLocusId.nunique()), "share_pct": {k: {"mean": round(float(np.mean(v)), 1), "range_over_developers": q(v)} for k, v in per.items()}, "number_of_loci": {k: int(round(D[k].sum())) for k in D}, "by_area": [{"area": a, "loci": int(r.loci), **{k: round(100 * float(r[k]), 1) for k in D}} for a, r in g.iterrows()]}


def drug_counts(F, what):
    """cS2G at OTG lead variants and L2G 25.12 at matched loci: discordant pairs, no launch outcome."""
    D = B.Drug(); from v100_10_b1_benchmarks import genes_pc; sy = genes_pc().set_index("gene").symbol.to_dict(); L = pd.read_parquet(B.REPO / "results/v116_rs_confirm/loci.parquet", columns=["gid", "lead", "mesh"]); m = {}
    if what == "lead":
        for a, b in zip(L.lead, L.mesh):
            m.setdefault(a, set()).update(B.lst(b))
        ch = np.array([s.split("_")[0] for s in F.sl])
    else:
        e = pd.read_parquet(B.REPO / "results/v104/e1_loci.parquet", columns=["gid", "studyLocusId", "matched"]); x = e[e.matched].merge(L, on="gid")
        for a, b in zip(x.studyLocusId, x.mesh):
            m.setdefault(a, set()).update(B.lst(b))
        ch = F.ch
    D.link([m.get(s, set()) for s in F.sl], F.st, np.array([sy.get(g, "") for g in F.ge]), ch); rng = np.random.default_rng(5); c = B.choose(F.C, F.U, F.fam, rng, 100, grid=F.grid); F.prepare(np.r_[c["SHARED"].ravel(), c["LITTLE"].ravel(), 0]); S = D.support(F.pick); cm = (lambda a: np.vectorize(F.col.__getitem__)(a)) if isinstance(F, CS2G) else (lambda a: a); A = {k: D.arm(S, cm(v)) for k, v in c.items()}; A["PUBLISHED"] = S[:, [int(cm(np.array([0]))[0])]].T; x, y, z = A["SHARED"], A["LITTLE"], A["PUBLISHED"]
    from v134_01_drug_counts import forecast
    A["BODY"] = z; f = forecast(D, A, 200); return {"supported": {k: round(float(v.sum(1).mean()), 1) for k, v in A.items() if k != "BODY"}, "only_SHARED_against_LITTLE": round(float((x & ~y).sum(1).mean()), 1), "only_LITTLE": round(float((~x & y).sum(1).mean()), 1), "only_SHARED_against_PUBLISHED": round(float((x & ~z).sum(1).mean()), 1), "only_PUBLISHED": round(float((~x & z).sum(1).mean()), 1), "forecast_log_rs": {k: f[k] for k in ("SHARED - LITTLE", "SHARED - PUBLISHED")}}


def data():
    D = pd.read_parquet(B.OUT / "disease_labels.parquet").rename(columns={"nearest_body": "body"}); D["body"] = D.body.map(B.lst); D["n"] = D.candidates.map(len); D["chrom"] = D.chrom.astype(str); C = pd.read_parquet(B.V127 / "rows.parquet", columns=["studyLocusId", "chromosome", "position", "gene", "type", "cands", "body"]); C = C[C.type == "CRISPRI"].rename(columns={"chromosome": "chrom"}); C["n"] = C.cands.map(len); C["body"] = C.body.map(B.lst); C["chrom"] = C.chrom.astype(str); return D, C


def families(D, C, V):
    """cS2G needs links at the loci used: v134 (disease genes, validated), v127 (CRISPRi), v122 (reach)."""
    K = ["studyLocusId", "pip", "vid", "snp", "Exon", "Promoter", "GTeX_Finemapped", "eQTLGen_Finemapped", "EpiMap", "ABC", "Cicero", "gene"]; a = pd.read_parquet(B.OUT / "links_sets.parquet")[K]; b = pd.read_parquet(B.V127 / "links.parquet"); b = b[b.studyLocusId.isin(set(C.studyLocusId)) & ~b.studyLocusId.isin(set(a.studyLocusId))]; X = pd.concat([a, b[K]], ignore_index=True); rows = [*D[["studyLocusId", "chrom", "position"]].itertuples(index=False), *C[["studyLocusId", "chrom", "position"]].itertuples(index=False), *V[["studyLocusId", "chrom", "position"]].itertuples(index=False)]; s = sets_of(rows); X = X[X.studyLocusId.isin(set(s))].reset_index(drop=True); return [L2G(), L2G(True), CS2G(X, s)]


def selftest():
    ok = word([.5, 5]) == "shared choice worse" and word([.1, 1.5]).endswith("margin") and word([-3, -.2]) == "shared choice better" and word([-1.5, 1.5]) == "no material difference" and word([-3, 1]) == "undecided" and word([-1, 4]) == "undecided"
    r = np.random.default_rng(2); n = 2000; U = pd.DataFrame({"type": r.choice(["EQTL", "BURDEN"], n), "chrom": r.choice(B.CH, n)}); x = np.linspace(0, 1, 30); best = np.where(U.type == "EQTL", .9, .3); C = (r.random((n, 30)) < .7 - .5 * (x[None] - best[:, None]) ** 2).astype(np.float32); c = B.choose(C, U, "l2g", r, 40); a, b = x[c["SHARED"]].mean(), x[c["LITTLE"]].mean(); ok &= a > b + .2; print("chosen on shared", round(a, 2), "on little", round(b, 2), "| self-test", "passed" if ok else "FAILED"); return 0 if ok else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    D, C, = data(); V = pd.read_parquet(B.OUT / "validated.parquet"); V["chrom"] = V.chrom.astype(str); co = "--counts-only" in sys.argv; res = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "draws": B.ND, "n_boot": NB, "families": {}}; LC = ["BURDEN", "CODING_IND", "METAB"]; FM = families(D, C, V); U = D.sort_values("type").drop_duplicates(["studyLocusId", "gene"])
    if not co:
        import pyarrow.dataset as ds; z = ds.dataset([str(p) for p in sorted((B.REPO / "Data/ot_25_12/disease").glob("*.parquet"))]).to_table(columns=["id", "name", "therapeuticAreas"]).to_pandas(); nm = dict(zip(z.id, z.name)); area = {i: (nm.get(t[0], t[0]) if t is not None and len(t) else "none") for i, t in zip(z.id, z.therapeuticAreas)}; K = pd.read_parquet(B.REPO / "results/v112/loci.parquet", columns=["studyLocusId", "efo", "chromosome", "position"]).rename(columns={"chromosome": "chrom"}); K["chrom"] = K.chrom.astype(str)
    for F in FM:
        r = res["families"][F.name] = {}
        for k, T, li in (("disease genes (approved targets + monogenic)", U, B.LITTLE), ("approved drug targets", D[D.type == "approved"], B.LITTLE), ("monogenic disease genes", D[D.type == "mendelian"], B.LITTLE), ("CRISPRi", C, LC)):
            r[k] = test(F, T[["studyLocusId", "chrom", "gene", "body", "n"]], li, co); print(F.name, k, json.dumps(r[k].get("label_free") or {a: b for a, b in r[k].items() if a in ("accuracy", "contrasts")}), flush=True)
        if co:
            continue
        if not isinstance(F, CS2G):
            r["reach"] = reach(F, K, area)
        else:  # v102 loci, the ones with cS2G links
            A = pd.concat([pd.read_parquet(B.REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId", "efo", "chrom", "pos"]) for u in ("UKB", "FinnGen")]).rename(columns={"pos": "position"}); A["chrom"] = A.chrom.astype(str); X = pd.read_parquet(B.REPO / "results/v122_second_method/links.parquet"); s = sets_of(A[["studyLocusId", "chrom", "position"]].itertuples(index=False)); r["reach"] = reach(CS2G(X[X.studyLocusId.isin(set(s))].reset_index(drop=True), s), A, area)
        print(F.name, "reach", r["reach"]["share_pct"], flush=True); rng = np.random.default_rng(SEED + 2); c = B.choose(F.C, F.U, F.fam, rng, B.ND, grid=F.grid); F.prepare(np.r_[c["SHARED"].ravel(), c["LITTLE"].ravel(), 0]); r["validated_loci"] = []
        for v in V.itertuples(index=False):
            i = F.locus([v.studyLocusId])[0]; e = {"locus": v.gene, "snp": v.snp, "pip": round(float(v.pip), 2), "trait": v.trait_name, "trait_of_the_listed_kind": bool(v.fits)}
            if i >= 0:
                for a, x in (("SHARED", c["SHARED"][:, CI[v.chrom]]), ("LITTLE", c["LITTLE"][:, CI[v.chrom]]), ("PUBLISHED", np.zeros(1, int))):
                    g = F.named(np.full(len(x), i), x); g = np.where(g >= 0, F.ge[np.maximum(g, 0)], "none"); u, k = np.unique(g, return_counts=True); e[a] = {"share_of_draws_naming_the_validated_gene": round(float(np.isin(g, list(v.validated)).mean()), 2), "gene_named_most": str(u[k.argmax()])}
                e["BODY"] = bool(set(v.validated) & set(B.lst(v.nearest_body)))
            r["validated_loci"].append(e)
    if co or True:
        L = pd.read_parquet(B.OUT / "links_lead.parquet"); s = sets_of([(x, x.split("_")[0], int(x.split("_")[1])) for x in L.studyLocusId.unique()]); res["drug_counts"] = {"L2G 25.12, matched OTG loci": drug_counts(FM[0], "matched"), "cS2G, OTG lead variants": drug_counts(CS2G(L[L.studyLocusId.isin(set(s))].reset_index(drop=True), s), "lead")}; print(json.dumps(res["drug_counts"]), flush=True)
    json.dump(res, open(B.OUT / ("counts.json" if co else "analysis.json"), "w"), indent=1, default=float); return 0


if __name__ == "__main__":
    sys.path[:0] = [str(B.REPO / "code" / d) for d in ("2_evidence_sharing/v122_second_method", "3_label_value/v121_where_which", "1_core/v112_independent_labels", "2_evidence_sharing/v108_v119_l2g_refits")]; sys.exit(main())
