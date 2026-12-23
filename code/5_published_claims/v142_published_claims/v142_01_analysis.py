"""v142_01 — Amendment 50: do published gene claims at metabolite loci with a known enzyme agree with it? Reads claims.parquet (v142_00) and, here for the first time, the truth gene of each locus.
Symbols -> Ensembl via the Open Targets 25.12 target table (approved, then synonyms and obsolete symbols; a symbol mapping to several ids counts as all of them).
P1 (primary): QTL-supported causal claims (Chen effector genes; Schlosser named gene with E; Wang effector gene with eQTL_sum > 0): share whose named genes do not include the truth gene.
S1: published colocalisation-only gene lists (Chen 'Expression relevant genes (colocalized)'; Schlosser genes with E): share of loci where the list names genes but not the truth gene; same for lists of exactly one gene.
S2: at loci where the colocalisation-only list misses the truth, how often the causal claim still names the truth gene. S3: claims on other grounds, descriptive.
Intervals: 10,000 draws over truth genes (each gene a unit). Writes results/v142_published_claims/{analysis.json,table.parquet}. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v142_published_claims/ (F66); amendments named in its code: Amendment 50.
  Inputs from earlier results (paths written in this file or its imports): v129_true_value.
  Raw inputs named in this file or its imports: Data/ot_25_12/target.
  Run: .venv/bin/python code/5_published_claims/v142_published_claims/v142_01_analysis.py  (logged runtime 1 s, logs/v142/v142_01.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/33_v142/v142_01_analysis.py
End of reproduction notes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
R = Path(__file__).resolve().parents[3]; O = R / "results/v142_published_claims"; NB, SEED = 10000, 20261218; F62 = (0.15, 0.38)


def word(c):
    return "claims inherit colocalisation errors" if c[0] > F62[0] else "claims are more often right than colocalisation alone" if c[1] < F62[0] else "undecided"


def symmap():
    t = ds.dataset(R / "Data/ot_25_12/target").to_table(columns=["id", "approvedSymbol", "symbolSynonyms", "obsoleteSymbols"]).to_pandas(); m = {}
    for r in t.itertuples(index=False):
        m.setdefault(r.approvedSymbol.upper(), set()).add(r.id)
    for col in ("symbolSynonyms", "obsoleteSymbols"):
        for r in t[["id", col]].itertuples(index=False):
            for x in (getattr(r, col) if getattr(r, col) is not None else []):
                s = (x.get("label") if isinstance(x, dict) else str(x)).upper()
                if s not in m or col != "symbolSynonyms":
                    m.setdefault(s, set()).add(r.id)
    return m


def boot(units, vals, seed=SEED):
    u, b = np.unique(units, return_inverse=True); r = np.random.default_rng(seed); W = r.multinomial(len(u), np.ones(len(u)) / len(u), NB); num, den = W @ np.bincount(b, vals, len(u)), W @ np.bincount(b, minlength=len(u)); d = num / np.maximum(den, 1)
    return {"n": len(vals), "units": len(u), "est": float(np.mean(vals)), "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "count": int(np.sum(vals))}


def selftest():
    assert [word(c) for c in ((.2, .4), (.0, .1), (.1, .3))] == ["claims inherit colocalisation errors", "claims are more often right than colocalisation alone", "undecided"]
    x = boot(np.array(["a", "a", "b", "c"]), np.array([1., 0, 0, 1])); assert x["count"] == 2 and abs(x["est"] - .5) < 1e-12; print("selftest passed")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    M = pd.read_parquet(O / "claims.parquet"); P = pd.read_parquet(R / "results/v129_true_value/panel.parquet", columns=["id", "traitFromSource", "gene"]).drop_duplicates(["id", "traitFromSource"]); M = M.merge(P.rename(columns={"id": "truth_id", "traitFromSource": "trait", "gene": "truth"}), on=["truth_id", "trait"], how="left", validate="many_to_one")
    S = symmap(); ids = lambda g: set().union(*[{str(x)} if str(x).startswith("ENSG") else S.get(str(x).upper(), set()) for x in g]) if len(g) else set()  # noqa: E731
    M["unmapped"] = [[x for x in g if str(x).upper() not in S and not str(x).startswith("ENSG")] for g in list(M.named) + []]; M["named_ids"] = M.named.map(lambda g: sorted(ids(g))); M["qtl_ids"] = M.qtl_list.map(lambda g: sorted(ids(g)))
    M["eqtl"] = np.where(M.paper == "39528826", ~M.raw.str.extract(r"eQTL_sum=([^;]*)")[0].fillna("0").str.strip().isin(["0", "None", "nan", "", "NA"]), np.where(M.paper == "37277652", M.code.fillna("").str.contains("E"), M.paper == "36635386"))
    M["claim"] = M.named.str.len() > 0; M["qtl_claim"] = M.claim & M.eqtl.astype(bool); M["hit"] = [t in set(g) for t, g in zip(M.truth, M.named_ids)]; M["list_hit"] = [t in set(g) for t, g in zip(M.truth, M.qtl_ids)]; M["has_list"] = M.qtl_list.str.len() > 0
    A = {"script": Path(__file__).name, "claims": len(M), "unmapped symbols": sorted({x for g in M.unmapped for x in g})}
    q = M[M.qtl_claim]; A["P1 QTL-supported causal claims: name a gene other than the truth"] = boot(q.truth.to_numpy(), (~q.hit).to_numpy(float)); A["P1 word"] = word(A["P1 QTL-supported causal claims: name a gene other than the truth"]["ci"]); A["P1 by paper"] = {p: boot(g.truth.to_numpy(), (~g.hit).to_numpy(float)) for p, g in q.groupby("paper")}
    l = M[M.has_list]; A["S1 colocalisation-only lists: miss the truth"] = boot(l.truth.to_numpy(), (~l.list_hit).to_numpy(float)); one = l[l.qtl_list.str.len() == 1]; A["S1 lists of exactly one gene: wrong"] = boot(one.truth.to_numpy(), (~one.list_hit).to_numpy(float)) if len(one) else None; A["S1 by paper"] = {p: boot(g.truth.to_numpy(), (~g.list_hit).to_numpy(float)) for p, g in l.groupby("paper")}
    z = M[M.has_list & ~M.list_hit]; A["S2 where the list misses the truth: claims made / claims naming the truth"] = [int(z.claim.sum()), int((z.claim & z.hit).sum()), len(z)]
    o = M[M.claim & ~M.eqtl.astype(bool)]; A["S3 claims on other grounds: n / naming another gene"] = [len(o), int((~o.hit).sum())]
    keep = ["paper", "truth_id", "trait", "lead", "truth", "named", "named_ids", "qtl_list", "basis", "raw", "eqtl", "claim", "hit", "list_hit", "has_list"]; M[keep].to_parquet(O / "table.parquet", index=False); json.dump(A, open(O / "analysis.json", "w"), indent=1, default=str); print(json.dumps(A, indent=1, default=str))


if __name__ == "__main__":
    main()
