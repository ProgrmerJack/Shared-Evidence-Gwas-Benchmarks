"""v122_01 — cS2G (Gazal 2022) rebuilt from its seven published constituents for every v102 locus (analysis notes, Amendment 29). No label is read.
Score of SNP s and gene g: sum_k w_k v_k(s,g), divided by the sum over genes of s if that sum exceeds 1. Locus score of g: sum over credible-set variants of PIP x score
(v102_01b rule: hg19 position match, rsID/Affx ids placed with allsnps.txt.gz). Gate 1: published cS2G for all 4.35 million SNP-gene rows. Gate 2: stored cS2G pick
(results/v102/cs2g_picks_<U>.parquet) at every locus. Writes results/v122_second_method/{links.parquet, build.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v122_second_method/ (F41); amendments named in its code: Amendment 29.
  Inputs from earlier results (paths written in this file or its imports): 00_intermediates, v100_corrected, v101_counts, v102.
  Raw inputs named in this file or its imports: Data/E2G_benchmarking/resources/UKBiobank.ABCGene.anyabc.tsv, Data/flames/FLAMES_paper_analyses-main/annotated_loci/all_FLAMES.csv, Data/flames/model/features.txt, Data/genebass/ot_25_12_evidence_gene_burden, Data/ot_25_12, Data/ot_gold_standards.
  Also reads inputs under $NEWBIO_ROOT/data/external (config/paths.yaml, external_root).
  Run: .venv/bin/python code/2_evidence_sharing/v122_second_method/v122_01_build.py --gate2  (logged runtime 3 s, logs/v122/v122_01_gate2.log)
  Or: python -m reproduce run <finding or stage>. Memory: not recorded in the logs; the logged runs used the cap set by
  the run script of this folder or code/lib/run_heavy.sh (5 GB for most stages after v120).
  Former path: scripts/18_v122/v122_01_build.py
End of reproduction notes.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

REPO = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(REPO / "code/1_core/v100_v104_corrected_pipeline"), str(REPO / "code/2_evidence_sharing/v122_second_method")]
from v100_10_b1_benchmarks import genes_pc  # noqa: E402
from v101_01_coverage import OT  # noqa: E402
from v102_01_build import CS2G, cs2g_idpos  # noqa: E402
from v122_lib import K, W, OUT, score_rows  # noqa: E402


def gate2(L, meta):
    """Recomputed full score, rounded as published, against the stored cS2G pick at every locus."""
    from v122_lib import Locus
    S = Locus(L); meta["gate2"] = {}
    for u in ("UKB", "FinnGen"):
        a = pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId", "candidates"]); b = pd.read_parquet(REPO / f"results/v102/cs2g_picks_{u}.parquet").cs2g_top; mine = S.restrict(a, W)
        meta["gate2"][u] = {"loci": len(a), "with_pick": int(b.str.len().gt(0).sum()), "identical": int(sum(sorted(x) == list(y) for x, y in zip(b, mine)))}
    meta["gate2"]["passes"] = all(v["loci"] == v["identical"] for v in meta["gate2"].values()); json.dump(meta, open(OUT / "build.json", "w"), indent=1); print(json.dumps(meta), flush=True)
    if not (meta["gate1"]["passes"] and meta["gate2"]["passes"]):
        raise SystemExit("GATE FAILED")


def main():
    from pyliftover import LiftOver
    OUT.mkdir(parents=True, exist_ok=True); lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); meta = {"weights": dict(zip(K, W.tolist()))}
    sls = sorted(set().union(*[set(pd.read_parquet(REPO / f"results/v102/loci_{u}.parquet", columns=["studyLocusId"]).studyLocusId) for u in ("UKB", "FinnGen")])); V, cache, need = [], {}, {}
    for f in sorted(glob.glob(str(OT / "credible_set_25.12/*.parquet"))):
        t = ds.dataset(f, format="parquet").to_table(columns=["studyLocusId", "locus"], filter=pc.field("studyLocusId").isin(sls)).to_pandas()
        for s, l in zip(t.studyLocusId, t.locus):
            for x in (l if l is not None else []):
                v = x["variantId"]
                if v not in cache:
                    c, p = v.split("_")[:2]; r = lo.convert_coordinate(f"chr{c}", int(p)) if p.isdigit() else None; cache[v] = (c, int(r[0][1])) if r else None
                    if r:
                        need.setdefault(c, set()).add(int(r[0][1]))
                if cache[v]:
                    V.append((s, *cache[v], float(x["posteriorProbability"] or 0)))
    V = pd.DataFrame(V, columns=["studyLocusId", "chrom", "pos", "pip"]); V["vid"] = np.arange(len(V)); ids = cs2g_idpos(need); sym = genes_pc().drop_duplicates("symbol").set_index("symbol").gene.to_dict(); print("variant rows", len(V), flush=True)
    parts, n, bad, worst = [], 0, 0, 0.0; ix = {k: i for i, k in enumerate(K)}
    for c in [str(i) for i in range(1, 23)]:
        rows, snp, last, g = [], [], None, -1; pub = []
        with gzip.open(CS2G / f"cS2G.{c}.SGscore.gz", "rt") as fh:
            fh.readline()
            for line in fh:
                s, gene, sc, info = line.rstrip("\n").split("\t"); v = [0.0] * 7
                for a in info.strip("|").split("|"):
                    k, x = a.split("="); v[ix[k]] = float(x)
                if s != last:
                    g += 1; last = s
                    if ":" in s:
                        q = s.split(":")[1].split("_")[0]; p = int(q) if q.isdigit() else -1
                    else:
                        p = ids.get(s, -1)
                rows.append((g, p, gene, *v)); pub.append(float(sc))
        R = pd.DataFrame(rows, columns=["snp", "pos", "symbol", *K]); del rows; d = np.abs(score_rows(R[K].to_numpy(), R.snp.to_numpy(), W) - np.array(pub)); n += len(R); bad += int((d > 0.00051).sum()); worst = max(worst, float(d.max()))
        R = R[R.pos.isin(need.get(c, set()))]; m = V[V.chrom == c].merge(R, on="pos"); m["snp"] = c + ":" + m.snp.astype(str); parts.append(m.drop(columns=["chrom", "pos"])); print("chromosome", c, len(m), flush=True)
    L = pd.concat(parts, ignore_index=True); L["gene"] = L.symbol.map(sym); L = L.drop(columns="symbol").astype({k: "float32" for k in K})
    meta["gate1"] = {"rows": n, "rows_off_by_more_than_rounding": bad, "max_abs_diff": worst, "passes": bad == 0}; L.to_parquet(OUT / "links.parquet", index=False); meta["link_rows"] = len(L); meta["loci_with_links"] = int(L.studyLocusId.nunique())
    gate2(L, meta)


if __name__ == "__main__":
    if "--gate2" in sys.argv:  # repeat gate 2 on the stored link table
        gate2(pd.read_parquet(OUT / "links.parquet"), {k: v for k, v in json.load(open(OUT / "build.json")).items() if k != "gate2"})
    else:
        main()
