"""v167 shared functions: pairs, linkage (1000 Genomes EUR, genotype reader as in v166), Europe PMC queries, parsing of PMC XML. Protocol: v167_01_search.py."""
import glob
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from pyliftover import LiftOver

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v167_paper_screen"; TXT = REPO / "Data/case_texts_screen"; BASE = (REPO / "Data/ot_26_12").resolve().parents[1]; LD = BASE / "data_cache/v149_mr_protocol/ld/1000G_EUR_Phase3_plink/1000G.EUR.QC."
sys.path.insert(0, str(REPO / "code/4_consequences/v158_error_map"))
import v158_lib as L  # noqa: E402

EQTL = ["eQTL", "eQTLs", "expression quantitative trait", "colocalization", "colocalisation", "transcriptome-wide association", "TWAS", "Mendelian randomization", "Mendelian randomisation", "SMR"]
CAPS = {"trait-matched pairs": {"S1/S2": 10, "S3": 8}, "other pairs": {"S1/S2": 1, "S3": 1}, "stop": 500}  # papers read per pair; pairs are taken in rank order until the list holds at least 500 distinct papers
UA = {"User-Agent": "python-urllib (literature screen)"}; KEY = ["called symbol", "encoding symbol"]; NOUSE = "ARIC_AA"


def get(url, timeout=120, tries=5):
    for i in range(tries):
        try:
            time.sleep(1.1); return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout).read()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1 or getattr(e, "code", 0) in (400, 404):
                raise
            time.sleep(5 * (i + 1))


def epmc(q, n, kind="lite"):
    d = urllib.parse.urlencode({"query": q, "format": "json", "resultType": kind, "pageSize": n}).encode()
    return json.loads(get("https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + d.decode()))


def emap():
    return pd.read_csv(REPO / "results/v158_error_map/error_map.tsv", sep="\t"), pd.read_csv(REPO / "results/v158_error_map/gwas_overlap.tsv", sep="\t", low_memory=False)


def drugs(genes):
    c = pd.concat([pd.read_parquet(f, columns=["id", "targetId", "clinicalPhase", "diseaseId", "diseaseFromSource", "drugId"]) for f in sorted(glob.glob(str(REPO / "Data/ot_25_06/evidence/sourceId=chembl/*.parquet")))])
    return c[(c.clinicalPhase == 4) & c.targetId.isin(genes)].drop_duplicates("id").reset_index(drop=True)


def ontology():
    a = pd.concat([pd.read_parquet(f, columns=["id", "name"]) for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/disease/*.parquet")))]).set_index("id").name
    n = pd.read_parquet(REPO / "Data/ot_26_12_evidence/disease/00000000.parquet", columns=["id", "name", "therapeuticAreas", "obsoleteTerms"]); new = {o: i for i, x in zip(n.id, n.obsoleteTerms) for o in (x if x is not None else [])}; nn = n.set_index("id")
    return lambda i: (new.get(i, i) if i not in nn.index else i), lambda i: nn.name.get(new.get(i, i), a.get(i, i)), lambda i: set(nn.therapeuticAreas.get(new.get(i, i), ())) - L.GENERIC


def pairs():
    M, G = emap(); enc = set(M["encoding gene"]); E = L.evidence(enc); D = drugs(enc); cur, name, area = ontology(); src, dis = defaultdict(set), defaultdict(set)
    for t, s, x in zip(E.targetId, E.source_folder, E.diseaseId):
        src[t].add(s.replace("evidence_", "")); dis[t].add(cur(x))
    for t, x in zip(D.targetId, D.diseaseId):
        src[t].add("approved_drug"); dis[t].add(cur(x))
    obs = pd.concat([pd.read_parquet(f, columns=["id", "obsoleteSymbols"]) for f in sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet")))]).drop_duplicates("id").set_index("id").obsoleteSymbols; R = []
    for (c, e), g in G[G["encoding gene"].isin(set(src))].groupby(KEY):
        eg, cg = g["encoding gene"].iloc[0], g["called gene"].iloc[0]; lead = g[g.via_lead]; T = Counter(cur(i) for s, d in g.drop_duplicates("gwas_set")[["gwas_set", "diseaseIds"]].values if isinstance(d, str) for i in d.split(";")); ex = set(T) & dis[eg]; ar = {z for i in T for z in area(i)} & {z for i in dis[eg] for z in area(i)}
        m = M[(M["called symbol"] == c) & (M["encoding symbol"] == e)]; old = [x["label"] for x in (obs.get(cg) if obs.get(cg) is not None else []) if re.search(r"\d", x["label"]) and len(x["label"]) >= 4]
        R.append({"pair": f"{c}/{e}", "called": c, "encoding": e, "called id": cg, "encoding id": eg, "former symbols of the called gene": ";".join(sorted(set(old))), "tier": "lead" if len(lead) else "weaker", "trait_matched": bool(ex or ar), "same trait": "; ".join(sorted(map(name, ex))), "shared areas": "; ".join(sorted(map(name, ar))), "n_sources": len(src[eg]), "evidence sources": ";".join(sorted(src[eg])),
                  "GWAS sets": int((lead if len(lead) else g).gwas_set.nunique()), "top traits": "; ".join(name(i) for i, _ in sorted(T.items(), key=lambda v: (-v[1], v[0]))[:6]), "protein leads": ";".join(sorted(set(m["lead variant"]))), "leads not from ARIC_AA": ";".join(sorted(set(m["lead variant"][~m["protein study (assay)"].str.contains(NOUSE)])))})
    P = pd.DataFrame(R).sort_values(["tier", "trait_matched", "n_sources", "GWAS sets", "pair"], ascending=[True, False, False, False, True]).reset_index(drop=True); P.insert(0, "rank", P.index + 1); return P


_lo = LiftOver(str(Path.home() / ".pyliftover/hg38ToHg19.over.chain.gz")); BIM = {}


def bim(c):
    if c not in BIM:
        b = pd.read_csv(f"{LD}{c}.bim", sep="\t", header=None, usecols=[1, 3], names=["c", "rs", "m", "pos", "a", "b"]); BIM.clear(); BIM[c] = (b, dict(zip(b.rs, b.index)), b.groupby("pos").indices, sum(1 for _ in open(f"{LD}{c}.fam")))
    return BIM[c]


def row(c, k):
    """Index of a variant in the reference: rs id, ('hg19', position) or ('hg38', position)."""
    b, rs, pos, _ = bim(c)
    if isinstance(k, str):
        return rs.get(k)
    p = k[1]
    if k[0] == "hg38":
        h = _lo.convert_coordinate(f"chr{c}", p - 1); p = h[0][1] + 1 if h else None
    i = pos.get(p, []); return int(i[0]) if len(i) == 1 else None


def geno(c, lo, hi):
    n = bim(c)[3]; nb = (n + 3) // 4
    with open(f"{LD}{c}.bed", "rb") as f:
        f.seek(3 + lo * nb); x = np.frombuffer(f.read(nb * (hi - lo)), np.uint8).reshape(hi - lo, nb)
    g = np.stack([(x >> s) & 3 for s in (0, 2, 4, 6)], 2).reshape(hi - lo, -1)[:, :n]; return np.select([g == 0, g == 2, g == 3], [2.0, 1.0, 0.0], np.nan)


def r2(c, a, b):
    i, j = row(c, a), row(c, b)
    if i is None or j is None:
        return None
    x, y = geno(c, i, i + 1)[0], geno(c, j, j + 1)[0]; k = ~np.isnan(x) & ~np.isnan(y); return round(float(np.corrcoef(x[k], y[k])[0, 1] ** 2), 3)


def best_r2(p, v):
    """Highest r2 of a variant with a protein lead of the pair (leads of ARIC_AA left out); None if not in the reference."""
    q = [r2(x.split("_")[0], v, ("hg38", int(x.split("_")[1]))) for x in str(p["leads not from ARIC_AA"]).split(";") if x != "nan" and x[0] != "X"]; q = [a for a in q if a is not None]; return max(q) if q else None


def proxies(P, W=1_000_000, lo=0.2):
    """Reference variants with r2 >= 0.2 with a protein lead (best lead of the pair); ARIC_AA leads left out."""
    out = []; jobs = [(v.split("_")[0], int(v.split("_")[1]), p, v) for p, s in zip(P.pair, P["leads not from ARIC_AA"]) for v in str(s).split(";") if v and v != "nan"]
    for c, p, pair, v in sorted(jobs):
        if c == "X":
            continue
        i = row(c, ("hg38", p))
        if i is None:
            continue
        b = bim(c)[0]; q = b.pos[i]; a, z = int(b.pos.searchsorted(q - W)), int(b.pos.searchsorted(q + W)); g = geno(c, a, z); g = np.where(np.isnan(g), np.nanmean(g, 1, keepdims=True), g); g = g - g.mean(1, keepdims=True); s = np.sqrt((g ** 2).sum(1)); k = s > 0
        r = np.zeros(len(g)); r[k] = (g[k] @ g[i - a] / (s[k] * s[i - a])) ** 2; h = np.where(r >= lo)[0]; out.append(pd.DataFrame({"pair": pair, "lead": v, "rs": b.rs.values[a + h], "chrom": c, "pos_hg19": b.pos.values[a + h], "r2": r[h].round(3)}))
    return pd.concat(out).sort_values(["pair", "r2", "rs"], ascending=[True, False, True]).drop_duplicates(["pair", "rs"]).reset_index(drop=True)


def symbols(r):
    """Names under which the called gene is searched: symbol and former symbols that hold a digit."""
    return [r["called"]] + [x for x in str(r["former symbols of the called gene"]).split(";") if x and x != "nan"]


def queries(r, px):
    """(search, query, records kept) for a pair; GWAS terms stand for 'any trait' (trait phrases such as 'protein measurement' are too common to search for)."""
    g = symbols(r); m = r["trait_matched"]; f = lambda F, W: "(" + " OR ".join(f'{x}:"{w}"' for x in F for w in W) + ")"; E = "(" + " OR ".join(f'"{t}"' for t in EQTL) + ")"; NR = ' NOT PUB_TYPE:"review"'
    yield "S1", f'{f(["TITLE", "ABSTRACT"], g)} AND {f(["TITLE", "ABSTRACT"], EQTL)}{NR}', 50 if m else 15
    yield "S2", f'{f(["RESULTS", "DISCUSS", "TABLE", "FIG"], g)} AND {E} AND ("{r["encoding"]}" OR "genome-wide association" OR "GWAS") AND OPEN_ACCESS:Y{NR}', 40 if m else 15
    v = [x for x in px[px.r2 >= 0.8].rs if x.startswith("rs")][:40]
    if v:
        yield "S3", "(" + " OR ".join(f'"{x}"' for x in v) + f") AND {E} AND OPEN_ACCESS:Y{NR}", 40 if m else 15
