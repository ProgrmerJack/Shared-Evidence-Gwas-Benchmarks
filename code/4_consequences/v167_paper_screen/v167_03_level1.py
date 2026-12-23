"""v167_03 — level 1 of the screen (automated): passages of every fetched text that name the called gene with an eQTL-type term and a trait word (S1, S2), or the protein lead or a proxy (S3); counts per paper and pair; the reading list.
Reading list (caps fixed in the protocol before any passage was read): pairs in rank order; within a pair, S1/S2 papers that pass level 1 ordered by [gene and eQTL-type term in title or abstract, a variant with r2 >= 0.8 in the
text, number of passing passages, search order], and S3 papers in search order; up to the cap of the pair; stop after the pair with which the list reaches 500 distinct papers. A paper already on the list for a pair by S3 does not use an S1/S2 place.
Writes results/v167_paper_screen/level1.tsv and Data/case_texts_screen/passages.json (extracts for reading; not redistributed; rewritten only if it changes). Run with python -P. No network.
"""
import gzip
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v167_lib as X  # noqa: E402

EQ = re.compile(r"eQTL|expression quantitative|coloc|TWAS|transcriptome-wide|Mendelian random|\bSMR\b|HEIDI|PrediXcan|FUSION|\bMR\b|genetically (?:predicted|regulated)"); RS = re.compile(r"\brs\d{3,}\b")
TR = re.compile(r"risk|disease|disorder|syndrome|cancer|carcinom|tumou?r|trait|GWAS|genome-wide association|susceptib|diabet|obes|schizophr|arthrit|endometrio|depressi|cholesterol|lipid|triglycerid|blood pressure|hypertens|height|body mass|asthma|sclerosis|alzheimer|parkinson|stroke|thrombo|fibrosis|infect|level|effector|causal|drug target", re.I)


def txt(e):
    return re.sub(r"\s+", " ", "".join(e.itertext())).strip()


def parse(p):
    """Passages of a PMC XML: (section, kind, text). Tables give one passage per row, with caption and header."""
    s = gzip.open(X.TXT / "xml" / f"{p}.xml.gz", "rt", encoding="utf8").read(); s = re.sub(r"<!DOCTYPE.*?>", "", s); s = re.sub(r'\s(?:xlink|xsi|xml|mml|ali):[\w-]+="[^"]*"|\sxmlns(?::\w+)?="[^"]*"', "", s); s = re.sub(r"<(/?)\w+:(\w[\w-]*)", r"<\1\2", s); r = ET.fromstring(s); out = []
    t = r.find(".//article-meta//article-title"); out.append(("title", "title", txt(t) if t is not None else ""))
    for a in r.findall(".//article-meta/abstract"):
        out.append(("abstract", "abstract", txt(a)))

    def walk(e, sec):
        for c in e:
            if c.tag in ("ref-list", "back") and c.tag == "ref-list":
                continue
            if c.tag == "sec":
                h = c.find("title"); walk(c, (sec + " > " if sec else "") + (txt(h) if h is not None else ""))
            elif c.tag == "table-wrap":
                cap = " ".join(txt(x) for x in (c.find("label"), c.find("caption")) if x is not None); H = [txt(x) for x in c.iterfind(".//thead/tr")]; head = " || ".join(" | ".join(txt(y) for y in x) for x in c.iterfind(".//thead/tr"))
                for tr in c.iterfind(".//tr"):
                    if txt(tr) not in H:
                        out.append((sec, "table", cap + " ## " + head + " ## " + " | ".join(txt(y) for y in tr)))
            elif c.tag == "fig":
                out.append((sec, "figure", txt(c)))
            elif c.tag == "p":
                for k in c.iter():
                    if k.tag in ("table-wrap", "fig"):
                        walk(c, sec); break
                out.append((sec, "text", txt(c)))
            elif len(c):
                walk(c, sec)
    for b in r.findall("body") + r.findall(".//floats-group"):
        walk(b, "")
    return out


def word(g):
    return re.compile(r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(x) for x in g) + r")(?![A-Za-z0-9]|-AS\d)")


def window(t, rx, w=260):
    """Extract around the matches of rx, merged."""
    iv = []
    for m in rx.finditer(t):
        a, b = max(0, m.start() - w), min(len(t), m.end() + w)
        if iv and a <= iv[-1][1]:
            iv[-1][1] = b
        else:
            iv.append([a, b])
    return " [...] ".join(t[a:b] for a, b in iv)


def main():
    P = pd.read_csv(X.OUT / "pairs.tsv", sep="\t"); Q = pd.read_csv(X.OUT / "queries.tsv", sep="\t"); px = pd.read_csv(X.OUT / "proxies.tsv", sep="\t"); AB = json.load(open(X.TXT / "abstracts.json")); rows, EX, cache = [], {}, {}
    for r in P.to_dict("records"):
        gx, ex = word(X.symbols(r)), word([r["encoding"]]); R2 = dict(zip(px.rs[px.pair == r["pair"]], px.r2[px.pair == r["pair"]])); rec = {}
        for s in ("S1", "S2", "S3"):
            f = X.TXT / "search" / f"{r['pair'].replace('/', '_')}_{s}.json"
            for i, x in enumerate(json.load(open(f))["records"] if f.exists() else []):
                rec.setdefault(x.get("pmcid") or x["id"], [x, {}])[1][s] = i
        for k, (x, ss) in rec.items():
            full = (X.TXT / "xml" / f"{k}.xml.gz").exists()
            if full and k not in cache:
                cache[k] = parse(k)
            T = cache[k] if full else [("title", "title", x["title"]), ("abstract", "abstract", AB.get(x["id"], ""))]; has = any(c == "text" for _, c, _ in T); ta = " ".join(t for a, _, t in T if a in ("title", "abstract")) or x["title"]
            hit = [(a, c, t) for a, c, t in T if gx.search(t) and EQ.search(a + " " + t) and TR.search(a + " " + t)]; any_ = [(a, c, t) for a, c, t in T if gx.search(t)]; enc = [(a, c, t) for a, c, t in T if ex.search(t)]; v = {}
            for a, c, t in T:
                for z in RS.findall(t):
                    if z in R2:
                        v.setdefault(z, []).append((a, c, t))
            p8 = sorted((z for z in v if R2[z] >= 0.8), key=lambda z: -R2[z]); tah = bool(gx.search(ta) and EQ.search(ta)); tg = {z for _, _, t in any_ for z in RS.findall(t)}
            rows.append({"pair": r["pair"], "rank": r["rank"], "paper": k, "pmid": x.get("pmid", ""), "year": x.get("pubYear", ""), "journal": x.get("journalTitle") or "preprint", "title": re.sub(r"<[^>]+>|&lt;.*?&gt;", "", x["title"]), "found by": "+".join(sorted(ss)), "order": min(ss.get("S1", 99), ss.get("S2", 99)), "S3 order": ss.get("S3"), "level": "full text" if full and has else "abstract", "called gene mentions": sum(len(gx.findall(t)) for _, c, t in T), "encoding gene mentions": sum(len(ex.findall(t)) for _, c, t in T),
                         "passing passages": len(hit), "called gene in title or abstract": tah, "variants r2>=0.8 in text": ";".join(p8), "variants r2 0.2-0.8 in text": ";".join(sorted((z for z in v if R2[z] < 0.8), key=lambda z: -R2[z])[:8]), "pass S1/S2": bool(hit or tah) and bool({"S1", "S2"} & set(ss)), "pass S3": bool(p8) and "S3" in ss})
            if hit or tah or p8:
                EX[f"{r['pair']}|{k}"] = {"abstract": next((t for a, _, t in T if a == "abstract"), ""), "hit": [(a, c, window(t, gx) if c != "table" else t) for a, c, t in hit], "called": [(a, c, window(t, gx, 200) if c != "table" else t) for a, c, t in any_ if (a, c, t) not in hit], "encoding": [(a, c, window(t, ex, 160) if c != "table" else t) for a, c, t in enc],
                                          "variants": {z: [R2[z], [(a, c, window(t, re.compile(z + r"\b"), 200) if c != "table" else t) for a, c, t in v[z]][:4]] for z in sorted(v, key=lambda z: -R2[z])[:8]}, "rs with the called gene": sorted(tg)[:15]}
    D = pd.DataFrame(rows); D = D.drop_duplicates(["pair", "paper"]); m = set(P.pair[P.trait_matched]); pick = []
    for p, g in D.groupby("rank"):
        if len({D.paper[x] for x, _, _ in pick}) >= X.CAPS["stop"]:
            break
        c = X.CAPS["trait-matched pairs" if g.pair.iloc[0] in m else "other pairs"]; a = g[g["pass S3"]].sort_values("S3 order").head(c["S3"]); b = g[g["pass S1/S2"] & ~g.paper.isin(a.paper)].assign(v=lambda z: z["variants r2>=0.8 in text"] != "").sort_values(["called gene in title or abstract", "v", "passing passages", "order"], ascending=[False, False, False, True]).head(c["S1/S2"])
        pick += [(x, i, "S3") for i, x in enumerate(a.index)] + [(x, i, "S1/S2") for i, x in enumerate(b.index)]
    D["reading list"] = ""
    for x, i, s in pick:
        D.loc[x, "reading list"] = s
    D.to_csv(X.OUT / "level1.tsv", sep="\t", index=False); z = json.dumps(EX); f = X.TXT / "passages.json"; (f.exists() and f.read_text() == z) or f.write_text(z); L = D[D["reading list"] != ""]
    print(len(D), "paper-pair rows;", D.paper.nunique(), "papers;", D[D["pass S1/S2"]].paper.nunique(), "pass S1/S2;", D[D["pass S3"]].paper.nunique(), "pass S3; reading list", len(L), "rows,", L.paper.nunique(), "papers,", L.pair.nunique(), "pairs"); print(L.groupby(["reading list", "level"]).size())


if __name__ == "__main__":
    main()
