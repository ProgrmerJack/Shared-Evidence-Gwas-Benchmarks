"""v167_04 — open supplementary files of the papers that put the called gene forward (readings.tsv) without a usable variant in the text read. Source: the PMC open-access collection (bucket pmc-oa-opendata, the distribution of PMC
itself); the Europe PMC supplementary-file service answered 503 on 2026-12-19. Files above 40 MB and figures are left out.
Lists every row that names the called gene and holds an rs number, with the linkage (1000 Genomes EUR) between the rs numbers and the protein leads of the pair. Which row gives the paper's variant for the gene is decided by reading.
Writes Data/case_texts_screen/supp/{PMCID/*,SOURCES.tsv,rows.json} (not redistributed). Files already present are kept. Run with python -P; network: pmc-oa-opendata.s3.amazonaws.com.
"""
import io
import json
import re
import subprocess
import sys
import urllib.parse
import zipfile
from datetime import date
from pathlib import Path

import openpyxl
import pandas as pd

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v167_lib as X  # noqa: E402
from v167_03_level1 import RS, word  # noqa: E402

B = "https://pmc-oa-opendata.s3.amazonaws.com/"; MAX = 40e6; S = X.TXT / "supp"


def rows(name, b):
    """Rows of a supplementary file as lists of text; nested archives are opened."""
    n = name.lower()
    if n.endswith(".zip"):
        z = zipfile.ZipFile(io.BytesIO(b))
        for i in z.infolist():
            yield from rows(f"{name}/{i.filename}", z.read(i))
    elif n.endswith(".xlsx"):
        w = openpyxl.load_workbook(io.BytesIO(b), read_only=True, data_only=True)
        for s in w:
            for r in s.iter_rows(values_only=True):
                yield f"{name}:{s.title}", [str(v) for v in r if v is not None]
    elif n.endswith((".csv", ".tsv", ".txt")):
        for l in b.decode("utf8", "replace").splitlines():
            yield name, re.split(r"[\t,]", l)
    elif n.endswith(".docx"):
        x = zipfile.ZipFile(io.BytesIO(b)).read("word/document.xml").decode("utf8", "replace")
        for r in re.findall(r"<w:tr[ >].*?</w:tr>|<w:p[ >].*?</w:p>", x, flags=re.S):
            yield name, [re.sub(r"<[^>]+>", "", c) for c in re.split(r"</w:tc>", r)]
    elif n.endswith(".pdf"):
        for l in subprocess.run(["pdftotext", "-layout", "-", "-"], input=b, capture_output=True).stdout.decode("utf8", "replace").splitlines():
            yield name, re.split(r"\s{2,}", l.strip())


def need():
    R = pd.read_csv(X.OUT / "readings.tsv", sep="\t", keep_default_na=False); P = pd.read_csv(X.OUT / "pairs.tsv", sep="\t").set_index("pair"); R = R[(R.put_forward == "yes") & R.paper.str.startswith("PMC")]
    return [(r.paper, r.pair) for r in R.itertuples() if not r.variant or r.variant_from == "supplement" or X.best_r2(P.loc[r.pair], r.variant) is None]


def main():
    P = pd.read_csv(X.OUT / "pairs.tsv", sep="\t").set_index("pair"); OUT, src = {}, []
    for k, pair in need():
        d = S / k; d.mkdir(parents=True, exist_ok=True); t = X.get(f"{B}?list-type=2&prefix={k}.&max-keys=500", timeout=45).decode(); fs = [(a, int(z)) for a, z in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", t)]; fs = [(a, z) for a, z in fs if re.search(r"\.(zip|xlsx|xls|csv|tsv|txt|docx|doc|pdf)$", a.lower()) and not re.search(rf"/{k}\.\d+\.\w+$", a)]
        r = P.loc[pair].to_dict(); gx = word(X.symbols(r)); leads = [x for x in str(r["leads not from ARIC_AA"]).split(";") if x != "nan"]; H, n, bad = [], 0, []
        for a, z in fs:
            f = d / a.split("/")[-1]
            if z > MAX:
                bad.append(f"{f.name}: {z} bytes, left out"); continue
            if not f.exists():
                f.write_bytes(X.get(B + urllib.parse.quote(a), timeout=45))
            src.append((k, pair, B + a, z))
            if f.suffix.lower() in (".xls", ".doc"):
                bad.append(f"{f.name}: old format, not read"); continue
            try:
                head = {}
                for s, v in rows(f.name, f.read_bytes()):
                    t = " | ".join(v); head.setdefault(s, []); len(head[s]) < 3 and head[s].append(t[:250])
                    if gx.search(t):
                        n += 1; rs = sorted(set(RS.findall(t)))[:8]
                        if rs and len(H) < 300:
                            H.append({"file": s, "first rows": head[s], "row": t[:400], "r2": {x: X.best_r2(P.loc[pair], x) for x in rs}})
            except Exception as e:  # noqa: BLE001
                bad.append(f"{f.name}: {str(e)[:60]}")
        OUT[f"{pair}|{k}"] = {"files": len(fs), "not read": bad, "rows naming the gene": n, "rows with a variant": H}; m = [v for h in H for v in h["r2"].values() if v is not None]; print(k, pair, len(fs), "files,", n, "rows,", len(H), "with a variant, max r2", max(m) if m else None, bad[:3], flush=True)
    json.dump(OUT, open(S / "rows.json", "w"), indent=1); pd.DataFrame(src, columns=["paper", "pair", "url", "bytes"]).assign(date=date.today().isoformat()).to_csv(S / "SOURCES.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
