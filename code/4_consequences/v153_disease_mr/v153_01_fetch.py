"""v153_01 — fetches the outcome GWAS rows around the labelled loci from GWAS Catalog harmonised summary statistics (no login; https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/).
Only the rows within +-2.5 Mb (GRCh38) of each lead of the study are kept (the disk holds about 46 GB free, less than the whole files):
  tbi  = the file is bgzipped and indexed: the .tbi is downloaded (its sha256 is recorded; the index itself is not kept); the byte ranges of the regions are read with HTTP Range
         requests (own tabix reader below, checked against a whole-file read by --selfcheck).
  full = no index: the whole file is streamed (resumed with Range after a dropped connection, FAILURES 2026-12-18), its md5 compared with the md5 the Catalog publishes
         (md5sum.txt, else the meta.yaml), its sha256 recorded, and the rows in the regions kept.
Studies of study_plan.parquet (v153_00): those with a coincidence-filtered primary label first, then other primary studies, then the rest; bytes transferred are counted and no whole file is started that would take the total past 60 GB.
Writes Data/smr_disease_outcomes/regions/<studyId>.tsv.gz (header and the raw lines, unchanged), .../records/<studyId>.json (URL, route, sizes, checksums, regions, rows, bytes),
results/v153_disease_mr/fetch_runs.json. A study with a record is skipped on a rerun. --studies FILE limits the run to the listed studies; --full-only-clean-primary streams whole files only for studies with a coincidence-filtered
primary label (the other whole files were skipped: about 40 GB at the 1.2 to 2.2 MB/s this network gave, 6 to 9 hours, for secondary rows only). Run with python -I.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v153_disease_mr/.
  Inputs: results/v153_disease_mr/{study_plan,loci}.parquet. Network: GWAS Catalog FTP over https.
  Run: code/4_consequences/v153_disease_mr/run_build.sh fetch (detached user service, memory cap 5 GB).
End of reproduction notes.
"""
import gzip
import hashlib
import io
import json
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]; OUT = REPO / "results/v153_disease_mr"; DS = REPO / "Data/smr_disease_outcomes"; FTP = "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/"
WIN = 2_500_000; BUDGET = 60e9; UA = {"User-Agent": "research-script"}


def http(url, rng=None, tries=12):
    """GET (optionally a byte range a-b inclusive); returns bytes; checks the length of a ranged answer."""
    for k in range(tries):
        try:
            h = dict(UA, **({"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})); r = urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120); b = r.read()
            if rng and (r.status != 206 or len(b) != rng[1] - rng[0] + 1):
                raise IOError(f"range answer {r.status} {len(b)}")
            return b
        except Exception as e:  # noqa: BLE001
            if getattr(e, "code", None) == 404:
                return None
            time.sleep(min(60, 3 * (k + 1)))
    raise RuntimeError(f"failed: {url} {rng}")


def size_of(url, tries=12):
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA), timeout=60); return int(r.headers["Content-Length"]), r.headers.get("Last-Modified")
        except Exception:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(min(60, 3 * (k + 1)))


def bgzf_blocks(b):
    """Decompress consecutive gzip members of b; stops before an incomplete member. Returns (data, list of (compressed offset, uncompressed offset))."""
    out, marks, i = io.BytesIO(), [], 0
    while i + 18 <= len(b):
        if b[i:i + 4] != b"\x1f\x8b\x08\x04":
            raise IOError("not a BGZF block")
        bsize = struct.unpack("<H", b[i + 16:i + 18])[0] + 1
        if i + bsize > len(b):
            break
        marks.append((i, out.tell())); out.write(zlib.decompress(b[i:i + bsize], 16 + zlib.MAX_WBITS)); i += bsize
    return out.getvalue(), marks


def read_tbi(raw):
    d = gzip.decompress(raw); assert d[:4] == b"TBI\x01"; n_ref, fmt, cs, cb, ce, meta, skip, l_nm = struct.unpack("<8i", d[4:36]); names = d[36:36 + l_nm].split(b"\0")[:n_ref]; p = 36 + l_nm; idx = {}
    for nm in names:
        (n_bin,) = struct.unpack("<i", d[p:p + 4]); p += 4; bins = {}
        for _ in range(n_bin):
            b, n_chunk = struct.unpack("<Ii", d[p:p + 8]); p += 8; ch = struct.unpack(f"<{2 * n_chunk}Q", d[p:p + 16 * n_chunk]); p += 16 * n_chunk; bins[b] = list(zip(ch[::2], ch[1::2]))
        (n_intv,) = struct.unpack("<i", d[p:p + 4]); p += 4; lin = struct.unpack(f"<{n_intv}Q", d[p:p + 8 * n_intv]); p += 8 * n_intv; idx[nm.decode()] = (bins, lin)
    return {"col_seq": cs, "col_beg": cb, "skip": skip, "meta": meta}, idx


def reg2bins(beg, end):
    end -= 1; out = [0]
    for sh, off in ((26, 1), (23, 9), (20, 73), (17, 585), (14, 4681)):
        out += list(range(off + (beg >> sh), off + (end >> sh) + 1))
    return out


def tbi_span(idx, chrom, beg, end):
    """Virtual offsets (min, max) of the chunks that may hold records of [beg, end) (0-based), or None."""
    if chrom not in idx:
        return None
    bins, lin = idx[chrom]; mo = lin[min(beg >> 14, len(lin) - 1)] if lin else 0; ch = [c for b in reg2bins(beg, end) for c in bins.get(b, []) if c[1] > mo]
    return (max(min(c[0] for c in ch), mo), max(c[1] for c in ch)) if ch else None


def regions_of(loci):
    """Merged windows per chromosome: lead +-WIN, 1-based inclusive."""
    out = []
    for c, g in loci.groupby("chromosome"):
        iv = sorted((max(1, p - WIN), p + WIN) for p in g.pos)
        m = [list(iv[0])]
        for a, b in iv[1:]:
            if a <= m[-1][1] + 1:
                m[-1][1] = max(m[-1][1], b)
            else:
                m.append([a, b])
        out += [(str(c), a, b) for a, b in m]
    return out


def cols(header):
    h = header.rstrip("\n").split("\t")
    if "hm_chrom" in h:
        return h.index("hm_chrom"), h.index("hm_pos")
    return h.index("chromosome"), h.index("base_pair_location")


def keep_line(fields, ci, pi, want):
    c = fields[ci]; p = fields[pi]
    if c not in want or not p.isdigit():
        return False
    p = int(p); return any(a <= p <= b for a, b in want[c])


def fetch_tbi(st, path, regs):
    url = FTP + path; size, lm = size_of(url); tb = http(url + ".tbi"); hdr, idx = read_tbi(tb); nbytes = len(tb)
    head, _ = bgzf_blocks(http(url, (0, min(size - 1, 2 ** 17)))); nbytes += min(size, 2 ** 17 + 1); header = head.split(b"\n", 1)[0].decode() + "\n"; ci, pi = cols(header)
    want = {}; [want.setdefault(c, []).append((a, b)) for c, a, b in regs]; lines = []; chrom_alias = {}
    for c in want:
        chrom_alias[c] = c if c in idx else ("chr" + c if "chr" + c in idx else c)
    for c, a, b in regs:
        sp = tbi_span(idx, chrom_alias[c], a - 1, b)
        if sp is None:
            continue
        c0, c1 = sp[0] >> 16, min(size - 1, (sp[1] >> 16) + 65536 + 1024); raw = http(url, (c0, c1)); nbytes += c1 - c0 + 1; data, marks = bgzf_blocks(raw)
        start = sp[0] & 0xFFFF; txt = data[start:].decode()
        for ln in txt.split("\n")[:-1]:
            f = ln.split("\t")
            if len(f) > max(ci, pi) and f[ci] == chrom_alias[c] and f[pi].isdigit() and a <= int(f[pi]) <= b:
                lines.append(ln)
    return header, lines, {"route": "tbi", "url": url, "size": size, "last_modified": lm, "tbi_sha256": hashlib.sha256(tb).hexdigest(), "tbi_size": len(tb), "bytes_transferred": nbytes, "chrom_names_in_index": sorted(idx)[:30]}


def fetch_full(st, path, regs):
    """Stream the whole file with resume; md5 and sha256 of the bytes; multi-member gzip (FAILURES 2026-12-12)."""
    url = FTP + path; size, lm = size_of(url); md5, sha = hashlib.md5(), hashlib.sha256(); off = 0; dec = zlib.decompressobj(16 + zlib.MAX_WBITS); buf = b""; header = None; lines = []; want = {}
    [want.setdefault(c, []).append((a, b)) for c, a, b in regs]; resumes = 0

    def feed(text_bytes):
        nonlocal buf, header, ci, pi
        buf += text_bytes; parts = buf.split(b"\n"); buf = parts.pop()
        for ln in parts:
            s = ln.decode()
            if header is None:
                header = s + "\n"; ci, pi = cols(header); continue
            f = s.split("\t")
            if len(f) > max(ci, pi) and keep_line(f, ci, pi, want):
                lines.append(s)
    ci = pi = None
    while off < size:
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=dict(UA, Range=f"bytes={off}-")), timeout=120)
            if r.status != 206 and off > 0:
                raise IOError("no range support")
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                md5.update(b); sha.update(b); off += len(b); data = b
                while data:
                    out = dec.decompress(data); feed(out)
                    if dec.eof:
                        data = dec.unused_data; dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    else:
                        data = b""
        except Exception:  # noqa: BLE001
            resumes += 1
            if resumes > 500:
                raise
            time.sleep(min(60, 2 * resumes))
    if buf:
        feed(b"\n")
    assert off == size, (off, size)
    exp = None; d = path.rsplit("/", 1)[0] + "/"; fn = path.rsplit("/", 1)[1]; t = http(FTP + d + "md5sum.txt")
    if t:
        for ln in t.decode().splitlines():
            x = ln.split()
            if len(x) >= 2 and x[-1].lstrip("*./") == fn:
                exp = x[0]
    if exp is None:
        y = http(FTP + path + "-meta.yaml")
        if y:
            for ln in y.decode().splitlines():
                if ln.strip().startswith("data_file_md5sum:"):
                    exp = ln.split(":", 1)[1].strip()
    return header, lines, {"route": "full", "url": url, "size": size, "last_modified": lm, "sha256": sha.hexdigest(), "md5": md5.hexdigest(), "md5_published": exp, "md5_match": (exp == md5.hexdigest()) if exp else None,
                           "bytes_transferred": off, "resumes": resumes}


def one(st, route, path, loci):
    rec = DS / "records" / f"{st}.json"
    if rec.exists():
        return json.load(open(rec))
    regs = regions_of(loci); t0 = time.time()
    try:
        header, lines, r = (fetch_tbi if route == "tbi" else fetch_full)(st, path, regs)
    except Exception as e:  # noqa: BLE001
        r = {"studyId": st, "route": route, "error": repr(e)[:500], "bytes_transferred": 0}; (DS / "records" / f"{st}.error.json").write_text(json.dumps(r, indent=1)); return r
    body = (header + "".join(x + "\n" for x in lines)).encode(); gz = gzip.compress(body, mtime=0); f = DS / "regions" / f"{st}.tsv.gz"; f.write_bytes(gz)
    r.update({"studyId": st, "path": path, "regions": [list(x) for x in regs], "rows_kept": len(lines), "extract": f"regions/{st}.tsv.gz", "extract_sha256": hashlib.sha256(gz).hexdigest(), "extract_size": len(gz),
              "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1)})
    tmp = rec.with_suffix(".part"); tmp.write_text(json.dumps(r, indent=1)); tmp.rename(rec); (DS / "records" / f"{st}.error.json").unlink(missing_ok=True); print(st, route, len(lines), r["bytes_transferred"], flush=True); return r


def selfcheck(st):
    """The tabix reader against a whole-file read of the same study: identical kept lines."""
    P = pd.read_parquet(OUT / "study_plan.parquet"); F = pd.read_parquet(OUT / "study_files.parquet").set_index("studyId"); L = pd.read_parquet(OUT / "loci.parquet")
    regs = regions_of(L[L.studyId == st]); path = F.path[st]; h1, l1, _ = fetch_tbi(st, path, regs); h2, l2, r2 = fetch_full(st, path, regs)
    o = {"studyId": st, "regions": len(regs), "lines_tbi": len(l1), "lines_full": len(l2), "identical": h1 == h2 and sorted(l1) == sorted(l2), "md5_match": r2["md5_match"], "bytes_full": r2["bytes_transferred"]}
    json.dump(o, open(OUT / "fetch_selfcheck.json", "w"), indent=1); print(o); sys.exit(0 if o["identical"] else 1)


def main():
    (DS / "regions").mkdir(parents=True, exist_ok=True); (DS / "records").mkdir(parents=True, exist_ok=True)
    P = pd.read_parquet(OUT / "study_plan.parquet"); P = P[P.fetch]
    if "--studies" in sys.argv:  # a subset (the pilot of v153_00_pilot)
        P = P[P.studyId.isin(set(open(sys.argv[sys.argv.index("--studies") + 1]).read().split()))]
    F = pd.read_parquet(OUT / "study_files.parquet").set_index("studyId"); L = pd.read_parquet(OUT / "loci.parquet")
    clean = set(L.studyId[L.label_primary.notna()])  # studies with a coincidence-filtered primary label first, then other primary studies, then the rest; range reads first in each group
    P = P.assign(clean=P.studyId.isin(clean), prim=P.n_primary > 0).sort_values(["clean", "prim", "route", "n_primary", "n_burden", "size"], ascending=[False, False, False, False, False, True])
    done = {p.stem: json.load(open(p)) for p in (DS / "records").glob("*.json") if not p.name.endswith(".error.json")}; used = sum(r["bytes_transferred"] for r in done.values()); t0 = time.time(); res = list(done.values())
    todo = [r for r in P.itertuples() if r.studyId not in done]
    with ThreadPoolExecutor(3) as ex:
        futs = []
        for r in todo:
            if r.route == "full" and "--full-only-clean-primary" in sys.argv and r.studyId not in clean:
                continue
            if r.route == "full":
                if used + r.size > BUDGET:
                    continue
                used += r.size
            futs.append(ex.submit(one, r.studyId, r.route, F.path[r.studyId], L[L.studyId == r.studyId]))
        res += [f.result() for f in futs]
    ok = [r for r in res if "error" not in r]; c = {"studies_planned": len(P), "studies_fetched": len(ok), "studies_failed": len(res) - len(ok), "failed": {r["studyId"]: r["error"] for r in res if "error" in r},
                                                   "bytes_transferred": int(sum(r["bytes_transferred"] for r in ok)), "by_route": pd.Series([r["route"] for r in ok]).value_counts().to_dict(),
                                                   "full_md5_mismatch": [r["studyId"] for r in ok if r.get("md5_match") is False], "full_md5_unpublished": [r["studyId"] for r in ok if r["route"] == "full" and r.get("md5_published") is None],
                                                   "rows_kept": int(sum(r["rows_kept"] for r in ok)), "runtime_s_this_run": round(time.time() - t0)}
    json.dump(c, open(OUT / "fetch_runs.json", "w"), indent=1); print(json.dumps(c, indent=1))


if __name__ == "__main__":
    selfcheck(sys.argv[2]) if sys.argv[1:2] == ["--selfcheck"] else main()
