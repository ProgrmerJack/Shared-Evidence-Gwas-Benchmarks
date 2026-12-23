"""Test of measure_gain.py: on the example files it must return the published numbers of cS2G (Supplementary Data and analysis.json of v171, v172), and it must refuse files that do not fit the panel.
Run: .venv/bin/python -P code/panel/test_measure_gain.py   (exit 1 on a failure)"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

H = Path(__file__).resolve().parent; P = H.parents[1] / "results/v174_label_panel"; R = H.parents[1] / "results"; T = Path(tempfile.mkdtemp())


def run(*a):
    return subprocess.run([sys.executable, str(H / "measure_gain.py"), "--draws", "2000", *map(str, a)], capture_output=True, text=True)


def main():
    g = json.load(open(R / "v172_cs2g_all_loci/analysis.json"))["top-1 accuracy"]; l = json.load(open(R / "v171_agreement/labels.json"))["all"]; X = P / "examples"; bad = 0
    for nm, args, want in (("GWAS loci", ("--panel", P / "gwas_loci.tsv", "--with", X / "cs2g_gwas_with_gtex.tsv", "--without", X / "cs2g_gwas_without_gtex.tsv", "--label", "gtex_call"), (g["all"]["loci"], g["all"]["A"]["est"], g["all"]["B"]["est"], g["all"]["O"]["est"], g["every called gene credited equally"]["O"]["est"])),
                           ("protein signals", ("--panel", P / "protein_signals.tsv", "--with", X / "cs2g_protein_with_gtex.tsv", "--without", X / "cs2g_protein_without_gtex.tsv"), (l["signals"], l["gain by the label from the call"]["est"], l["gain by the encoding gene"]["est"], l["overstatement"]["est"], l["overstatement"]["est"]))):
        r = run(*args, "--out", T / "o.json"); o = json.load(open(T / "o.json")); got = (o["loci"], *[o[k]["points"] for k in ("reported gain", "independent gain", "overstatement", "overstatement, all called genes share the credit")]); ok = r.returncode == 0 and got[0] == want[0] and all(abs(a - b) <= 0.006 for a, b in zip(got[1:], want[1:])); bad += not ok; print("PASS" if ok else "FAIL", nm, got, [round(w, 2) for w in want])
    (T / "x.tsv").write_text("locus_id\tgene\nnot_a_locus\tENSG00000000001\n"); r = run("--panel", P / "gwas_loci.tsv", "--with", T / "x.tsv", "--without", T / "x.tsv"); ok = r.returncode != 0 and "no locus_id of the panel" in r.stderr; bad += not ok; print("PASS" if ok else "FAIL", "refuses a file whose loci are not in the panel")
    r = run("--panel", P / "gwas_loci.tsv", "--with", X / "cs2g_protein_with_gtex.tsv", "--without", X / "cs2g_protein_without_gtex.tsv"); ok = r.returncode != 0; bad += not ok; print("PASS" if ok else "FAIL", "refuses a file for the other panel"); sys.exit(bool(bad))


if __name__ == "__main__":
    main()
