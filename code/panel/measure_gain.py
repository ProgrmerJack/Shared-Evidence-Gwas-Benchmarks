#!/usr/bin/env python3
"""measure_gain.py: measures what one kind of QTL evidence adds to a gene-prioritisation method, twice, at the same loci.

  reported gain     top-1 accuracy with the evidence minus without it, judged by labels built from colocalisation calls
  independent gain  the same, judged by labels that no QTL supplied (GWAS loci) or by the gene that encodes the protein (protein signals)
  overstatement     reported gain minus independent gain

Input: two tab-separated files with the gene (Ensembl identifier) that your method ranks first at each locus, run with and without the evidence:
    locus_id <tab> gene            (column signal_id instead of locus_id for the protein signals)
A column named 'fit' may number repeated fits of the method; they are averaged and resampled. Loci absent from a file count as silent: the nearest gene answers there (--silent nearest, the default) or they earn no credit (--silent zero).

    python measure_gain.py --panel gwas_loci.tsv       --with with.tsv --without without.tsv                       all QTL features against the strongest call of any QTL type
    python measure_gain.py --panel gwas_loci.tsv       --with with.tsv --without without.tsv --label gtex_call     GTEx eQTL evidence against GTEx calls
    python measure_gain.py --panel protein_signals.tsv --with with.tsv --without without.tsv --label gtex_call     (or other_cohorts_call)

Every labelled gene counts once, however many loci it labels. Intervals: 95% percentile intervals over 10,000 draws of independent regions (column block). Needs Python 3.9 or later, numpy and pandas.
The example files in examples/ are cS2G with and without its GTEx strategy."""
import argparse
import json

import numpy as np
import pandas as pd


def read_picks(path, key):
    d = pd.read_csv(path, sep="\t", dtype=str)
    d["fit"] = d["fit"] if "fit" in d else "1"
    return {f: x.drop_duplicates(key).set_index(key).gene for f, x in d.groupby("fit")}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--panel", required=True); a.add_argument("--with", dest="w", required=True); a.add_argument("--without", dest="wo", required=True)
    a.add_argument("--label", default=None, help="qtl_call (default for GWAS loci), gtex_call (default for protein signals) or other_cohorts_call")
    a.add_argument("--silent", choices=("nearest", "zero"), default="nearest"); a.add_argument("--draws", type=int, default=10000); a.add_argument("--seed", type=int, default=1); a.add_argument("--out")
    o = a.parse_args()
    P = pd.read_csv(o.panel, sep="\t", dtype=str, keep_default_na=False)
    gwas = "locus_id" in P; key = "locus_id" if gwas else "signal_id"; truth = P["qtl_free_gene" if gwas else "encoding_gene"]
    name = o.label or ("qtl_call" if gwas else "gtex_call"); label = P[name + "_gene"]; every = P[{"qtl_call": "all_called_genes", "gtex_call": "all_gtex_genes"}[name]] if gwas else label
    k = (label != "").to_numpy(); P, truth, label, every = P[k].reset_index(drop=True), truth[k].to_numpy(str), label[k].to_numpy(str), [set(x.split(";")) for x in every[k]]

    W, WO = read_picks(o.w, key), read_picks(o.wo, key)
    if set(W) != set(WO):
        raise SystemExit("the two files must hold the same fits")
    if not P[key].isin(set().union(*[set(x.index) for x in W.values()])).any():
        raise SystemExit(f"no {key} of the panel is in the file given with --with")

    def picked(x):
        g = x.reindex(P[key]).to_numpy(object)
        return np.array([v if isinstance(v, str) else (n if o.silent == "nearest" else "") for v, n in zip(g, P.nearest_gene)])

    gain = {"reported gain": [], "independent gain": [], "reported gain, all called genes share the credit": []}
    for f in sorted(W):
        p1, p0 = picked(W[f]), picked(WO[f])
        gain["reported gain"].append((p1 == label) * 1.0 - (p0 == label)); gain["independent gain"].append((p1 == truth) * 1.0 - (p0 == truth))
        gain["reported gain, all called genes share the credit"].append(np.array([((x in e) - (y in e)) / len(e) for x, y, e in zip(p1, p0, every)]))
    gain = {n: np.array(v) for n, v in gain.items()}
    gain["overstatement"] = gain["reported gain"] - gain["independent gain"]; gain["overstatement, all called genes share the credit"] = gain["reported gain, all called genes share the credit"] - gain["independent gain"]

    group = truth if gwas else (P.protein_set + truth).to_numpy(str)
    w = 1 / pd.Series(group).map(pd.Series(group).value_counts()).to_numpy(float); u, b = np.unique(P.block, return_inverse=True); r = np.random.default_rng(o.seed)
    draws = r.multinomial(len(u), np.ones(len(u)) / len(u), o.draws).astype(np.float32); den = draws @ np.bincount(b, w); nf = len(W); fits = r.integers(nf, size=(o.draws, nf))
    R = {"loci": len(P), "genes": int(pd.Series(group).nunique()), "independent regions": len(u), "fits": nf, "loci where the evidence changes the pick, %": round(100 * float(np.mean([(picked(W[f]) != picked(WO[f])).mean() for f in W])), 1)}
    for n, v in gain.items():
        t = np.stack([draws @ np.bincount(b, w * x, len(u)) for x in v], 1); d = 100 * np.take_along_axis(t, fits, 1).mean(1) / den
        R[n] = {"points": round(100 * float((v * w).sum() / (nf * w.sum())), 2), "95% interval": [round(float(q), 2) for q in np.percentile(d, [2.5, 97.5])]}
    print(json.dumps(R, indent=1))
    if o.out:
        json.dump(R, open(o.out, "w"), indent=1)


if __name__ == "__main__":
    main()
