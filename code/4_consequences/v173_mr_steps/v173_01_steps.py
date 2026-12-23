"""v173_01 — do the further steps of drug-target studies repair the Mendelian-randomisation protocol of F74 and F77? Those stages nominated a gene from blood eQTLs (SMR and HEIDI) and asked for replication in GTEx. Published drug-target
studies also ask that the eQTL and the outcome colocalise, and test only the genes of the druggable genome (for example Storm et al. 2021, Nat Commun). Both steps are added here at the same protein assays, whose gene is known.
Design, fixed before any nomination of this stage was compared with the encoding gene:
  base        F77: P_SMR < 0.05/m (m = 15,693), P_HEIDI >= 0.01, protein-coding candidate; one gene per assay, the one with the smallest P_SMR.
  coloc       the nominated gene must also colocalise: coloc.abf (Giambartolomei 2014) of the eQTLGen eQTL and the protein association over the variants they share in the gene's cis window (variants without a finite standard error left out), default priors (1e-4, 1e-4, 1e-5), prior s.d.
              of the effect 0.15, both traits in s.d. units; PP.H4 >= 0.8. Sensitivity: the rule of Storm 2021 (PP.H3 + PP.H4 >= 0.8 and PP.H4 >= 0.75).
  druggable   only genes of the druggable genome (Finan 2017, 4,463 genes in DGIdb) are tested; threshold 0.05/m_d, m_d = druggable probes that a genome-wide run tests.
  all steps   druggable genes, coloc and replication in GTEx (same sign, P < 0.05 in at least one of 49 tissues).
  outcome     W = share of assays whose picked gene is not the encoding gene, against the nearest gene at the same assays; each encoding gene weight 1, gene-cluster bootstrap of v149 (paired).
  PRIMARY     'coloc' and 'all steps', each against the nearest gene: 'wrong more often than the nearest gene' if the interval of the difference is above 0, 'less often' if below 0, else 'not distinguishable'.
  SECONDARY   nominations that replicate but do not colocalise (added after the first run); 'druggable' alone; the nearest druggable gene as comparator; assays whose encoding gene is itself druggable (the only ones the restricted protocol can get right); each step against base on the assays both keep.
  Forecast (label-free counts, step 'counts'): half-width of W 6 to 9 points and of the difference 8 to 12, so a remaining error of a third is measured well and a difference of 10 points is borderline. Run because the text says these
  steps were not tested.
Steps: prep (m_d; SMR query) | coloc | counts | analysis. Writes results/v173_mr_steps/{prep.json,coloc.parquet,counts.json,analysis.json}.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v173_mr_steps/ (F99).
  Inputs: results/v149_mr_protocol/{assays,cand,signals,smr_eqtlgen,smr_gtex}.parquet; Data/smr_mr_protocol (eQTLGen BESD, SMR 1.4.3), outcome files of v149_00 (data_cache/v149_mr_protocol/ma), Data/druggable_genome_dgidb, Data/ot_25_12/target.
  Run: .venv/bin/python -P code/4_consequences/v173_mr_steps/v173_01_steps.py prep coloc counts analysis (memory cap 5 GB; about 2 minutes).
End of reproduction notes.
"""
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.csv as pv
import pyarrow.dataset as ds

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v149_mr_protocol"))
from v149_02_counts import REPO, RULES, Boot, ci, load, nominate, replicated  # noqa: E402

OUT = REPO / "results/v173_mr_steps"; C49 = REPO / "data_cache/v149_mr_protocol"; CC = REPO / "data_cache/v173_mr_followup"; SMR = C49 / "smr_bin/smr-1.4.3-linux-x86_64/smr"; BESD = C49 / "eqtlgen/cis-eQTLs-full_eQTLGen_AF_incl_nr_formatted_20191212.new.txt_besd-dense"
WINDOW, BASE = "Bonferroni over the probes tested for the assay", next(iter(RULES)); P1 = P2 = 1e-4; P12 = 1e-5; SD = 0.15


def druggable():
    d = pd.read_csv(REPO / "Data/druggable_genome_dgidb/dgidb_genes_HingoraniCasas_2017-05-31.tsv", sep="\t", dtype=str); t = ds.dataset(sorted(glob.glob(str(REPO / "Data/ot_25_12/target/*.parquet")))).to_table(columns=["id", "approvedSymbol"]).to_pandas().drop_duplicates("approvedSymbol").set_index("approvedSymbol").id
    x = d.gene_name.map(t).fillna(d.gene_claim_name.map(t)); return set(x.dropna()), len(d)


def query(probes, p, out):
    CC.mkdir(parents=True, exist_ok=True); f = CC / f"{out}.probes"; f.write_text("\n".join(sorted(probes)) + "\n"); r = subprocess.run([str(SMR), "--beqtl-summary", str(BESD), "--extract-probe", str(f), "--query", str(p), "--out", str(CC / out)], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-1500:] + r.stderr[-1500:])
    return pv.read_csv(CC / f"{out}.txt", parse_options=pv.ParseOptions(delimiter="\t"), convert_options=pv.ConvertOptions(include_columns=["SNP", "Probe", "b", "SE"])).to_pandas()


def prep():
    D, n = druggable(); E = pd.read_csv(str(BESD) + ".epi", sep=r"\s+", header=None, usecols=[1], names=["probe"], dtype=str) if False else pd.read_csv(str(BESD) + ".epi", sep=r"\s+", header=None, dtype=str)[1]; pr = sorted({p for p in E if p.split(".")[0] in D}); q = query(pr, "5e-8", "druggable_top"); ref = set()
    for c in range(1, 23):
        ref |= set(pd.read_csv(C49 / f"ld/1000G_EUR_Phase3_plink/1000G.EUR.QC.{c}.bim", sep="\t", header=None, usecols=[1])[1])
    o = {"druggable genes in DGIdb": n, "mapped to an Ensembl gene": len(D), "with an eQTLGen probe": len(pr), "m_d, with a cis SNP at P < 5e-8 in the LD reference": int(q[q.SNP.isin(ref)].Probe.nunique())}; OUT.mkdir(exist_ok=True); json.dump(o, open(OUT / "prep.json", "w"), indent=1); print(json.dumps(o, indent=1))


def abf(b, se):
    v = se ** 2; r = SD ** 2 / (SD ** 2 + v); return 0.5 * (np.log(1 - r) + r * (b / se) ** 2)


def lse(x):
    m = x.max(); return m + np.log(np.exp(x - m).sum())


def posteriors(l1, l2):
    """coloc.abf combine step: PP.H0 to PP.H4 from the log approximate Bayes factors of two traits over the same variants."""
    s1, s2, s12 = lse(l1), lse(l2), lse(l1 + l2); d = s1 + s2 - s12; h3 = -np.inf if d <= 0 else np.log(P1) + np.log(P2) + s1 + s2 + np.log1p(-np.exp(-d)); h = np.array([0, np.log(P1) + s1, np.log(P2) + s2, h3, np.log(P12) + s12]); return np.exp(h - lse(h))


def pairs():
    A, K, T, G, m = load(); D, _ = druggable(); md = json.load(open(OUT / "prep.json"))["m_d, with a cis SNP at P < 5e-8 in the LD reference"]; T["drug"] = T.probe.isin(D); N = nominate(T, m, WINDOW); N = N[(N.p_SMR < 0.05 / m) | (N.drug & (N.p_SMR < 0.05 / md))].reset_index(drop=True); N["base"] = N.p_SMR < 0.05 / m; N["rep"] = replicated(N, G); return A, K, N, D, m, md


def coloc():
    A, K, N, D, m, md = pairs(); E = query(set(N.probeID), 1, "nominated"); E = {k: v for k, v in E.groupby("Probe")}; o = []
    for (st, a), g in N.groupby(["study", "assay"]):
        y = pd.read_csv(C49 / "ma" / st / f"{a}.ma", sep=" ", usecols=["SNP", "b", "se"]).drop_duplicates("SNP").set_index("SNP"); y = y[(y.se > 0) & np.isfinite(y.se) & y.b.notna()]
        for p in g.probeID:
            x = E[p]; x = x[(x.SE > 0) & np.isfinite(x.SE) & x.SNP.isin(y.index)].drop_duplicates("SNP"); z = y.loc[x.SNP]; h = posteriors(abf(x.b.to_numpy(float), x.SE.to_numpy(float)), abf(z.b.to_numpy(float), z.se.to_numpy(float))) if len(x) else np.full(5, np.nan); o.append((st, a, p, len(x), *h))
    o = pd.DataFrame(o, columns=["study", "assay", "probeID", "variants", "H0", "H1", "H2", "H3", "H4"]); o.to_parquet(OUT / "coloc.parquet", index=False); print(o.describe().round(3).to_string()); print("PP.H4 >= 0.8:", int((o.H4 >= .8).sum()), "of", len(o))


def data():
    A, K, N, D, m, md = pairs(); N = N.merge(pd.read_parquet(OUT / "coloc.parquet"), on=["study", "assay", "probeID"], validate="one_to_one"); ai = A.set_index(["study", "assay"]); k = K.assign(drug=K.gene.isin(D)); s = pd.read_parquet(REPO / "results/v149_mr_protocol/signals.parquet"); ix = ai.index_signal
    N["coloc"] = N.H4 >= .8; N["storm"] = (N.H3 + N.H4 >= .8) & (N.H4 >= .75); kd = k[k.drug & k.studyLocusId.isin(set(ix))].sort_values(["studyLocusId", "rank"]).drop_duplicates("studyLocusId").set_index("studyLocusId").gene
    R = {"base (F77)": N.base, "coloc": N.base & N.coloc, "coloc, rule of Storm 2021": N.base & N.storm, "druggable": N.drug, "druggable and coloc": N.drug & N.coloc, "replicated": N.base & N.rep, "replicated, not colocalising": N.base & N.rep & ~N.coloc, "coloc and replicated": N.base & N.coloc & N.rep, "all steps": N.drug & N.coloc & N.rep}
    P = {}
    for nm, q in R.items():
        x = N[q].sort_values(["study", "assay", "p_SMR", "probe"]).groupby(["study", "assay"], as_index=False).first()[["study", "assay", "probe"]].rename(columns={"probe": "pick"})
        for c, col in (("egene", "gene"), ("cluster", "cluster"), ("near", "nearest_index"), ("sig", "index_signal")):
            x[c] = [ai[col][(i, j)] for i, j in zip(x.study, x.assay)]
        x["near_drug"] = x.sig.map(kd); x["enc_drug"] = x.egene.isin(D); P[nm] = x
    return A, N, R, P, D


def counts():
    A, N, R, P, D = data(); B = Boot(A.cluster.unique()); g = np.random.default_rng(173); o = {"steps": json.load(open(OUT / "prep.json"))}
    for nm, x in P.items():
        y, z = g.random(len(x)) < .4, g.random(len(x)) < .3; a, b = B.share(x.egene, x.cluster, y), B.share(x.egene, x.cluster, z); f = lambda v: round((ci(v)["ci95"][1] - ci(v)["ci95"][0]) / 2, 1)  # noqa: E731
        o[nm] = {"nominations": int(R[nm].sum()), "assays": len(x), "encoding genes": int(x.egene.nunique()), "assays whose encoding gene is druggable": int(x.enc_drug.sum()), "half-width of W at random status": f(a), "half-width of the difference at random status": f(a - b)}
    json.dump(o, open(OUT / "counts.json", "w"), indent=1); print(json.dumps(o, indent=1))


def word(c):
    return "wrong more often than the nearest gene" if c[0] > 0 else "wrong less often than the nearest gene" if c[1] < 0 else "not distinguishable from the nearest gene"


def compare(B, x, near="near"):
    x = x[x[near].notna()]; a, b = B.share(x.egene, x.cluster, x.pick != x.egene), B.share(x.egene, x.cluster, x[near] != x.egene); o = {"assays": len(x), "encoding genes": int(x.egene.nunique()), "W pick": ci(a), "W nearest": ci(b), "difference": ci(a - b)}; o["word"] = word(o["difference"]["ci95"]); d = x[x.pick != x[near]]
    o["picks differ"] = {"assays": len(d), "nearest right": int((d[near] == d.egene).sum()), "protocol right": int((d.pick == d.egene).sum())}; return o


def analysis():
    A, N, R, P, D = data(); B = Boot(A.cluster.unique()); O = {}; f = lambda q: f"{q['est']:.1f} [{q['ci95'][0]:.1f}, {q['ci95'][1]:.1f}]"  # noqa: E731
    for nm, x in P.items():
        o = {"all assays with a nomination": compare(B, x)}
        if "drugg" in nm or nm == "all steps":
            o["against the nearest druggable gene"] = compare(B, x, "near_drug")
        o["encoding gene is druggable"] = compare(B, x[x.enc_drug]); w = N[R[nm]]; eg = A.set_index(["study", "assay"]); e = [eg.gene[(i, j)] for i, j in zip(w.study, w.assay)]; c = [eg.cluster[(i, j)] for i, j in zip(w.study, w.assay)]; o["share of nominations that are not the encoding gene"] = ci(B.share(e, c, w.probe.to_numpy() != np.array(e))) | {"nominations": len(w)}
        if nm != "base (F77)":
            b = P["base (F77)"].merge(x[["study", "assay", "pick"]], on=["study", "assay"], suffixes=("_b", "")); o["against base at the assays both keep"] = {"assays": len(b), "difference in W": ci(B.share(b.egene, b.cluster, b.pick != b.egene) - B.share(b.egene, b.cluster, b.pick_b != b.egene))}; l = P["base (F77)"].merge(x[["study", "assay"]], on=["study", "assay"], how="left", indicator=True); l = l[l._merge == "left_only"]
            if len(l) > 10:
                o["base at the assays this step drops"] = compare(B, l)
        O[nm] = o; a = o["all assays with a nomination"]; print(f"{nm:28s} {a['assays']:4d} assays {a['encoding genes']:4d} genes | pick {f(a['W pick'])} | nearest {f(a['W nearest'])} | diff {f(a['difference'])} | {a['word']} | {a['picks differ']}")
        d = o["encoding gene is druggable"]; print(f"{'   encoding gene druggable':28s} {d['assays']:4d} assays | pick {f(d['W pick'])} | nearest {f(d['W nearest'])} | diff {f(d['difference'])}", *([("| nearest druggable", f(o["against the nearest druggable gene"]["W nearest"]), "diff", f(o["against the nearest druggable gene"]["difference"]))] if "against the nearest druggable gene" in o else []))
    s = json.load(open(REPO / "results/v149_mr_protocol/one_pick.json"))["ALL NOMINATED ASSAYS"]["difference pick - nearest"]["est"]; O["gate: base equals F77"] = abs(s - O["base (F77)"]["all assays with a nomination"]["difference"]["est"]) < 1e-9; print("gate", O["gate: base equals F77"]); json.dump(O, open(OUT / "analysis.json", "w"), indent=1); print("finished")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"prep": prep, "coloc": coloc, "counts": counts, "analysis": analysis}[s]()
