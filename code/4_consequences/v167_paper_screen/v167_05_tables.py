"""v167_05 — join the readings with linkage and evidence; tables and counts. No network.
readings.tsv holds the reading judgements (typed; rules in protocol.json). Its columns 'relation' (direct, near, none: how the independent evidence for the encoding gene relates to the paper's trait), 'encoding_disease' (names of the
evidence diseases), 'encoding_other' (evidence outside those sources) and 'called_evidence' (independent evidence found for the called gene, with its source) are filled for the same-signal papers that put the called gene forward. Everything else is computed here:
r2 of the paper's variant with the protein leads, signal class, tier (A: direct and no evidence for the called gene; B: direct with such evidence, or near; C: none), evidence records, counts, shares with intervals.
names = encoding_b: the paper names ADH1B at the variant that leads both the ADH1C and the ADH1B protein signal; counted as encoding and reported. Shares of the denominator: papers found by the variant search (S3, no gene in the query); 95% intervals by resampling pairs (2,000 draws, seed 167).
Writes results/v167_paper_screen/{papers.tsv,cases.tsv,denominator.tsv,analysis.json,SUMMARY.md}. Run with python -P.

Reproduction (see reproduce/manifest.yaml):
  Result: results/v167_paper_screen/.
  Inputs: results/v158_error_map/{error_map,gwas_overlap}.tsv; results/v167_paper_screen/{pairs,queries,level1,readings}.tsv; Data/ot_26_12_evidence; Data/ot_25_06/evidence/sourceId=chembl; Data/ot_25_12; 1000 Genomes EUR
  (data_cache/v149_mr_protocol/ld); Data/case_texts_screen (texts, for the check of the quotations).
  Run: .venv/bin/python -P code/4_consequences/v167_paper_screen/v167_05_tables.py (memory below 4 GB).
End of reproduction notes.
"""
import html
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
import v167_lib as X  # noqa: E402
from v167_03_level1 import parse  # noqa: E402

DEN = ["called", "encoding", "both", "other"]; LAB = ["label_called", "label_encoding", "label_both"]


def quotes(R, title):
    """Every quotation must stand word for word in the stored text."""
    AB = json.load(open(X.TXT / "abstracts.json")); nz = lambda s: re.sub(r"\s+", " ", s); bad = []
    for r in R[R.quote != ""].itertuples():
        t = " ".join(x for _, _, x in parse(r.paper)) if (X.TXT / "xml" / f"{r.paper}.xml.gz").exists() else re.sub(r"</?[A-Za-z][^>]*>", "", html.unescape(AB.get(r.paper, ""))) + " " + title[(r.pair, r.paper)]
        if nz(r.quote) not in nz(t) or len(r.quote.split()) > 30:
            bad.append((r.paper, r.quote))
    return bad


def share(d, rng):
    """Shares of DEN among papers, each with a 95% interval over pairs."""
    P = sorted(d.pair.unique()); C = np.array([[((d.pair == p) & (d.names == k)).sum() for k in DEN] for p in P]); i = rng.integers(0, len(P), (2000, len(P))); B = C[i].sum(1); B = 100 * B / B.sum(1, keepdims=True); T = C.sum(0)
    return {k: {"papers": int(T[j]), "share %": round(100 * T[j] / T.sum(), 1), "95% interval": [round(float(x), 1) for x in np.percentile(B[:, j], [2.5, 97.5])]} for j, k in enumerate(DEN)} | {"papers": int(T.sum()), "pairs": len(P)}


def main():
    P = pd.read_csv(X.OUT / "pairs.tsv", sep="\t").set_index("pair"); Q = pd.read_csv(X.OUT / "queries.tsv", sep="\t"); D = pd.read_csv(X.OUT / "level1.tsv", sep="\t", keep_default_na=False); R = pd.read_csv(X.OUT / "readings.tsv", sep="\t", keep_default_na=False)
    chk = X.pairs().set_index("pair"); assert list(chk.index) == list(P.index) and (chk["GWAS sets"] == P["GWAS sets"]).all(), "pairs.tsv does not regenerate"
    M = set(R.pair[R.part == "main"] + "|" + R.paper[R.part == "main"]); L = D[D["reading list"] != ""]; assert M == set(L.pair + "|" + L.paper) and len(M) == (R.part == "main").sum(), "readings and reading list differ"
    D = D.rename(columns={"reading list": "list"}); R = R.merge(D[["pair", "rank", "paper", "pmid", "year", "journal", "title", "found by", "level", "list", "called gene mentions", "encoding gene mentions"]], on=["pair", "paper"], how="left"); assert R.title.notna().all()
    bad = quotes(R, {(a, b): t for a, b, t in zip(R.pair, R.paper, R.title)}); assert not bad, bad
    R["text read"] = R.level.map({"full text": "passages of the full text", "abstract": "title and abstract"}); R["max r2 with a protein lead"] = [X.best_r2(P.loc[p], v) if v else None for p, v in zip(R.pair, R.variant)]
    q = R["max r2 with a protein lead"]; R["signal"] = np.select([R.variant == "", q.isna(), q >= .8, q >= .2], ["no variant in the text read", "variant not in the reference", "same", "partial"], "other"); y = R.put_forward == "yes"; same = y & (R.signal == "same")
    assert ((R.relation != "") == same).all(), R[(R.relation != "") != same][["pair", "paper", "signal"]]
    R["tier"] = np.where(~same, "", np.select([R.relation == "none", (R.relation == "direct") & (R.called_evidence == "")], ["C", "A"], "B")); E = X.L.evidence(set(P["encoding id"])); G = X.drugs(set(P["encoding id"])); name = X.ontology()[1]; rec = []
    for r in R.itertuples():
        o = []
        for d in [x for x in r.encoding_disease.split("; ") if x]:
            e = E[(E.targetId == P.loc[r.pair, "encoding id"]) & (E.diseaseId.map(name) == d)].sort_values(["score", "id"], ascending=[False, True]).drop_duplicates("datasourceId"); g = G[(G.targetId == P.loc[r.pair, "encoding id"]) & (G.diseaseId.map(name) == d)].sort_values("id").head(1); assert len(e) + len(g), (r.pair, d)
            o += [f"{d} [{a}, Open Targets 26.12 {i}]" for a, i in zip(e.datasourceId, e.id)] + [f"{d} [approved drug {a}, Open Targets 25.06 {i}]" for a, i in zip(g.drugId, g.id)]
        rec.append("; ".join(o + [x for x in [r.encoding_other] if x]))
    R["encoding gene evidence (record)"] = rec; R["trait-matched pair"] = R.pair.map(P.trait_matched); cols = ["part", "pair", "rank", "trait-matched pair", "paper", "pmid", "year", "journal", "title", "found by", "list", "text read", "put_forward", "strength", "trait", "evidence", "other_evidence", "variant", "variant_from", "max r2 with a protein lead", "signal", "encoding_mention", "names", "tier", "quote", "note"]
    R[cols].to_csv(X.OUT / "papers.tsv", sep="\t", index=False); K = R[same].sort_values(["tier", "part", "rank", "paper"], ascending=[True, False, True, True]); K[["tier", "part", "pair", "paper", "pmid", "year", "journal", "title", "trait", "evidence", "strength", "variant", "max r2 with a protein lead", "encoding_mention", "relation", "encoding gene evidence (record)", "called_evidence", "other_evidence", "quote", "second_reading", "note", "text read"]].to_csv(X.OUT / "cases.tsv", sep="\t", index=False)
    m = R[R.part == "main"]; S = m[(m.list == "S3") & (m.signal == "same")]; b = S.names == "encoding_b"; S = S.assign(names=S.names.where(~b, "encoding")); N = S[S.names.isin(DEN)]; T = S.groupby(["pair", "names"]).size().unstack(fill_value=0).reindex(columns=DEN + LAB + ["protein", "none"], fill_value=0); T = T.loc[[p for p in P.index if p in T.index]]; T.to_csv(X.OUT / "denominator.tsv", sep="\t"); rng = np.random.default_rng(167); my = m[m.put_forward == "yes"]; a2 = my[my.signal == "same"]; on = lambda d: int((~d.encoding_mention.isin(["preferred", "alternative"])).sum())
    J = {"pairs": {"error-map pairs": int(X.emap()[0].groupby(["called gene", "encoding gene"]).ngroups), "eligible": len(P), "tier lead": int((P.tier == "lead").sum()), "tier weaker": int((P.tier == "weaker").sum()), "trait-matched": int(P.trait_matched.sum()), "searched": int(Q.pair.nunique()), "with a paper read": int(m.pair.nunique()), "trait-matched pairs with a paper read": int(m.pair[m["trait-matched pair"]].nunique())},
         "search": {"queries": len(Q), "dates": sorted(Q.date.unique()), "hits": {k: int(v) for k, v in Q.groupby("search").hits.sum().items()}, "distinct records screened by level 1": int(D.paper.nunique()), "of these full text": int(D[D.level == "full text"].paper.nunique()), "papers passing level 1": int(D[(D["pass S1/S2"].astype(str) == "True") | (D["pass S3"].astype(str) == "True")].paper.nunique())},
         "read (main screen)": {"paper-pair rows": len(m), "distinct papers": int(m.paper.nunique()), "distinct papers by level": {k: int(v) for k, v in m.groupby("text read").paper.nunique().items()}, "read completely": 0},
         "called gene put forward (main screen)": {"rows": len(my), "distinct papers": int(my.paper.nunique()), "strength": {k: int(v) for k, v in my.strength.value_counts().sort_index().items()}, "signal of the paper's variant": {k: int(v) for k, v in my.signal.value_counts().sort_index().items()}, "same signal, tier": {k: int(v) for k, v in a2.tier.value_counts().sort_index().items()}, "same signal, encoding gene not named as a candidate": on(a2), "tier A or B, encoding gene not named as a candidate": on(a2[a2.tier != "C"]), "distinct papers, tier A or B": int(a2[a2.tier != "C"].paper.nunique()), "variant from a supplementary file": int((my.variant_from == "supplement").sum())},
         "denominator (S3 papers, same signal)": {"papers read": len(S), "naming a gene for a trait": len(N), "all pairs": share(N, rng), "trait-matched pairs": share(N[N["trait-matched pair"]], rng), "of 'encoding': papers on the ADH1C lead that name ADH1B": int(b.sum()), "position label only": {k: int((S.names == k).sum()) for k in LAB}, "encoded protein is the trait": int((S.names == "protein").sum()), "no gene named (mostly instruments)": int((S.names == "none").sum()), "papers naming the called gene, of these on eQTL-type evidence": [int(N.names.isin(["called", "both"]).sum()), int((N.names.isin(["called", "both"]) & (N.put_forward == "yes")).sum())]},
         "extension (read after the main screen, not in any share)": {"papers": int((R.part == "extension").sum()), "put forward": int((y & (R.part == "extension")).sum()), "same signal": {k: int(v) for k, v in R[same & (R.part == "extension")].tier.value_counts().items()}, "partial": int((y & (R.part == "extension") & (R.signal == "partial")).sum()), "tier A or B, encoding gene not named as a candidate": on(R[same & (R.part == "extension") & (R.tier != "C")])},
         "second reading": {"cases read again": int((R.second_reading != "").sum()), "verdict changed": int(R.second_reading.str.startswith("changed").sum())}}
    json.dump(J, open(X.OUT / "analysis.json", "w"), indent=1); print(json.dumps(J, indent=1)); summary(J, R[same | (R.second_reading != "")], R, P)


def summary(J, K, R, P):
    d = J["denominator (S3 papers, same signal)"]; f = J["called gene put forward (main screen)"]; r = J["read (main screen)"]; p = J["pairs"]; s = J["search"]; sh = lambda z: ", ".join(f"{k} {z[k]['papers']} ({z[k]['share %']}% [{z[k]['95% interval'][0]}, {z[k]['95% interval'][1]}])" for k in DEN); sig = f["signal of the paper's variant"]; e = J["extension (read after the main screen, not in any share)"]
    c = R[(R.tier.isin(["A", "B"]))].sort_values(["tier", "part", "rank", "paper"], ascending=[True, False, True, True]); row = lambda x: f"| {x.tier} | {x.part} | {x.pair.replace('/', ' / ')} | {x.paper} ({x.journal}, {x.year}) | {x.trait} | {x.evidence} | {x.variant}, {x._asdict()['r2']} | {x.encoding_mention} | {'; '.join(a for a in (x.encoding_disease, x.encoding_other) if a)} ({x.relation}) | {x.called_evidence or 'none found'} |"
    t = ["# Literature screen: is the gene named by a wrong GTEx call put forward at plasma-protein signals of another gene?", "", "Generated by code/4_consequences/v167_paper_screen/v167_05_tables.py. Called gene: the gene named by the wrong GTEx eQTL call of the error map (v158). Encoding gene: the gene of the protein. Rules: protocol.json. Reading judgements: readings.tsv. A mention of a paper is no statement that its conclusion is wrong: the called gene may act in a tissue or trait that these data do not cover.", "",
         f"**Coverage.** {p['eligible']} of {p['error-map pairs']} pairs are eligible ({p['tier lead']} with the protein lead in a GWAS credible set, {p['tier weaker']} with another variant of the protein set only; {p['trait-matched']} trait-matched). All were searched ({s['queries']} queries, {', '.join(s['dates'])}); {s['distinct records screened by level 1']} records went through the automated level 1 ({s['of these full text']} with full text). Read by hand: {r['distinct papers']} distinct papers ({r['paper-pair rows']} paper-pair rows) of the first {p['with a paper read']} pairs that had a paper ({p['trait-matched pairs with a paper read']} of the {p['trait-matched']} trait-matched); level: " + ", ".join(f"{v} {k}" for k, v in r["distinct papers by level"].items()) + ". No paper was read completely.", "",
         f"**How often.** The called gene is put forward on eQTL-type evidence in {f['rows']} rows ({f['distinct papers']} papers): " + ", ".join(f"{v} {k}" for k, v in f["strength"].items()) + ". Signal of the paper's variant: " + "; ".join(f"{k} {v}" for k, v in sig.items()) + f". Of the {sig.get('same', 0)} at the same signal, tiers: " + ", ".join(f"{k} {v}" for k, v in f["same signal, tier"].items()) + f". In {f['tier A or B, encoding gene not named as a candidate']} of the tier A or B rows the encoding gene is not named as a candidate. {f['variant from a supplementary file']} of the variants come from open supplementary files, searched for the papers that give none in the text.", "",
         f"**Denominator (variant search without a gene name).** {d['papers read']} papers report the protein lead or a proxy (r2 >= 0.8); {d['naming a gene for a trait']} name a gene for a disease or trait there: {sh(d['all pairs'])}. Trait-matched pairs: {sh(d['trait-matched pairs'])}. Intervals resample pairs. 'encoding' includes {d["of 'encoding': papers on the ADH1C lead that name ADH1B"]} papers that name ADH1B at the variant shared by the ADH1C and ADH1B signals (both encoding genes of the error map, called gene ADH7). Apart: {sum(d['position label only'].values())} papers give a gene only as a position label ({', '.join(k[6:] + ' ' + str(v) for k, v in d['position label only'].items())}), {d['encoded protein is the trait']} have the encoded protein as the trait, {d['no gene named (mostly instruments)']} name no gene (mostly lists of instruments for another exposure). Of the {d['papers naming the called gene, of these on eQTL-type evidence'][0]} papers that name the called gene, {d['papers naming the called gene, of these on eQTL-type evidence'][1]} do so on eQTL-type evidence.", "",
         f"**Extension.** After the main screen the {e['papers']} unread papers that pass level 1 and name the called gene were read for the two pairs with several cases (DOCK7/ANGPTL3, ARL14EP/FSHB): {e['put forward']} put it forward, {sum(e['same signal'].values())} at the same signal ({e['tier A or B, encoding gene not named as a candidate']} of tier A or B without the encoding gene as a candidate), {e['partial']} at partial linkage (r2 0.2 to 0.8). They are in no share above.", "",
         f"**Second reading.** {J['second reading']['cases read again']} rows were read again from the source text; {J['second reading']['verdict changed']} changed.", "", "**Set after the protocol, all after reading had begun:** the extension; the search of supplementary files (from the open-access collection of PMC, because the Europe PMC file service did not answer); the rule that a TWAS is represented by the best variant of the trait at the gene and a Mendelian randomisation with several instruments by the strongest one; and the scale direct / near / none. 'direct' is the same trait in a record of the evidence sources or a record that names it; 'near' is a record for a related disease of the same organ system or lineage; a shared broad area alone (schizophrenia and the ESAM disorder, basal cell carcinoma and the CASP8 disorder, myocardial infarction and the PPCS cardiomyopathy) counts as none.", "", "## Tier A and B", "", "| tier | part | called / encoding gene | paper | trait | evidence for the called gene in the paper | variant, r2 | encoding gene in the paper | independent evidence, encoding gene (relation to the trait) | independent evidence, called gene |", "|---|---|---|---|---|---|---|---|---|---|"]
    t += [row(x) for x in c.rename(columns={"max r2 with a protein lead": "r2"}).itertuples()] + ["", "Evidence records with their ids, quotations and tier C are in cases.tsv; every paper read is in papers.tsv.", "", "## Limits", "",
          "- The reading list is capped per pair and ordered by a fixed rule, so counts describe the papers read, not the literature. S1 and S2 look for the called gene and cannot give a share; only the variant search can.",
          "- Papers were read at the level of title, abstract and extracted passages. A gene named only in a figure or a supplementary table is missed. Supplementary files above 40 MB and in old formats (.xls, .doc) were not read.",
          "- Papers that put the called gene forward without a variant in the text, or with one outside the reference, are not assessable. No variant was inferred.",
          "- Linkage is from 1000 Genomes Europeans, also for studies of other ancestry. Same signal means r2 >= 0.8 with the protein lead, not a colocalisation test.",
          "- 'near' evidence is for a related, not the same, disease. One reader made the judgements."]
    (X.OUT / "SUMMARY.md").write_text("\n".join(t) + "\n")


if __name__ == "__main__":
    main()
