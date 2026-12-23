"""Shared cross-validation split module (analysis notes, A1; definitions fixed in Amendment 1).

Every corrected analysis (code/1_core/v100_v104_corrected_pipeline/) builds its folds here. Schemes:

  LOLO  5-fold KFold(shuffle, seed) over sorted unique locus ids.
  LOGO  strict gene-component blocking: union-find over positive genes (genes positive at the same
        locus are joined, transitively); 5-fold KFold(shuffle, seed) over sorted component ids;
        test = loci of the fold's components; training drops the test loci AND every row (positive or
        negative) of every gene in those components. Checked at run time with assert_gene_blocked.
  LOCO  one fold per chromosome.
  LOTO  one fold per trait (a locus listed under two traits keeps its rows in each trait's fold).

Input frame: one row per (locus, candidate gene[, trait]) with a 0/1 label column. Every locus must
carry >= 1 positive; anything else is rejected (ValueError), never silently dropped.

The independent audit implementation (audit/2026-12-11/audit/reimpl_lib.py) is the reference the
tests compare against; this module was written for the project and shares only the specification.

Reproduction (see reproduce/manifest.yaml):
  Result: shared helpers (splits, statistics, tests), imported by the stages.
  Former path: scripts/lib/splits.py
End of reproduction notes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

SCHEMES = ("LOLO", "LOGO", "LOCO", "LOTO")


class LeakageError(AssertionError):
    """Raised when a gene-blocked fold lets a positive gene of a test locus into training."""


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray  # bool mask over frame rows
    test: np.ndarray   # bool mask over frame rows


# ----------------------------------------------------------------------------- validation
def validate_frame(frame: pd.DataFrame, locus="locus", gene="gene", y="y") -> None:
    for c in (locus, gene, y):
        if c not in frame.columns:
            raise ValueError(f"missing column {c!r}")
        if frame[c].isna().any():
            raise ValueError(f"NaN in key column {c!r}")
    vals = set(pd.unique(frame[y]))
    if not vals <= {0, 1}:
        raise ValueError(f"label column {y!r} must be 0/1, got {sorted(vals)[:5]}")
    npos = frame.groupby(locus)[y].sum()
    bad = npos.index[npos == 0]
    if len(bad):
        raise ValueError(f"{len(bad)} loci have no positive (e.g. {list(bad[:3])}); restrict to positive-bearing loci first")
    if not frame.index.is_unique:
        raise ValueError("frame index must be unique")


# ----------------------------------------------------------------------------- gene components
def gene_components(frame: pd.DataFrame, locus="locus", gene="gene", y="y"):
    """Union-find over positive genes. Returns (gene_comp, locus_comp): dicts gene->component id and
    locus->component id. Component id = lexicographically smallest gene name in the component, so the
    ids do not depend on row order."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    pos = frame.loc[frame[y] == 1, [locus, gene]]
    for _, g in pos.groupby(locus, sort=True):
        genes = sorted(g[gene].astype(str).unique())
        r0 = find(genes[0])
        for other in genes[1:]:
            r1 = find(other)
            if r1 != r0:
                parent[r1] = r0
    members: dict = {}
    for gname in pos[gene].astype(str).unique():
        members.setdefault(find(gname), []).append(gname)
    canon = {root: min(gs) for root, gs in members.items()}
    gene_comp = {gname: canon[find(gname)] for gname in pos[gene].astype(str).unique()}
    locus_comp = {}
    for lid, g in pos.groupby(locus, sort=True):
        comps = {gene_comp[str(x)] for x in g[gene].unique()}
        if len(comps) != 1:  # cannot happen by construction; guard against a broken union-find
            raise RuntimeError(f"locus {lid} spans components {comps}")
        locus_comp[lid] = comps.pop()
    return gene_comp, locus_comp


def assert_gene_blocked(frame: pd.DataFrame, train: np.ndarray, test: np.ndarray,
                        locus="locus", gene="gene", y="y") -> None:
    """No positive gene of any test locus may appear in any training row."""
    if np.any(train & test):
        raise LeakageError("train and test overlap")
    test_loci = set(frame.loc[test, locus])
    pos_test_genes = set(frame.loc[frame[locus].isin(test_loci) & (frame[y] == 1), gene].astype(str))
    leaked = pos_test_genes & set(frame.loc[train, gene].astype(str))
    if leaked:
        raise LeakageError(f"{len(leaked)} positive genes of test loci in training, e.g. {sorted(leaked)[:5]}")
    if set(frame.loc[train, locus]) & test_loci:
        raise LeakageError("a test locus has rows in training")


def leak_report(frame: pd.DataFrame, folds, locus="locus", gene="gene", y="y") -> dict:
    """For any scheme: number of (test locus, fold) pairs whose positive gene(s) appear among the
    training rows as a positive, and as any row."""
    n_pos_in_train = n_any_in_train = n_test_loci = 0
    for f in folds:
        tr = frame.loc[f.train]
        tr_pos = set(tr.loc[tr[y] == 1, gene].astype(str))
        tr_any = set(tr[gene].astype(str))
        te = frame.loc[f.test]
        for _, g in te.groupby(locus):
            pg = set(g.loc[g[y] == 1, gene].astype(str))
            if not pg:
                continue  # a multi-trait locus can have its positive under another trait's rows
            n_test_loci += 1
            n_pos_in_train += bool(pg & tr_pos)
            n_any_in_train += bool(pg & tr_any)
    return {"test_locus_fold_pairs": n_test_loci, "positive_gene_seen_as_positive_in_train": n_pos_in_train,
            "positive_gene_seen_in_any_train_row": n_any_in_train}


# ----------------------------------------------------------------------------- folds
def _kfold_keys(keys_sorted: np.ndarray, n_splits: int, seed: int) -> dict:
    if len(keys_sorted) < n_splits:
        raise ValueError(f"{len(keys_sorted)} groups < {n_splits} folds")
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = {}
    for k, (_, te) in enumerate(kf.split(keys_sorted)):
        for i in te:
            out[keys_sorted[i]] = k
    return out


def make_folds(frame: pd.DataFrame, scheme: str, seed: int = 0, n_splits: int = 5,
               locus="locus", gene="gene", y="y", chrom="chrom", trait="trait") -> list[Fold]:
    """Return the list of folds for one scheme. Every row is tested exactly once (LOTO: once per
    row; a locus under two traits is tested in each trait's fold)."""
    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}; use one of {SCHEMES}")
    validate_frame(frame, locus, gene, y)
    loc = frame[locus].to_numpy()
    folds: list[Fold] = []
    if scheme == "LOLO":
        fold_of = _kfold_keys(np.array(sorted(pd.unique(loc))), n_splits, seed)
        lf = frame[locus].map(fold_of).to_numpy()
        for k in range(n_splits):
            te = lf == k
            folds.append(Fold(f"LOLO{k}", ~te, te))
    elif scheme == "LOGO":
        gene_comp, locus_comp = gene_components(frame, locus, gene, y)
        fold_of = _kfold_keys(np.array(sorted(set(locus_comp.values()))), n_splits, seed)
        lf = frame[locus].map(lambda x: fold_of[locus_comp[x]]).to_numpy()
        genes = frame[gene].astype(str).to_numpy()
        for k in range(n_splits):
            te = lf == k
            held = {g for g, c in gene_comp.items() if fold_of[c] == k}
            tr = (~te) & ~np.isin(genes, list(held))
            folds.append(Fold(f"LOGO{k}", tr, te))
    elif scheme == "LOCO":
        if chrom not in frame.columns or frame[chrom].isna().any():
            raise ValueError(f"LOCO needs a complete {chrom!r} column")
        multi = frame.groupby(locus)[chrom].nunique()
        if (multi > 1).any():
            raise ValueError(f"{int((multi > 1).sum())} loci span >1 chromosome")
        ch = frame[chrom].astype(str).to_numpy()
        for c in sorted(pd.unique(ch)):
            te = ch == c
            folds.append(Fold(f"LOCO_{c}", ~te, te))
    else:  # LOTO
        if trait not in frame.columns or frame[trait].isna().any():
            raise ValueError(f"LOTO needs a complete {trait!r} column")
        tr_ = frame[trait].astype(str).to_numpy()
        for t in sorted(pd.unique(tr_)):
            te = tr_ == t
            folds.append(Fold(f"LOTO_{t}", ~te, te))
    # structural checks common to all schemes
    cover = np.zeros(len(frame), dtype=int)
    for f in folds:
        if not f.test.any():
            raise ValueError(f"{f.name}: empty test fold")
        if frame.loc[f.train, y].sum() == 0:
            raise ValueError(f"{f.name}: no positive in training")
        cover += f.test
        if scheme == "LOGO":
            assert_gene_blocked(frame, f.train, f.test, locus, gene, y)
        elif np.any(f.train & f.test):
            raise LeakageError(f"{f.name}: train/test overlap")
    if not np.all(cover == 1):
        raise RuntimeError("folds do not test every row exactly once")
    return folds


def oof_predict(frame: pd.DataFrame, feats, folds, make_model) -> np.ndarray:
    """Out-of-fold P(y=1) for every row; make_model() returns an unfitted sklearn-style classifier."""
    pred = np.full(len(frame), np.nan)
    X = frame[feats].to_numpy(dtype=float)
    yv = frame["y"].to_numpy()
    if np.isnan(X).any():
        raise ValueError("NaN in features; impute before calling oof_predict")
    for f in folds:
        m = make_model()
        m.fit(X[f.train], yv[f.train])
        pred[f.test] = m.predict_proba(X[f.test])[:, 1]
    if np.isnan(pred).any():
        raise RuntimeError("some rows received no out-of-fold prediction")
    return pred
