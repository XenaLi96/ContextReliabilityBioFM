"""Exploratory training-only test of missing label/assay combinations."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_ag2_support_projection import assay_basis, project
from run_alphagenome2_paper_recipe import support_table


def blocked_pairs(m):
    """Remove the entire label/assay combination AND validation donors."""
    tab = support_table(m, "assay")
    for pair in tab[tab.alignment_admissible].itertuples():
        match = ((m.label == pair.label) & (m.assay == pair.context)).to_numpy()
        donors = np.unique(m.donor_id[match])
        other = ~m.donor_id.isin(donors)
        blocks = ([donors] if m.assay[other].eq(pair.context).any()
                  else np.array_split(donors, 2))
        folds = []
        for ids in blocks:
            held = m.donor_id.isin(ids).to_numpy()
            fit, val = np.flatnonzero(~held & ~match), np.flatnonzero(held & match)
            src = m.iloc[fit]
            if src.label.nunique() < 2 or not src.assay.eq(pair.context).any():
                break
            elsewhere = src[src.label.eq(pair.label)].groupby("assay").donor_id.agg(["size", "nunique"])
            if not ((elsewhere["size"] >= 20) & (elsewhere["nunique"] >= 5)).any():
                break
            if not support_table(src, "assay").alignment_admissible.any():
                break
            folds.append((fit, val))
        if len(folds) == len(blocks):
            yield pair.label, pair.context, folds


def challenge_rule(records):
    result = dict(enable=False, reason="insufficient_challenges", challenges=len(records))
    if len({r["label"] for r in records}) < 2 or len({r["assay"] for r in records}) < 2:
        return result
    frame = pd.DataFrame(records)
    k = (len(frame) + 3) // 4
    gain = frame.proj - frame.raw
    tail = frame.proj.nsmallest(k).mean() - frame.raw.nsmallest(k).mean()
    low = gain.groupby(frame.assay).mean().min()
    result.update(mean_gain=float(gain.mean()), tail_gain=float(tail), worst_change=float(low))
    if low < -.10 - 1e-12:
        result.update(reason="assay_harm")
    elif gain.mean() <= 1e-12:
        result.update(reason="no_macro_gain")
    elif tail < .01 - 1e-12:
        result.update(reason="no_tail_gain")
    else:
        result.update(enable=True, reason="passed")
    return result


def missing_pair_trials(x, source):
    """GPU LC probe, fixed seed and original training budget, paired OFF/ON."""
    from paper_projection_fit import train, tr
    from run_paper_projection import LC, paper_args
    cfg = paper_args(tr, "dataset_id", "cuda")
    cases = list(blocked_pairs(source))
    if len({q[0] for q in cases}) < 2 or len({q[1] for q in cases}) < 2:
        return []
    outcomes = []
    for label, assay, folds in cases:
        n, raw, proj = 0, 0, 0
        for fit, val in folds:
            src = source.iloc[fit]
            if set(src.donor_id) & set(source.iloc[val].donor_id):
                raise ValueError("Validation donor exposed")
            scaler = StandardScaler()
            a = scaler.fit_transform(x[fit]).astype(np.float32)
            b = scaler.transform(x[val]).astype(np.float32)
            basis, _ = assay_basis(a, src)
            if not len(basis):
                break
            def hits(tx, vx):
                pred = train(tx, vx, src, "dataset_id", LC, 20261212, cfg, False)
                return int((pred == label).sum())
            raw += hits(a, b)
            proj += hits(project(a, basis), project(b, basis))
            n += len(val)
        else:
            outcomes.append(dict(label=label, assay=assay, n=n, raw=raw/n, proj=proj/n,
                                 folds=len(folds)))
    return outcomes
