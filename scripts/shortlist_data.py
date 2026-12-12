"""Shared outer indices only; no access to any outcome at pilot time."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import refit_overall_performance as refit
from complete_router_controls import splits as extra_splits
from run_projection_gate_extra import EXTRA, extra_data
from run_paper_projection import LC, SEEDS, method_seed
from fit_projection_gate import deployment, fingerprint


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paper", "ag", "fm", "out", "gate"):
        p.add_argument("--"+k, type=Path, required=True)
    return p


def inventory(args):
    rows = refit.inventory(args)
    rows = rows[((rows.key.str.startswith("paper")) & ~rows.model.str.startswith("scvi"))
                | ((rows.model == "ag2") & (rows.split == "leave"))]
    extras = [(f"extra{i:02d}", t, model, axis, "leave")
              for i, (t, axis, model) in enumerate(EXTRA)]
    table = pd.concat([rows, pd.DataFrame(extras, columns=rows.columns)])
    assert len(table) == 46 and table.key.is_unique
    return {r.key: r for r in table.itertuples(index=False)}


def inputs(args, r):
    if r.key.startswith("extra"):
        m, src = extra_data(args.fm, int(r.key[-2:]))
        with np.load(src) as a:
            x = a["embeddings"].astype(np.float32)
            if "cell_index" in a:
                np.testing.assert_array_equal(a["cell_index"], m.cell_index)
    else:
        m, x = refit.inputs(args, r)
    assert len(m) == len(x) and m.cell_index.is_unique
    return m, x


def parts(args, r, m, seed):
    if r.key.startswith("extra"):
        import train_support_calibrated_interventions as tr
        for j, spec, src, te in extra_splits(args, "extra", int(r.key[-2:]), m):
            yield j, src, te, method_seed(tr, seed, spec, LC)
    else:
        for j, (src, te) in enumerate(refit.folds(args, r, m, seed)):
            yield j, src, te, seed+100*(j+1)


def folds(args, r, m, seed):
    for j, src, te, init in parts(args, r, m, seed):
        assert len(src) and len(te)
        train, test = m.iloc[src], m.iloc[te]
        np.testing.assert_array_equal(src, np.flatnonzero(~m.donor_id.isin(test.donor_id)))
        if r.split == "leave":
            assert test[r.axis].nunique() == 1
            np.testing.assert_array_equal(te, np.flatnonzero(m[r.axis].eq(test[r.axis].iloc[0])))
        yield j, src, te, init


def stem(r, j, seed):
    return f"{r.key}_{j:02d}_{seed if r.split == 'cv' else SEEDS[0]}"
