"""Build training-only decisions independently of all held-out predictions."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_paper_projection import CV, SEEDS, get_meta, tasks, sha
from run_projection_gate_extra import EXTRA, extra_data
from projection_switch import fit_projection_switch


def deployment(axis, observed=False):
    return "observed" if observed else "unseen_dataset" if axis == "dataset_id" else "unseen_assay"


def ag_data(ag):
    root = ag / "paper_recipe_20261210"
    info = json.loads((root / "manifest.json").read_text())["paths"]["strict_paper"]
    for key in ("metadata", "embedding"):
        assert sha(info[key]) == info["hashes"][key]
    m = pd.read_csv(info["metadata"], dtype={"donor_id": str})
    return m, Path(info["embedding"])


def cases(args):
    frame = tasks(args.data)
    for i in [*range(4, 23), *range(4)]:
        r = frame.iloc[i]
        for seed in (SEEDS if r.split_type == CV else [SEEDS[0]]):
            path = args.paper / f"row_{i:02d}" / f"seed_{seed}.npz"
            with np.load(path) as a:
                # Only split indices, not scores, predictions or labels.
                for k in sorted(a.files):
                    if not k.startswith("strict_train_"):
                        continue
                    j = int(k.rsplit("_", 1)[1])
                    yield ("paper", i, j, seed, r.context_field,
                           deployment(r.context_field, r.split_type == CV), a[k])
    root = args.ag / "paper_recipe_20261210/strict_paper" / f"seed_{SEEDS[0]}"
    with np.load(root / "splits.npz") as a:
        names = sorted(k[:-6] for k in a.files if "__holdout" in k and k.endswith("_train"))
        assert len(names) == 8
        for j, name in enumerate(names):
            axis = name.split("__")[0]
            yield ("ag", 0, j, SEEDS[0], axis, deployment(axis), a[name+"_train"])

    for i, (_, axis, _) in enumerate(EXTRA):
        path = args.output / "extra" / f"extra_{i:02d}.npz"
        with np.load(path) as a:
            for k in sorted(a.files):
                if k.startswith("train_"):
                    yield ("extra", i, int(k.split("_")[1]), SEEDS[0], axis, deployment(axis), a[k])


def load_source(args, group, i, rows):
    if group == "extra":
        m, path = extra_data(args.fm, i)
    elif group == "ag":
        m, path = ag_data(args.ag)
    else:
        m, path = get_meta(args.data, rows.iloc[i], args.fm)
    with np.load(path) as a:
        x = a["embeddings"].astype(np.float32)
        if "cell_index" in a.files:
            np.testing.assert_array_equal(a["cell_index"], m.cell_index)
    assert len(m) == len(x)
    return m, x


def key(group, i, j, seed):
    return f"{group}_{i:02d}_{j:02d}_{seed}"


def fingerprint(x, m, axis):
    keys = sorted({"assay", "donor_id", "label", axis})
    h = hashlib.sha256(np.ascontiguousarray(x))
    h.update(pd.util.hash_pandas_object(m[keys].astype(str), index=False).values.tobytes())
    return h.hexdigest()


def fit(args):
    if args.challenge:
        import torch
        torch.set_num_threads(2)
    directory = args.output / ("challenge" if args.challenge else "validation")
    directory.mkdir(parents=True, exist_ok=True)
    rows, cache = tasks(args.data), {}
    for group, i, j, seed, axis, regime, idx in cases(args):
        if args.challenge and regime != "unseen_dataset":
            continue
        dest = directory / (key(group, i, j, seed)+".json")
        if dest.exists():
            continue
        with dest.with_suffix(".lock").open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if dest.exists():
                continue
            if (group, i) not in cache:
                cache[group, i] = load_source(args, group, i, rows)
            m, x = cache[group, i]
            source = m.iloc[idx].reset_index(drop=True)
            if source.label.nunique() < 2:
                continue

            start = time.monotonic()
            if args.challenge:
                switch = fit_projection_switch(x[idx], source, axis, regime, policy="challenge")
            else:
                switch = fit_projection_switch(x[idx], source, axis, regime)
            src = fingerprint(x[idx], source, axis)
            result = dict(diagnostics=switch.diagnostics, validation=switch.validation,
                          source=src, regime=regime, axis=axis, n=len(idx),
                          code={k: sha(Path(__file__).with_name(k)) for k in
                                ("projection_switch.py", "projection_challenge.py", "fit_projection_gate.py")})
            tmp = dest.with_suffix(".pending")
            tmp.write_text(json.dumps(result, allow_nan=False, default=int))
            tmp.replace(dest)
            print(dest.stem, "completed", round(time.monotonic()-start, 2), flush=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ["data", "fm", "ag", "paper", "output"]:
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--challenge", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    fit(arguments())
