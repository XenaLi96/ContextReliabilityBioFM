"""Paired control fits on previously unused context pairs, after freezing gate votes."""
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from analyze_paper_projection import ba
from embedding_assay_stress import JOBS
from fit_projection_gate import ag_data, fingerprint
from freeze_alignment_risk import arguments, fresh_key, pair_splits
from matched_embedding_controls import aligned
from run_paper_projection import LC, SCA, paper_args, sha


def verify(root):
    manifest = json.loads((root/"hashes.json").read_text())
    for k, digest in manifest.items():
        path = root/k if k.endswith(".csv") else Path(__file__).with_name(k)
        assert sha(path) == digest
    return pd.read_csv(root/"decisions.csv").set_index("key")


def run(args):
    import torch
    from paper_projection_fit import tr, train
    torch.set_num_threads(2)
    frozen = verify(args.out)
    folder = args.out/"pairs"
    folder.mkdir(exist_ok=True, parents=True)
    for t, model in JOBS:
        subset = frozen[(frozen.model == model) & (frozen.tissue == t) &
                        (frozen.experiment == "fresh")]
        if subset.empty or all((folder/(k+".csv")).exists() for k in subset.index):
            continue
        ref = ag_data(args.ag)[0] if t == "bone_marrow" else None
        m, x = aligned(args, t, model, ref)
        classes = pd.Index(sorted(m.label.unique()))
        for axis in ("assay", "dataset_id"):
            cfg = paper_args(tr, axis, "cuda")
            for j, idx, te in pair_splits(m, axis):
                k = fresh_key(t, model, axis, j)
                dst = folder/(k+".csv")
                with dst.with_suffix(".lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if dst.exists():
                        continue
                    source, target = m.iloc[idx], m.iloc[te]
                    digest = fingerprint(x[idx], source, axis)
                    assert digest == frozen.at[k, "source"]
                    assert set(target.donor_id).isdisjoint(source.donor_id)
                    scaler = StandardScaler()
                    z, v = scaler.fit_transform(x[idx]), scaler.transform(x[te])
                    y = classes.get_indexer(target.label)
                    groups = list(target.groupby(axis).indices.values())
                    assert len(groups) == 2
                    records = []
                    for seed in range(203100, 203105):
                        out = dict(key=k, seed=seed, source=digest, code=sha(__file__),
                                   test_hash=fingerprint(m.cell_index.to_numpy()[te], target, axis))
                        for h, tag in [(LC, "base"), (SCA, "align")]:
                            preds = train(z, v, source, axis, h, seed+100*j, cfg, False)
                            p = classes.get_indexer(preds)
                            assert p.min() >= 0
                            values = [ba(y[g], p[g]) for g in groups]
                            out[tag] = np.mean(values)
                            out[tag+"_min"] = min(values)
                        records.append(out)
                    temp = dst.with_suffix(".pending")
                    pd.DataFrame(records).to_csv(temp, index=False)
                    temp.replace(dst)
                    print(k, "done", flush=True)


if __name__ == "__main__":
    run(arguments())
