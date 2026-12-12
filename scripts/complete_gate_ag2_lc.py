"""Complete matched LC controls missing from the original AG2 arm inventory."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_ag2_support_projection import OTHER, SEEDS, inputs, import_training, paper_args, method_seed, sha
from run_paper_projection import LC
from run_alphagenome2_paper_recipe import support_table
from summarize_ag2_support_projection import donor_grid


def complete(args):
    import torch
    torch.set_num_threads(2)
    output = args.output / "ag_off"
    output.mkdir(parents=True, exist_ok=True)
    src = pd.read_csv(args.ag / "bd_followup_20261210/prepared/source_stratum_counts.csv",
                      dtype={"donor_id": str})
    labels = sorted(src.true_label.unique())
    root = args.ag / "paper_recipe_20261210"
    for name in OTHER:
        m, x, tr, te, task, path, orig = inputs(root, name, SEEDS[0])
        axis = task["axis"]
        trainer = import_training(path)
        cfg = paper_args(trainer, axis, "cuda")
        train, test = m.iloc[tr], m.iloc[te]
        scaler = StandardScaler()
        a, b = scaler.fit_transform(x[tr]).astype(np.float32), scaler.transform(x[te]).astype(np.float32)
        for seed in SEEDS:
            dst = output / f"{name}_{seed}.csv"
            with dst.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if dst.exists():
                    continue
                folder = args.ag / "support_projection_20261212" / name / f"seed_{seed}"
                info = json.loads((folder/"config.json").read_text())
                common = method_seed(trainer, seed, task, "erm_mlp")
                assert info["training_seed"] == common and info["training"] == sha(path)
                assert info["split_sha"] == sha(root / "strict_paper" / f"seed_{seed}" / "splits.npz")
                with np.load(root / "strict_paper" / f"seed_{seed}" / "splits.npz") as a0:
                    np.testing.assert_array_equal(a0[name+"_train"], tr)
                    np.testing.assert_array_equal(a0[name+"_test"], te)
                pred = trainer.train_predict(a, train.label.to_numpy(), train[axis].to_numpy(),
                                             b, test[axis].to_numpy(), LC, cfg, common,
                                             donor_train=train.donor_id.to_numpy())
                g = test.rename(columns={"label": "true_label"}).assign(pred_label=pred)
                grid = donor_grid(g, src, labels)
                tab = support_table(test.assign(context=name), "context")
                supported = sorted(tab.loc[tab.supported_cell, "label"])
                recalls = g.pred_label.eq(g.true_label).groupby(g.true_label).mean()
                row = dict(task=name, scope="whole", seed=seed, block="old", method=LC,
                           ba=recalls.loc[supported].mean(), mae=grid.absolute_error.mean(),
                           training_seed=common, **{"recall:"+k: recalls[k] for k in supported})
                tmp = dst.with_suffix(".tmp")
                pd.DataFrame([row]).to_csv(tmp, index=False)
                tmp.replace(dst)
                print(name, seed, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ag", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    complete(p.parse_args())
