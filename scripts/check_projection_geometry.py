"""Compare assay and lineage distance attenuation in held donor rectangles."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import check_projection_axes as axes
from check_protected_projection import bases
import benchmark_crl as bm
from contrast_resolution import split_validation


def rectangles(x, frame, min_cells=5):
    """Edges of complete within-donor 2 assay x 2 label grids only."""
    result = []
    for donor, block in frame.reset_index(drop=True).groupby("donor_id"):
        if block.dataset_id.nunique() != 1:
            raise ValueError("One held study at a time")
        means = {k: x[f.index].mean(0, dtype=float)
                 for k, f in block.groupby(["assay", "label"]) if len(f) >= min_cells}
        for a, b in combinations(sorted(block.assay.unique()), 2):
            common = sorted(y for c, y in means if c == a and (b, y) in means)
            for i, j in combinations(common, 2):
                ai, aj, bi, bj = [means[k] for k in [(a, i), (a, j), (b, i), (b, j)]]
                edges = np.array([ai-bi, aj-bj, ai-aj, bi-bj])
                norms = np.linalg.norm(edges, axis=1, keepdims=True)
                if np.all(norms > 0):
                    result.append((donor, edges/norms))
    return result


def effects(pairs, basis):
    scores = []
    for d, edges in pairs:
        loss = 100*np.square(edges @ basis.T).sum(axis=1)
        scores.append(dict(donor=d, technology=loss[:2].mean(), lineage=loss[2:].mean()))
    return pd.DataFrame(scores).groupby("donor").mean()


def geometry(args):
    tasks = bm.inventory(args)
    rows = []
    for key in bm.BACKBONES:
        m, x = bm.inputs(args, tasks[tasks.key == key].iloc[0])
        mixed = m.groupby(["dataset_id", "donor_id"]).assay.nunique()
        for study in sorted(set(mixed[mixed > 1].index.get_level_values(0))):
            mask = m.dataset_id.eq(study)
            test = m[mask]
            src = m[~mask & ~m.donor_id.isin(test.donor_id)]
            for seed in bm.SEEDS:
                dev, _ = split_validation(src.dataset_id.to_numpy(), src.donor_id.to_numpy(),
                                          seed + 1000)
                train = src.iloc[dev]
                scaler = bm.StandardScaler()
                z = scaler.fit_transform(x[train.index])
                pairs = rectangles(scaler.transform(x[test.index]), test)
                if not pairs:
                    continue
                if args.replicated:
                    from replicated_projection import bases as replicated_bases
                    opts, _ = replicated_bases(z, train)
                    directions = [(arm, basis, None) for arm, basis in opts.items()]
                elif args.protected:
                    opts, _ = bases(z, train)
                    directions = [(arm, basis, None) for arm, basis in opts.items()]
                else:
                    directions = axes.directions(z, train, seed+1000)
                for arm, basis, _ in directions:
                    values = effects(pairs, basis)
                    rows.append(dict(key=key, seed=seed, arm=arm, study=study[:4], rank=len(basis),
                                     donors=len(values), rectangles=len(pairs),
                                     **values.mean().to_dict()))
    raw = pd.DataFrame(rows)
    prefix = "protected_geometry" if args.protected else "geometry"
    if args.replicated:
        prefix = "replicated_geometry"
    raw.to_csv(args.out/f"{prefix}_detail.csv", index=False, mode="x")
    raw["difference"] = raw.technology - raw.lineage
    raw.groupby(["key", "study", "arm"]).mean().drop(columns="seed").to_csv(
        args.out/f"{prefix}.csv", mode="x")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["data", "ag", "out", "fm"]:
        p.add_argument("--"+field, type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--protected", action="store_true")
    mode.add_argument("--replicated", action="store_true")
    geometry(p.parse_args())
