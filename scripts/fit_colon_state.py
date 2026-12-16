"""Fit frozen heads for the pre-specified HTAN colon state experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_alphagenome2_paper_recipe import SEEDS, paper_args, sha, support_table

STATES = ["normal", "tubular adenoma"]
TYPES = {"absorptive cell": "absorptive", "goblet cell": "goblet"}
COHORTS = {"e40c6272-af77-4a10-9385-62a398884f27": "DIS",
           "d6dfdef1-406d-4efb-808c-3c5eddbfe0cb": "VAL"}
MODELS = {"geneformer_v1": "geneformer_v1_embeddings.npz",
          "scgpt_continual": "scgpt_embeddings.npz"}
ARMS = {"erm": "erm_mlp", "class": "context_reweight", "lc": "label_context_reweight",
        "align": "sca_lite", "dro": "group_dro"}
PLAN = Path(__file__).resolve().parents[1] / "docs" / "COLON_STATE.md"


def cohort(raw):
    m = raw[raw.dataset_id.isin(COHORTS) & raw.disease.isin(STATES)
            & raw.label.isin(TYPES)].copy()
    assert set(m.assay) == {"TruDrop"} and m.cell_index.is_unique
    assert not m.donor_id.isna().any() and m.donor_id.str.strip().ne("").all()
    m["cohort"] = m.dataset_id.map(COHORTS)
    m["kind"] = m.label.map(TYPES)
    m["label"] = m.disease
    assert m.groupby("donor_id").cohort.nunique().max() == 1
    assert m.groupby("cohort").size().to_dict() == {"DIS": 3174, "VAL": 2873}
    assert m.donor_id.nunique() == 41 and m.groupby("donor_id").label.nunique().eq(2).sum() == 15
    return m


def assign_folds(m):
    d = m.groupby("donor_id").agg(cohort=("cohort", "first"),
                                  profile=("label", lambda x: "|".join(sorted(set(x)))))
    rng = np.random.default_rng(20261216)
    folds = {}
    for _, rows in d.groupby(["cohort", "profile"]):
        order = rng.permutation(4)
        for j, donor in enumerate(rng.permutation(rows.index)):
            folds[donor] = order[j % 4]
    return m.donor_id.map(folds).to_numpy()


def splits(m):
    for source, target in (("DIS", "VAL"), ("VAL", "DIS")):
        a, b = np.flatnonzero(m.cohort == source), np.flatnonzero(m.cohort == target)
        yield target, "kind", a, b
    fold = assign_folds(m)
    for k in range(4):
        yield f"cv{k}", "cohort", np.flatnonzero(fold != k), np.flatnonzero(fold == k)


@lru_cache(maxsize=2)
def cached(fm, model, meta):
    root = fm / (model + "_colon")
    if sha(root / "metadata.csv") != sha(meta):
        raise ValueError("Cell order/metadata mismatch")
    path = root / MODELS[model]
    with np.load(path, allow_pickle=False) as z:
        x = z["embeddings"]
    raw = pd.read_csv(meta, dtype={"donor_id": str})
    assert raw.cell_index.is_unique and len(x) == len(raw) and np.isfinite(x).all()
    m = cohort(raw)
    return m.reset_index(drop=True), x[m.index], sha(path)


def fit(m, x, axis, src, te, seed, arms):
    import train_support_calibrated_interventions as tr
    a = m.iloc[src]
    assert set(a.donor_id).isdisjoint(m.iloc[te].donor_id)
    assert set(a.label) == set(STATES)
    recipe = paper_args(tr, axis, "cpu")
    sc = StandardScaler()
    train, test = sc.fit_transform(x[src]), sc.transform(x[te])
    pred = {}
    for arm in arms:
        # Group by state alone for the class-only control. No target covariates.
        c = a["label" if arm == "class" else axis].to_numpy()
        p = tr.train_predict(train, a.label.to_numpy(), c, test, np.repeat("hidden", len(te)),
                             ARMS[arm], recipe, seed, donor_train=a.donor_id.to_numpy(),
                             positive_label=STATES[1])
        assert p.shape == (len(te),) and np.all((p >= 0) & (p <= 1))
        pred[arm] = p
    return pred


def run(job):
    import torch
    import train_support_calibrated_interventions as tr
    torch.set_num_threads(1)
    args, model, seed, part = job
    m, x, digest = cached(args.fm, model, args.metadata)
    outputs = {}
    for key, axis, src, te in splits(m):
        if key != part:
            continue
        a = m.iloc[src]
        if axis == "kind":
            assert set(a.cohort).isdisjoint(m.iloc[te].cohort)
        support = support_table(a, axis)
        if len(support) != 4 or not support.alignment_admissible.all():
            raise ValueError(f"Unsupported {key}: {support}")
        outputs[key+"_test"] = te
        for arm, p in fit(m, x, axis, src, te, seed, ARMS).items():
            outputs[key+"_"+arm] = p
        if axis == "kind":
            for kind in TYPES.values():
                i, j = (ix[m.kind.to_numpy()[ix] == kind] for ix in (src, te))
                for arm, p in fit(m, x, axis, i, j, seed, ["erm", "class"]).items():
                    outputs[key+"_"+kind+"_"+arm] = p
        print(model, seed, key, "done", flush=True)
    info = dict(model=model, seed=seed, code=sha(__file__), backend=sha(tr.__file__),
                protocol=sha(PLAN), features=digest, metadata=sha(args.metadata),
                torch=str(torch.__version__))
    target = args.out / f"{model}_{seed}_{part}.npz"
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, info=json.dumps(info), **outputs)
    tmp.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("fm", "metadata", "out"):
        parser.add_argument("--"+field, required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    data = cohort(pd.read_csv(args.metadata, dtype={"donor_id": str})).reset_index(drop=True)
    args.out.mkdir(parents=True, exist_ok=False)
    tabs = [support_table(data.iloc[src], axis).assign(fold=k)
            for k, axis, src, te in splits(data)]
    pd.concat(tabs).to_csv(args.out / "support.csv", index=False)
    print("Plan", sha(PLAN), "Fit", sha(__file__), flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, [(args, model, seed, key) for key, *_ in splits(data)
                            for seed in SEEDS for model in MODELS]))
