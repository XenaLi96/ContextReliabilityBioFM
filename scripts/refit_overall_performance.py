"""Matched-head controls, not end-to-end backbone fine-tuning."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from run_paper_projection import BASE, LC, SCA, SEEDS, CV, get_meta, tasks, paper_args, sha
from run_alphagenome2_paper_recipe import support_table
from run_pathology_prevalence_robustness import load_run

ARMS = [BASE, LC, SCA]
AG = ["assay", "dataset_id"]
IMAGE = ["conch", "hoptimus0", "uni", "virchow2"]
GENES = ["idh", "kras", "tp53"]


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "paper", "ag", "fm", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--part", choices=["cells", "slides", "all"], default="all")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def inventory(args):
    rows = []
    for i, r in tasks(args.data).iterrows():
        rows.append((f"paper{i:02d}", r.task, r.model, r.context_field,
                     "cv" if r.split_type == CV else "leave"))
    for axis in AG:
        for split in ("cv", "leave"):
            rows.append((f"ag_{axis}_{split}", "bone_marrow_"+axis, "ag2", axis, split))
    for gene in GENES:
        for model in IMAGE:
            rows.append((gene+"_"+model, gene, model, "site", "leave"))
    return pd.DataFrame(rows, columns=["key","task","model","axis","split"])


def inputs(args, r):
    if r.axis == "site":
        f, x, spec = load_run(args.data / "tcga_image_context_shift" / r.key / "summary.json")
        col = spec["label_column"]
        assert col == r.task.upper()+"_status"
        keep = f[col].notna().to_numpy()
        m, x = f.loc[keep].reset_index(drop=True), x[keep]
        assert set(m[col]) == {r.task.upper()+s for s in ("_wt","_mut")}
        assert m.patient_id.is_unique and not m[["site","patient_id"]].isna().any().any()
        m = m.assign(label=m[col], cell_index=m.patient_id, donor_id=m.patient_id,
                     site=m.site.astype(str)).sort_values("patient_id")
        x = x[m.index]
        m = m.reset_index(drop=True)
        sites = pd.read_csv(args.data/"pathology_prevalence_robustness/site_support.csv",
                            dtype={"heldout_site": str})
        ref = sites[(sites.task == col) & (sites.model == spec["model_name"])]
        assert set(ref.heldout_site) == set(m.site)
        for item in ref.itertuples():
            y = m[m.site == item.heldout_site].label
            n = y.str.endswith("_mut").sum()
            assert (len(y), n, len(y)-n) == (item.n_patients, item.n_positive, item.n_negative)
            assert item.support_eligible == (len(y)>=25 and min(n, len(y)-n)>=8)
        test_sites = sorted(ref[ref.support_eligible].heldout_site)
        assert len(test_sites) == {"idh":3, "kras":4, "tp53":6}[r.task]
        m["eligible"] = m.site.isin(test_sites)
        return m, x
    if r.model == "ag2":
        meta = json.loads((args.ag/"manifest.json").read_text())["paths"]["strict_paper"]
        for k in ("metadata","embedding"):
            assert sha(meta[k]) == meta["hashes"][k]
        m = pd.read_csv(meta["metadata"], dtype={"donor_id": str})
        src = meta["embedding"]
    else:
        m, src = get_meta(args.data, tasks(args.data).iloc[int(r.key[-2:])], args.fm)
    with np.load(src) as a:
        if "cell_index" in a:
            np.testing.assert_array_equal(m.cell_index, a["cell_index"])
        x = a["embeddings"].astype(np.float32)
    return m, x


def folds(args, r, m, seed):
    if r.axis == "site":
        for value in sorted(m.site[m.eligible].unique()):
            te = m.site.eq(value).to_numpy()
            yield np.flatnonzero(~te), np.flatnonzero(te)
    elif r.model == "ag2":
        folder = args.ag/"strict_paper"/f"seed_{seed}"
        tasks_ag = json.loads((folder/"tasks.json").read_text())
        tag = "patient_cv" if r.split == "cv" else "leave_one"
        with np.load(folder/"splits.npz") as f:
            for task in tasks_ag:
                if task["axis"] == r.axis and task["regime"] == tag:
                    yield f[task["task"]+"_train"], f[task["task"]+"_test"]
    else:
        rel = Path(f"row_{r.key[-2:]}/seed_{seed}.npz")
        with np.load(args.paper/rel) as a:
            for j in range(sum(k.startswith("test_") for k in a.files)):
                yield a[f"strict_train_{j}"], a[f"test_{j}"]


def fingerprint(m, r):
    keys = m[["cell_index","donor_id","label",r.axis]].astype(str)
    return hashlib.sha256(pd.util.hash_pandas_object(keys,index=False).values.tobytes()).hexdigest()


def refit(args, r, m, x, seed, dst):
    import train_support_calibrated_interventions as tr
    cfg = paper_args(tr, r.axis, args.device)
    classes = pd.Index(sorted(m.label.unique()))
    parts = list(folds(args, r, m, seed))
    test = np.concatenate([te for _, te in parts])
    assert len(np.unique(test)) == len(test) and len(parts) >= 2
    record = dict(key=r.key, seed=seed, source=fingerprint(m, r), code=sha(__file__),
                  backend=sha(Path(tr.__file__)), support=[])
    pred = {k: [] for k in ARMS}
    for j, (src, te) in enumerate(parts):
        a, b = m.iloc[src], m.iloc[te]
        assert set(a.donor_id).isdisjoint(b.donor_id)
        if r.split == "leave":
            assert b[r.axis].nunique() == 1 and set(a[r.axis]).isdisjoint(b[r.axis])
        supp = support_table(a, r.axis)
        record["support"].append(int(supp[supp.alignment_admissible].label.nunique()))
        scaler = StandardScaler()
        z, v = scaler.fit_transform(x[src]), scaler.transform(x[te])
        shared_seed = seed + 100*(j+1)
        for k in ARMS:
            if args.device == "cpu":
                p = tr.train_predict(z, a.label.to_numpy(), a[r.axis].to_numpy(),
                                     v, np.repeat("held-out", len(te)), k, cfg, shared_seed,
                                     donor_train=a.donor_id.to_numpy())
            else:
                from paper_projection_fit import train
                p = train(z, v, a, r.axis, k, shared_seed, cfg, False)
            y = classes.get_indexer(p)
            assert y.min() >= 0 and len(y) == len(te)
            pred[k].append(y.astype(np.int16))
    tmp = dst.with_suffix(".pending.npz")
    np.savez_compressed(tmp, info=json.dumps(record), idx=test,
                        ends=np.cumsum([len(te) for _, te in parts]),
                        **{k: np.concatenate(v) for k, v in pred.items()})
    tmp.replace(dst)
    print(r.key, seed, len(test), record["support"], flush=True)


def main(args):
    import torch
    torch.set_num_threads(1 if args.device == "cpu" else 2)
    folder = args.out/"refits"
    folder.mkdir(exist_ok=True, parents=True)
    for r in inventory(args).itertuples():
        if args.part != "all" and (r.axis == "site") != (args.part == "slides"):
            continue
        m = None
        for seed in SEEDS:
            path = folder / f"{r.key}_{seed}.npz"
            with path.with_suffix(".lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not path.exists():
                    if m is None:
                        m, x = inputs(args, r)
                        assert len(m) == len(x) and m.cell_index.is_unique and np.isfinite(x).all()
                    refit(args, r, m, x, seed, path)


if __name__ == "__main__":
    main(arguments())
