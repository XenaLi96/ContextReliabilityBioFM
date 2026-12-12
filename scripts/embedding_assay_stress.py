"""Fresh matched assay-block stress test; no real deployment head grid needed."""
import fcntl
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from analyze_paper_projection import NAMES, ba, context_groups
from embedding_router import choose_embedding, geometry_choice
from fit_projection_gate import ag_data, fingerprint
from matched_embedding_controls import aligned, args_parser
from run_paper_projection import LC, SCA, paper_args, sha
from run_projection_gate_extra import MODELS
from stress_sca_router import TISSUES

JOBS = [(t, model) for t in TISSUES for model in MODELS] + [("bone_marrow", "ag2")]


def held_assays(m):
    if m.assay.nunique() < 4:
        return
    cv = GroupKFold(min(3, m.assay.nunique()//2))
    for j, (src, te) in enumerate(cv.split(m, groups=m.assay)):
        idx = src[~m.donor_id.iloc[src].isin(m.donor_id.iloc[te]).to_numpy()]
        tr, val = m.iloc[idx], m.iloc[te]
        assert not set(tr.donor_id) & set(val.donor_id) and not set(tr.assay) & set(val.assay)
        if min(tr.assay.nunique(), val.assay.nunique(), tr.label.nunique(), val.label.nunique()) < 2:
            continue
        yield j, idx, te


def fit(args, t, model, dest):
    from paper_projection_fit import tr, train
    ref = ag_data(args.ag)[0] if t == "bone_marrow" else None
    m, x = aligned(args, t, model, ref)
    classes = pd.Index(sorted(m.label.unique()))
    cfg = paper_args(tr, "assay", "cuda")
    results = []
    for j, idx, te in held_assays(m):
        source, target = m.iloc[idx], m.iloc[te]
        groups = context_groups(target, "assay")
        if not groups:
            continue
        plan = choose_embedding(x[idx], source, "assay", rule="retrieval")
        z, v = plan.transform(x[idx]), plan.transform(x[te])
        y = classes.get_indexer(target.label)
        k = f"{t}_{model}_{j}"
        profile = dict(key=k, experiment="new_assay", model=model, tissue=t, split=j,
                       seed0=20261212, axis="assay", deployment="unseen_assay",
                       source=fingerprint(x[idx], source, "assay"), retrieval=plan.method,
                       embedding=geometry_choice(plan.features, "embedding")[0], **plan.features)
        # Save the source-only features before fitting either control.
        pd.DataFrame([profile]).to_csv(dest.with_name(f"train_{k}.csv"), index=False)
        for seed in range(20261212, 20261217):
            record = dict(key=k, seed=seed, n_groups=len(groups),
                          split_hash=fingerprint(m.cell_index.to_numpy()[idx], source, "assay"),
                          runner=sha(__file__))
            for h, name in [(LC, "base"), (SCA, "align")]:
                pred = train(z, v, source, "assay", h, seed+100*j, cfg, False)
                p = classes.get_indexer(pred)
                assert p.min() >= 0
                values = [ba(y[ix], p[ix]) for _, ix in groups]
                record[name] = np.mean(values)
                record[name+"_min"] = min(values)
            results.append(record)
        print(k, "done", flush=True)
    tmp = dest.with_suffix(".tmp")
    if results:
        pd.DataFrame(results).to_csv(tmp, index=False)
    else:
        pd.DataFrame(columns=["key","seed","base","align"]).to_csv(tmp, index=False)
    tmp.replace(dest)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)
    args = args_parser().parse_args()
    folder = args.out / "new"
    folder.mkdir(exist_ok=True, parents=True)
    for t, model in JOBS:
        path = folder / f"score_{t}_{model}.csv"
        with path.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not path.exists():
                fit(args, t, model, path)
