"""Paired control: change the training context axis on identical X, y, test IDs."""
import fcntl

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from analyze_paper_projection import ba
from audit_identical_embeddings import digest
from freeze_alignment_risk import arguments
from matched_embedding_controls import aligned
from run_paper_projection import LC, SCA, paper_args


def main():
    import torch
    from paper_projection_fit import train, tr
    torch.set_num_threads(2)
    args = arguments()
    folder = args.out/"matched_seed"
    folder.mkdir(parents=True, exist_ok=True)
    pairs = pd.read_csv(args.out/"identical_inputs.csv")
    original = tr.ProjectorHead
    for code, pair in pairs.groupby("train_hash"):
        if not pair.admissible.all() or pair.test_ids.nunique() != 1:
            continue
        assert len(pair) == 2 and set(pair.axis) == {"assay", "dataset_id"}
        assert pair.train_ids.nunique() == pair.model.nunique() == pair.tissue.nunique() == 1
        r = pair.iloc[0]
        path = folder/(code+".csv")
        with path.with_suffix(".lock").open("a") as fd:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                continue
            group, i, j, seed = r.key.split("_")
            archive = (args.paper/f"row_{i}/seed_{seed}.npz" if group=="paper" else
                       args.gate/"extra"/f"extra_{i}.npz")
            with np.load(archive) as a:
                src = a[("strict_" if group=="paper" else "") + f"train_{int(j)}"]
                te = a[f"test_{int(j)}"]
            m, x = aligned(args, r.tissue, r.model)
            assert (digest(src), digest(te), digest(x[src])) == (r.train_ids,r.test_ids,code)
            sub = m.iloc[src]
            assert not set(sub.donor_id) & set(m.donor_id.iloc[te])
            scaler = StandardScaler()
            z, v = scaler.fit_transform(x[src]), scaler.transform(x[te])
            labels = pd.Index(sorted(m.label.unique()))
            y = labels.get_indexer(m.label.iloc[te])
            width = max(sub.assay.nunique(), sub.dataset_id.nunique())

            # The fast trainer ignores the auxiliary logits but constructing
            # that readout consumes CPU randomness before minibatch shuffling.
            def equal_width(dim, h, p, n, unused, dropout):
                return original(dim, h, p, n, width, dropout)
            tr.ProjectorHead = equal_width
            results = []
            try:
                for axis in ("assay","dataset_id"):
                    cfg = paper_args(tr, axis, "cuda")
                    for sd in range(204100,204105):
                        d = dict(train_hash=code, tissue=r.tissue, model=r.model,
                                 axis=axis, seed=sd, cells=len(te))
                        for method, tag in [(LC, "base"),(SCA, "align")]:
                            pred = train(z, v, sub, axis, method, sd, cfg, False)
                            ids = labels.get_indexer(pred)
                            assert ids.min() >= 0
                            d[tag] = ba(y, ids)
                        results.append(d)
            finally:
                tr.ProjectorHead = original
            tmp = path.with_suffix(".pending")
            pd.DataFrame(results).to_csv(tmp, index=False)
            tmp.replace(path)
            print(code[:8], r.tissue, r.model, flush=True)


if __name__ == "__main__":
    main()
