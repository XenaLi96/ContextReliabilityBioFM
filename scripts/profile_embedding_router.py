"""Cache one-model training diagnostics, independently of the scoring table."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from embedding_router import choose_embedding, geometry_choice
from fit_projection_gate import cases, fingerprint, key, ag_data
from matched_embedding_controls import aligned, args_parser, matched
from run_paper_projection import SEEDS, sha
from run_projection_gate_extra import MODELS
from stress_sca_router import TISSUES, blocks


def archive_splits(args):
    args.output = args.gate
    meta = pd.read_csv(args.history/"decisions.csv")
    meta = meta[(meta.policy == "off") & meta.model.isin(MODELS)].set_index("key")
    pairs = {}
    for g, i, j, seed, axis, regime, idx in cases(args):
        k = key(g, i, j, seed)
        if k not in meta.index:
            continue
        r = meta.loc[k]
        pair = (r.tissue, axis, regime, j, seed)
        if pair not in pairs:
            pairs[pair] = (idx, {})
        np.testing.assert_array_equal(idx, pairs[pair][0])
        pairs[pair][1][r.model] = (k, r.source_hash)
    assert sum(len(v[1]) for v in pairs.values()) == len(meta)
    assert all(set(v[1]) == set(MODELS) for v in pairs.values())
    return pairs


def main():
    p = args_parser()
    for k in ("paper", "data"):
        p.add_argument("--"+k, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    pairs = archive_splits(args)
    results, people = [], {}
    for t in TISSUES:
        ref = None
        for model in MODELS:
            m, x = aligned(args, t, model)
            if ref is None:
                ref = m
                people[t] = set(m.donor_id.astype(str))
            else:
                pd.testing.assert_frame_equal(m, ref)
            for (tissue, axis, regime, j, seed), (idx, pair) in pairs.items():
                if tissue != t:
                    continue
                k, digest = pair[model]
                assert fingerprint(x[idx], m.iloc[idx], axis) == digest
                tag = "cv" if regime == "observed" else "leave"
                results.append(record(m, x, t, model, axis, regime, j, seed, idx, tag, k))
            for j, idx, _ in blocks(m):
                results.append(record(m, x, t, model, "dataset_id", "unseen_dataset",
                                      j, SEEDS[0], idx, "block", f"{model}_{t}_{j}"))
        print(t, len(results), flush=True)
    ref, _ = ag_data(args.ag)
    for model in [*MODELS, "ag2"]:
        m, x = aligned(args, "bone_marrow", model, ref)
        for i in range(8):
            axis, idx, _ = matched(args, m, i)
            regime = "unseen_assay" if axis == "assay" else "unseen_dataset"
            results.append(record(m, x, "bone_marrow", model, axis, regime,
                                  i, SEEDS[0], idx, "matched", f"{model}_{i}"))
    ok = {t: sorted(u for u in people if people[u].isdisjoint(people[t])) for t in people}
    path = args.out/"profiles.csv"
    pd.DataFrame(results).to_csv(path, index=False)
    files = [path, Path(__file__), Path(__file__).with_name("embedding_router.py")]
    manifest = dict(files={p.name: sha(p) for p in files}, allowed=ok)
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2))


def record(m, x, t, model, axis, regime, split, seed, idx, tag, k):
    plan = choose_embedding(x[idx], m.iloc[idx], axis, rule="retrieval")
    f = plan.features
    return dict(tissue=t, model=model, axis=axis, deployment=regime, split=split, seed0=seed,
                experiment=tag, key=k, source=fingerprint(x[idx], m.iloc[idx], axis),
                embedding=geometry_choice(f, "embedding")[0], retrieval=plan.method, **f)


if __name__ == "__main__":
    main()
