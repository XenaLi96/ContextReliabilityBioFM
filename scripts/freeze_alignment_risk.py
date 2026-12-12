"""Cross-fitted alignment decisions on existing experiments and fresh paired splits."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from alignment_risk_gate import AlignmentRiskGate, sensitivity
from embedding_router import X_KEYS, geometry, eligible
from embedding_assay_stress import held_assays
from fit_projection_gate import ag_data, fingerprint
from matched_embedding_controls import aligned, args_parser, matched
from profile_embedding_router import archive_splits
from run_paper_projection import sha
from run_projection_gate_extra import MODELS
from stress_sca_router import TISSUES, blocks
from sklearn.preprocessing import StandardScaler


def arguments():
    p = args_parser()
    for k in ("archive", "paper", "data"):
        p.add_argument("--"+k, type=Path, required=True)
    return p.parse_args()


def pair_splits(m, axis):
    values = np.unique(m[axis])
    if len(values) < 4:
        return
    old = blocks(m) if axis == "dataset_id" else held_assays(m)
    blocked = {tuple(sorted(m[axis].iloc[te].unique())) for _, _, te in old}
    names = np.random.default_rng(91212).permutation(values)
    for j in range(len(names)//2):
        pair = sorted(names[2*j:2*j+2])
        if tuple(pair) in blocked:
            continue
        te = np.flatnonzero(m[axis].isin(pair))
        idx = np.flatnonzero(~m.donor_id.isin(m.donor_id.iloc[te]))
        src = m.iloc[idx]
        if src[axis].nunique() < 2 or src.label.nunique() < 2:
            continue
        if any(len(g) < 20 or g.label.nunique() < 2 for _, g in m.iloc[te].groupby(axis)):
            continue
        assert not set(src.donor_id) & set(m.donor_id.iloc[te])
        assert not set(src[axis]) & set(pair)
        yield j, idx, te


def fresh_key(t, model, axis, j):
    return f"fresh_{t}_{model}_{axis}_{j}"


def excluded(args):
    return json.loads((args.archive/"manifest.json").read_text())["allowed"]


def history(args):
    manifest = json.loads((args.archive/"manifest.json").read_text())
    for k, digest in manifest["files"].items():
        p = args.archive/k if k.endswith(".csv") else Path(__file__).with_name(k)
        assert sha(p) == digest
    old = pd.read_csv(args.archive/"profiles.csv")
    old = old[old.experiment == "leave"]
    ba = pd.read_csv(args.archive/"paired.csv", usecols=["key","base","align","experiment"])
    return old.merge(ba[ba.experiment=="leave"], on=["key","experiment"], validate="1:1")


def build(args):
    args.output = args.gate
    paired = archive_splits(args)
    old = pd.read_csv(args.archive/"ablation_detail.csv",
                      usecols=["key","source","experiment","admissible",*X_KEYS]).set_index("key")
    assert old.index.is_unique
    rows = []

    def record(m, x, idx, tissue, model, axis, split, k, exp):
        src = m.iloc[idx]
        a = x[idx]
        digest = fingerprint(a, src, axis)
        features = geometry(StandardScaler().fit_transform(a))
        groups = eligible(src.reset_index(drop=True), axis)
        admissible = len(groups) > len({label for _, label in groups})
        if exp != "fresh":
            check = old.loc[k]
            assert check.source == digest and check.admissible == admissible
            assert check.experiment == exp
            np.testing.assert_allclose([features[z] for z in X_KEYS], check[list(X_KEYS)].astype(float),
                                       rtol=1e-5, atol=1e-6)
        rows.append(dict(key=k, source=digest, tissue=tissue, model=model, axis=axis, split=split,
                         experiment=exp, admissible=admissible, turnover=sensitivity(a), **features))

    for t in TISSUES:
        ref = ag_data(args.ag)[0] if t == "bone_marrow" else None
        for model in [*MODELS] + (["ag2"] if ref is not None else []):
            if model in MODELS:
                m, x = aligned(args, t, model)
                for (tissue, axis, regime, j, seed), (idx, pair) in paired.items():
                    if tissue != t:
                        continue
                    k, _ = pair[model]
                    exp = "cv" if regime == "observed" else "leave"
                    record(m, x, idx, t, model, axis, j, k, exp)
                for j, idx, _ in blocks(m):
                    record(m, x, idx, t, model, "dataset_id", j, f"{model}_{t}_{j}", "block")
            if ref is not None:
                m, x = aligned(args, t, model, ref)
                for i in range(8):
                    axis, src, _ = matched(args, m, i)
                    record(m, x, src, t, model, axis, i, f"{model}_{i}", "matched")
            for j, idx, _ in held_assays(m):
                k = f"{t}_{model}_{j}"
                if k in old.index:
                    record(m, x, idx, t, model, "assay", j, k, "new_assay")
            for axis in ("assay", "dataset_id"):
                for j, idx, _ in pair_splits(m, axis):
                    record(m, x, idx, t, model, axis, j, fresh_key(t, model, axis, j), "fresh")
        print(t, len(rows), flush=True)
    f = pd.DataFrame(rows)
    assert f.key.is_unique
    assert set(f[f.experiment.ne("fresh")].key) == set(old.index)
    return f


def decisions(features, past, allowed):
    all_rows = []
    for (t, model), test in features.groupby(["tissue", "model"]):
        train = past[past.tissue.isin(allowed[t]) & past.admissible]
        assert t not in set(train.tissue)
        assert not set(train.source) & set(test.source)
        test = test.copy()
        for policy in ("shared", "unseen"):
            catalog = train if policy == "shared" else train[train.model != model]
            gate = AlignmentRiskGate(catalog)
            votes = [vars(gate.score(row)) for row in test.to_dict("records")]
            for k in votes[0]:
                test[policy+"_"+k] = [v[k] for v in votes]
            test[policy+"_tissues"] = gate.n_tissues
            test[policy+"_n"] = len(catalog)
        all_rows.append(test)
    return pd.concat(all_rows, ignore_index=True)


def main():
    args = arguments()
    args.out.mkdir(exist_ok=True, parents=True)
    f = build(args)
    tab = decisions(f, history(args), excluded(args))
    path = args.out/"decisions.csv"
    tab.to_csv(path, index=False)
    files = [path, Path(__file__), Path(__file__).with_name("alignment_risk_gate.py")]
    hashes = {k.name: sha(k) for k in files}
    (args.out/"hashes.json").write_text(json.dumps(hashes, indent=2))
    print(tab.groupby("experiment").size())


if __name__ == "__main__":
    main()
