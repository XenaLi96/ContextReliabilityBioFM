"""Diagnostics only: matched initializations and counterfactual X swaps."""
import numpy as np
import pandas as pd

from alignment_risk_gate import AlignmentRiskGate
from freeze_alignment_risk import arguments, excluded, history


def identical(root):
    tab = pd.read_csv(root / "identical_inputs.csv")
    results = []
    for code, group in tab.groupby("train_hash"):
        if not group.admissible.all() or group.test_ids.nunique() != 1:
            continue
        assert len(group) == 2 and group.train_ids.nunique() == 1
        f = pd.read_csv(root / "matched_seed" / (code + ".csv"))
        first = group.iloc[0]
        assert f.train_hash.eq(code).all() and f.cells.eq(first.n_eval).all()
        assert f.tissue.eq(first.tissue).all() and f.model.eq(first.model).all()
        f["delta"] = (f["align"] - f.base) * 100
        x = f.pivot(index="seed", columns="axis", values="delta")
        assert list(x.index) == list(range(204100, 204105))
        assert x.shape == (5, 2) and np.isfinite(x.values).all()
        a, b = x.assay.mean(), x.dataset_id.mean()
        results.append(dict(tissue=first.tissue, model=first.model, train_hash=code,
                            train_cells=first.n_src, test_cells=first.n_eval,
                            assay_pp=a, dataset_pp=b,
                            assay_positive=(x.assay > 0).sum(),
                            dataset_positive=(x.dataset_id > 0).sum(),
                            opposite=a*b < 0, strong=min(a,b) <= -2 and max(a,b) >= 2,
                            different_harm=(a <= -2) != (b <= -2)))
    return pd.DataFrame(results)


def swaps(frame, past, allowed):
    # Only GF/scGPT pairs. Keep the destination's history and support fixed.
    rows = []
    two = frame[frame.experiment.isin(["leave", "fresh"]) & (frame.model != "ag2")]
    for (t, model), dest in two.groupby(["tissue", "model"]):
        h = past[past.tissue.isin(allowed[t]) & past.admissible]
        other = two[two.tissue.eq(t) & two.model.ne(model)]
        keys = ["experiment", "axis", "split"]
        src = other.set_index(keys).loc[dest.set_index(keys).index]
        assert np.array_equal(src.admissible.values, dest.admissible.values)
        for prefix in ("shared", "unseen"):
            gate = AlignmentRiskGate(h if prefix == "shared" else h[h.model != model])
            for (_, d), (_, s) in zip(dest.iterrows(), src.iterrows()):
                vote, swap = gate.score(d), gate.score(s)
                np.testing.assert_allclose(vote.risk, d[prefix+"_risk"], atol=1e-7)
                assert vote.enabled == d[prefix+"_enabled"]
                rows.append(dict(experiment=d.experiment, key=d.key, model=model, tissue=t,
                                 axis=d.axis, calibration=prefix,
                                 delta=d.effect_pp, admissible=d.admissible,
                                 on=vote.enabled, switched=swap.enabled,
                                 risk=vote.risk, switched_risk=swap.risk))
    return pd.DataFrame(rows)


def main():
    args = arguments()
    root = args.out
    pairs = identical(root)
    pairs.to_csv(root/"same_seed_summary.csv", index=False)
    print(pairs[["opposite","strong","different_harm"]].sum())
    f = pd.read_csv(root/"detail.csv")
    x = swaps(f, history(args), excluded(args))
    x.to_csv(root/"swaps.csv", index=False)
    report = []
    for (exp, cal), g in x.groupby(["experiment","calibration"]):
        on, swap = g.on & g.admissible, g.switched & g.admissible
        report.append(dict(experiment=exp, calibration=cal, n=len(g),
                           changes=(on != swap).sum(), delta=(g.delta*on).mean(),
                           swapped_delta=(g.delta*swap).mean(),
                           harm_kept=((g.delta <= -2) & on).sum(),
                           swapped_harm_kept=((g.delta <= -2) & swap).sum()))
    out = pd.DataFrame(report)
    out.to_csv(root/"swap_summary.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
