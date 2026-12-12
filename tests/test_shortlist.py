from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from shortlist import choose, errors, partition, pilot, quality
from train_shortlist import train_shortlist


def cohort(n=8):
    f = pd.DataFrame([(str(s), str(s)+"/"+str(d), str(y))
                      for s in range(5) for d in range(n) for y in range(2) for _ in range(5)],
                     columns=["assay", "donor_id", "label"])
    f["dataset_id"] = f.assay
    f["cell_index"] = np.arange(len(f))
    return f, np.column_stack([f.assay.astype(float), f.label.astype(float)]).astype("f")


@pytest.mark.parametrize("axis,dep", [("assay", "observed"), ("dataset_id", "unseen_dataset"),
                                       ("assay", "unseen_assay")])
def test_source_only_partition(axis, dep):
    f, _ = cohort()
    f.loc[f.donor_id.str.endswith("/0"), "donor_id"] = "same"
    tr, va = partition(f, axis, dep)
    assert set(f.donor_id.iloc[tr]).isdisjoint(f.donor_id.iloc[va])
    assert f[axis].iloc[va].nunique() >= 2
    if dep != "observed":
        assert set(f[axis].iloc[tr]).isdisjoint(f[axis].iloc[va])
    else:
        assert set(f[axis].iloc[va]) <= set(f[axis].iloc[tr])
    assert len(tr) >= len(f)/2


def test_gates_and_defaults():
    ref = dict(avg=.80, worst=.55, mae=.10, score=.575)
    result = dict(lc=ref, erm=dict(ref, avg=.75, worst=.65, score=.60),
                  align=dict(ref, worst=.70, mae=.14, score=.61),
                  lc_p=dict(ref, worst=.60, score=.60))
    assert choose(result) == "lc_p"
    assert choose(result, guard=False) == "align"
    assert choose(result, projection=False) == "lc"
    assert choose({}) == "lc"


def test_fixed_label_denominator_and_donor_equal():
    y = np.array([1, 1, 0, 1, 1])
    p = np.array([1, 0, 0, 1, 0])
    d = np.array([0, 0, 0, 0, 1])
    assert errors(y, p, d, 3) == pytest.approx((.5/3+2/3)/2)
    v = quality(y, p, d, [np.arange(4), np.array([4])], 3)
    assert v["avg"] == .75 and v["worst"] == 0


def test_pilot_then_one_full_candidate_no_target_selection():
    f, x = cohort()
    calls = []

    def fit(a, b, m, axis, method, seed, cfg, legacy):
        calls.append((cfg.epochs, len(a), len(b), seed))
        if cfg.epochs == 3:
            assert len(a) < len(f) and len(b) != 7
            np.testing.assert_allclose(a.mean(0), 0, atol=1e-5)
        return np.repeat("0", len(b))

    plan, pred = train_shortlist(x, f, x[:7]*123, "assay", "unseen_assay",
                                 seed=113, fitter=fit)
    assert len(plan["metrics"]) == 5 and len(pred) == 7
    assert plan["choice"] == "lc"
    assert len(calls) == 6 and len(set(calls[:5])) == 1
    assert calls[-1] == (20, len(f), 7, 113)


def test_small_source_does_not_force_alignment_or_projection():
    f, x = cohort(3)
    model = lambda a, b, *args: np.repeat("0", len(b))
    plan = pilot(x, f, "assay", "unseen_assay", fitter=model)
    assert set(plan["metrics"]) == {"lc", "erm"}
    fallback = pilot(x[:30], f.iloc[:30], "assay", "unseen_assay", fitter=None)
    assert fallback["reason"] == "no_validation" and fallback["choice"] == "lc"
    with pytest.raises(ValueError):
        pilot(x, f.assign(donor_id="unknown"), "assay", "unseen_assay", fitter=model)
    with pytest.raises(ValueError):
        partition(f, "assay", "unseen_dataset")
