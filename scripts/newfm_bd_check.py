"""Descriptive check of the fixed BD Rhapsody test context, not an adaptive minimum."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from score_lbcl import draw, by_donor, recalls
from newfm_report import MODELS

BD = "BD Rhapsody Targeted mRNA"


def details(out, fm):
    m = pd.read_csv(fm / "geneformer_v1_bone_marrow/metadata.csv", dtype={"donor_id": str})
    ix = np.flatnonzero(m.assay == BD)
    test = m.iloc[ix]
    labels = pd.Index(sorted(m.label.unique()))
    y = labels.get_indexer(test.label)
    donor, people = pd.factorize(test.donor_id)
    w = draw(np.random.default_rng(20261214), np.zeros(len(people)), 5000)
    rows = []
    for model in MODELS:
        folder = out / model / "marrow_assay"
        matches = 0
        for path in sorted(folder.glob("fold_*/predictions.npz")):
            with np.load(path) as f:
                if not np.array_equal(f["cell_index"], test.cell_index):
                    continue
                matches += 1
                plan = json.loads((path.parent / "selection.json").read_text())
                assert plan["classes"] == labels.tolist()
                for arm in ["erm", "lc", "align", "lc_p", "align_p", "pilot"]:
                    key = plan["choice"] if arm == "pilot" else arm
                    if key not in f:
                        continue
                    pred = f[key]
                    truth, hit, totals = by_donor(donor, len(people), y, np.ones(len(test)), pred, len(labels))
                    rec = recalls(w, truth, hit, np.unique(y))
                    ba = 100*rec.mean(axis=-1).mean(axis=1)
                    if arm == "erm":
                        ref = ba
                    diff = ba-ref
                    lo, hi = np.quantile(diff[1:], [.025, .975])
                    mass = totals.sum((0, 1))/totals.sum()
                    rows.append(dict(model=model, arm=arm, actual=key, n=len(y), donors=len(people),
                                     ba=ba[0], change=diff[0], lo=lo, hi=hi, top_label=labels[mass.argmax()],
                                     top_percent=100*mass.max(), neutrophil=100*mass[labels.get_loc("neutrophil")]))
        assert matches == 1
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("out", "fm"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    table = details(args.out, args.fm)
    table.to_csv(args.out / "bd_check.csv", index=False)
    print(table[table.arm.isin(["erm", "pilot"])].round(3).to_string(index=False))
