"""Small, data-free checks of state classification, donor pairing and resampling."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fit_colon_state import STATES, assign_folds
from score_colon_state import score, design, screen


class ColonState(unittest.TestCase):
    def test_units_and_scores(self):
        m = pd.DataFrame([(i, "DIS" if i < 4 else "VAL", STATES[y], k)
                          for i in range(8) for y in range(2)
                          for k in ["absorptive", "goblet"] for _ in range(i % 3 + 1)],
                         columns=["donor_id", "cohort", "label", "kind"])
        m["donor_id"] = m.donor_id.astype(str)
        folds = assign_folds(m)
        self.assertTrue(m.assign(fold=folds).groupby("donor_id").fold.nunique().eq(1).all())
        ids, y, w = design(m, 20)
        p = np.random.default_rng(3).choice([.1, .2, .5, .9], len(ids))
        stats = score(p, m, "kind", (ids, y, w))
        for j, weights in enumerate(w):
            self.assertEqual(weights.sum(), 8)
            self.assertEqual(weights[:4].sum(), 4)
            ix = np.repeat(np.arange(len(m)), weights[ids].astype(int))
            self.assertAlmostEqual(stats["auc"][j], 100 * roc_auc_score(y[ix], p[ix]))
            ba = []
            for kind in ["absorptive", "goblet"]:
                sub = ix[m.kind.to_numpy()[ix] == kind]
                ba.append(balanced_accuracy_score(y[sub], p[sub] >= .5))
            self.assertAlmostEqual(stats["worst"][j], 100 * min(ba))
            self.assertAlmostEqual(stats["gap"][j], 100 * abs(ba[1] - ba[0]))
        exact = score(y.astype(float), m, "kind", (ids, y, w))
        for metric in ["paired", "paired_equal", "donor_auc", "pooled"]:
            np.testing.assert_allclose(exact[metric], 100)
        tied = score(np.full(len(ids), .5), m, "kind", (ids, y, w))
        np.testing.assert_allclose(tied["paired"], 0)
        np.testing.assert_allclose(tied["donor_auc"], 50)

    def test_success_guardrails(self):
        rows = [dict(arm=arm, metric=k, point=p, low=1., high=5.)
                for arm, auc in [("lc", -1.), ("align", -1.01)]
                for k, p in zip(["pooled", "donor_auc", "worst", "gap"], [-1., auc, 3., -1.])]
        d = pd.DataFrame(rows).assign(test="VAL", model="mean", ref="erm")
        self.assertEqual(screen(d).passed.tolist(), [True, False])
        self.assertFalse(screen(d.assign(low=0.)).passed.any())

    def test_probabilities_match_hard_labels(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch required for training")
        import train_support_calibrated_interventions as tr
        from fit_colon_state import paper_args
        torch.set_num_threads(1)
        cfg = paper_args(tr, "kind", "cpu")
        cfg.epochs = 1
        x = np.random.default_rng(1).normal(size=(80, 5)).astype("f")
        y = np.tile(STATES, 40)
        c = np.repeat(["A", "B"], 40)
        args = (x, y, c, x[:10], c[:10], "sca_lite", cfg, 42)
        ids = np.arange(80).astype(str)
        labels = tr.train_predict(*args, donor_train=ids)
        p = tr.train_predict(*args, donor_train=ids, positive_label=STATES[1])
        np.testing.assert_array_equal(labels == STATES[1], p >= .5)


if __name__ == "__main__":
    unittest.main()
