"""
تست‌های دو استراتژی ارزیابی و اجرای موازی run ها.

    python -m unittest tests.test_protocols -v
"""

import os
import sys
import json
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import src.nested_cv as nested_cv          # noqa: E402
import src.internal_cv as internal_cv      # noqa: E402
from tests.test_leakage import TINY_CFG, synthetic, quiet   # noqa: E402

EVAL = {"cv_folds": 5, "cv_repeats": 2, "loocv": True}


def _strip_times(run):
    drop = {"time_total_s", "time_filter_s", "time_svm_config_s", "time_search_s",
            "time_select_s", "time_eval_s"}
    if isinstance(run, dict):
        return {k: _strip_times(v) for k, v in run.items() if k not in drop}
    if isinstance(run, list):
        return [_strip_times(v) for v in run]
    return run


class TestParallelEqualsSerial(unittest.TestCase):
    def test_nested_parallel_identical_to_serial(self):
        X, y = synthetic(n=50, d=60, seed=3)
        ser = quiet(nested_cv.run_nested, X, y, "toy", TINY_CFG, n_runs=3, verbose=False, n_procs=1)
        par = quiet(nested_cv.run_nested, X, y, "toy", TINY_CFG, n_runs=3, verbose=False, n_procs=3)
        self.assertEqual([r["run"] for r in par["runs"]], [1, 2, 3])
        self.assertEqual(_strip_times(ser["runs"]), _strip_times(par["runs"]))

    def test_internal_parallel_identical_to_serial(self):
        X, y = synthetic(n=40, d=50, seed=4, n_classes=3)
        ser = quiet(internal_cv.run_internal, X, y, "toy", TINY_CFG, n_runs=2, verbose=False,
                    eval_cfg=EVAL, n_procs=1)
        par = quiet(internal_cv.run_internal, X, y, "toy", TINY_CFG, n_runs=2, verbose=False,
                    eval_cfg=EVAL, n_procs=2)
        self.assertEqual(_strip_times(ser["runs"]), _strip_times(par["runs"]))


class TestInternalProtocol(unittest.TestCase):
    def test_selection_uses_all_samples_and_same_method_as_nested(self):
        X, y = synthetic(n=40, d=50, seed=5)
        seen = []
        real = nested_cv.fit_fold_model

        def spy(X_, y_, seed, cfg, *a, **kw):
            seen.append((len(y_), seed))
            return real(X_, y_, seed, cfg, *a, **kw)

        with mock.patch.object(internal_cv, "fit_fold_model", spy):
            rec = quiet(internal_cv.run_internal_one, X, y, 2, TINY_CFG, eval_cfg=EVAL)
        self.assertEqual(seen, [(40, 2000)])          # یک بار، روی همه‌ی نمونه‌ها، seed = 1000·r
        self.assertEqual(rec["protocol"], "internal-cv")
        self.assertEqual(len(rec["loocv"]["y_pred"]), 40)
        self.assertEqual(len(rec["cv"]["accuracy_per_repeat"]), EVAL["cv_repeats"])
        self.assertAlmostEqual(rec["cv"]["accuracy"], np.mean(rec["cv"]["accuracy_per_repeat"]))
        acc = np.mean(np.asarray(rec["loocv"]["y_pred"]) == y)
        self.assertAlmostEqual(rec["loocv"]["accuracy"], acc)

    def test_loocv_uses_groups_with_replicates(self):
        X, y = synthetic(n=30, d=20, seed=6)
        groups = np.arange(30)
        groups[1] = groups[0]
        out = internal_cv.evaluate_subset_loocv(X, y, ["g0", "g1", "g2"],
                                                {"kernel": "linear", "C": 1.0}, groups=groups)
        self.assertEqual(out["scheme"], "leave-one-group-out")

    def test_checkpoint_separate_from_nested_and_resumable(self):
        X, y = synthetic(n=40, d=50, seed=7)
        with tempfile.TemporaryDirectory() as d:
            a = quiet(internal_cv.run_internal, X, y, "toy", TINY_CFG, n_runs=1, eval_cfg=EVAL,
                      checkpoint_dir=d, verbose=False)
            files = os.listdir(d)
            self.assertEqual(len(files), 1)
            self.assertTrue(files[0].startswith("internal-cv_toy_"))
            with open(os.path.join(d, files[0]), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["protocol"], "internal-cv")
            b = quiet(internal_cv.run_internal, X, y, "toy", TINY_CFG, n_runs=2, eval_cfg=EVAL,
                      checkpoint_dir=d, verbose=False)
            self.assertEqual(_strip_times(a["runs"][0]), _strip_times(b["runs"][0]))
            self.assertEqual([r["run"] for r in b["runs"]], [1, 2])
        self.assertNotEqual(internal_cv.internal_cfg_hash(TINY_CFG, nested_cv.RIMELF_Optimizer, EVAL),
                            nested_cv._cfg_hash(TINY_CFG, "shap", nested_cv.RIMELF_Optimizer, None))

    def test_summary_keys(self):
        X, y = synthetic(n=40, d=50, seed=8)
        res = quiet(internal_cv.run_internal, X, y, "toy", TINY_CFG, n_runs=2, eval_cfg=EVAL,
                    verbose=False)
        s = res["summary"]
        for k in ("cv_accuracy_mean", "cv_auc_mean", "loocv_accuracy_mean", "n_genes_mean"):
            self.assertIn(k, s)
        self.assertNotIn("loocv_auc_mean", s)


if __name__ == "__main__":
    unittest.main()
