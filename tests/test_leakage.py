"""
تست‌های نشت اطلاعات (Data Leakage) برای پایپ‌لاین SHAP-RIME-LF.

اجرا (از ریشه‌ی پروژه):
    python -m unittest discover -s tests -v

همه‌ی تست‌ها روی داده‌ی مصنوعی کوچک و بودجه‌ی جستجوی خیلی کم اجرا می‌شن (چند دقیقه). تست
اجرای اسکریپت‌ها روی داده‌ی واقعی جداست: tests/smoke_scripts.py
"""

import ast
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import src.nested_cv as nested_cv                                   # noqa: E402
from src.data_loader import load_and_clean_data                     # noqa: E402
from src.preprocessing import FoldPreprocessor, find_replicate_groups  # noqa: E402
from src.optimizers.common import (FitnessCache, stratified_splits, make_model,  # noqa: E402
                                   evaluate_final_subset, evaluate_topk_subset)
from src.optimizers.rime_lf_optimizer import RIMELF_Optimizer       # noqa: E402
from src import model_selector                                      # noqa: E402

TINY_CFG = dict(outer_folds=5, top_n=15, n_agents=8, max_iter=4, patience=3, penalty_coef=0.001,
                search_cv_splits=3, search_cv_repeats=1, n_jobs=1)


def synthetic(n=60, d=120, signal=1.5, seed=0, n_classes=2):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = np.arange(n) % n_classes
    for c in range(1, n_classes):
        X[y == c, (c - 1) * 3:(c - 1) * 3 + 3] += signal
    X = pd.DataFrame(X, columns=[f"g{i}" for i in range(d)])
    return X, y


def quiet(fn, *a, **kw):
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **kw)


# ======================================================================================
class TestDataLoader(unittest.TestCase):
    def _write_arff(self, d):
        path = os.path.join(d, "toy.arff")
        lines = ["@RELATION toy", "@ATTRIBUTE g1 REAL", "@ATTRIBUTE g1 REAL", "@ATTRIBUTE const REAL",
                 "@ATTRIBUTE g3 REAL", "@ATTRIBUTE class {a,b}", "@DATA"]
        rows = ["1.0,10,5,?,a", "2.0,20,5,3,a", "3.0,30,5,4,b", "4.0,40,5,5,b",
                "5.0,50,5,6,a", "6.0,60,5,7,b"]
        with open(path, "w") as f:
            f.write("\n".join(lines + rows) + "\n")
        return path

    def test_global_scaling_is_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            path = self._write_arff(d)
            with self.assertRaises(ValueError):
                quiet(load_and_clean_data, path, scale=True)

    def test_loader_returns_raw_unprocessed_data_with_unique_names(self):
        with tempfile.TemporaryDirectory() as d:
            X, y, classes = quiet(load_and_clean_data, self._write_arff(d))
        self.assertTrue(X.columns.is_unique)
        self.assertEqual(list(X.columns), ["g1", "g1__dup1", "const", "g3"])
        self.assertIn("const", X.columns)                 # ژن ثابت قبل از split حذف نمی‌شه
        self.assertTrue(np.isnan(X.loc[0, "g3"]))         # NaN قبل از split پر نمی‌شه
        np.testing.assert_allclose(X["g1__dup1"].to_numpy(), [10, 20, 30, 40, 50, 60])  # بدون scaling
        np.testing.assert_array_equal(y, [0, 0, 1, 1, 0, 1])


# ======================================================================================
class TestFoldPreprocessor(unittest.TestCase):
    def test_statistics_come_only_from_train(self):
        rng = np.random.default_rng(1)
        tr = pd.DataFrame(rng.normal(5, 2, size=(20, 4)), columns=list("abcd"))
        te = pd.DataFrame(rng.normal(1e6, 1e5, size=(5, 4)), columns=list("abcd"))  # تست «سمی»
        p = FoldPreprocessor().fit(tr)
        np.testing.assert_allclose(p.mean_.to_numpy(), tr.mean().to_numpy())
        np.testing.assert_allclose(p.scale_.to_numpy(), tr.std(ddof=0).to_numpy())
        np.testing.assert_allclose(p.transform(te).to_numpy(),
                                   ((te - tr.mean()) / tr.std(ddof=0)).to_numpy())
        z = p.transform(tr)
        np.testing.assert_allclose(z.mean().to_numpy(), 0, atol=1e-12)
        np.testing.assert_allclose(z.std(ddof=0).to_numpy(), 1, atol=1e-12)

    def test_constant_and_empty_columns_judged_on_train_only(self):
        tr = pd.DataFrame({"const_tr": [1.0] * 6, "nan_tr": [np.nan] * 6,
                           "ok": [1.0, 2, 3, 4, 5, 6]})
        te = pd.DataFrame({"const_tr": [9.0, -9.0], "nan_tr": [1.0, 2.0], "ok": [np.nan, 7.0]})
        p = FoldPreprocessor().fit(tr)
        self.assertEqual(list(p.columns_), ["ok"])
        out = p.transform(te)
        self.assertEqual(list(out.columns), ["ok"])
        self.assertAlmostEqual(out.iloc[0, 0], 0.0)   # NaN تست با میانگین train پر می‌شه → z=0

    def test_imputation_uses_train_mean(self):
        tr = pd.DataFrame({"a": [1.0, np.nan, 3.0, 5.0]})
        p = FoldPreprocessor().fit(tr)
        self.assertAlmostEqual(p.mean_["a"], 3.0)


# ======================================================================================
class TestReplicatesAndSplits(unittest.TestCase):
    def test_replicate_detection(self):
        X, _ = synthetic(n=40, d=200)
        self.assertEqual(len(np.unique(find_replicate_groups(X))), 40)   # بدون مثبت کاذب
        X.iloc[30] = X.iloc[4] * 1.02 + 0.1      # کپی با تبدیل خطی (مثل SRBCT)
        X.iloc[31] = X.iloc[7]                    # کپی دقیق
        g = find_replicate_groups(X)
        self.assertEqual(g[30], g[4])
        self.assertEqual(g[31], g[7])
        self.assertEqual(len(np.unique(g)), 38)

    def test_outer_split_unchanged_without_replicates(self):
        _, y = synthetic(n=50)
        new = nested_cv.outer_splits(y, 5, 3000, None)
        old = list(StratifiedKFold(5, shuffle=True, random_state=3000).split(np.zeros(50), y))
        for (a, b), (c, d) in zip(new, old):
            np.testing.assert_array_equal(a, c)
            np.testing.assert_array_equal(b, d)

    def test_groups_never_straddle_outer_or_inner_splits(self):
        X, y = synthetic(n=60)
        X.iloc[50] = X.iloc[2] * 0.99 + 0.3      # همون کلاس (هر دو اندیس زوج → کلاس ۰)
        X.iloc[51] = X.iloc[3]                    # همون کلاس ۱
        groups = find_replicate_groups(X)
        for seed in (1000, 2000, 3000):
            for tr, te in nested_cv.outer_splits(y, 5, seed, groups):
                nested_cv.check_split(tr, te, groups)
                self.assertEqual(len(set(tr) | set(te)), 60)
                for itr, ite in stratified_splits(y[tr], 3, 2, 42, groups[tr]):
                    self.assertFalse(set(groups[tr][itr]) & set(groups[tr][ite]))

    def test_check_split_detects_overlap(self):
        with self.assertRaises(AssertionError):
            nested_cv.check_split([0, 1, 2], [2, 3])
        with self.assertRaises(AssertionError):
            nested_cv.check_split([0, 1], [2, 3], groups=np.array([0, 1, 1, 2]))


# ======================================================================================
class TestInnerCV(unittest.TestCase):
    def test_fitness_uses_per_fold_scaling_and_paper_formula(self):
        X, y = synthetic(n=40, d=10)
        X = X * 7 + 3                       # داده‌ی استانداردنشده
        cfg = {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": None}
        cache = FitnessCache(X, y, cfg, penalty_coef=0.01, n_features_total=10, cv_splits=4,
                             cv_repeats=2)
        cols = [0, 1, 2, 5]
        accs = []
        for tr, te in stratified_splits(y, 4, 2, 42):
            m = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale",
                                                    random_state=42, tol=1e-4))
            # بدون NaN/ستون ثابت، FoldPreprocessor همون z-score StandardScaler (ddof=0) رو می‌ده
            m.fit(X.iloc[tr, cols], y[tr])
            accs.append(m.score(X.iloc[te, cols], y[te]))
        expected = np.mean(accs) - 0.01 * len(cols) / 10
        self.assertAlmostEqual(cache._score_one(tuple(cols)), expected, places=12)
        self.assertIsInstance(make_model(cfg).steps[0][1], FoldPreprocessor)


# ======================================================================================
class TestOuterTestIsolation(unittest.TestCase):
    """قانون اصلی: Outer Test در هیچ مرحله‌ای از یادگیری استفاده نشه."""

    def test_no_outer_test_row_reaches_any_learning_step(self):
        X, y = synthetic(n=50, d=80)
        seen = []          # (stage, set(index labels))
        current = {}

        real_check = nested_cv.check_split

        def spy_check(train_idx, test_idx, groups=None):
            current["test"] = set(np.asarray(test_idx).tolist())
            current["train"] = set(np.asarray(train_idx).tolist())
            return real_check(train_idx, test_idx, groups)

        def record(stage, data):
            rows = set(pd.DataFrame(data).index.tolist())
            seen.append((stage, rows))
            self.assertFalse(rows & current["test"], f"{stage} saw outer-test rows")
            self.assertTrue(rows <= current["train"], f"{stage} saw rows outside outer-train")

        real_fit = FoldPreprocessor.fit
        real_shap = nested_cv.get_kSV_features
        real_kernel = nested_cv.auto_select_kernel
        real_model = nested_cv.make_model

        def spy_fit(self_, X_train, y_=None):
            # fit های CV داخلی ndarray می‌گیرن (اونا رو تست poison پایین پوشش می‌ده)
            if isinstance(X_train, pd.DataFrame):
                record("preprocessing", X_train)
            return real_fit(self_, X_train, y_)

        def spy_shap(X_, y_, **kw):
            record("shap", X_)
            self.assertEqual(len(y_), len(X_))
            return real_shap(X_, y_, **kw)

        def spy_kernel(X_, y_, **kw):
            record("kernel", X_)
            return real_kernel(X_, y_, **kw)

        class SpyOptimizer(RIMELF_Optimizer):
            def __init__(s, X_, y_, **kw):
                record("optimizer", X_)
                super().__init__(X_, y_, **kw)

        def spy_model(svm_cfg):
            m = real_model(svm_cfg)
            orig = m.fit

            def fit(Xf, yf):
                record("final_model", Xf)
                return orig(Xf, yf)
            m.fit = fit
            return m

        with mock.patch.object(nested_cv, "check_split", spy_check), \
             mock.patch.object(FoldPreprocessor, "fit", spy_fit), \
             mock.patch.object(nested_cv, "get_kSV_features", spy_shap), \
             mock.patch.object(nested_cv, "auto_select_kernel", spy_kernel), \
             mock.patch.object(nested_cv, "make_model", spy_model):
            res = quiet(nested_cv.run_one, X, y, 1, TINY_CFG, optimizer_class=SpyOptimizer,
                        verbose=False)

        stages = [s for s, _ in seen]
        for st in ("shap", "kernel", "optimizer", "final_model"):
            self.assertEqual(stages.count(st), res["n_outer_folds"], st)
        # Outer-level: یک بار برای ورودی SHAP + یک بار داخل Pipeline مدل نهایی، در هر fold
        self.assertEqual(stages.count("preprocessing"), 2 * res["n_outer_folds"])

    def test_poisoned_outer_test_never_reaches_any_fit(self):
        """Outer Test با مقدار ۱e6 «مسموم» می‌شه؛ هیچ fit ای (پیش‌پردازش بیرونی و همه‌ی fit های
        CV داخلی، SHAP، کرنل، بهینه‌ساز، مدل نهایی) نباید مقداری با این بزرگی ببینه."""
        X, y = synthetic(n=50, d=60, seed=8)
        tr, te = nested_cv.outer_splits(y, 5, 1000, None)[0]
        Xp = X.copy()
        Xp.iloc[te] = 1e6
        fits = {"df": 0, "ndarray": 0}
        real_fit = FoldPreprocessor.fit

        def spy_fit(self_, X_, y_=None):
            fits["df" if isinstance(X_, pd.DataFrame) else "ndarray"] += 1
            self.assertLess(np.nanmax(np.abs(np.asarray(X_, dtype=float))), 1e5,
                            "an outer-test row reached a preprocessing fit")
            return real_fit(self_, X_, y_)

        with mock.patch.object(FoldPreprocessor, "fit", spy_fit):
            out = quiet(nested_cv._run_fold, Xp, y, tr, te, 1000, TINY_CFG, "shap",
                        RIMELF_Optimizer, None)
        self.assertGreater(fits["ndarray"], 0)     # fit های CV داخلی هم بررسی شدن
        self.assertEqual(fits["df"], 2)
        self.assertEqual(len(out["y_pred"]), len(te))

    def test_learning_is_invariant_to_outer_test_content(self):
        """اگه X و y نمونه‌های تست رو کاملاً عوض کنیم، هیچ چیزِ یادگرفته‌شده نباید عوض بشه."""
        X, y = synthetic(n=50, d=80, seed=3)
        tr, te = nested_cv.outer_splits(y, 5, 1000, None)[0]
        rng = np.random.default_rng(9)
        X2, y2 = X.copy(), y.copy()
        X2.iloc[te] = rng.normal(1e3, 50, size=(len(te), X.shape[1]))
        y2[te] = 1 - y2[te]

        a = quiet(nested_cv._run_fold, X, y, tr, te, 1000, TINY_CFG, "shap", RIMELF_Optimizer, None)
        b = quiet(nested_cv._run_fold, X2, y2, tr, te, 1000, TINY_CFG, "shap", RIMELF_Optimizer, None)
        for k in ("genes", "svm_cfg", "inner_search_fitness", "history", "n_fitness_evals",
                  "n_features_after_preprocessing"):
            self.assertEqual(a[k], b[k], k)

    def test_fit_fold_model_has_no_test_argument(self):
        import inspect
        params = inspect.signature(nested_cv.fit_fold_model).parameters
        self.assertFalse([p for p in params if "test" in p.lower()])


# ======================================================================================
class TestInnerFoldPreprocessing(unittest.TestCase):
    """پیش‌پردازش هر fold داخلی فقط روی Inner Train همون fold fit می‌شه."""
    CFG = {"kernel": "linear", "C": 1.0, "gamma": "scale", "class_weight": None}

    def _data(self, n=40, d=6, seed=0):
        X, y = synthetic(n=n, d=d, seed=seed)
        X = X * 3 + 10
        X.iloc[:, 0] = np.arange(n, dtype=float)       # ستون شناسه: هر ردیف رو یکتا مشخص می‌کنه
        return X, y

    def _spy(self, sink):
        real_fit = FoldPreprocessor.fit

        def spy_fit(self_, X_, y_=None):
            A = np.asarray(X_, dtype=float)
            res = real_fit(self_, X_, y_)
            sink.append({"ids": set(A[:, 0].astype(int).tolist()), "n": len(A),
                         "keep": res.keep_idx_.copy(), "mean": np.asarray(res.mean_).copy(),
                         "scale": np.asarray(res.scale_).copy(),
                         "n_const": res.n_dropped_constant_})
            return res
        return mock.patch.object(FoldPreprocessor, "fit", spy_fit)

    def test_fitness_preprocessor_fitted_on_inner_train_only(self):
        X, y = self._data()
        cache = FitnessCache(X, y, self.CFG, 0.001, 6, cv_splits=4, cv_repeats=2)
        fits = []
        with self._spy(fits):
            cache._score_one((0, 1, 2))
        self.assertEqual(len(fits), len(cache.cv))
        for f, (itr, iva) in zip(fits, cache.cv):           # n_jobs=1 → به ترتیب split ها
            self.assertEqual(f["ids"], set(itr.tolist()))
            self.assertFalse(f["ids"] & set(iva.tolist()))

    def test_kernel_selection_preprocessor_fitted_on_inner_train_only(self):
        from src.optimizers.common import auto_select_kernel, adaptive_n_splits
        X, y = self._data(seed=1)
        fits = []
        with self._spy(fits):
            auto_select_kernel(X.iloc[:, :3], y, verbose=False, n_repeats=2)
        n_splits = adaptive_n_splits(y, max_splits=5)
        train_sets = {frozenset(tr.tolist()) for r in range(2)
                      for tr, _ in stratified_splits(y, n_splits, 1, 100 + r)}
        self.assertEqual(len(fits), 14 * 2 * n_splits)       # ۱۴ کانفیگ × ۲ تکرار × fold
        for f in fits:
            self.assertIn(frozenset(f["ids"]), train_sets)
            self.assertLess(f["n"], len(y))

    def test_changing_inner_validation_does_not_change_inner_parameters(self):
        X, y = self._data(seed=2)
        cache = FitnessCache(X, y, self.CFG, 0.001, 6, cv_splits=4, cv_repeats=1)
        itr0, iva0 = cache.cv[0]
        X2 = X.copy()
        X2.iloc[iva0, 1:] = np.random.default_rng(3).normal(1e4, 1e3, size=(len(iva0), 5))
        X2.iloc[iva0[0], 2] = np.nan
        cache2 = FitnessCache(X2, y, self.CFG, 0.001, 6, cv_splits=4, cv_repeats=1)
        a, b = [], []
        with self._spy(a):
            cache._score_one((0, 1, 2, 3))
        with self._spy(b):
            cache2._score_one((0, 1, 2, 3))
        for k in ("keep", "mean", "scale"):
            np.testing.assert_array_equal(a[0][k], b[0][k])
        sub = X.iloc[itr0, [0, 1, 2, 3]]
        np.testing.assert_allclose(a[0]["mean"], sub.mean().to_numpy())
        np.testing.assert_allclose(a[0]["scale"], sub.std(ddof=0).to_numpy())

    def test_columns_consistent_when_constant_only_in_inner_train(self):
        X, y = self._data(seed=4)
        cache = FitnessCache(X, y, self.CFG, 0.001, 6, cv_splits=4, cv_repeats=1)
        itr0, iva0 = cache.cv[0]
        X.iloc[itr0, 3] = 5.0                              # ثابت فقط در Inner Train fold اول
        X.iloc[iva0, 3] = np.linspace(-50, 50, len(iva0))
        cache = FitnessCache(X, y, self.CFG, 0.001, 6, cv_splits=4, cv_repeats=1)
        fits = []
        with self._spy(fits):
            fit_val = cache._score_one((1, 2, 3))
        self.assertGreater(fit_val, 0.0)                    # بدون خطا (ستون‌ها سازگار)
        self.assertEqual(fits[0]["n_const"], 1)
        p = FoldPreprocessor().fit(X.iloc[itr0, [1, 2, 3]].to_numpy())
        self.assertEqual(p.transform(X.iloc[iva0, [1, 2, 3]].to_numpy()).shape, (len(iva0), 2))

    def test_inner_imputation_uses_inner_train_mean(self):
        A = np.array([[1.0, 0], [3.0, 1], [np.nan, 2], [100.0, 3]])
        p = FoldPreprocessor().fit(A[:3])                   # ردیف آخر (validation) دخالتی نداره
        self.assertAlmostEqual(p.mean_[0], 2.0)
        self.assertAlmostEqual(p.transform(np.array([[np.nan, 1.0]]))[0, 0], 0.0)

    def test_pipeline_runs_end_to_end_with_missing_values(self):
        X, y = synthetic(n=50, d=60, seed=6)
        rng = np.random.default_rng(1)
        X = X.mask(rng.random(X.shape) < 0.05)
        X["all_nan_col"] = np.nan
        r = quiet(nested_cv.run_one, X, y, 1, TINY_CFG, verbose=False)
        self.assertTrue(0.0 <= r["accuracy"] <= 1.0)
        self.assertTrue(np.isfinite(r["auc"]))


# ======================================================================================
class TestFoldwiseAUC(unittest.TestCase):
    def test_binary_fold_auc_matches_sklearn(self):
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(0)
        y = np.array([0, 1] * 10)
        s = rng.normal(size=20) + y
        self.assertAlmostEqual(nested_cv.fold_auc(y, s, 2), roc_auc_score(y, s))
        self.assertAlmostEqual(nested_cv.fold_auc(y, 1000 * s - 7, 2), roc_auc_score(y, s))

    def test_multiclass_fold_auc_is_macro_ovr(self):
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(1)
        y = np.array([0, 1, 2] * 8)
        S = rng.normal(size=(24, 3)) + np.eye(3)[y]
        expected = np.mean([roc_auc_score((y == k).astype(int), S[:, k]) for k in range(3)])
        self.assertAlmostEqual(nested_cv.fold_auc(y, S, 3), expected)

    def test_undefined_auc_is_nan_not_replaced(self):
        self.assertTrue(np.isnan(nested_cv.fold_auc(np.zeros(5, int), np.arange(5.0), 2)))
        y = np.array([0, 1, 0, 1])                         # کلاس ۲ در تست این fold نیست
        self.assertTrue(np.isnan(nested_cv.fold_auc(y, np.ones((4, 3)), 3)))
        y = np.array([0, 1, 2, 0, 1, 2])                   # مدل کلاس ۲ رو در آموزش ندیده
        self.assertTrue(np.isnan(nested_cv.fold_auc(y, np.ones((6, 2)), 3, model_classes=[0, 1])))

    def test_aggregation_mean_std_and_counts(self):
        agg = nested_cv.aggregate_fold_auc([0.9, 0.8, np.nan, 1.0])
        self.assertAlmostEqual(agg["auc"], 0.9)
        self.assertAlmostEqual(agg["auc_fold_std"], np.std([0.9, 0.8, 1.0], ddof=1))
        self.assertEqual((agg["n_auc_folds_valid"], agg["n_auc_folds_invalid"]), (3, 1))
        empty = nested_cv.aggregate_fold_auc([np.nan, np.nan])
        self.assertTrue(np.isnan(empty["auc"]) and np.isnan(empty["auc_fold_std"]))
        self.assertEqual(empty["n_auc_folds_invalid"], 2)

    def test_foldwise_differs_from_pooled_when_scales_differ(self):
        """دو fold که هر کدوم کامل جدا می‌کنن (AUC=1) ولی مقیاس decision متفاوت دارن: AUC تجمیعی
        (روش قبلی) کمتر از ۱ می‌شه؛ fold-wise درست ۱ می‌ده."""
        from sklearn.metrics import roc_auc_score
        y1, s1 = np.array([0, 0, 1, 1]), np.array([-1.0, -0.5, 0.5, 1.0])
        y2, s2 = np.array([0, 0, 1, 1]), np.array([5.0, 6.0, 7.0, 8.0])
        pooled = roc_auc_score(np.r_[y1, y2], np.r_[s1, s2])
        agg = nested_cv.aggregate_fold_auc([nested_cv.fold_auc(y1, s1, 2),
                                            nested_cv.fold_auc(y2, s2, 2)])
        self.assertLess(pooled, 1.0)
        self.assertEqual(agg["auc"], 1.0)

    def _check_run_auc(self, n_classes):
        from sklearn.metrics import roc_auc_score
        X, y = synthetic(n=60, d=60, signal=1.0, seed=7, n_classes=n_classes)
        captured = []
        real = nested_cv._run_fold

        def spy(*a, **kw):
            f = real(*a, **kw)
            captured.append((np.asarray(f["test_idx"]), np.asarray(f["decision"])))
            return f
        with mock.patch.object(nested_cv, "_run_fold", spy):
            r = quiet(nested_cv.run_one, X, y, 2, TINY_CFG, verbose=False)
        manual = []
        for te, dec in captured:
            if n_classes == 2:
                manual.append(roc_auc_score(y[te], dec))
            else:
                manual.append(np.mean([roc_auc_score((y[te] == k).astype(int), dec[:, k])
                                       for k in range(n_classes)]))
        np.testing.assert_allclose(r["auc_folds"], manual)
        self.assertAlmostEqual(r["auc"], np.mean(manual))
        self.assertAlmostEqual(r["auc_fold_std"], np.std(manual, ddof=1))
        self.assertEqual(r["n_auc_folds_valid"], r["n_outer_folds"])
        return r

    def test_run_level_auc_binary(self):
        r = self._check_run_auc(2)
        self.assertGreaterEqual(r["sensitivity"], 0.0)     # معیارهای برچسبی همچنان هستن

    def test_run_level_auc_multiclass(self):
        self._check_run_auc(3)

    def test_summary_aggregates_fold_level_auc(self):
        runs = [{"auc": 0.8, "auc_folds": [0.7, 0.9], **{k: 0.5 for k in nested_cv.METRIC_KEYS
                                                         if k != "auc"}},
                {"auc": 0.9, "auc_folds": [0.9, np.nan], **{k: 0.5 for k in nested_cv.METRIC_KEYS
                                                            if k != "auc"}}]
        for r in runs:
            r.update(mean_n_genes=3, mean_inner_search_fitness=0.9, n_fitness_evals=1,
                     time_filter_s=0, time_svm_config_s=0, time_search_s=0, time_total_s=0)
        s = nested_cv.summarize(runs)
        self.assertAlmostEqual(s["auc_mean"], 0.85)
        self.assertAlmostEqual(s["auc_std"], np.std([0.8, 0.9], ddof=1))
        self.assertAlmostEqual(s["auc_fold_level_mean"], np.mean([0.7, 0.9, 0.9]))
        self.assertAlmostEqual(s["auc_fold_level_std"], np.std([0.7, 0.9, 0.9], ddof=1))
        self.assertEqual((s["auc_fold_level_n_valid"], s["auc_fold_level_n_invalid"]), (3, 1))

    def test_label_metrics_binary_and_multiclass_unchanged(self):
        m = nested_cv.compute_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), 2)
        self.assertAlmostEqual(m["sensitivity"], 1.0)      # recall کلاس ۱
        self.assertAlmostEqual(m["specificity"], 0.5)      # recall کلاس ۰
        self.assertAlmostEqual(m["accuracy"], 0.75)
        m3 = nested_cv.compute_metrics(np.array([0, 1, 2, 2]), np.array([0, 1, 2, 1]), 3)
        self.assertAlmostEqual(m3["sensitivity"], np.mean([1, 1, 0.5]))
        self.assertNotIn("auc", m3)


# ======================================================================================
class TestEndToEnd(unittest.TestCase):
    def test_random_labels_give_chance_accuracy(self):
        """کنترل منفی: با برچسب تصادفی، دقت Outer Test باید نزدیک شانس باشه (پروتکل قدیمی
        روی Colon با برچسب تصادفی ~۸۳٪ می‌داد)."""
        X, _ = synthetic(n=80, d=300, signal=0.0, seed=11)
        y = np.random.default_rng(5).permutation(np.arange(80) % 2)
        res = quiet(nested_cv.run_nested, X, y, "null", TINY_CFG, n_runs=3, verbose=False)
        acc = res["summary"]["accuracy_mean"]
        inner = res["summary"]["mean_inner_search_fitness_mean"]
        self.assertLess(acc, 0.70, f"outer-test accuracy on pure noise = {acc:.3f}")
        # فیتنس داخلی (انتخاب‌شده روی همون داده) خوش‌بینانه‌ست — دقیقاً چیزی که نباید گزارش بشه
        self.assertGreater(inner, acc)

    def test_real_signal_is_learned_and_results_reproducible(self):
        X, y = synthetic(n=60, d=150, signal=3.0, seed=2, n_classes=3)
        r1 = quiet(nested_cv.run_one, X, y, 1, TINY_CFG, verbose=False)
        r2 = quiet(nested_cv.run_one, X, y, 1, TINY_CFG, verbose=False)
        self.assertGreater(r1["accuracy"], 0.8)
        for k in nested_cv.METRIC_KEYS:
            self.assertEqual(r1[k], r2[k], k)
        self.assertEqual([f["genes"] for f in r1["folds"]], [f["genes"] for f in r2["folds"]])

    def test_replicates_and_top_k_mode(self):
        X, y = synthetic(n=50, d=60, seed=4)
        X.iloc[40] = X.iloc[0] * 1.01           # کپی
        res = quiet(nested_cv.run_nested, X, y, "rep", TINY_CFG, n_runs=1, top_k=4)
        self.assertTrue(all(f["n_genes"] == 4 for f in res["runs"][0]["folds"]))

    def test_checkpoint_hash_depends_on_protocol(self):
        h1 = nested_cv._cfg_hash(TINY_CFG, "shap", RIMELF_Optimizer, None)
        with mock.patch.object(nested_cv, "PROTOCOL_VERSION", 1):
            h0 = nested_cv._cfg_hash(TINY_CFG, "shap", RIMELF_Optimizer, None)
        self.assertNotEqual(h0, h1)


# ======================================================================================
class TestCheckpointAuditability(unittest.TestCase):
    """قالب چک‌پوینت ۲: پیش‌بینی‌های Outer Test هر fold ذخیره می‌شن و معیارها رو بازتولید می‌کنن."""

    AUDIT_DROP = ("dataset", "protocol_version", "run", "run_seed", "fold_seed", "outer_fold",
                  "n_outer_folds", "test_idx", "test_sample_ids", "y_true", "y_pred", "decision",
                  "model_classes", "audit_source")

    def _run_to_disk(self, d, n_classes=2, name="toy", seed=9):
        X, y = synthetic(n=60, d=60, signal=1.2, seed=seed, n_classes=n_classes)
        X.index = [f"S{i:03d}" for i in range(len(X))]          # شناسه‌ی نمونه ≠ موقعیت
        res = quiet(nested_cv.run_nested, X, y, name, TINY_CFG, n_runs=1, checkpoint_dir=d,
                    class_names=[f"c{k}" for k in range(n_classes)])
        path = [os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json")]
        self.assertEqual(len(path), 1)
        import json
        with open(path[0], encoding="utf-8") as fh:
            return X, y, res, path[0], json.load(fh)

    def _check_saved_predictions_reproduce_metrics(self, n_classes):
        from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                                     f1_score, matthews_corrcoef)
        with tempfile.TemporaryDirectory() as d:
            X, y, res, _, ck = self._run_to_disk(d, n_classes)
        self.assertEqual((ck["protocol_version"], ck["checkpoint_schema"]), (3, 2))
        self.assertEqual(ck["class_names"], [f"c{k}" for k in range(n_classes)])
        run = ck["runs"][0]
        self.assertEqual(run["folds"], res["runs"][0]["folds"])  # روی دیسک = در حافظه
        expected_splits = list(StratifiedKFold(5, shuffle=True, random_state=1000).split(X, y))
        pooled_true, pooled_pred = np.full(len(y), -1), np.full(len(y), -1)
        for k, f in enumerate(run["folds"]):
            # متادیتا
            self.assertEqual((f["dataset"], f["protocol_version"], f["run"], f["run_seed"],
                              f["fold_seed"], f["outer_fold"], f["audit_source"]),
                             ("toy", 3, 1, 1000, 1000 + k, k + 1, "recorded"))
            self.assertEqual(f["n_genes"], len(f["genes"]))
            self.assertTrue(set(f["genes"]) <= set(X.columns))
            self.assertIn("kernel", f["svm_cfg"])
            # همون split بیرونی قبلی؛ برچسب‌های درست از داده؛ شناسه‌ی نمونه‌ها
            np.testing.assert_array_equal(f["test_idx"], expected_splits[k][1])
            np.testing.assert_array_equal(f["y_true"], y[f["test_idx"]])
            self.assertEqual(f["test_sample_ids"], list(X.index[f["test_idx"]]))
            # بازتولید مستقل accuracy و AUC همین fold (فقط sklearn، نه کد پروژه)
            yt, yp = np.array(f["y_true"]), np.array(f["y_pred"])
            dec = np.array(f["decision"])
            self.assertEqual(accuracy_score(yt, yp), f["fold_test_accuracy"])
            if n_classes == 2:
                auc = roc_auc_score(yt, dec)
            else:
                auc = np.mean([roc_auc_score((yt == c).astype(int), dec[:, c])
                               for c in range(n_classes)])
            self.assertAlmostEqual(auc, f["fold_test_auc"], places=12)
            self.assertAlmostEqual(auc, run["auc_folds"][k], places=12)
            pooled_true[f["test_idx"]], pooled_pred[f["test_idx"]] = yt, yp
        self.assertTrue((pooled_true >= 0).all())
        # معیارهای run (تجمیع out-of-fold، بدون تغییر روش) از همین پیش‌بینی‌ها
        self.assertEqual(accuracy_score(pooled_true, pooled_pred), run["accuracy"])
        self.assertAlmostEqual(balanced_accuracy_score(pooled_true, pooled_pred),
                               run["balanced_accuracy"], places=12)
        self.assertAlmostEqual(f1_score(pooled_true, pooled_pred, average="macro"),
                               run["macro_f1"], places=12)
        self.assertAlmostEqual(matthews_corrcoef(pooled_true, pooled_pred), run["mcc"], places=12)
        self.assertAlmostEqual(np.mean(run["auc_folds"]), run["auc"], places=12)
        nested_cv.verify_run_record(run)

    def test_saved_predictions_reproduce_fold_accuracy_and_auc_binary(self):
        self._check_saved_predictions_reproduce_metrics(2)

    def test_saved_predictions_reproduce_fold_accuracy_and_auc_multiclass(self):
        self._check_saved_predictions_reproduce_metrics(3)

    def test_saved_predictions_are_those_of_the_final_fold_model(self):
        """y_pred / decision ذخیره‌شده = خروجی همون FoldModel ای که روی Outer Test ارزیابی شد."""
        X, y = synthetic(n=50, d=50, seed=12)
        models = []
        real = nested_cv.fit_fold_model

        def capture(*a, **kw):
            m = real(*a, **kw)
            models.append(m)
            return m
        with mock.patch.object(nested_cv, "fit_fold_model", capture):
            r = quiet(nested_cv.run_one, X, y, 1, TINY_CFG, verbose=False)
        self.assertEqual(len(models), len(r["folds"]))
        for m, f in zip(models, r["folds"]):
            pred, dec = m.predict(X.iloc[f["test_idx"]])
            np.testing.assert_array_equal(pred, f["y_pred"])
            np.testing.assert_array_equal(np.asarray(dec, dtype=float), f["decision"])
            self.assertEqual((m.genes, m.svm_cfg), (f["genes"], f["svm_cfg"]))

    def test_corrupted_predictions_are_detected(self):
        X, y = synthetic(n=50, d=50, seed=13)
        r = quiet(nested_cv.run_one, X, y, 1, TINY_CFG, verbose=False)
        import copy
        bad = copy.deepcopy(r)
        bad["folds"][0]["y_pred"][0] = 1 - bad["folds"][0]["y_pred"][0]
        with self.assertRaises(AssertionError):
            nested_cv.verify_run_record(bad)
        bad = copy.deepcopy(r)
        bad["folds"][1]["decision"] = list(-np.asarray(bad["folds"][1]["decision"]))
        with self.assertRaises(AssertionError):
            nested_cv.verify_run_record(bad)

    def test_schema1_checkpoint_upgraded_without_rerunning_search(self):
        """چک‌پوینت قدیمی v3 (بدون پیش‌بینی‌ها) دوباره استفاده می‌شه: فقط مدل نهایی هر fold بازسازی
        و با اعداد ثبت‌شده تطبیق داده می‌شه؛ هیچ نتیجه‌ای عوض نمی‌شه و جستجو دوباره اجرا نمی‌شه."""
        import json
        with tempfile.TemporaryDirectory() as d:
            X, y, res, path, ck = self._run_to_disk(d, 2, name="legacy")
            original = ck["runs"][0]
            legacy = json.loads(json.dumps(ck))
            legacy.pop("checkpoint_schema"), legacy.pop("class_names")
            for r in legacy["runs"]:
                for k in ("checkpoint_schema", "dataset", "n_classes"):
                    r.pop(k)
                for f in r["folds"]:
                    for k in self.AUDIT_DROP:
                        f.pop(k)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(legacy, fh)
            with mock.patch.object(nested_cv, "run_one",
                                   side_effect=AssertionError("search must not rerun")):
                res2 = quiet(nested_cv.run_nested, X, y, "legacy", TINY_CFG, n_runs=1,
                             checkpoint_dir=d)
            up = res2["runs"][0]
            for k in nested_cv.METRIC_KEYS + ["auc_folds", "auc_fold_std", "mean_n_genes"]:
                self.assertEqual(up[k], original[k], k)
            for f_up, f_orig in zip(up["folds"], original["folds"]):
                self.assertEqual(f_up["audit_source"], "reconstructed_final_model")
                for k in ("test_idx", "test_sample_ids", "y_true", "y_pred", "genes", "svm_cfg",
                          "fold_test_accuracy", "fold_test_auc", "outer_fold", "fold_seed"):
                    self.assertEqual(f_up[k], f_orig[k], k)
                np.testing.assert_allclose(f_up["decision"], f_orig["decision"], rtol=0, atol=1e-9)
            with open(path, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["checkpoint_schema"], 2)   # فایل ارتقا یافت
            backup = path[:-5] + ".schema1.bak.json"
            with open(backup, encoding="utf-8") as fh:
                self.assertEqual(json.load(fh), legacy)                 # نسخه‌ی اصلی دست‌نخورده

    def test_schema1_upgrade_refuses_mismatching_results(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            X, y, res, path, ck = self._run_to_disk(d, 2, name="legacy_bad")
            ck.pop("checkpoint_schema")
            for r in ck["runs"]:
                r.pop("checkpoint_schema")
                for f in r["folds"]:
                    for k in self.AUDIT_DROP:
                        f.pop(k)
            # نتیجه‌ی ثبت‌شده با مدل نهایی بازسازی‌شده نمی‌خونه (مثلاً کد/داده عوض شده)
            f = ck["runs"][0]["folds"][2]
            f["fold_test_accuracy"] = f["fold_test_accuracy"] - 1.0 / 12
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(ck, fh)
            with self.assertRaises(AssertionError):
                quiet(nested_cv.run_nested, X, y, "legacy_bad", TINY_CFG, n_runs=1,
                      checkpoint_dir=d)

    def test_incompatible_checkpoints_are_rejected(self):
        import json
        for field, value in (("protocol_version", 2), ("checkpoint_schema", 99),
                             ("dataset", "other.arff"), ("cfg_hash", "deadbeef00")):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as d:
                X, y, res, path, ck = self._run_to_disk(d, 2)
                ck[field] = value
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(ck, fh)
                with self.assertRaises(ValueError):
                    quiet(nested_cv.run_nested, X, y, "toy", TINY_CFG, n_runs=2, checkpoint_dir=d)
        with tempfile.TemporaryDirectory() as d:          # پیش‌بینی دست‌کاری‌شده در قالب ۲
            X, y, res, path, ck = self._run_to_disk(d, 2)
            f = ck["runs"][0]["folds"][0]
            f["y_pred"][0] = 1 - f["y_pred"][0]
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(ck, fh)
            with self.assertRaises(AssertionError):
                quiet(nested_cv.run_nested, X, y, "toy", TINY_CFG, n_runs=2, checkpoint_dir=d)

    def test_checkpoint_hash_unchanged_by_schema(self):
        """قالب ذخیره‌سازی روی نتایج اثری نداره، پس hash پیکربندی (و نام فایل چک‌پوینت‌های v3
        موجود، مثلاً outputs_protocol_v3_ovarian_colon) عوض نمی‌شه."""
        import main as main_mod
        h = nested_cv._cfg_hash(main_mod.CFG, "shap", RIMELF_Optimizer, None)
        self.assertEqual(h, "6b62b3c326")
        with mock.patch.object(nested_cv, "CHECKPOINT_SCHEMA", 7):
            self.assertEqual(nested_cv._cfg_hash(main_mod.CFG, "shap", RIMELF_Optimizer, None), h)

    def test_predictions_frame(self):
        with tempfile.TemporaryDirectory() as d:
            X, y, res, _, ck = self._run_to_disk(d, 3)
        df = nested_cv.predictions_frame(ck["runs"], ck["class_names"])
        self.assertEqual(len(df), len(y))
        self.assertEqual(sorted(df["sample_index"]), list(range(len(y))))
        self.assertTrue({"dataset", "protocol", "run", "run_seed", "outer_fold", "sample_id",
                         "y_true", "y_pred", "decision_0", "decision_2", "genes", "n_genes",
                         "kernel", "C", "audit_source"} <= set(df.columns))
        for k, g in df.groupby("outer_fold"):
            self.assertAlmostEqual((g.y_true == g.y_pred).mean(), g.fold_test_accuracy.iloc[0])


# ======================================================================================
class TestLegacyPathsDisabled(unittest.TestCase):
    def test_legacy_functions_raise(self):
        for fn in (model_selector.run_pipeline, evaluate_final_subset, evaluate_topk_subset):
            with self.assertRaises(RuntimeError):
                fn(None, None)

    def test_no_script_uses_a_leaky_call(self):
        """تحلیل ایستا روی همه‌ی فایل‌های .py پروژه."""
        allowed_shap_callers = {"src/nested_cv.py", "plot_convergence.py",
                                "generate_shap_explainability.py"}
        legacy = {"run_pipeline", "evaluate_final_subset", "evaluate_topk_subset"}
        problems = []
        for dirpath, dirnames, files in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in (".git", "data", "tests", "__pycache__")
                           and not d.startswith("outputs")]
            for fn in files:
                if not fn.endswith(".py"):
                    continue
                path = os.path.join(dirpath, fn)
                rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
                with open(path, encoding="utf-8") as fh:
                    src = fh.read()
                tree = ast.parse(src)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                        if name in legacy:
                            problems.append(f"{rel}: calls {name}")
                        if name == "get_kSV_features" and rel not in allowed_shap_callers:
                            problems.append(f"{rel}: calls get_kSV_features outside the nested protocol")
                        if name == "load_and_clean_data":
                            for kw in node.keywords:
                                if kw.arg == "scale" and not (isinstance(kw.value, ast.Constant)
                                                              and kw.value.value is False):
                                    problems.append(f"{rel}: load_and_clean_data(scale=...)")
                            if len(node.args) > 1:
                                problems.append(f"{rel}: load_and_clean_data positional scale")
                    if isinstance(node, ast.ImportFrom):
                        for a in node.names:
                            if a.name in legacy:
                                problems.append(f"{rel}: imports {a.name}")
                # اسکریپت‌هایی که خودشون SHAP صدا می‌زنن باید روی تقسیم بیرونی کار کنن
                if rel in allowed_shap_callers - {"src/nested_cv.py"}:
                    if "outer_splits" not in src or "FoldPreprocessor" not in src:
                        problems.append(f"{rel}: SHAP call not restricted to an outer-train split")
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
