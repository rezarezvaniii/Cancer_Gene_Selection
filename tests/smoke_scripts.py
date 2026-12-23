"""
تست دود (smoke) همه‌ی اسکریپت‌های قابل‌اجرای پروژه روی داده‌ی واقعی، با بودجه‌ی جستجوی خیلی کم و
خروجی در یک پوشه‌ی موقت (هیچ فایلی در outputs*/ پروژه نوشته نمی‌شه).

هدف: هیچ ImportError/خطای اجرایی نباشه و همه‌ی مسیرها از پروتکل nested استفاده کنن.
اعدادی که این اسکریپت چاپ می‌کنه (به‌خاطر بودجه‌ی کم) برای مقاله نیستن.

اجرا (از ریشه‌ی پروژه):
    python tests/smoke_scripts.py
"""

import os
import sys
import tempfile
import time
import traceback

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import main as main_mod                      # noqa: E402
import run_ablation                          # noqa: E402
import test_algorithm_swap                   # noqa: E402
import test_fixed_gene_count                 # noqa: E402
import probe_pool_size                       # noqa: E402
import plot_convergence                      # noqa: E402
import generate_shap_explainability          # noqa: E402
import sanity_permutation_test               # noqa: E402

QUICK = main_mod.QUICK_CFG


def run(name, fn):
    t = time.time()
    try:
        fn()
        print(f"\n✅ SMOKE OK   {name}  ({time.time() - t:.0f}s)\n")
        return True
    except BaseException:
        traceback.print_exc()
        print(f"\n❌ SMOKE FAIL {name}\n")
        return False


def main():
    tmp = tempfile.mkdtemp(prefix="shap_rime_smoke_")
    print(f"output dir: {tmp}")
    ok = {}

    def _main():
        main_mod.main(["SRBCT.arff", "--runs", "1", "--quick", "--output-dir", tmp])
        s = pd.read_csv(os.path.join(tmp, "summary.csv"))
        from src.nested_cv import PROTOCOL_VERSION
        assert (s["Protocol"] == f"nested-v{PROTOCOL_VERSION}").all(), s
        assert "auc_fold_level (mean ± std over all R×K outer folds)" in s.columns
        pr = pd.read_csv(os.path.join(tmp, "per_run_results.csv"))
        assert {"auc", "auc_fold_std", "n_auc_folds_valid", "n_auc_folds_invalid"} <= set(pr.columns)
        # بازبینی‌پذیری: پیش‌بینی‌های Outer Test ذخیره‌شده معیارهای گزارش‌شده رو بازتولید می‌کنن
        import glob
        import json
        from src.nested_cv import verify_run_record, CHECKPOINT_SCHEMA
        (ck_path,) = glob.glob(os.path.join(tmp, "run_checkpoints", "nested_SRBCT.arff_full_*.json"))
        with open(ck_path, encoding="utf-8") as fh:
            ck = json.load(fh)
        assert ck["checkpoint_schema"] == CHECKPOINT_SCHEMA and ck["replicate_groups"], ck.keys()
        for r in ck["runs"]:
            verify_run_record(r)
        preds = pd.read_csv(os.path.join(tmp, "outer_test_predictions_SRBCT.arff.csv"))
        assert len(preds) == 83 and preds["sample_index"].nunique() == 83, len(preds)
        assert {"decision_0", "decision_3", "y_true_name", "genes", "kernel"} <= set(preds.columns)
        assert abs((preds.y_true == preds.y_pred).mean() - pr["accuracy"].iloc[0]) < 1e-6
        # گروه نمونه‌ی تکراری (ردیف ۹ و ۷۲) در یک fold بیرونی
        assert preds.set_index("sample_index").loc[[9, 72], "outer_fold"].nunique() == 1
    ok["main.py (SRBCT, replicate pair)"] = run("main.py", _main)

    ok["run_ablation.py"] = run("run_ablation.py", lambda: run_ablation.main(
        ["Colon.arff", "--runs", "1", "--quick", "--output-dir", tmp]))

    def _swap():
        test_algorithm_swap.LIGHT_CFG = QUICK
        test_algorithm_swap.OUT_DIR = tmp
        test_algorithm_swap.DATASETS_TO_TEST = ["Colon.arff"]
        test_algorithm_swap.main(["RIME-LF"])
    ok["test_algorithm_swap.py"] = run("test_algorithm_swap.py", _swap)

    def _fixed():
        test_fixed_gene_count.CFG = QUICK
        test_fixed_gene_count.OUT_DIR = tmp
        test_fixed_gene_count.main(["Colon.arff", "--runs", "1"])
    ok["test_fixed_gene_count.py"] = run("test_fixed_gene_count.py", _fixed)

    def _probe():
        probe_pool_size.CFG = QUICK
        probe_pool_size.OUT_DIR = tmp
        probe_pool_size.DATASETS = ["Colon.arff"]
        probe_pool_size.main(["--runs", "1"])
    ok["probe_pool_size.py"] = run("probe_pool_size.py", _probe)

    def _conv():
        plot_convergence.N_AGENTS = 6
        plot_convergence.MAX_ITER = 4
        plot_convergence.SEARCH_CV_REPEATS = 1
        plot_convergence.main(["Colon.arff", "--out-dir", tmp])
    ok["plot_convergence.py"] = run("plot_convergence.py", _conv)

    def _shap():
        out = generate_shap_explainability.main(["SRBCT.arff", "--out-dir", tmp])
        assert not set(out["train_idx"]) & set(out["test_idx"])
    ok["generate_shap_explainability.py"] = run("generate_shap_explainability.py", _shap)

    def _perm():
        res = sanity_permutation_test.main(["Colon.arff", "--runs", "1", "--quick",
                                            "--output-dir", tmp])
        assert res["summary"]["balanced_accuracy_mean"] < 0.75
    ok["sanity_permutation_test.py"] = run("sanity_permutation_test.py", _perm)

    print("\n" + "=" * 60)
    for k, v in ok.items():
        print(f"{'PASS' if v else 'FAIL'}  {k}")
    print(f"outputs: {tmp}")
    sys.exit(0 if all(ok.values()) else 1)


if __name__ == "__main__":
    main()
