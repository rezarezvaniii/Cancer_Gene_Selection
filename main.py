"""
اجرای اصلی SHAP-RIME-LF — ۳۰ اجرای مستقل برای هر دیتاست، با یکی از دو استراتژی ارزیابی:

  --protocol nested   (پیش‌فرض) استراتژی II: Nested / External CV — fold تست بیرونی کنار گذاشته
                      می‌شه و در هیچ مرحله‌ای از انتخاب ژن دیده نمی‌شه (src/nested_cv.py). برای مقایسه
                      با مقالاتی که مجموعه‌ی تست مستقل / nested CV دارن.
  --protocol internal استراتژی I: Internal CV — انتخاب ژن روی کل داده، سپس 10-fold CV و LOOCV روی
                      ژن‌های انتخاب‌شده (src/internal_cv.py). پروتکل مقاله‌ی پایه (Sahu et al.)؛ فقط
                      برای مقایسه‌ی هم‌شرایط با مقالاتی که همین پروتکل رو دارن.
  خروجی دو استراتژی در دو پوشه‌ی جدا نوشته می‌شه و هیچ‌وقت در یک جدول قاطی نمی‌شه.

  --procs N  اجرای هم‌زمان run ها در N پروسه (نتایج دقیقاً همون اجرای سریالی).

    python main.py --protocol internal --procs 12            # استراتژی I، همه‌ی دیتاست‌ها
    python main.py Colon.arff --protocol nested --procs 12   # استراتژی II

جزئیات پروتکل: src/nested_cv.py
    هر run (seed = 1000*r): تقسیم ۵-fold طبقه‌بندی‌شده؛ در هر fold، پیش‌پردازش (حذف ژن all-NaN /
    imputation / حذف ژن بدون واریانس / scaling)، فیلتر SHAP، انتخاب کرنل SVM و جستجوی RIME-LF
    فقط روی ۴ قسمت آموزشی انجام می‌شن و دقت روی قسمت پنجم (دیده‌نشده) سنجیده می‌شه.

اجرا:
    python main.py                      # همه‌ی دیتاست‌های DATASET_FILES
    python main.py Ovarian.arff         # فقط یک (یا چند) دیتاست
    python main.py Ovarian.arff --runs 1   # فقط ۱ run
    python main.py Colon.arff --runs 1 --quick --output-dir outputs_smoke   # تست دود (بودجه‌ی کم)

اجرا run به run چک‌پوینت می‌شه؛ اگه قطع شد، همون دستور رو دوباره بزنید، از همون‌جا ادامه می‌ده.
چک‌پوینت‌های پروتکل قدیمی (نسخه‌ی ۱) به‌خاطر hash متفاوت دوباره استفاده نمی‌شن.

خروجی‌ها (--output-dir، پیش‌فرض OUTPUT_DIR):
    summary.csv           میانگین ± انحراف معیار ۳۰ run برای هر معیار + زمان + تعداد ارزیابی
                          (auc = میانگین AUC های fold-level هر run، ± انحراف معیار بین run ها؛ و
                          auc_fold_level = میانگین ± انحراف معیار همه‌ی R×K AUC fold-level)
    per_run_results.csv   هر ۳۰ run جدا (برای Wilcoxon و جدول ضمیمه)
    gene_frequency_<ds>.csv  هر ژن در چند درصد از ۱۵۰ مدل fold انتخاب شده
    outer_test_predictions_<ds>.csv  پیش‌بینی Outer Test هر نمونه در هر run/fold (y_true، y_pred،
                          decision_function، ژن‌ها و کانفیگ SVM همون fold) — برای بازبینی و ROC
    run_checkpoints/      جزئیات کامل هر fold (ژن‌ها، کرنل، تاریخچه‌ی همگرایی، زمان‌ها، و
                          پیش‌بینی‌های Outer Test؛ قالب چک‌پوینت: nested_cv.CHECKPOINT_SCHEMA)
    ردیف‌های summary/per_run برای دیتاست‌هایی که در این اجرا نیستن حفظ می‌شن (ادغام، نه بازنویسی).
"""

import os
import sys
import argparse
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

from src.data_loader import load_and_clean_data
from src.nested_cv import (run_nested, gene_frequency, predictions_frame, METRIC_KEYS,
                           PROTOCOL_VERSION)
from src.model_selector import ALGORITHMS
from src import internal_cv


DATASET_FILES = [
    # ---- ۱۱ دیتاست میکروآرایه ----                      # نمونه / ژن / کلاس
    "Colon.arff",                      # Colon Tumor          62 /  2000 / 2
    "CNS.arff",                        # CNS                  60 /  7129 / 2
    "Ovarian.arff",                    # Ovarian             253 / 15154 / 2
    "Leukemia.arff",                   # ALL-AML              72 /  7129 / 2
    "Breast.arff",                     # Breast Cancer        97 / 24481 / 2
    "Prostate_Tumor.csv",              # Prostate Tumor      102 / 10509 / 2
    "MLL.arff",                        # MLL                  72 / 12582 / 3
    "Leukemia-3c.csv",                 # Leukemia-3c          72 /  7129 / 3
    "Leukemia_4c.csv",                 # Leukemia-4c          72 /  7129 / 4
    "SRBCT.arff",                      # SRBCT                83 /  2308 / 4
    "Lung_Cancer.xlsx",                # Lung Cancer         203 / 12600 / 5
    # ---- ۳ دیتاست Omic (CuMiDa) ----
    "Breast_GSE10797.arff",            # Breast (Omic)        66 / 22278 / 3
    "Lung_GSE18842.arff",              # Lung (Omic)          90 / 54676 / 2
    "Leukemia_GSE22529_U133A.arff",    # Leukemia (Omic)      52 / 22284 / 2
]

OUTPUT_DIR = "outputs_nested_30runs"             # استراتژی II (nested / external CV)
INTERNAL_OUTPUT_DIR = "outputs_internal_cv_30runs"  # استراتژی I (internal CV، پروتکل مقاله‌ی پایه)
ALGORITHM = "RIME-LF"
N_RUNS = 30

# بودجه‌ی جستجو — همون تنظیمات PAPER/MEDIUM قبلی (Table 3 مقاله)
CFG = {
    "outer_folds": 5,          # fold بیرونی (ارزیابی بی‌طرف)
    "top_n": 60,               # تعداد ژن فیلتر SHAP
    "n_agents": 80,
    "max_iter": 100,
    "patience": 20,
    "penalty_coef": 0.001,
    "search_cv_splits": 5,     # CV داخلی (فقط روی داده‌ی آموزشی) برای فیتنس جستجو
    "search_cv_repeats": 2,
    "n_jobs": -1,
}

# بودجه‌ی خیلی کم — فقط برای تست دود/اعتبارسنجی اجرای کد، نه برای نتایج مقاله
QUICK_CFG = {**CFG, "n_agents": 10, "max_iter": 8, "patience": 4, "search_cv_repeats": 1}


def _merge_csv(path, new_df, datasets, **to_csv_kw):
    """ردیف‌های دیتاست‌های این اجرا جایگزین می‌شن؛ بقیه‌ی ردیف‌های فایل قبلی حفظ می‌شن."""
    if os.path.exists(path):
        old = pd.read_csv(path)
        if "Dataset" in old.columns:
            old = old[~old["Dataset"].isin(datasets)]
            new_df = pd.concat([old, new_df], ignore_index=True)
    new_df.to_csv(path, index=False, **to_csv_kw)
    return new_df


def save_outputs(results, class_names, output_dir=OUTPUT_DIR):
    rows, per_run = [], []
    for ds, res in results.items():
        s = res["summary"]
        row = {"Dataset": ds, "Protocol": f"nested-v{PROTOCOL_VERSION}", "N Runs": s["n_runs"],
               "Classes": " / ".join(class_names[ds])}
        for k in METRIC_KEYS:
            scale = 1 if k in ("mcc", "auc") else 100
            row[k] = f"{s[f'{k}_mean'] * scale:.2f} ± {s[f'{k}_std'] * scale:.2f}"
        row["auc_fold_level (mean ± std over all R×K outer folds)"] = (
            f"{s['auc_fold_level_mean']:.3f} ± {s['auc_fold_level_std']:.3f}")
        row["auc_valid_folds"] = f"{s['auc_fold_level_n_valid']}/" \
            f"{s['auc_fold_level_n_valid'] + s['auc_fold_level_n_invalid']}"
        row["accuracy_max"] = f"{s['accuracy_max'] * 100:.2f}"
        row["accuracy_min"] = f"{s['accuracy_min'] * 100:.2f}"
        row["mean_selected_genes"] = f"{s['mean_n_genes_mean']:.1f}"
        row["inner_search_fitness (optimistic, NOT for reporting)"] = \
            f"{s['mean_inner_search_fitness_mean'] * 100:.2f}"
        row["fitness_evals_per_run"] = int(s["n_fitness_evals_mean"])
        row["time_shap_s_per_run"] = round(s["time_filter_s_mean"], 1)
        row["time_svm_config_s_per_run"] = round(s["time_svm_config_s_mean"], 1)
        row["time_search_s_per_run"] = round(s["time_search_s_mean"], 1)
        row["time_total_min_per_run"] = round(s["time_total_s_mean"] / 60, 2)
        rows.append(row)

        for r in res["runs"]:
            pr = {"Dataset": ds, "Protocol": f"nested-v{r.get('protocol_version', 1)}",
                  "Run": r["run"], "Seed": r["seed"]}
            for k in METRIC_KEYS:
                pr[k] = round(r[k], 6)
            pr["auc_fold_std"] = round(r["auc_fold_std"], 6)
            pr["n_auc_folds_valid"] = r["n_auc_folds_valid"]
            pr["n_auc_folds_invalid"] = r["n_auc_folds_invalid"]
            pr["per_class_recall"] = " / ".join(f"{v:.4f}" for v in r["per_class_recall"])
            pr["mean_n_genes"] = r["mean_n_genes"]
            pr["inner_search_fitness"] = round(r["mean_inner_search_fitness"], 6)
            pr["n_fitness_evals"] = r["n_fitness_evals"]
            pr["time_total_s"] = round(r["time_total_s"], 1)
            per_run.append(pr)

        freq, total = gene_frequency(res["runs"])
        pd.DataFrame([{"gene": g, "times_selected": c, "fraction_of_fold_models": round(p, 4)}
                      for g, c, p in freq]).to_csv(
            os.path.join(output_dir, f"gene_frequency_{ds}.csv"), index=False)
        predictions_frame(res["runs"], class_names[ds]).to_csv(
            os.path.join(output_dir, f"outer_test_predictions_{ds}.csv"), index=False)

    datasets = list(results)
    summary = _merge_csv(os.path.join(output_dir, "summary.csv"), pd.DataFrame(rows), datasets,
                         encoding="utf-8-sig")
    _merge_csv(os.path.join(output_dir, "per_run_results.csv"), pd.DataFrame(per_run), datasets)
    return summary


def save_internal_outputs(results, class_names, output_dir=INTERNAL_OUTPUT_DIR):
    """خروجی استراتژی I (internal CV) — فایل‌ها و ستون‌ها با پیشوند/اسم پروتکل، جدا از استراتژی II."""
    rows, per_run = [], []
    for ds, res in results.items():
        s = res["summary"]
        row = {"Dataset": ds, "Protocol": f"{internal_cv.PROTOCOL_NAME}-v{internal_cv.INTERNAL_PROTOCOL_VERSION}",
               "N Runs": s["n_runs"], "Classes": " / ".join(class_names[ds])}
        for part, keys in (("cv", METRIC_KEYS), ("loocv", internal_cv.LABEL_METRICS)):
            for k in keys:
                if f"{part}_{k}_mean" not in s:
                    continue
                scale = 1 if k in ("mcc", "auc") else 100
                row[f"{part}_{k}"] = f"{s[f'{part}_{k}_mean'] * scale:.2f} ± {s[f'{part}_{k}_std'] * scale:.2f}"
            if f"{part}_accuracy_max" in s:
                row[f"{part}_accuracy_max"] = f"{s[f'{part}_accuracy_max'] * 100:.2f}"
                row[f"{part}_accuracy_min"] = f"{s[f'{part}_accuracy_min'] * 100:.2f}"
        row["mean_selected_genes"] = f"{s['n_genes_mean']:.1f} ± {s['n_genes_std']:.1f}"
        row["search_fitness"] = f"{s['inner_search_fitness_mean'] * 100:.2f}"
        row["time_total_min_per_run"] = round(s["time_total_s_mean"] / 60, 2)
        rows.append(row)
        for r in res["runs"]:
            pr = {"Dataset": ds, "Protocol": row["Protocol"], "Run": r["run"], "Seed": r["seed"]}
            for k in METRIC_KEYS:
                pr[f"cv_{k}"] = round(r["cv"][k], 6)
            pr["cv_accuracy_repeat_std"] = round(r["cv"]["accuracy_repeat_std"], 6)
            if r.get("loocv"):
                for k in internal_cv.LABEL_METRICS:
                    pr[f"loocv_{k}"] = round(r["loocv"][k], 6)
            pr["n_genes"] = r["n_genes"]
            pr["genes"] = ";".join(r["genes"])
            pr["kernel"] = r["svm_cfg"].get("kernel")
            pr["C"] = r["svm_cfg"].get("C")
            pr["class_weight"] = r["svm_cfg"].get("class_weight")
            pr["search_fitness"] = round(r["inner_search_fitness"], 6)
            pr["time_total_s"] = round(r["time_total_s"], 1)
            per_run.append(pr)
        pd.DataFrame([{"gene": g, "times_selected": c, "fraction_of_runs": round(p, 4)}
                      for g, c, p in internal_cv.gene_frequency_internal(res["runs"])]).to_csv(
            os.path.join(output_dir, f"gene_frequency_{ds}.csv"), index=False)
    datasets = list(results)
    summary = _merge_csv(os.path.join(output_dir, "summary.csv"), pd.DataFrame(rows), datasets,
                         encoding="utf-8-sig")
    _merge_csv(os.path.join(output_dir, "per_run_results.csv"), pd.DataFrame(per_run), datasets)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", help="اسم فایل دیتاست‌ها (پیش‌فرض: همه)")
    ap.add_argument("--runs", type=int, default=N_RUNS)
    ap.add_argument("--protocol", choices=["nested", "internal"], default="nested",
                    help="nested = استراتژی II (تست کنار گذاشته)، internal = استراتژی I (پروتکل مقاله‌ی پایه)")
    ap.add_argument("--procs", type=int, default=1, help="تعداد پروسه برای اجرای هم‌زمان run ها")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--quick", action="store_true",
                    help="بودجه‌ی خیلی کم برای تست اجرای کد (نتایجش برای مقاله نیست)")
    args = ap.parse_args(argv)

    cfg = QUICK_CFG if args.quick else CFG
    files = args.datasets or DATASET_FILES
    internal = args.protocol == "internal"
    out_dir = args.output_dir or (INTERNAL_OUTPUT_DIR if internal else OUTPUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    ckpt_dir = os.path.join(out_dir, "run_checkpoints")

    results, class_names = {}, {}
    summary_df = None
    for filename in files:
        filepath = f"data/{filename}"
        if not os.path.exists(filepath):
            print(f"❌ '{filepath}' پیدا نشد — رد شد.")
            continue
        scheme = (internal_cv.LABEL if internal else
                  f"Strategy II: {cfg['outer_folds']}-fold nested (external) CV")
        print("\n" + "=" * 70 + f"\n🚀 {filename}  ({args.runs} runs | {scheme})\n" + "=" * 70, flush=True)
        try:
            X, y, classes = load_and_clean_data(filepath)   # داده‌ی خام: هیچ پیش‌پردازشی روی کل داده
            class_names[filename] = [str(c) for c in classes]
            if internal:
                results[filename] = internal_cv.run_internal(
                    X, y, filename, cfg, n_runs=args.runs, optimizer_class=ALGORITHMS[ALGORITHM],
                    checkpoint_dir=ckpt_dir, class_names=class_names[filename], n_procs=args.procs,
                )
                summary_df = save_internal_outputs(results, class_names, out_dir)
                s = results[filename]["summary"]
                print(f"\n✅ {filename} [Strategy I]: 10-fold CV ACC = {s['cv_accuracy_mean'] * 100:.2f} ± "
                      f"{s['cv_accuracy_std'] * 100:.2f} | LOOCV ACC = {s['loocv_accuracy_mean'] * 100:.2f} ± "
                      f"{s['loocv_accuracy_std'] * 100:.2f} | genes ≈ {s['n_genes_mean']:.1f} "
                      f"({s['n_runs']} run)", flush=True)
            else:
                results[filename] = run_nested(
                    X, y, filename, cfg, n_runs=args.runs,
                    optimizer_class=ALGORITHMS[ALGORITHM], variant="full",
                    checkpoint_dir=ckpt_dir, class_names=class_names[filename], n_procs=args.procs,
                )
                summary_df = save_outputs(results, class_names, out_dir)
                s = results[filename]["summary"]
                print(f"\n✅ {filename} [Strategy II]: ACC = {s['accuracy_mean'] * 100:.2f} ± "
                      f"{s['accuracy_std'] * 100:.2f} (بر روی {s['n_runs']} run، فقط نمونه‌های دیده‌نشده)",
                      flush=True)
        except Exception as e:
            import traceback
            print(f"❌ Error processing {filename}: {e}")
            traceback.print_exc()

    if summary_df is not None:
        print("\n" + "📊" * 20)
        main_cols = (["cv_accuracy", "loocv_accuracy", "cv_balanced_accuracy", "cv_auc"] if internal
                     else METRIC_KEYS)
        cols = [c for c in ["Dataset", "Protocol", "N Runs"] + main_cols + ["mean_selected_genes"]
                if c in summary_df.columns]
        print(summary_df[cols].to_string(index=False))
        print(f"\n💾 خروجی‌ها در '{out_dir}/'")
    return results


if __name__ == "__main__":
    main()
