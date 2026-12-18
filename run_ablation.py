"""
Ablation Study — با همون پروتکل nested CV و *همون بودجه‌ی* آزمایش اصلی (پاسخ به ایراد ۲-۳).

چهار حالت (همه دقیقاً با یک بودجه، یک seed ها و یک fold ها):
  full        — SHAP + RIME-LF + کانفیگ خودکار SVM (روش کامل)
  no_shap     — فیلتر تصادفی ۶۰ ژن به‌جای SHAP
  no_levy     — RIME خام (بدون Lévy Flight)
  no_autocfg  — SVM ثابت (rbf, C=1) به‌جای انتخاب خودکار

حالت full از همون چک‌پوینت‌های main.py خونده می‌شه (اگه قبلاً اجرا شده باشه) و دوباره حساب نمی‌شه.

اجرا:
    python run_ablation.py                       # همه‌ی ۱۴ دیتاست، ۱۰ run
    python run_ablation.py Colon.arff --runs 30  # دیتاست/تعداد run دلخواه

همه‌ی حالت‌ها از src/nested_cv.py استفاده می‌کنن: فیلتر (SHAP یا تصادفی)، کرنل و جستجو فقط روی Outer
Train هر fold؛ Outer Test فقط برای پیش‌بینی. fold های بیرونی برای همه‌ی حالت‌ها یکسان‌اند (seed=1000·r)
پس Wilcoxon جفت‌شده بین run ها معتبره.

خروجی: outputs_nested_30runs/ablation_results.csv (هر دیتاست × حالت) و ablation_per_run.csv
(هر run جدا — برای Wilcoxon بین full و هر حالت حذف‌شده).
"""

import os
import sys
import argparse
import pandas as pd
from scipy.stats import wilcoxon

sys.stdout.reconfigure(encoding="utf-8")

from main import DATASET_FILES, OUTPUT_DIR, CFG, QUICK_CFG
from src.data_loader import load_and_clean_data
from src.nested_cv import run_nested, METRIC_KEYS
from src.optimizers.rime_lf_optimizer import RIMELF_Optimizer
from src.optimizers.rime_only_optimizer import RIMEOnly_Optimizer

FIXED_SVM_CFG = {"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": None}

VARIANTS = {
    "full":       dict(filter_mode="shap",   optimizer_class=RIMELF_Optimizer,  fixed_svm_cfg=None),
    "no_shap":    dict(filter_mode="random", optimizer_class=RIMELF_Optimizer,  fixed_svm_cfg=None),
    "no_levy":    dict(filter_mode="shap",   optimizer_class=RIMEOnly_Optimizer, fixed_svm_cfg=None),
    "no_autocfg": dict(filter_mode="shap",   optimizer_class=RIMELF_Optimizer,  fixed_svm_cfg=FIXED_SVM_CFG),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--output-dir", default=OUTPUT_DIR)
    ap.add_argument("--quick", action="store_true", help="بودجه‌ی خیلی کم — فقط تست اجرای کد")
    args = ap.parse_args(argv)
    cfg = QUICK_CFG if args.quick else CFG
    out_dir = args.output_dir
    files = args.datasets or DATASET_FILES
    ckpt_dir = os.path.join(out_dir, "run_checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    rows, per_run = [], []
    for filename in files:
        path = f"data/{filename}"
        if not os.path.exists(path):
            print(f"❌ '{path}' پیدا نشد — رد شد.")
            continue
        X, y, _ = load_and_clean_data(path)   # خام؛ پیش‌پردازش فقط داخل fold
        full_acc = None
        for name, kw in VARIANTS.items():
            print(f"\n{'=' * 60}\n📁 {filename} | {name}\n{'=' * 60}")
            res = run_nested(X, y, filename, cfg, n_runs=args.runs, variant=name,
                             checkpoint_dir=ckpt_dir, **kw)
            s = res["summary"]
            accs = [r["accuracy"] for r in res["runs"]]
            row = {"Dataset": filename, "Variant": name, "N Runs": s["n_runs"]}
            for k in METRIC_KEYS:
                row[f"{k}_mean"] = round(s[f"{k}_mean"], 6)
                row[f"{k}_std"] = round(s[f"{k}_std"], 6)
            row["mean_n_genes"] = round(s["mean_n_genes_mean"], 2)
            row["fitness_evals_per_run"] = int(s["n_fitness_evals_mean"])
            row["time_total_min_per_run"] = round(s["time_total_s_mean"] / 60, 2)
            if name == "full":
                full_acc = accs
                row["wilcoxon_p_vs_full"] = ""
            else:
                try:
                    row["wilcoxon_p_vs_full"] = round(float(wilcoxon(full_acc, accs).pvalue), 5)
                except ValueError:   # همه‌ی اختلاف‌ها صفر
                    row["wilcoxon_p_vs_full"] = 1.0
            rows.append(row)
            for r in res["runs"]:
                per_run.append({"Dataset": filename, "Variant": name, "Run": r["run"],
                                **{k: round(r[k], 6) for k in METRIC_KEYS},
                                "mean_n_genes": r["mean_n_genes"]})
            pd.DataFrame(rows).to_csv(os.path.join(out_dir, "ablation_results.csv"), index=False)
            pd.DataFrame(per_run).to_csv(os.path.join(out_dir, "ablation_per_run.csv"), index=False)

    df = pd.DataFrame(rows)
    if not df.empty and "accuracy_mean" in df:
        print("\n" + "📊" * 15)
        print(df.groupby("Variant")[["accuracy_mean", "macro_f1_mean", "mcc_mean", "mean_n_genes"]]
              .mean().reindex(list(VARIANTS)).round(4))
    return df


if __name__ == "__main__":
    main()
