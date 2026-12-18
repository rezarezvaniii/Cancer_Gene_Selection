"""
تولید سه نمودار SHAP برای بخش "Model Explainability" مقاله — هماهنگ با همون فیلتری که در پایپ‌لاین
استفاده شده (src/shapley_filter.py: RandomForest با n_estimators=400 و class_weight='balanced'،
TreeExplainer)، و بدون نشت اطلاعات.

⚠️ اصلاح نشت اطلاعات (نسخه‌ی ۳): نسخه‌ی قبلی
    - داده رو روی *کل* نمونه‌ها imputation/scaling می‌کرد (load_and_clean_data(scale=True))،
    - Random Forest و SHAP (هم رتبه‌بندی ۶۰ ژن، هم مدل توضیح) رو روی *همه‌ی* نمونه‌ها fit می‌کرد،
    - و SHAP رو روی همون نمونه‌هایی که مدل باهاشون آموزش دیده بود گزارش می‌کرد.
  الان دقیقاً یک تقسیم بیرونی از پروتکل nested (همون seed های src/nested_cv.py؛ --run و --fold)
  استفاده می‌شه:
    1) پیش‌پردازش (FoldPreprocessor)، فیلتر SHAP (۶۰ ژن)، و RF توضیح‌دهنده فقط روی Outer Train fit
       می‌شن؛ ۱۰ ژن نمایشی هم فقط با رتبه‌بندی SHAP روی Outer Train انتخاب می‌شن.
    2) مقادیر SHAP رسم‌شده، توضیح پیش‌بینی‌های همون مدل برای نمونه‌های Outer Test (دیده‌نشده) هستن.
       برچسب نمونه‌های تست هیچ‌جا استفاده نمی‌شه (TreeSHAP به برچسب نیاز نداره).
  یعنی هیچ تصمیمی (ژن‌های فیلتر، ژن‌های نمایشی، مدل) از نمونه‌های تست تأثیر نمی‌گیره.

نمودار (c): ضریب همبستگی پیرسون بین بردارهای SHAP هر جفت ژن (قطر = ۱).

اجرا:
    python generate_shap_explainability.py Lung_Cancer.xlsx
    python generate_shap_explainability.py Lung_Cancer.xlsx --run 1 --fold 0

خروجی (توی outputs/):
    shap_fig5_bar_<dataset>_r<run>f<fold>.png
    shap_fig6_beeswarm_<dataset>_r<run>f<fold>.png
    shap_fig7_interaction_heatmap_<dataset>_r<run>f<fold>.png
    shap_top_genes_<dataset>_r<run>f<fold>.txt
"""

import sys
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier

sys.stdout.reconfigure(encoding="utf-8")

from src.data_loader import load_and_clean_data
from src.preprocessing import FoldPreprocessor
from src.shapley_filter import get_kSV_features
from src.nested_cv import resolve_groups, outer_splits
from src.optimizers.common import adaptive_n_splits

# ===================== تنظیمات (هماهنگ با src/shapley_filter.py و main.CFG) =====================
N_ESTIMATORS = 400          # همون عددی که shapley_filter.py استفاده می‌کنه
TOP_N_FILTER = 60           # همون N فیلتر اصلی مقاله
TOP_N_DISPLAY = 10          # چند تا ژن توی نمودارها نشون داده بشه
OUTER_FOLDS = 5


def to_mean_abs(sv):
    if isinstance(sv, list):
        return np.abs(np.array(sv)).mean(axis=(0, 1))
    elif sv.ndim == 3:
        return np.abs(sv).mean(axis=(0, 2))
    return np.abs(sv).mean(axis=0)


def to_raw_for_class(sv):
    """مقادیر خام SHAP برای beeswarm (نه mean-abs) — کلاس با برچسب ۱ (یا تنها کلاس)."""
    if isinstance(sv, list):
        return np.array(sv[min(1, len(sv) - 1)])
    elif sv.ndim == 3:
        return sv[:, :, min(1, sv.shape[2] - 1)]
    return sv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="مثلاً Lung_Cancer.xlsx")
    ap.add_argument("--run", type=int, default=1, help="شماره‌ی run (seed = 1000·run، مثل nested_cv)")
    ap.add_argument("--fold", type=int, default=0, help="کدوم fold بیرونی (۰ تا K-1)")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args(argv)

    filename = args.dataset
    filepath = f"data/{filename}"
    if not os.path.exists(filepath):
        print(f"❌ فایل پیدا نشد: {filepath}")
        sys.exit(1)

    print(f"📂 در حال بارگذاری {filename} ...")
    X, y, classes = load_and_clean_data(filepath)

    # ===================== همون تقسیم بیرونی پروتکل nested =====================
    groups = resolve_groups(X)
    seed = 1000 * args.run
    n_outer = adaptive_n_splits(y, max_splits=OUTER_FOLDS, groups=groups)
    train_idx, test_idx = outer_splits(y, n_outer, seed, groups)[args.fold]
    fold_seed = seed + args.fold
    ytr = y[train_idx]
    print(f"✂️  run {args.run}, fold {args.fold + 1}/{n_outer}: Outer Train={len(train_idx)} "
          f"(fit همه‌چیز)، Outer Test={len(test_idx)} (فقط توضیح پیش‌بینی، بدون برچسب)")

    prep = FoldPreprocessor().fit(X.iloc[train_idx])
    Xtr = prep.transform(X.iloc[train_idx])
    Xte = prep.transform(X.iloc[test_idx])

    # ===================== Phase 1 دقیقاً مثل پایپ‌لاین (فقط Outer Train) =====================
    top_filter_genes, _ = get_kSV_features(Xtr, ytr, top_n=TOP_N_FILTER,
                                           n_estimators=N_ESTIMATORS, seed=fold_seed)
    Xtr_f, Xte_f = Xtr[top_filter_genes], Xte[top_filter_genes]

    print(f"🌲 آموزش RF روی {len(top_filter_genes)} ژن فیلترشده (فقط Outer Train) ...")
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS, n_jobs=-1, random_state=fold_seed, class_weight="balanced"
    )
    rf.fit(Xtr_f, ytr)
    explainer = shap.TreeExplainer(rf)

    # ژن‌های نمایشی: فقط بر اساس SHAP روی Outer Train انتخاب می‌شن
    mean_abs_train = to_mean_abs(explainer.shap_values(Xtr_f))
    top_display_idx = np.argsort(-mean_abs_train)[:TOP_N_DISPLAY]
    top_display_genes = [top_filter_genes[i] for i in top_display_idx]

    # مقادیر رسم‌شده: توضیح پیش‌بینی‌های نمونه‌های دیده‌نشده (Outer Test)
    print("🔍 محاسبه‌ی SHAP برای نمونه‌های Outer Test (دیده‌نشده) ...")
    shap_values_test = explainer.shap_values(Xte_f)
    mean_abs_test = to_mean_abs(shap_values_test)
    sv_raw = to_raw_for_class(shap_values_test)

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{filename.replace('.', '_')}_r{args.run}f{args.fold}"

    with open(f"{args.out_dir}/shap_top_genes_{tag}.txt", "w", encoding="utf-8") as f:
        f.write(f"Dataset {filename}; outer split run={args.run} fold={args.fold} "
                f"(train n={len(train_idx)}, held-out n={len(test_idx)}).\n")
        f.write("Genes ranked by mean |SHAP| on the OUTER-TRAIN split (selection); the held-out "
                "column explains predictions on unseen samples.\n")
        for rank, gi in enumerate(top_display_idx, 1):
            f.write(f"{rank}. {top_filter_genes[gi]}  (train mean|SHAP|={mean_abs_train[gi]:.5f}; "
                    f"held-out mean|SHAP|={mean_abs_test[gi]:.5f})\n")
    print(f"💾 لیست ژن‌های برتر: {args.out_dir}/shap_top_genes_{tag}.txt")

    # ===================== Figure 5: Bar plot (held-out samples) =====================
    print("🎨 رسم Figure 5 (bar plot) ...")
    vals = mean_abs_test[top_display_idx]
    order = np.argsort(vals)
    plt.figure(figsize=(9, 6))
    plt.barh([top_display_genes[i] for i in order], vals[order], color="#2E5B8A")
    plt.xlabel("mean(|SHAP value|) on held-out samples")
    plt.title("(a) SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/shap_fig5_bar_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ===================== Figure 6: Beeswarm (held-out samples) =====================
    print("🎨 رسم Figure 6 (beeswarm/summary plot) ...")
    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        sv_raw[:, top_display_idx], Xte_f.iloc[:, top_display_idx],
        feature_names=top_display_genes, show=False,
    )
    plt.title("(b) SHAP Summary Plot (held-out samples)")
    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/shap_fig6_beeswarm_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close()

    # ===================== Figure 7: SHAP value correlation heatmap (held-out samples) =====================
    print("🔬 محاسبه‌ی ضریب همبستگی بین بردارهای SHAP ژن‌های برتر ...")
    inter_mat = np.corrcoef(sv_raw[:, top_display_idx].T)

    print("🎨 رسم Figure 7 (correlation heatmap) ...")
    plt.figure(figsize=(9, 8))
    sns.heatmap(
        inter_mat, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
        xticklabels=top_display_genes, yticklabels=top_display_genes,
        cbar_kws={"label": "Pearson correlation between SHAP value vectors"},
    )
    plt.title("(c) SHAP Value Correlation Heatmap (held-out samples)")
    plt.tight_layout()
    plt.savefig(f"{args.out_dir}/shap_fig7_interaction_heatmap_{tag}.png", dpi=200, bbox_inches="tight")
    plt.close()

    print(f"\n✅ تمام شد! سه نمودار + لیست ژن‌های برتر توی {args.out_dir}/ ذخیره شدن.")
    return {"train_idx": train_idx, "test_idx": test_idx, "pool": top_filter_genes,
            "display_genes": top_display_genes}


if __name__ == "__main__":
    main()
