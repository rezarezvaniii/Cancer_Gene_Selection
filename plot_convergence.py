"""
رسم نمودار «Accuracy بر حسب Iteration» و «Loss بر حسب Iteration» حین آموزش
(یعنی حین جستجوی بهینه‌سازی، نه بعدش) روی Leukemia-3c یا Leukemia-4c، برای
چند الگوریتم کنار هم — دقیقاً همون خواسته‌ی استاد.

⚠️ نکته‌ی مهم درباره‌ی این‌که «loss» و «accuracy» اینجا چی هستن:
این یه الگوریتم متاهیوریستیک (RIME-LF/IGWO/...) است، نه شبکه‌ی عصبی — پس «loss»
به‌معنای معمول (خروجی مستقیم یک تابع loss قابل‌مشتق‌گیری) وجود نداره. طبق قرارداد
رایج در همین حوزه (مقاله‌های IGWO/RIME/HDRIME و مشابه)، «accuracy» = بهترین فیتنس
(alpha_score) تا اون ایتریشن (که چون penalty_coef خیلی کوچیکه، تقریباً همون دقت
CV خامه)، و «loss» = 1 - accuracy (نرخ خطا). این دقیقاً همون چیزیه که در
convergence curve این‌جور مقاله‌ها رسم می‌شه.

⚠️ برای این‌که منحنی‌ها واقعاً قابل‌مقایسه باشن (طول یکسان، بدون قطع زودهنگام)،
patience رو خیلی بزرگ گذاشتم (early stopping خاموش) — وگرنه اگه یه الگوریتم
زودتر از بقیه early-stop کنه، نمودارش کوتاه‌تر می‌شه و مقایسه بصری گمراه‌کننده
می‌شه.

⚠️ اصلاح نشت اطلاعات: نسخه‌ی قبلی اسکیل (روی کل داده)، فیلتر SHAP و انتخاب کرنل رو روی *همه‌ی*
نمونه‌ها انجام می‌داد. الان دقیقاً همون چیزی رسم می‌شه که داخل پروتکل nested اتفاق می‌افته: یک
تقسیم بیرونی (run/fold قابل‌انتخاب، همون seed های src/nested_cv.py) گرفته می‌شه و پیش‌پردازش،
فیلتر SHAP، انتخاب کرنل و جستجوی هر الگوریتم فقط روی Outer Train اون fold انجام می‌شه. Outer Test
اصلاً استفاده نمی‌شه (این نمودار هیچ دقت تستی گزارش نمی‌کنه). محور y «فیتنس CV داخلی روی داده‌ی
آموزشی»ه، نه دقت تعمیم — دقت گزارش‌شده‌ی مقاله فقط از Outer Test (main.py) میاد.

اجرا:
    python plot_convergence.py Leukemia-3c.csv
    python plot_convergence.py Leukemia_4c.csv --run 1 --fold 0
"""

import sys
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

from src.data_loader import load_and_clean_data
from src.preprocessing import FoldPreprocessor
from src.shapley_filter import get_kSV_features
from src.nested_cv import resolve_groups, outer_splits
from src.optimizers.common import auto_select_kernel, adaptive_n_splits
from src.optimizers.rime_lf_optimizer import RIMELF_Optimizer
from src.optimizers.igwo_optimizer import IGWO_Optimizer
from src.optimizers.igo_optimizer import IGO_Optimizer
from src.optimizers.isboa_optimizer import ISBOA_Optimizer

# ===================== تنظیمات =====================
TOP_N_SHAPLEY = 60
N_AGENTS = 60          # کمتر از اجرای نهایی گذاشتم تا این نمودار در زمان معقولی دربیاد؛
                        # اگه می‌خوای دقیقاً با تنظیمات اصلی main.py یکی باشه، برابر همونی
                        # که آنجا گذاشتی کن (N_AGENTS اونجا رو چک کن)
MAX_ITER = 100
PENALTY_COEF = 0.001
SEARCH_CV_SPLITS = 5
SEARCH_CV_REPEATS = 2
OUTER_FOLDS = 5

# الگوریتم‌هایی که می‌خوایم روی هم نمودار بدیم — کلید = اسمی که توی legend میاد
ALGORITHMS_TO_RUN = {
    "RIME-LF (proposed)": RIMELF_Optimizer,
    "IGWO (baseline)": IGWO_Optimizer,
    "IGO": IGO_Optimizer,
    "ISBOA": ISBOA_Optimizer,
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", help="مثلاً Leukemia-3c.csv")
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
    groups = resolve_groups(X)
    seed = 1000 * args.run
    n_outer = adaptive_n_splits(y, max_splits=OUTER_FOLDS, groups=groups)
    train_idx, _test_idx_unused = outer_splits(y, n_outer, seed, groups)[args.fold]
    fold_seed = seed + args.fold
    ytr = y[train_idx]
    groups_tr = None if groups is None else groups[train_idx]
    print(f"✂️  run {args.run}, fold {args.fold + 1}/{n_outer}: فقط {len(train_idx)} نمونه‌ی Outer Train "
          f"استفاده می‌شه (Outer Test کنار گذاشته شد)")

    Xtr = FoldPreprocessor().fit_transform(X.iloc[train_idx])

    print("🔍 فیلتر SHAP (فقط Outer Train)...")
    top_genes, _ = get_kSV_features(Xtr, ytr, top_n=TOP_N_SHAPLEY, seed=fold_seed)
    # ستون‌های خام استخر: پیش‌پردازش در هر fold داخلی فقط روی Inner Train fit می‌شه (همون nested_cv)
    X_reduced = X.iloc[train_idx][top_genes]

    print("⚙️  انتخاب خودکار کرنل SVM (فقط Outer Train، مشترک بین همه‌ی الگوریتم‌ها)...")
    svm_cfg = auto_select_kernel(X_reduced, ytr, verbose=False, groups=groups_tr)
    print(f"   کرنل انتخاب‌شده: {svm_cfg}")

    histories = {}
    for name, OptClass in ALGORITHMS_TO_RUN.items():
        print(f"\n▶️  در حال اجرای {name} ...")
        optimizer = OptClass(
            X_reduced, ytr,
            svm_cfg=svm_cfg,
            n_wolves=N_AGENTS,
            max_iter=MAX_ITER,
            penalty_coef=PENALTY_COEF,
            n_jobs=-1,
            verbose=True,
            seed=fold_seed,
            patience=MAX_ITER + 1,   # ⚠️ early stopping خاموش — برای این‌که منحنی‌ها هم‌طول بمونن
            search_cv_splits=SEARCH_CV_SPLITS,
            search_cv_repeats=SEARCH_CV_REPEATS,
            groups=groups_tr,
        )
        _, _, history, _ = optimizer.optimize()
        histories[name] = np.array(history)
        print(f"   ✔️  {name}: {len(history)} ایتریشن، فیتنس نهایی={history[-1]:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)

    # ===================== نمودار ۱: Accuracy بر حسب Iteration =====================
    plt.figure(figsize=(9, 6))
    for name, hist in histories.items():
        plt.plot(range(1, len(hist) + 1), hist, label=name, linewidth=2)
    plt.xlabel("Iteration")
    plt.ylabel("Best inner-CV fitness on the training split")
    plt.title(f"Accuracy vs. Iteration \u2014 {filename}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    acc_path = f"{args.out_dir}/convergence_accuracy_{filename.replace('.', '_')}.png"
    plt.savefig(acc_path, dpi=150)
    print(f"\n💾 ذخیره شد: {acc_path}")

    # ===================== نمودار ۲: Loss (=1-Accuracy) بر حسب Iteration =====================
    plt.figure(figsize=(9, 6))
    for name, hist in histories.items():
        loss = 1.0 - hist
        plt.plot(range(1, len(loss) + 1), loss, label=name, linewidth=2)
    plt.xlabel("Iteration")
    plt.ylabel("Loss (1 \u2212 best inner-CV fitness, training split)")
    plt.title(f"Loss vs. Iteration \u2014 {filename}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    loss_path = f"{args.out_dir}/convergence_loss_{filename.replace('.', '_')}.png"
    plt.savefig(loss_path, dpi=150)
    print(f"💾 ذخیره شد: {loss_path}")


if __name__ == "__main__":
    main()
