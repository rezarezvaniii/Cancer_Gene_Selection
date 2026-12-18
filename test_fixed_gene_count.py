"""
تمرین استاد: «دیتاست‌هایی که مقاله ازت بهتره رو با همون تعداد ژنی که مقاله گزارش کرده تست کن.»

دقیقاً K تا از بهترین ژن‌های رتبه‌بندی SHAP برداشته می‌شه (بدون جستجوی wrapper) و ارزیابی می‌شه.

⚠️ اصلاح نشت اطلاعات: نسخه‌ی قبلی رتبه‌بندی SHAP و انتخاب کرنل رو روی *کل* داده‌ی اسکیل‌شده انجام
می‌داد و بعد K ژن برتر رو با CV روی *همون* داده ارزیابی می‌کرد (evaluate_topk_subset) — نمونه‌های
تست در انتخاب ژن‌ها دیده شده بودن. الان از src/nested_cv.py با top_k=K استفاده می‌شه: در هر fold
بیرونی، پیش‌پردازش + رتبه‌بندی SHAP + انتخاب K ژن اول + انتخاب کرنل فقط روی Outer Train انجام
می‌شه و دقت فقط روی Outer Test (دیده‌نشده) گزارش می‌شه. چون رتبه‌بندی داخل هر fold جداست، K ژن
انتخاب‌شده ممکنه بین fold ها فرق کنه (فراوانی‌شون در gene_frequency ذخیره می‌شه).

اجرا:
    python test_fixed_gene_count.py            # ۳۰ run (مثل مقاله)
    python test_fixed_gene_count.py --runs 5
"""

import os
import sys
import argparse
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

from main import CFG
from src.data_loader import load_and_clean_data
from src.nested_cv import run_nested

# طبق جدول ۱۲ مقاله‌ی پایه (ستون kSV-IGWO): چند تا ژن برای هر دیتاست گزارش شده
PAPER_GENE_COUNTS = {
    "Colon.arff": 21,          # جدول ۴: 21 ژن -> average 98.51%
    "CNS.arff": 12,            # جدول ۱۰: 12 ژن -> average 99.25%
    "MLL.arff": 8,             # جدول ۹: 8 ژن -> average 100%
    "SRBCT.arff": 18,          # جدول ۶: 18 ژن -> average 100%
    "Prostate_Tumor.csv": 8,   # جدول ۱۱: 8 ژن -> average 98.77%
    "Lung.arff": 12,           # جدول ۵: 12 ژن -> average 97.99%
}

DATASETS_TO_TEST = ["Colon.arff", "CNS.arff", "MLL.arff", "SRBCT.arff"]
OUT_DIR = "outputs"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--runs", type=int, default=30)
    args = ap.parse_args(argv)
    ckpt_dir = os.path.join(OUT_DIR, "fixed_gene_count_checkpoints")

    rows = []
    for filename in args.datasets or DATASETS_TO_TEST:
        filepath = f"data/{filename}"
        if not os.path.exists(filepath):
            print(f"❌ '{filepath}' پیدا نشد — رد شد.")
            continue
        k = PAPER_GENE_COUNTS.get(filename)
        if k is None:
            print(f"⚠️  عدد ژن مقاله برای {filename} تعریف نشده — رد شد.")
            continue

        print("\n" + "=" * 60 + f"\n🚀 {filename}  (K = {k} ژن برتر SHAP، nested CV)\n" + "=" * 60)
        X, y, _ = load_and_clean_data(filepath)
        res = run_nested(X, y, filename, CFG, n_runs=args.runs, variant=f"top{k}",
                         checkpoint_dir=ckpt_dir, top_k=k)
        s = res["summary"]
        print(f"\n📌 {filename}: K={k} → outer-test ACC = {s['accuracy_mean'] * 100:.2f} ± "
              f"{s['accuracy_std'] * 100:.2f}% (max {s['accuracy_max'] * 100:.2f}, "
              f"min {s['accuracy_min'] * 100:.2f})")
        rows.append({
            "Dataset": filename,
            "Genes (paper K)": k,
            "N Runs": s["n_runs"],
            "Highest": f"{s['accuracy_max'] * 100:.2f}%",
            "Average": f"{s['accuracy_mean'] * 100:.2f}%",
            "Std": f"{s['accuracy_std'] * 100:.2f}",
            "Lowest": f"{s['accuracy_min'] * 100:.2f}%",
        })

    if rows:
        df = pd.DataFrame(rows)
        print("\n" + "📊" * 15)
        print(df.to_string(index=False))
        os.makedirs(OUT_DIR, exist_ok=True)
        df.to_csv(f"{OUT_DIR}/fixed_gene_count_comparison.csv", index=False)
        print(f"\n💾 ذخیره شد در {OUT_DIR}/fixed_gene_count_comparison.csv")
        return df


if __name__ == "__main__":
    main()
