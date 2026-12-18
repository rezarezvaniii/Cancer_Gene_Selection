"""
کنترل منفی (Permutation / Null test) برای اثبات نبودِ نشت اطلاعات روی داده‌ی واقعی.

برچسب‌ها با یک seed ثابت به‌صورت تصادفی جابه‌جا می‌شن (رابطه‌ی واقعی ژن↔کلاس از بین می‌ره، ولی
توزیع کلاس‌ها حفظ می‌شه) و دقیقاً همون پروتکل nested مقاله (src/nested_cv.py، همون CFG) اجرا
می‌شه. اگه هیچ نشتی نباشه، دقت Outer Test باید در حد شانس باشه (≈ نسبت کلاس اکثریت یا کمتر؛
balanced accuracy ≈ ۰.۵ برای دو کلاس). فیتنس داخلی جستجو (روی همون داده‌ی آموزشی) هم چاپ می‌شه تا
اندازه‌ی خوش‌بینیِ «ارزیابی روی داده‌ی انتخاب» دیده بشه.

اجرا:
    python sanity_permutation_test.py Colon.arff --runs 2
    python sanity_permutation_test.py Colon.arff --runs 1 --quick
"""

import os
import sys
import argparse
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

from main import CFG, QUICK_CFG
from src.data_loader import load_and_clean_data
from src.nested_cv import run_nested


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--perm-seed", type=int, default=12345)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--output-dir", default=os.path.join("outputs", "permutation_test"))
    args = ap.parse_args(argv)
    cfg = QUICK_CFG if args.quick else CFG

    X, y, classes = load_and_clean_data(f"data/{args.dataset}")
    y_perm = np.random.default_rng(args.perm_seed).permutation(y)
    majority = np.bincount(y_perm).max() / len(y_perm)

    res = run_nested(X, y_perm, args.dataset, cfg, n_runs=args.runs,
                     variant=f"permuted{args.perm_seed}",
                     checkpoint_dir=os.path.join(args.output_dir, "run_checkpoints"))
    s = res["summary"]
    print("\n" + "=" * 70)
    print(f"PERMUTED LABELS — {args.dataset} ({s['n_runs']} runs, {'quick' if args.quick else 'paper'} budget)")
    print(f"  outer-test accuracy          : {s['accuracy_mean'] * 100:.2f} ± {s['accuracy_std'] * 100:.2f} %")
    print(f"  outer-test balanced accuracy : {s['balanced_accuracy_mean'] * 100:.2f} %   (chance = "
          f"{100 / len(classes):.1f} %)")
    print(f"  majority-class rate          : {majority * 100:.2f} %")
    print(f"  inner search fitness (train) : {s['mean_inner_search_fitness_mean'] * 100:.2f} %  "
          f"(optimistic; never reported)")
    return res


if __name__ == "__main__":
    main()
