"""
تست سریع جایگزینی الگوریتم wrapper (مثلاً RIME-LF به‌جای IGWO) — با پروتکل بدون نشت (Nested CV).

⚠️ اصلاح نشت اطلاعات: نسخه‌ی قبلی این اسکریپت
    - SHAP رو روی *کل* داده‌ی اسکیل‌شده اجرا می‌کرد (load_and_clean_data(scale=True) + get_kSV_features)،
    - با run_pipeline کرنل رو روی کل داده انتخاب و زیرمجموعه رو روی همون داده با CV ارزیابی می‌کرد،
    - و با baseline های ثابت (Colon 88.33٪، CNS 95.89٪) مقایسه می‌کرد که خودشون از همون پایپ‌لاین
      آلوده اومده بودن.
  الان هر دو الگوریتم (کاندید و IGWO مرجع) با همون src/nested_cv.py و همون fold ها/seed ها اجرا
  می‌شن و فقط دقت Outer Test مقایسه می‌شه.

استفاده:
    python test_algorithm_swap.py RIME-LF
    python test_algorithm_swap.py IGO --runs 2
"""

import sys
import os
import argparse
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

from main import CFG
from src.data_loader import load_and_clean_data
from src.model_selector import run_algorithm_nested, ALGORITHMS

DATASETS_TO_TEST = ["Colon.arff", "CNS.arff"]
BASELINE_ALGORITHM = "IGWO"

# تنظیمات سبک برای تست سریع (نه تنظیمات کامل main.py)
LIGHT_CFG = {**CFG, "n_agents": 60, "max_iter": 50, "patience": 15,
             "search_cv_splits": 4, "search_cv_repeats": 1}

DROP_THRESHOLD_PP = 2.0  # حداکثر افت مجاز (واحد درصد) نسبت به baseline تا "قابل قبول" باشه
OUT_DIR = "outputs"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("algorithm", choices=list(ALGORITHMS))
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args(argv)
    algorithm = args.algorithm
    ckpt_dir = os.path.join(OUT_DIR, "algorithm_swap_checkpoints")

    rows = []
    for filename in DATASETS_TO_TEST:
        filepath = f"data/{filename}"
        if not os.path.exists(filepath):
            print(f"❌ '{filepath}' پیدا نشد — رد شد.")
            continue
        print("\n" + "=" * 60 + f"\n🚀 {algorithm} vs {BASELINE_ALGORITHM} روی {filename} (nested CV)\n" + "=" * 60)
        X, y, _ = load_and_clean_data(filepath)

        acc = {}
        for alg in dict.fromkeys([algorithm, BASELINE_ALGORITHM]):
            res = run_algorithm_nested(X, y, filename, algorithm=alg, cfg=LIGHT_CFG,
                                       n_runs=args.runs, checkpoint_dir=ckpt_dir)
            acc[alg] = res["summary"]["accuracy_mean"] * 100
            acc[alg + "_genes"] = res["summary"]["mean_n_genes_mean"]

        drop = acc[BASELINE_ALGORITHM] - acc[algorithm]
        verdict = "✅ قابل‌قبول" if drop <= DROP_THRESHOLD_PP else "❌ افت محسوس"
        rows.append({
            "Dataset": filename,
            "Algorithm": algorithm,
            f"{algorithm} outer-test acc": f"{acc[algorithm]:.2f}%",
            f"{BASELINE_ALGORITHM} outer-test acc": f"{acc[BASELINE_ALGORITHM]:.2f}%",
            "Delta (pp)": f"{-drop:+.2f}",
            "Genes (mean)": f"{acc[algorithm + '_genes']:.1f}",
            "Verdict": verdict,
        })

    if rows:
        df = pd.DataFrame(rows)
        print("\n" + "📊" * 15)
        print(df.to_string(index=False))
        os.makedirs(OUT_DIR, exist_ok=True)
        out_path = f"{OUT_DIR}/algorithm_swap_{algorithm}.csv"
        df.to_csv(out_path, index=False)
        print(f"\n💾 ذخیره شد در {out_path}")
        return df


if __name__ == "__main__":
    main()
