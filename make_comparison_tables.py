"""
دو جدول مقایسه‌ی جدا، یکی برای هر استراتژی ارزیابی (هیچ‌وقت در یک جدول قاطی نمی‌شن):

  جدول I  — استراتژی I (internal CV: انتخاب ژن روی کل داده + 10-fold CV / LOOCV)
            در برابر mRMR-BLO (Sahu et al., medRxiv 2025.10.07.25337478) که با همین پروتکل گزارش شده.
  جدول II — استراتژی II (nested / external CV: fold تست کنار گذاشته)
            فقط برای مقایسه با روش‌هایی که با همین پروتکل اجرا/گزارش شدن.

    python make_comparison_tables.py [--internal-dir D1] [--nested-dir D2 ...] [--out-dir D]
"""

import os
import sys
import argparse
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

# اعداد mRMR-BLO (SVM / AdaBoost / ELM) — از مقاله‌ی پایه (همون اعداد جدول ۴ مقاله‌ی ما)
BASE = {  # فایل: (اسم در مقاله، SVM، AdaBoost، ELM)
    "Colon.arff": ("Colon Tumor", 91.55, 94.44, 92.96),
    "CNS.arff": ("CNS", 92.86, 95.60, 95.65),
    "Ovarian.arff": ("Ovarian", 97.56, 95.12, 96.20),
    "Leukemia.arff": ("ALL-AML", 97.53, 95.12, 96.20),
    "Breast.arff": ("Breast Cancer", 94.05, 95.12, 86.59),
    "Prostate_Tumor.csv": ("Prostate Tumor", 97.89, 97.75, 95.35),
    "MLL.arff": ("MLL", 97.56, 97.78, 95.40),
    "Leukemia-3c.csv": ("Leukemia-3c", 97.59, 98.06, 95.92),
    "Leukemia_4c.csv": ("Leukemia-4c", 96.70, 96.67, 94.32),
    "SRBCT.arff": ("SRBCT", 98.13, 98.15, 95.88),
    "Lung_Cancer.xlsx": ("Lung Cancer", 98.15, 98.18, 95.96),
    "Breast_GSE10797.arff": ("Breast (Omic)", 92.42, 90.91, 93.94),
    "Lung_GSE18842.arff": ("Lung (Omic)", 96.70, 97.80, 95.60),
    "Leukemia_GSE22529_U133A.arff": ("Leukemia (Omic)", 96.15, 95.92, 94.23),
}


def _mean(cell):
    return float(str(cell).split("±")[0].strip())


def table_internal(internal_dir):
    s = pd.read_csv(os.path.join(internal_dir, "summary.csv"), encoding="utf-8-sig").set_index("Dataset")
    rows = []
    for fn, (name, svm, ada, elm) in BASE.items():
        r = {"Dataset": name, "mRMR-BLO SVM": svm, "mRMR-BLO AdaBoost": ada, "mRMR-BLO ELM": elm}
        if fn in s.index:
            row = s.loc[fn]
            loo, cv = _mean(row["loocv_accuracy"]), _mean(row["cv_accuracy"])
            r.update({"Ours LOOCV": row["loocv_accuracy"], "Ours 10-fold CV": row["cv_accuracy"],
                      "Ours genes": row["mean_selected_genes"], "Runs": int(row["N Runs"]),
                      "LOOCV ≥ mRMR-BLO SVM": loo >= svm,
                      "LOOCV ≥ best mRMR-BLO": loo >= max(svm, ada, elm),
                      "10-fold ≥ best mRMR-BLO": cv >= max(svm, ada, elm)})
        rows.append(r)
    return pd.DataFrame(rows)


def table_nested(nested_dirs):
    frames = []
    for d in nested_dirs:
        p = os.path.join(d, "summary.csv")
        if os.path.exists(p):
            f = pd.read_csv(p, encoding="utf-8-sig")
            f["source"] = d
            frames.append(f)
    if not frames:
        return pd.DataFrame()
    s = pd.concat(frames).sort_values("N Runs").drop_duplicates("Dataset", keep="last").set_index("Dataset")
    rows = []
    for fn, (name, *_rest) in BASE.items():
        r = {"Dataset": name}
        if fn in s.index:
            row = s.loc[fn]
            r.update({"Ours accuracy": row["accuracy"], "balanced acc": row["balanced_accuracy"],
                      "macro F1": row["macro_f1"], "MCC": row["mcc"], "AUC": row["auc"],
                      "genes": row["mean_selected_genes"], "Runs": int(row["N Runs"]),
                      "source": row["source"]})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--internal-dir", default="outputs_internal_cv_30runs")
    ap.add_argument("--nested-dir", nargs="*", default=[
        "outputs_nested_30runs", "outputs_protocol_v3_colon_30runs", "outputs_protocol_v3_ovarian_colon",
        "outputs_protocol_v3_1run_A", "outputs_protocol_v3_1run_B"])
    ap.add_argument("--out-dir", default=".")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    if os.path.exists(os.path.join(a.internal_dir, "summary.csv")):
        t1 = table_internal(a.internal_dir)
        t1.to_csv(os.path.join(a.out_dir, "table_I_internal_cv_vs_mRMR-BLO.csv"), index=False,
                  encoding="utf-8-sig")
        print("جدول I — استراتژی I (internal CV) در برابر mRMR-BLO (همون پروتکل)\n")
        print(t1.to_string(index=False))
        done = t1.dropna(subset=["Ours LOOCV"])
        print(f"\nLOOCV ≥ mRMR-BLO SVM: {int(done['LOOCV ≥ mRMR-BLO SVM'].sum())}/{len(done)} | "
              f"LOOCV ≥ best of SVM/Ada/ELM: {int(done['LOOCV ≥ best mRMR-BLO'].sum())}/{len(done)} | "
              f"10-fold ≥ best: {int(done['10-fold ≥ best mRMR-BLO'].sum())}/{len(done)}")
    t2 = table_nested(a.nested_dir)
    if len(t2):
        t2.to_csv(os.path.join(a.out_dir, "table_II_nested_cv.csv"), index=False, encoding="utf-8-sig")
        print("\nجدول II — استراتژی II (nested / external CV)\n")
        print(t2.to_string(index=False))


if __name__ == "__main__":
    main()
