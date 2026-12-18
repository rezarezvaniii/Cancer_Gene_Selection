"""
Diagnostic-only probe (not part of the pipeline): does widening the Phase-1 SHAP
pool from 60 to 150 help RIME-LF on Colon/CNS?

Leakage fix: the previous version ranked genes with SHAP on the *whole* (globally scaled)
dataset and then scored the subset with run_pipeline on the same samples. It now runs
the full nested protocol (src/nested_cv.py) with top_n=150, so the SHAP pool, kernel and
subset are chosen on each outer-training split only and accuracy is measured on the
untouched outer-test split.

Run from the project root:
    python probe_pool_size.py            # 1 run per dataset
    python probe_pool_size.py --runs 3
"""
import os
import sys
import argparse
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

from main import CFG
from src.data_loader import load_and_clean_data
from src.nested_cv import run_nested

DATASETS = ["Colon.arff", "CNS.arff"]
POOL_SIZE = 150
OUT_DIR = "outputs"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    args = ap.parse_args(argv)
    cfg = {**CFG, "top_n": POOL_SIZE}

    rows = []
    for filename in DATASETS:
        print(f"\n=== {filename} (pool={POOL_SIZE}, nested CV) ===")
        X, y, _ = load_and_clean_data(f"data/{filename}")
        res = run_nested(X, y, filename, cfg, n_runs=args.runs, variant=f"pool{POOL_SIZE}",
                         checkpoint_dir=os.path.join(OUT_DIR, "pool_size_checkpoints"))
        s = res["summary"]
        print(f"RESULT {filename}: outer-test acc={s['accuracy_mean'] * 100:.2f}% "
              f"(max {s['accuracy_max'] * 100:.2f}, min {s['accuracy_min'] * 100:.2f}) "
              f"genes≈{s['mean_n_genes_mean']:.1f}")
        rows.append({
            "Dataset": filename,
            "Pool size": POOL_SIZE,
            "N Runs": s["n_runs"],
            "Average": f"{s['accuracy_mean'] * 100:.2f}%",
            "Highest": f"{s['accuracy_max'] * 100:.2f}%",
            "Lowest": f"{s['accuracy_min'] * 100:.2f}%",
            "Selected Genes (mean)": f"{s['mean_n_genes_mean']:.1f}",
        })

    df = pd.DataFrame(rows)
    print("\n" + df.to_string(index=False))
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(f"{OUT_DIR}/pool_size_probe_{POOL_SIZE}.csv", index=False)
    print(f"\nSaved to {OUT_DIR}/pool_size_probe_{POOL_SIZE}.csv")
    return df


if __name__ == "__main__":
    main()
