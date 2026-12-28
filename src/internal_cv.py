"""
استراتژی I — اعتبارسنجی متقابل داخلی (Internal Cross-Validation): انتخاب ژن روی کل داده، سپس
ارزیابی زیرمجموعه‌ی انتخاب‌شده با 10-fold CV و LOOCV.

چرا این پروتکل هست:
    برای مقایسه‌ی هم‌شرایط با مقالاتی که همین پروتکل رو به کار بردن — از جمله مقاله‌ی پایه
    (Sahu et al., mRMR-BLO, medRxiv 2025.10.07.25337478؛ بخش ۴، ص ۱۸: «SVM classifier with 10-fold
    cross-validation ... while the Leave-One-Out cross-validation (LOOCV) method provided the final
    evaluation of the proposed methodology with the selected genes»). اعداد این مقالات با همین
    پروتکل به دست اومدن، پس مقایسه‌ی منصفانه با اون‌ها فقط با همین پروتکل ممکنه.

    در ادبیات (Ambroise & McLachlan, PNAS 2002, 99(10):6562–6566) این ارزیابی «internal CV»
    نامیده می‌شه و نشون داده شده که خوش‌بینانه است، چون نمونه‌هایی که در CV نهایی نقش تست دارن
    قبلاً در انتخاب ژن دیده شدن. برآورد بی‌طرف خطای تعمیم از استراتژی II میاد
    (src/nested_cv.py — external / nested CV). هر دو باید در مقاله با همین اسم‌ها و این توضیح
    گزارش بشن؛ نتایج این دو استراتژی هیچ‌وقت در یک جدول یا یک فایل خروجی با هم قاطی نمی‌شن
    (اسم پروتکل در هر رکورد و اسم فایل چک‌پوینت ثبت می‌شه).

پروتکل — برای هر یک از R اجرای مستقل (seed_r = 1000·r، مثل استراتژی II):
    1) انتخاب روی *همه‌ی* نمونه‌ها، با دقیقاً همون روش استراتژی II (همون تابع
       nested_cv.fit_fold_model): FoldPreprocessor -> SHAP (RF 400 درخت) -> ۶۰ ژن برتر ->
       انتخاب کرنل/C/class_weight با CV -> RIME-LF با فیتنس Acc_CV − λ·|s|/N
    2) ارزیابی ژن‌های انتخاب‌شده (همون کانفیگ SVM):
       الف) Repeated stratified 10-fold CV (cv_repeats تکرار، seed = seed_r + تکرار) — دقت هر
            تکرار از پیش‌بینی‌های out-of-fold همون تکرار؛ AUC به‌صورت fold-wise
       ب) LOOCV (اگه نمونه‌ی تکراری باشه Leave-One-Group-Out، تا نسخه‌ی دوم همون نمونه در
          آموزش نباشه)
       در هر دو، مدل هر fold = Pipeline[FoldPreprocessor, SVC] که فقط روی بخش آموزشی همون fold
       fit می‌شه (تنها چیزی که از کل داده میاد، *انتخاب ژن و کانفیگ SVM* است).
    عدد گزارش‌شده = میانگین ± انحراف معیار روی R run.
"""

import os
import json
import time
import hashlib
import numpy as np
from sklearn.model_selection import LeaveOneOut, LeaveOneGroupOut

from .nested_cv import (fit_fold_model, compute_metrics, fold_auc, aggregate_fold_auc,
                        resolve_groups, METRIC_KEYS)
from .optimizers.common import make_model, adaptive_n_splits, stratified_splits, has_replicates
from .optimizers.rime_lf_optimizer import RIMELF_Optimizer
from .parallel_runs import map_runs


PROTOCOL_NAME = "internal-cv"
INTERNAL_PROTOCOL_VERSION = 1
LABEL = "Strategy I: whole-data gene selection + 10-fold CV / LOOCV (internal CV)"

DEFAULT_EVAL = {"cv_folds": 10, "cv_repeats": 10, "loocv": True}
LABEL_METRICS = [k for k in METRIC_KEYS if k != "auc"]


# ----------------------------------------------------------------------------------------
# ارزیابی یک زیرمجموعه‌ی ژنی ثابت
# ----------------------------------------------------------------------------------------
def evaluate_subset_cv(X, y, genes, svm_cfg, seed, n_splits=10, n_repeats=10, groups=None):
    """Repeated stratified k-fold روی ژن‌های داده‌شده. خروجی: معیارهای هر تکرار + AUC fold-wise."""
    y = np.asarray(y)
    n_classes = int(len(np.unique(y)))
    Xg = X[list(genes)]
    k = adaptive_n_splits(y, max_splits=n_splits, groups=groups)
    repeats, fold_aucs = [], []
    for rep in range(n_repeats):
        y_pred = np.full(len(y), -1)
        for tr, te in stratified_splits(y, k, 1, seed + rep, groups):
            clf = make_model(svm_cfg).fit(Xg.iloc[tr], y[tr])
            y_pred[te] = clf.predict(Xg.iloc[te])
            fold_aucs.append(fold_auc(y[te], clf.decision_function(Xg.iloc[te]), n_classes,
                                      model_classes=clf.classes_))
        if np.any(y_pred == -1):
            raise AssertionError("بعضی نمونه‌ها در CV پیش‌بینی نشدن")
        repeats.append(compute_metrics(y, y_pred, n_classes))
    out = {m: float(np.mean([r[m] for r in repeats])) for m in LABEL_METRICS}
    out.update(aggregate_fold_auc(fold_aucs))
    out["n_splits"] = int(k)
    out["n_repeats"] = int(n_repeats)
    out["accuracy_per_repeat"] = [r["accuracy"] for r in repeats]
    out["accuracy_repeat_std"] = float(np.std(out["accuracy_per_repeat"], ddof=1)) \
        if n_repeats > 1 else 0.0
    return out


def evaluate_subset_loocv(X, y, genes, svm_cfg, groups=None):
    """LOOCV روی ژن‌های داده‌شده (با نمونه‌ی تکراری: Leave-One-Group-Out). AUC برای LOOCV تعریف
    نمی‌شه (هر fold یک نمونه) و گزارش نمی‌شه."""
    y = np.asarray(y)
    n_classes = int(len(np.unique(y)))
    Xg = X[list(genes)]
    if has_replicates(groups):
        splits = LeaveOneGroupOut().split(Xg, y, groups)
        scheme = "leave-one-group-out"
    else:
        splits = LeaveOneOut().split(Xg, y)
        scheme = "leave-one-out"
    y_pred = np.full(len(y), -1)
    for tr, te in splits:
        clf = make_model(svm_cfg).fit(Xg.iloc[tr], y[tr])
        y_pred[te] = clf.predict(Xg.iloc[te])
    if np.any(y_pred == -1):
        raise AssertionError("بعضی نمونه‌ها در LOOCV پیش‌بینی نشدن")
    out = compute_metrics(y, y_pred, n_classes)
    out["scheme"] = scheme
    out["y_pred"] = y_pred.tolist()
    return out


# ----------------------------------------------------------------------------------------
# یک run
# ----------------------------------------------------------------------------------------
def run_internal_one(X, y, run_idx, cfg, optimizer_class=RIMELF_Optimizer, groups=None,
                     dataset_name=None, eval_cfg=None, verbose=False):
    eval_cfg = {**DEFAULT_EVAL, **(eval_cfg or {})}
    if not X.columns.is_unique:
        raise ValueError("X باید اسم ستون یکتا داشته باشه (data_loader.load_and_clean_data).")
    y = np.asarray(y)
    seed = 1000 * run_idx
    t0 = time.perf_counter()

    # 1) انتخاب روی کل داده — همون تابع انتخاب استراتژی II، این بار با همه‌ی نمونه‌ها
    model = fit_fold_model(X, y, seed, cfg, "shap", optimizer_class, None, groups_train=groups)
    t_select = time.perf_counter() - t0

    # 2) ارزیابی ژن‌های انتخاب‌شده
    t1 = time.perf_counter()
    cv = evaluate_subset_cv(X, y, model.genes, model.svm_cfg, seed, eval_cfg["cv_folds"],
                            eval_cfg["cv_repeats"], groups)
    loo = evaluate_subset_loocv(X, y, model.genes, model.svm_cfg, groups) if eval_cfg["loocv"] else None
    t_eval = time.perf_counter() - t1

    rec = {
        "run": int(run_idx), "seed": int(seed), "dataset": dataset_name,
        "protocol": PROTOCOL_NAME, "protocol_version": INTERNAL_PROTOCOL_VERSION,
        "n_samples": int(len(y)), "n_classes": int(len(np.unique(y))),
        "pool": model.pool, "genes": model.genes, "n_genes": len(model.genes),
        "svm_cfg": model.svm_cfg,
        "cv": cv, "loocv": loo,
        **{k: v for k, v in model.info.items() if k != "n_train"},
        "time_select_s": t_select, "time_eval_s": t_eval,
        "time_total_s": time.perf_counter() - t0,
    }
    if verbose:
        print(f"   ✔️  run {run_idx}: CV{cv['n_splits']}×{cv['n_repeats']} ACC={cv['accuracy'] * 100:.2f}%"
              + (f" | LOOCV ACC={loo['accuracy'] * 100:.2f}%" if loo else "")
              + f" | genes={rec['n_genes']} | kernel={model.svm_cfg['kernel']} | "
                f"{rec['time_total_s'] / 60:.1f} min")
    return rec


# ----------------------------------------------------------------------------------------
# R run + چک‌پوینت
# ----------------------------------------------------------------------------------------
def internal_cfg_hash(cfg, optimizer_class, eval_cfg):
    key = {"cfg": {k: v for k, v in cfg.items() if k != "n_jobs"}, "opt": optimizer_class.__name__,
           "eval": eval_cfg, "protocol": f"{PROTOCOL_NAME}-v{INTERNAL_PROTOCOL_VERSION}"}
    return hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


def _write(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def run_internal(X, y, dataset_name, cfg, n_runs=30, optimizer_class=RIMELF_Optimizer,
                 checkpoint_dir=None, verbose=True, groups="auto", eval_cfg=None,
                 class_names=None, n_procs=1):
    eval_cfg = {**DEFAULT_EVAL, **(eval_cfg or {})}
    y = np.asarray(y)
    groups = resolve_groups(X, groups, verbose=verbose)
    h = internal_cfg_hash(cfg, optimizer_class, eval_cfg)
    ckpt, runs = None, []
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        safe = str(dataset_name).replace(" ", "_").replace("/", "_")
        ckpt = os.path.join(checkpoint_dir, f"{PROTOCOL_NAME}_{safe}_{h}.json")
        if os.path.exists(ckpt):
            with open(ckpt, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("cfg_hash") != h or data.get("protocol") != PROTOCOL_NAME:
                raise ValueError(f"چک‌پوینت ناسازگار: {ckpt}")
            runs = data["runs"]
            if verbose and runs:
                print(f"♻️  [{dataset_name} | {PROTOCOL_NAME}] {len(runs)} run از قبل ذخیره شده — ادامه")
    done = {r["run"] for r in runs}
    todo = [r for r in range(1, n_runs + 1) if r not in done]
    parallel = n_procs > 1 and len(todo) > 1
    run_cfg = {**cfg, "n_jobs": 1} if parallel else cfg
    if verbose and todo:
        print(f"\n▶️  [{dataset_name} | {PROTOCOL_NAME}] run های {todo[0]}..{todo[-1]} "
              f"({len(todo)} run، {min(n_procs, len(todo)) if parallel else 1} پروسه)")
    kw = dict(X=X, y=y, cfg=run_cfg, optimizer_class=optimizer_class, groups=groups,
              dataset_name=dataset_name, eval_cfg=eval_cfg, verbose=False)
    for i, (r, rec) in enumerate(map_runs(run_internal_one, todo, kw, n_procs if parallel else 1)):
        runs.append(rec)
        runs.sort(key=lambda d: d["run"])
        if verbose:
            cv, loo = rec["cv"], rec["loocv"]
            print(f"   ✔️  run {r} ({i + 1}/{len(todo)}): CV ACC={cv['accuracy'] * 100:.2f}%"
                  + (f" | LOOCV ACC={loo['accuracy'] * 100:.2f}%" if loo else "")
                  + f" | genes={rec['n_genes']} | kernel={rec['svm_cfg']['kernel']} | "
                    f"{rec['time_total_s'] / 60:.1f} min", flush=True)
        if ckpt:
            _write(ckpt, {"dataset": dataset_name, "protocol": PROTOCOL_NAME,
                          "protocol_version": INTERNAL_PROTOCOL_VERSION, "label": LABEL,
                          "cfg_hash": h, "cfg": {k: v for k, v in cfg.items() if k != "n_jobs"},
                          "eval_cfg": eval_cfg,
                          "class_names": [str(c) for c in class_names] if class_names else None,
                          "runs": runs})
    runs = [r for r in runs if r["run"] <= n_runs]
    return {"dataset": dataset_name, "protocol": PROTOCOL_NAME, "runs": runs,
            "summary": summarize_internal(runs)}


def summarize_internal(runs):
    out = {"n_runs": len(runs)}
    for part in ("cv", "loocv"):
        keys = METRIC_KEYS if part == "cv" else LABEL_METRICS
        for k in keys:
            v = np.array([r[part][k] if r.get(part) else np.nan for r in runs], dtype=float)
            if np.all(np.isnan(v)):
                continue
            out[f"{part}_{k}_mean"] = float(np.nanmean(v))
            out[f"{part}_{k}_std"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
            out[f"{part}_{k}_max"] = float(np.nanmax(v))
            out[f"{part}_{k}_min"] = float(np.nanmin(v))
    for k in ("n_genes", "inner_search_fitness", "time_total_s"):
        v = np.array([r[k] for r in runs], dtype=float)
        out[f"{k}_mean"] = float(v.mean())
        out[f"{k}_std"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return out


def gene_frequency_internal(runs):
    counts = {}
    for r in runs:
        for g in r["genes"]:
            counts[g] = counts.get(g, 0) + 1
    return sorted(((g, c, c / len(runs)) for g, c in counts.items()), key=lambda t: -t[1])
