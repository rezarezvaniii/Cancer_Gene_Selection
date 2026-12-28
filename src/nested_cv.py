"""
پروتکل ارزیابی بدون نشت اطلاعات (Nested Cross-Validation) برای SHAP-RIME-LF.

چرا این فایل لازم شد (پاسخ به ایراد ۲-۱ داور / استاد):
    نسخه‌ی قبلی (main.py -> run_pipeline) این کارها رو روی *کل* نمونه‌ها انجام می‌داد:
        imputation + StandardScaler  ->  SHAP (Random Forest)  ->  انتخاب کرنل SVM
        ->  جستجوی RIME-LF  ->  ارزیابی نهایی با CV
    یعنی همون نمونه‌هایی که بعداً به‌عنوان «تست» در CV نهایی استفاده می‌شدن، قبلاً در انتخاب
    ۶۰ ژن، انتخاب کرنل و انتخاب زیرمجموعه‌ی نهایی دیده شده بودن (selection bias؛
    Ambroise & McLachlan, PNAS 2002).

پروتکل (نسخه‌ی ۳، PROTOCOL_VERSION) — برای هر یک از R اجرای مستقل:
    seed_r = 1000 * r
    تقسیم داده به K=5 fold بیرونی طبقه‌بندی‌شده (StratifiedKFold، random_state=seed_r؛ اگه
    دیتاست نمونه‌ی تکراری داشته باشه StratifiedGroupKFold تا دو نسخه‌ی یک نمونه هیچ‌وقت در
    train و test پخش نشن)
    برای هر fold بیرونی k:
        fit_fold_model(Outer Train)   <- فقط X و y آموزشی به این تابع داده می‌شه؛ تست اصلاً
                                         پارامترش نیست:
            1) FoldPreprocessor روی کل Outer Train (حذف ژن all-NaN / imputation / حذف ژن بدون
               واریانس / z-score) — فقط ورودی فیلتر SHAP
            2) Random Forest + TreeSHAP فقط روی Outer Train  -> ۶۰ ژن برتر (استخر)
            3) انتخاب کرنل/C/class_weight SVM با CV داخلی روی ستون‌های *خام* استخر
            4) RIME-LF با فیتنس CV داخلی روی ستون‌های *خام* استخر
               در 3 و 4، مدل هر fold داخلی Pipeline[FoldPreprocessor, SVC] است: پیش‌پردازش
               فقط روی Inner Train همون fold fit و روی Inner Validation فقط اعمال می‌شه.
            5) مدل نهایی Pipeline[FoldPreprocessor, SVC] روی کل Outer Train (ستون‌های خام ژن‌های
               انتخاب‌شده) — پیش‌پردازش این مدل فقط از Outer Train میاد
        FoldModel.predict(Outer Test) <- تنها استفاده از تست: اعمال پیش‌پردازش ذخیره‌شده و پیش‌بینی
    معیارهای برچسبی (Accuracy, Balanced Acc, Macro-F1, MCC, Sensitivity, Specificity): از
    پیش‌بینی‌های out-of-fold هر K fold کنار هم (هر نمونه دقیقاً یک بار، توسط مدلی که اون رو ندیده).
    AUC: برای هر fold بیرونی *جدا* (برچسب‌ها و decision_function همون fold) حساب می‌شه، چون
    خروجی decision_function مدل‌های SVM مستقل مقیاس یکسانی ندارن و کنار هم گذاشتنشون معتبر نیست؛
    AUC هر run = میانگین AUC fold ها (± انحراف معیار بین fold ها). fold ای که AUC براش تعریف
    نشده (کلاسی در تستش نیست) NaN ثبت و شمرده می‌شه، با عدد دیگه‌ای جایگزین نمی‌شه.
    عدد گزارش‌شده = میانگین ± انحراف معیار روی R run.

تغییرات نسخه‌ی ۲ نسبت به نسخه‌ی ۱ (چک‌پوینت‌های نسخه‌ی ۱ دوباره استفاده نمی‌شن):
    - حذف ژن‌های بدون واریانس/all-NaN از data_loader (قبل از split) به داخل fold منتقل شد
    - scaler در CV داخلی (فیتنس و انتخاب کرنل) داخل هر fold داخلی fit می‌شه
    - تشخیص و گروه‌بندی نمونه‌های تکراری (هم‌پوشانی train/test)
    - اسم ستون‌های تکراری یکتا شد (Colon: ۹۱ اسم تکراری)
تغییرات نسخه‌ی ۳ نسبت به نسخه‌ی ۲:
    - کل پیش‌پردازش CV داخلی (نه فقط scaler) داخل هر fold داخلی و روی Inner Train fit می‌شه
    - AUC به‌صورت fold-wise (به‌جای AUC تجمیعی از decision_function مدل‌های مختلف)

بازبینی‌پذیری (قالب چک‌پوینت ۲، CHECKPOINT_SCHEMA — پروتکل علمی و نتایج همون نسخه‌ی ۳):
    هر fold بیرونی اندیس نمونه‌های Outer Test، y_true، y_pred و decision_function مدل نهایی رو
    ذخیره می‌کنه؛ verify_run_record نشون می‌ده همه‌ی معیارهای گزارش‌شده دقیقاً از همین‌ها میان.
"""

import os
import json
import time
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, confusion_matrix, roc_auc_score)

from .preprocessing import FoldPreprocessor, find_replicate_groups, describe_replicates
from .shapley_filter import get_kSV_features
from .optimizers.common import (auto_select_kernel, make_model, adaptive_n_splits,
                                stratified_splits, FitnessCache)
from .optimizers.rime_lf_optimizer import RIMELF_Optimizer
from .parallel_runs import map_runs


PROTOCOL_VERSION = 3

# نسخه‌ی *قالب* چک‌پوینت (جدا از نسخه‌ی پروتکل علمی؛ در hash نیست چون روی نتایج اثری نداره):
#   1 = نسخه‌ی اول v3: فقط معیارهای هر fold، بدون پیش‌بینی تک‌تک نمونه‌ها
#   2 = برای هر fold بیرونی: اندیس نمونه‌های Outer Test، y_true، y_pred، decision_function
#       (همون خروجی‌هایی که accuracy و AUC اون fold ازشون حساب شده) + متادیتا (دیتاست، پروتکل،
#       run، seed، شماره‌ی fold، ژن‌ها، کانفیگ SVM). چک‌پوینت قالب ۱ موقع بارگذاری ارتقا داده
#       می‌شه (_upgrade_schema1_run) و چک‌پوینت قالب جدیدتر از این کد رد می‌شه.
CHECKPOINT_SCHEMA = 2

METRIC_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "mcc",
               "sensitivity", "specificity", "auc"]


def random_filter(columns, top_n, seed):
    """جایگزین فیلتر SHAP برای ablation (w/o SHAP). از داده/برچسب استفاده نمی‌کنه."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(columns), size=min(top_n, len(columns)), replace=False)
    return [columns[i] for i in idx]


# ----------------------------------------------------------------------------------------
# معیارها
# ----------------------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, n_classes):
    """معیارهای برچسبی روی پیش‌بینی‌های out-of-fold (AUC جداست: fold_auc / aggregate_fold_auc)."""
    labels = np.arange(n_classes)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tp = np.diag(cm).astype(float)
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = cm.sum() - tp - fn - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        sens = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        spec = np.where(tn + fp > 0, tn / (tn + fp), np.nan)

    if n_classes == 2:
        # کلاس مثبت = برچسب ۱ (بعد از LabelEncoder، ترتیب الفبایی اسم کلاس‌ها — اسم کلاس‌ها در
        # خروجی ذخیره می‌شه). recall تک‌تک کلاس‌ها هم جدا ذخیره می‌شه (per_class_recall).
        sensitivity, specificity = float(sens[1]), float(spec[1])
    else:
        # چندکلاسه: میانگین macro
        sensitivity, specificity = float(np.nanmean(sens)), float(np.nanmean(spec))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "per_class_recall": [float(v) for v in sens],
    }


def fold_auc(y_true, scores, n_classes, model_classes=None):
    """ROC-AUC یک fold بیرونی، فقط با برچسب‌ها و decision_function همون fold.

    دوکلاسه: roc_auc_score(y, score) — score مثبت = کلاس با برچسب ۱.
    چندکلاسه: میانگین macro از AUC های one-vs-rest *همه‌ی* n_classes کلاس (ستون k از
    decision_function با shape='ovr' برای کلاس k) — همون تعریف قبلی، ولی fold به fold.
    اگه AUC تعریف‌شده نباشه (کلاسی در تست این fold نیست، یا مدل این fold همه‌ی کلاس‌ها رو در
    آموزش ندیده) NaN برمی‌گرده — هیچ عدد جایگزینی ساخته نمی‌شه."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    labels = np.arange(n_classes)
    if model_classes is not None and not np.array_equal(np.asarray(model_classes), labels):
        return float("nan")
    if not np.all(np.isin(labels, y_true)):
        return float("nan")
    if not np.all(np.isfinite(scores)):
        return float("nan")
    if n_classes == 2:
        return float(roc_auc_score(y_true, scores))
    if scores.ndim != 2 or scores.shape[1] != n_classes:
        return float("nan")
    return float(np.mean([roc_auc_score((y_true == k).astype(int), scores[:, k]) for k in labels]))


def aggregate_fold_auc(aucs):
    """میانگین و انحراف معیار (ddof=1) AUC های fold-level معتبر + تعداد fold های معتبر/نامعتبر."""
    v = np.asarray(aucs, dtype=float)
    valid = v[~np.isnan(v)]
    return {
        "auc": float(valid.mean()) if len(valid) else float("nan"),
        "auc_fold_std": float(valid.std(ddof=1)) if len(valid) > 1 else float("nan"),
        "n_auc_folds_valid": int(len(valid)),
        "n_auc_folds_invalid": int(len(v) - len(valid)),
    }


# ----------------------------------------------------------------------------------------
# آموزش داخل یک fold بیرونی — فقط با Outer Train
# ----------------------------------------------------------------------------------------
class FoldModel:
    """همه‌ی چیزهایی که از Outer Train یاد گرفته شده. predict تنها جاییه که Outer Test مصرف می‌شه.
    clf = Pipeline[FoldPreprocessor, SVC] که روی ستون‌های خام ژن‌های انتخاب‌شده‌ی Outer Train fit
    شده؛ preprocessor = پیش‌پردازش کل Outer Train که فقط ورودی فیلتر SHAP بود (برای گزارش)."""

    def __init__(self, preprocessor, pool, svm_cfg, genes, clf, info):
        self.preprocessor = preprocessor
        self.pool = list(pool)
        self.svm_cfg = svm_cfg
        self.genes = list(genes)
        self.clf = clf
        self.info = info

    def predict(self, X_test_raw):
        Xte = X_test_raw[self.genes]          # خام؛ پیش‌پردازشِ fit‌شده روی Outer Train داخل clf اعمال می‌شه
        return self.clf.predict(Xte), self.clf.decision_function(Xte)


def fit_fold_model(X_train_raw, y_train, seed, cfg, filter_mode="shap",
                   optimizer_class=RIMELF_Optimizer, fixed_svm_cfg=None,
                   groups_train=None, top_k=None):
    """کل مراحل یادگیری SHAP-RIME-LF روی *فقط* داده‌ی آموزشی. داده‌ی تست پارامتر این تابع نیست.

    top_k: اگه داده بشه، به‌جای جستجوی wrapper، دقیقاً top_k ژن اول رتبه‌بندی SHAP (همون fold)
           انتخاب می‌شه (برای آزمایش «تعداد ژن ثابت»)."""
    y_train = np.asarray(y_train)

    # 1) پیش‌پردازش کل Outer Train — فقط برای ورودی فیلتر (SHAP/تصادفی)
    prep = FoldPreprocessor().fit(X_train_raw)
    Xtr = prep.transform(X_train_raw)

    # 2) فیلتر — فقط روی train
    t0 = time.perf_counter()
    if filter_mode == "shap":
        pool, _ = get_kSV_features(Xtr, y_train, top_n=cfg["top_n"], seed=seed,
                                   n_jobs=cfg.get("n_jobs", -1))
    elif filter_mode == "random":
        pool = random_filter(list(Xtr.columns), cfg["top_n"], seed)
    else:
        raise ValueError(filter_mode)
    t_filter = time.perf_counter() - t0
    # ستون‌های *خام* استخر: CV داخلی (کرنل و فیتنس) پیش‌پردازش رو در هر fold داخلی فقط روی
    # Inner Train fit می‌کنه (make_model = Pipeline[FoldPreprocessor, SVC])
    Xtr_p = X_train_raw[pool]

    # 3) کانفیگ SVM — فقط با CV داخلی روی train
    t0 = time.perf_counter()
    svm_cfg = fixed_svm_cfg if fixed_svm_cfg is not None else \
        auto_select_kernel(Xtr_p, y_train, verbose=False, groups=groups_train)
    t_cfg = time.perf_counter() - t0

    # 4) wrapper — فیتنس فقط با CV داخلی روی train
    t0 = time.perf_counter()
    if top_k is not None:
        k = max(2, min(int(top_k), len(pool)))
        genes = list(pool[:k])
        cache = FitnessCache(Xtr_p, y_train, svm_cfg, cfg["penalty_coef"], Xtr_p.shape[1],
                             cv_splits=cfg["search_cv_splits"], cv_repeats=cfg["search_cv_repeats"],
                             groups=groups_train)
        inner_fitness = cache.raw_accuracy([Xtr_p.columns.get_loc(g) for g in genes])
        history, n_evals = [], 1
    else:
        opt = optimizer_class(
            Xtr_p, y_train, svm_cfg=svm_cfg, n_wolves=cfg["n_agents"], max_iter=cfg["max_iter"],
            penalty_coef=cfg["penalty_coef"], n_jobs=cfg["n_jobs"], verbose=False, seed=seed,
            patience=cfg["patience"], search_cv_splits=cfg["search_cv_splits"],
            search_cv_repeats=cfg["search_cv_repeats"], n_top_candidates=1, groups=groups_train,
        )
        _, _, history, top_candidates = opt.optimize()
        genes, inner_fitness = top_candidates[0]
        n_evals = len(opt.cache.cache)
    t_search = time.perf_counter() - t0

    # 5) مدل نهایی روی کل Outer Train (پیش‌پردازش داخل Pipeline، فقط با آماره‌های Outer Train)
    clf = make_model(svm_cfg).fit(Xtr_p[genes], y_train)

    info = {
        "n_train": int(len(y_train)),
        "n_features_after_preprocessing": int(Xtr.shape[1]),
        "n_dropped_all_nan_train": prep.n_dropped_all_nan_,
        "n_dropped_constant_train": prep.n_dropped_constant_,
        "inner_search_fitness": float(inner_fitness),   # خوش‌بینانه، داخل train — فقط برای مقایسه
        "n_fitness_evals": int(n_evals),
        "n_iterations": len(history),
        "history": [float(h) for h in history],
        "time_filter_s": t_filter,
        "time_svm_config_s": t_cfg,
        "time_search_s": t_search,
    }
    return FoldModel(prep, pool, svm_cfg, genes, clf, info)


def check_split(train_idx, test_idx, groups=None):
    """نگهبان: train و test هیچ نمونه (و هیچ گروه نمونه‌ی تکراری) مشترکی ندارن."""
    tr, te = set(np.asarray(train_idx).tolist()), set(np.asarray(test_idx).tolist())
    if tr & te:
        raise AssertionError(f"Outer train/test overlap: {sorted(tr & te)[:10]}")
    if groups is not None:
        g = np.asarray(groups)
        shared = set(g[list(tr)].tolist()) & set(g[list(te)].tolist())
        if shared:
            raise AssertionError(f"Replicate group split across train/test: {sorted(shared)[:10]}")


def _run_fold(X, y, train_idx, test_idx, seed, cfg, filter_mode, optimizer_class, fixed_svm_cfg,
              groups=None, top_k=None):
    train_idx, test_idx = np.asarray(train_idx), np.asarray(test_idx)
    check_split(train_idx, test_idx, groups)
    groups_train = None if groups is None else np.asarray(groups)[train_idx]

    model = fit_fold_model(X.iloc[train_idx], y[train_idx], seed, cfg, filter_mode,
                           optimizer_class, fixed_svm_cfg, groups_train=groups_train, top_k=top_k)

    # تنها استفاده از Outer Test: پیش‌بینی، و بعد معیارهای همین fold
    pred, dec = model.predict(X.iloc[test_idx])
    n_classes = int(len(np.unique(y)))
    auc = fold_auc(y[test_idx], dec, n_classes, model_classes=model.clf.classes_)

    return {
        "test_idx": test_idx.tolist(),
        "y_true": y[test_idx].tolist(),
        "y_pred": pred.tolist(),
        "decision": np.asarray(dec, dtype=float).tolist(),
        "model_classes": np.asarray(model.clf.classes_).tolist(),
        "genes": model.genes,
        "n_genes": len(model.genes),
        "svm_cfg": model.svm_cfg,
        "fold_test_accuracy": float(np.mean(pred == y[test_idx])),
        "fold_test_auc": auc,
        **model.info,
    }


# ----------------------------------------------------------------------------------------
# یک run کامل (K fold بیرونی)
# ----------------------------------------------------------------------------------------
def outer_splits(y, n_splits, seed, groups=None):
    """بدون نمونه‌ی تکراری دقیقاً StratifiedKFold(shuffle=True, random_state=seed) (مثل نسخه‌ی ۱)."""
    return stratified_splits(y, n_splits, 1, seed, groups)


def run_one(X, y, run_idx, cfg, filter_mode="shap", optimizer_class=RIMELF_Optimizer,
            fixed_svm_cfg=None, verbose=True, tag="", groups=None, top_k=None, dataset_name=None):
    if not X.columns.is_unique:
        raise ValueError("X باید اسم ستون یکتا داشته باشه (data_loader.load_and_clean_data).")
    y = np.asarray(y)
    seed = 1000 * run_idx
    n_classes = int(len(np.unique(y)))
    n_outer = adaptive_n_splits(y, max_splits=cfg["outer_folds"], groups=groups)

    y_pred = np.full(len(y), -1)
    folds = []
    t_run = time.perf_counter()
    for k, (tr, te) in enumerate(outer_splits(y, n_outer, seed, groups)):
        f = _run_fold(X, y, tr, te, seed + k, cfg, filter_mode, optimizer_class, fixed_svm_cfg,
                      groups=groups, top_k=top_k)
        if np.any(y_pred[te] != -1):
            raise AssertionError("یک نمونه بیش از یک بار در Outer Test قرار گرفت")
        y_pred[te] = f["y_pred"]
        if verbose:
            print(f"      {tag} run {run_idx} fold {k + 1}/{n_outer}: "
                  f"test acc={f['fold_test_accuracy'] * 100:.2f}% | AUC={f['fold_test_auc']:.3f} | "
                  f"inner search fitness={f['inner_search_fitness'] * 100:.2f}% | "
                  f"genes={f['n_genes']} | kernel={f['svm_cfg']['kernel']} | "
                  f"{f['time_filter_s'] + f['time_svm_config_s'] + f['time_search_s']:.0f}s")
        # ثبت برای بازبینی: همون پیش‌بینی‌ها و decision هایی که معیارهای این fold ازشون حساب شد
        f = {**_fold_metadata(dataset_name, run_idx, seed, seed + k, k, n_outer,
                              X.index[np.asarray(te)].tolist(), "recorded"), **f}
        verify_fold_record(f, n_classes)
        folds.append(f)

    if np.any(y_pred == -1):
        raise AssertionError("بعضی نمونه‌ها هیچ‌وقت در Outer Test پیش‌بینی نشدن")

    metrics = compute_metrics(y, y_pred, n_classes)
    auc_folds = [f["fold_test_auc"] for f in folds]
    res = {
        "run": run_idx,
        "seed": seed,
        "protocol_version": PROTOCOL_VERSION,
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "dataset": dataset_name,
        "n_classes": n_classes,
        "n_outer_folds": n_outer,
        **metrics,
        **aggregate_fold_auc(auc_folds),     # auc = میانگین AUC fold ها؛ auc_fold_std بین fold ها
        "auc_folds": auc_folds,
        "mean_n_genes": float(np.mean([f["n_genes"] for f in folds])),
        "mean_inner_search_fitness": float(np.mean([f["inner_search_fitness"] for f in folds])),
        "n_fitness_evals": int(sum(f["n_fitness_evals"] for f in folds)),
        "time_filter_s": float(sum(f["time_filter_s"] for f in folds)),
        "time_svm_config_s": float(sum(f["time_svm_config_s"] for f in folds)),
        "time_search_s": float(sum(f["time_search_s"] for f in folds)),
        "time_total_s": float(time.perf_counter() - t_run),
        "folds": folds,
    }
    verify_run_record(res)
    return res


# ----------------------------------------------------------------------------------------
# بازبینی‌پذیری چک‌پوینت: پیش‌بینی‌های ذخیره‌شده‌ی هر fold بیرونی
# ----------------------------------------------------------------------------------------
AUDIT_FOLD_KEYS = ("dataset", "protocol_version", "run", "run_seed", "fold_seed", "outer_fold",
                   "n_outer_folds", "test_idx", "test_sample_ids", "y_true", "y_pred", "decision",
                   "model_classes", "genes", "n_genes", "svm_cfg", "audit_source")


def _fold_metadata(dataset_name, run_idx, run_seed, fold_seed, k, n_outer, sample_ids, source):
    return {"dataset": dataset_name, "protocol_version": PROTOCOL_VERSION, "run": int(run_idx),
            "run_seed": int(run_seed), "fold_seed": int(fold_seed), "outer_fold": int(k + 1),
            "n_outer_folds": int(n_outer), "test_sample_ids": sample_ids, "audit_source": source}


def _same(a, b, tol=1e-12):
    return (np.isnan(a) and np.isnan(b)) or (not np.isnan(a) and not np.isnan(b) and abs(a - b) <= tol)


def fold_metrics_from_record(f, n_classes):
    """accuracy و AUC یک fold فقط از y_true / y_pred / decision ذخیره‌شده (همون توابع گزارش)."""
    y_true, y_pred = np.asarray(f["y_true"]), np.asarray(f["y_pred"])
    acc = float(np.mean(y_pred == y_true))
    auc = fold_auc(y_true, np.asarray(f["decision"], dtype=float), n_classes,
                   model_classes=f.get("model_classes"))
    return acc, auc


def verify_fold_record(f, n_classes):
    """پیش‌بینی‌های ذخیره‌شده باید دقیقاً accuracy و AUC گزارش‌شده‌ی همون fold رو بدن."""
    missing = [k for k in AUDIT_FOLD_KEYS if k not in f]
    if missing:
        raise AssertionError(f"fold record بدون فیلدهای بازبینی: {missing}")
    n = len(f["test_idx"])
    if not (len(f["y_true"]) == len(f["y_pred"]) == len(f["decision"]) == len(f["test_sample_ids"]) == n):
        raise AssertionError("طول اندیس/برچسب/پیش‌بینی/decision یک fold یکسان نیست")
    if f["n_genes"] != len(f["genes"]):
        raise AssertionError("n_genes با تعداد ژن‌های ذخیره‌شده نمی‌خونه")
    acc, auc = fold_metrics_from_record(f, n_classes)
    if acc != f["fold_test_accuracy"] or not _same(auc, f["fold_test_auc"]):
        raise AssertionError(
            f"run {f['run']} fold {f['outer_fold']}: پیش‌بینی‌های ذخیره‌شده acc={acc}, AUC={auc} می‌دن، "
            f"گزارش‌شده acc={f['fold_test_accuracy']}, AUC={f['fold_test_auc']}")
    return acc, auc


def verify_run_record(run, n_classes=None):
    """کل یک run از روی پیش‌بینی‌های ذخیره‌شده: هر نمونه دقیقاً یک بار در Outer Test، معیارهای
    برچسبی (تجمیع out-of-fold) و AUC (میانگین fold ها) دقیقاً همون اعداد ذخیره‌شده."""
    n_classes = int(n_classes if n_classes is not None else run["n_classes"])
    folds = run["folds"]
    if len(folds) != run["n_outer_folds"]:
        raise AssertionError(f"run {run['run']}: {len(folds)} fold ذخیره شده، {run['n_outer_folds']} انتظار")
    idx = np.concatenate([np.asarray(f["test_idx"], dtype=int) for f in folds])
    if len(np.unique(idx)) != len(idx) or not np.array_equal(np.sort(idx), np.arange(len(idx))):
        raise AssertionError(f"run {run['run']}: هر نمونه باید دقیقاً یک بار در Outer Test باشه")
    y_true, y_pred = np.empty(len(idx), int), np.empty(len(idx), int)
    for f in folds:
        verify_fold_record(f, n_classes)
        y_true[f["test_idx"]], y_pred[f["test_idx"]] = f["y_true"], f["y_pred"]
    m = compute_metrics(y_true, y_pred, n_classes)
    agg = aggregate_fold_auc([f["fold_test_auc"] for f in folds])
    for k in ("accuracy", "balanced_accuracy", "macro_f1", "mcc", "sensitivity", "specificity"):
        if not _same(m[k], run[k]):
            raise AssertionError(f"run {run['run']}: {k} از پیش‌بینی‌ها = {m[k]}، ذخیره‌شده = {run[k]}")
    for k in ("auc", "auc_fold_std"):
        if not _same(agg[k], run[k]):
            raise AssertionError(f"run {run['run']}: {k} از AUC fold ها = {agg[k]}، ذخیره‌شده = {run[k]}")
    if len(run["auc_folds"]) != len(folds) or not all(
            _same(a, f["fold_test_auc"]) for a, f in zip(run["auc_folds"], folds)):
        raise AssertionError(f"run {run['run']}: auc_folds با fold ها نمی‌خونه")
    return m


def _upgrade_schema1_run(run, X, y, groups, dataset_name):
    """چک‌پوینت قالب ۱ (اولین نسخه‌ی v3) پیش‌بینی‌های تک‌تک نمونه‌ها رو نداره. اون‌ها رو بدون اجرای
    دوباره‌ی جستجو بازسازی می‌کنه: همون split بیرونی (همون seed) و *فقط* مدل نهایی هر fold —
    Pipeline[FoldPreprocessor, SVC] با ژن‌ها و کانفیگ SVM ذخیره‌شده، fit روی Outer Train (قطعی؛
    SVC تصادفی نیست) — دوباره ساخته می‌شه. بعد باید دقیقاً همون accuracy و AUC هر fold و همون
    معیارهای run رو بده، وگرنه خطا (یعنی کد یا داده از زمان اون run عوض شده و چک‌پوینت قابل
    استفاده نیست). نتایج ذخیره‌شده هیچ‌وقت تغییر نمی‌کنن؛ فقط فیلدهای بازبینی اضافه می‌شن."""
    n_classes = int(len(np.unique(y)))
    splits = list(outer_splits(y, run["n_outer_folds"], run["seed"], groups))
    if len(splits) != len(run["folds"]):
        raise AssertionError(f"run {run['run']}: تعداد fold چک‌پوینت با split فعلی نمی‌خونه")
    for k, ((tr, te), f) in enumerate(zip(splits, run["folds"])):
        if f["n_train"] != len(tr):
            raise AssertionError(f"run {run['run']} fold {k + 1}: n_train={f['n_train']} ولی split فعلی {len(tr)}")
        clf = make_model(f["svm_cfg"]).fit(X.iloc[tr][f["genes"]], y[tr])
        Xte = X.iloc[te][f["genes"]]
        f.update({"test_idx": np.asarray(te).tolist(), "y_true": y[te].tolist(),
                  "y_pred": clf.predict(Xte).tolist(),
                  "decision": np.asarray(clf.decision_function(Xte), dtype=float).tolist(),
                  "model_classes": np.asarray(clf.classes_).tolist()})
        f.update(_fold_metadata(dataset_name, run["run"], run["seed"], run["seed"] + k, k,
                                run["n_outer_folds"], X.index[np.asarray(te)].tolist(),
                                "reconstructed_final_model"))
    run.setdefault("dataset", dataset_name)
    run.setdefault("n_classes", n_classes)
    verify_run_record(run, n_classes)          # هر عدم تطابق -> AssertionError
    run["checkpoint_schema"] = CHECKPOINT_SCHEMA
    return run


def _write_checkpoint(path, dataset_name, variant, h, groups, runs, class_names=None):
    payload = {"dataset": dataset_name, "variant": variant, "cfg_hash": h,
               "protocol_version": PROTOCOL_VERSION, "checkpoint_schema": CHECKPOINT_SCHEMA,
               "replicate_groups": describe_replicates(groups) if groups is not None else [],
               "runs": runs}
    if class_names is not None:
        payload["class_names"] = [str(c) for c in class_names]
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)                      # نوشتن اتمی: چک‌پوینت نصفه‌نیمه نمی‌مونه


def _load_checkpoint(path, dataset_name, variant, h, X, y, groups, verbose=True):
    """چک‌پوینت فقط وقتی دوباره استفاده می‌شه که دقیقاً همین دیتاست/variant/پیکربندی/پروتکل باشه.
    قالب ۱ -> ارتقا (با نسخه‌ی پشتیبان از فایل اصلی)؛ قالب ناشناخته/جدیدتر -> خطا."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    expect = {"dataset": dataset_name, "variant": variant, "cfg_hash": h,
              "protocol_version": PROTOCOL_VERSION}
    bad = {k: (data.get(k), v) for k, v in expect.items() if data.get(k) != v}
    bad.update({f"runs[{r.get('run')}].protocol_version": (r.get("protocol_version"), PROTOCOL_VERSION)
                for r in data.get("runs", []) if r.get("protocol_version") != PROTOCOL_VERSION})
    if bad:
        raise ValueError(f"چک‌پوینت ناسازگار، دوباره استفاده نمی‌شه: {path} -> {bad}")
    schema = data.get("checkpoint_schema", 1)
    if schema > CHECKPOINT_SCHEMA:
        raise ValueError(f"چک‌پوینت با قالب {schema} از نسخه‌ی جدیدتر کد ساخته شده ({path})")
    runs = data["runs"]
    if schema < CHECKPOINT_SCHEMA or any(r.get("checkpoint_schema", 1) < CHECKPOINT_SCHEMA for r in runs):
        legacy = [r for r in runs if r.get("checkpoint_schema", 1) < CHECKPOINT_SCHEMA]
        for r in legacy:
            _upgrade_schema1_run(r, X, y, groups, dataset_name)
        backup = path[:-len(".json")] + f".schema{schema}.bak.json"
        if not os.path.exists(backup):
            import shutil
            shutil.copy2(path, backup)
        if verbose:
            print(f"🔎 [{dataset_name} | {variant}] {len(legacy)} run قالب قدیمی چک‌پوینت: پیش‌بینی‌های "
                  f"Outer Test از مدل نهایی ذخیره‌شده بازسازی و با معیارهای ثبت‌شده تطبیق داده شد "
                  f"(نسخه‌ی اصلی: {os.path.basename(backup)})")
        return runs, True
    for r in runs:
        verify_run_record(r)
    return runs, False


def predictions_frame(runs, class_names=None):
    """جدول پیش‌بینی‌های Outer Test: یک ردیف برای هر (run, fold بیرونی, نمونه)."""
    rows = []
    for r in runs:
        for f in r["folds"]:
            cfg = f["svm_cfg"]
            dec = np.asarray(f["decision"], dtype=float)
            for i in range(len(f["test_idx"])):
                row = {"dataset": f["dataset"], "protocol": f"nested-v{f['protocol_version']}",
                       "run": f["run"], "run_seed": f["run_seed"], "fold_seed": f["fold_seed"],
                       "outer_fold": f["outer_fold"], "sample_index": f["test_idx"][i],
                       "sample_id": f["test_sample_ids"][i],
                       "y_true": f["y_true"][i], "y_pred": f["y_pred"][i]}
                if class_names is not None:
                    row["y_true_name"] = class_names[f["y_true"][i]]
                    row["y_pred_name"] = class_names[f["y_pred"][i]]
                if dec.ndim == 1:
                    row["decision"] = dec[i]                 # دوکلاسه: مثبت = کلاس با برچسب ۱
                else:
                    for c in range(dec.shape[1]):
                        row[f"decision_{c}"] = dec[i, c]     # چندکلاسه: ستون c = one-vs-rest کلاس c
                row.update({"n_genes": f["n_genes"], "genes": ";".join(f["genes"]),
                            "kernel": cfg.get("kernel"), "C": cfg.get("C"),
                            "gamma": cfg.get("gamma"), "class_weight": cfg.get("class_weight"),
                            "fold_test_accuracy": f["fold_test_accuracy"],
                            "fold_test_auc": f["fold_test_auc"], "audit_source": f["audit_source"]})
                rows.append(row)
    return pd.DataFrame(rows)


def _cfg_hash(cfg, filter_mode, optimizer_class, fixed_svm_cfg, top_k=None):
    key = {"cfg": {k: v for k, v in cfg.items() if k != "n_jobs"},
           "filter": filter_mode, "opt": optimizer_class.__name__,
           "fixed": fixed_svm_cfg, "protocol": PROTOCOL_VERSION}
    if top_k is not None:
        key["top_k"] = int(top_k)
    return hashlib.md5(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


def resolve_groups(X, groups="auto", verbose=True):
    """groups='auto': نمونه‌های تکراری/تقریباً یکسان رو خودکار پیدا می‌کنه (بدون برچسب).
    None: بدون گروه‌بندی. آرایه: همون آرایه."""
    if groups is None:
        return None
    if isinstance(groups, str):
        if groups != "auto":
            raise ValueError(groups)
        groups = find_replicate_groups(X)
    groups = np.asarray(groups)
    reps = describe_replicates(groups)
    if not reps:
        return None
    if verbose:
        print(f"🔗 {len(reps)} replicate group(s) found (near-identical samples kept together in "
              f"every train/test split): {reps[:10]}")
    return groups


def run_nested(X, y, dataset_name, cfg, n_runs=30, filter_mode="shap",
               optimizer_class=RIMELF_Optimizer, fixed_svm_cfg=None,
               variant="full", checkpoint_dir=None, verbose=True, groups="auto", top_k=None,
               class_names=None, n_procs=1):
    """R اجرای مستقل از پروتکل nested. هر run بلافاصله بعد از تموم شدن چک‌پوینت می‌شه.
    class_names (اختیاری): اسم کلاس‌ها به ترتیب برچسب‌های ۰..C-1، فقط برای ثبت در چک‌پوینت.
    n_procs: تعداد پروسه برای اجرای هم‌زمان run ها (۱ = سریالی، مثل قبل)."""
    y = np.asarray(y)
    groups = resolve_groups(X, groups, verbose=verbose)
    h = _cfg_hash(cfg, filter_mode, optimizer_class, fixed_svm_cfg, top_k)
    ckpt = None
    runs = []
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        safe = str(dataset_name).replace(" ", "_").replace("/", "_")
        ckpt = os.path.join(checkpoint_dir, f"nested_{safe}_{variant}_{h}.json")
        if os.path.exists(ckpt):
            runs, upgraded = _load_checkpoint(ckpt, dataset_name, variant, h, X, y, groups, verbose)
            if upgraded:
                _write_checkpoint(ckpt, dataset_name, variant, h, groups, runs, class_names)
            if runs and verbose:
                print(f"♻️  [{dataset_name} | {variant}] {len(runs)} run از قبل ذخیره شده — ادامه")
    done = {r["run"] for r in runs}
    todo = [r for r in range(1, n_runs + 1) if r not in done]

    # n_procs>1: run های مستقل هم‌زمان در پروسه‌های جدا (src/parallel_runs.py) — نتایج دقیقاً همون
    # اجرای سریالی؛ داخل هر پروسه n_jobs=1 (n_jobs در hash چک‌پوینت نیست و روی نتیجه اثری نداره)
    parallel = n_procs > 1 and len(todo) > 1
    run_cfg = {**cfg, "n_jobs": 1} if parallel else cfg
    if parallel and verbose:
        print(f"\n▶️  [{dataset_name} | {variant}] {len(todo)} run هم‌زمان روی {min(n_procs, len(todo))} "
              f"پروسه: {todo}")
    if not parallel and verbose and todo:
        print(f"\n▶️  [{dataset_name} | {variant}] run {todo[0]}/{n_runs} (seed={1000 * todo[0]})")
    kw = dict(X=X, y=y, cfg=run_cfg, filter_mode=filter_mode, optimizer_class=optimizer_class,
              fixed_svm_cfg=fixed_svm_cfg, verbose=verbose and not parallel, tag=variant,
              groups=groups, top_k=top_k, dataset_name=dataset_name)
    for i, (r, res) in enumerate(map_runs(run_one, todo, kw, n_procs if parallel else 1)):
        runs.append(res)
        runs.sort(key=lambda d: d["run"])
        if verbose:
            print(f"   ✔️  run {r}: ACC={res['accuracy'] * 100:.2f}% | "
                  f"BalAcc={res['balanced_accuracy'] * 100:.2f}% | F1={res['macro_f1'] * 100:.2f}% | "
                  f"MCC={res['mcc']:.3f} | AUC(fold mean)={res['auc']:.3f}±{res['auc_fold_std']:.3f} | "
                  f"genes≈{res['mean_n_genes']:.1f} | "
                  f"(inner search fitness={res['mean_inner_search_fitness'] * 100:.2f}%) | "
                  f"{res['time_total_s'] / 60:.1f} min")
        if ckpt:
            _write_checkpoint(ckpt, dataset_name, variant, h, groups, runs, class_names)
        if not parallel and verbose and i + 1 < len(todo):
            nxt = todo[i + 1]
            print(f"\n▶️  [{dataset_name} | {variant}] run {nxt}/{n_runs} (seed={1000 * nxt})")

    runs = [r for r in runs if r["run"] <= n_runs]
    return {"dataset": dataset_name, "variant": variant, "runs": runs,
            "summary": summarize(runs)}


def summarize(runs):
    out = {"n_runs": len(runs)}
    for k in METRIC_KEYS + ["mean_n_genes", "mean_inner_search_fitness"]:
        v = np.array([r[k] for r in runs], dtype=float)
        out[f"{k}_mean"] = float(np.nanmean(v))
        out[f"{k}_std"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
        out[f"{k}_max"] = float(np.nanmax(v))
        out[f"{k}_min"] = float(np.nanmin(v))
    for k in ("n_fitness_evals", "time_filter_s", "time_svm_config_s", "time_search_s", "time_total_s"):
        out[f"{k}_mean"] = float(np.mean([r[k] for r in runs]))
    # auc_mean/std بالا: بین run ها (هر run = میانگین AUC fold هاش). اینجا: همه‌ی R×K AUC fold-level
    out["auc_n_runs_valid"] = int(np.sum(~np.isnan([r["auc"] for r in runs])))
    agg = aggregate_fold_auc([a for r in runs for a in r.get("auc_folds", [])])
    out["auc_fold_level_mean"] = agg["auc"]
    out["auc_fold_level_std"] = agg["auc_fold_std"]
    out["auc_fold_level_n_valid"] = agg["n_auc_folds_valid"]
    out["auc_fold_level_n_invalid"] = agg["n_auc_folds_invalid"]
    return out


def gene_frequency(runs):
    """هر ژن در چند مدل (از R×K مدل fold) انتخاب شده — برای پایداری و تفسیر زیستی."""
    counts, total = {}, 0
    for r in runs:
        for f in r["folds"]:
            total += 1
            for g in f["genes"]:
                counts[g] = counts.get(g, 0) + 1
    return sorted(((g, c, c / total) for g, c in counts.items()), key=lambda t: -t[1]), total
