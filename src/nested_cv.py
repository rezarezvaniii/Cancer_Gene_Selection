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


PROTOCOL_VERSION = 3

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
        pool, _ = get_kSV_features(Xtr, y_train, top_n=cfg["top_n"], seed=seed)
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
        "pred": pred.tolist(),
        "decision": np.asarray(dec).tolist(),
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
            fixed_svm_cfg=None, verbose=True, tag="", groups=None, top_k=None):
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
        y_pred[te] = f["pred"]
        if verbose:
            print(f"      {tag} run {run_idx} fold {k + 1}/{n_outer}: "
                  f"test acc={f['fold_test_accuracy'] * 100:.2f}% | AUC={f['fold_test_auc']:.3f} | "
                  f"inner search fitness={f['inner_search_fitness'] * 100:.2f}% | "
                  f"genes={f['n_genes']} | kernel={f['svm_cfg']['kernel']} | "
                  f"{f['time_filter_s'] + f['time_svm_config_s'] + f['time_search_s']:.0f}s")
        for key in ("pred", "decision", "test_idx"):
            f.pop(key)
        folds.append(f)

    if np.any(y_pred == -1):
        raise AssertionError("بعضی نمونه‌ها هیچ‌وقت در Outer Test پیش‌بینی نشدن")

    metrics = compute_metrics(y, y_pred, n_classes)
    auc_folds = [f["fold_test_auc"] for f in folds]
    return {
        "run": run_idx,
        "seed": seed,
        "protocol_version": PROTOCOL_VERSION,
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
               variant="full", checkpoint_dir=None, verbose=True, groups="auto", top_k=None):
    """R اجرای مستقل از پروتکل nested. هر run بلافاصله بعد از تموم شدن چک‌پوینت می‌شه."""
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
            with open(ckpt, "r", encoding="utf-8") as f:
                runs = json.load(f)["runs"]
            if runs and verbose:
                print(f"♻️  [{dataset_name} | {variant}] {len(runs)} run از قبل ذخیره شده — ادامه")
    done = {r["run"] for r in runs}

    for r in range(1, n_runs + 1):
        if r in done:
            continue
        if verbose:
            print(f"\n▶️  [{dataset_name} | {variant}] run {r}/{n_runs} (seed={1000 * r})")
        res = run_one(X, y, r, cfg, filter_mode, optimizer_class, fixed_svm_cfg,
                      verbose=verbose, tag=variant, groups=groups, top_k=top_k)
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
            with open(ckpt, "w", encoding="utf-8") as f:
                json.dump({"dataset": dataset_name, "variant": variant, "cfg_hash": h,
                           "protocol_version": PROTOCOL_VERSION,
                           "replicate_groups": describe_replicates(groups) if groups is not None else [],
                           "runs": runs}, f, ensure_ascii=False,
                          default=lambda o: o.item() if hasattr(o, "item") else str(o))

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
