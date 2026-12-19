"""
ابزارهای مشترک بین بهینه‌سازها (RIME-LF، RIME، IGWO، IGO، ISBOA):
- ساخت طبقه‌بند SVM و انتخاب خودکار کرنل (فقط روی داده‌ای که بهش داده می‌شه = Outer Train)
- کراس‌ولیدیشن داخلی تطبیقی (متناسب با کوچیک‌ترین کلاس) و آگاه از نمونه‌های تکراری (groups)
- کش فیتنس (برای جلوگیری از محاسبه‌ی دوباره‌ی زیرمجموعه‌های تکراری)
- ارزیابی موازی جمعیت با joblib

⚠️ اصلاحات نشت اطلاعات (Data Leakage) — نسخه‌ی پروتکل ۳:
  1) کل پیش‌پردازش (حذف ژن all-NaN، imputation با میانگین، حذف ژن بدون واریانس، z-score) حالا
     *داخل هر fold داخلی* و فقط روی Inner Train fit می‌شه: Pipeline[FoldPreprocessor, SVC].
     ورودی FitnessCache و auto_select_kernel داده‌ی *خام* (پیش‌پردازش‌نشده) Outer Train است، پس
     هیچ آماره‌ای (میانگین imputation، فیلتر واریانس، میانگین/انحراف معیار) از نمونه‌های Inner
     Validation وارد مدل اون fold نمی‌شه. (نسخه‌ی ۲ فقط StandardScaler رو داخل fold داشت و
     imputation/فیلتر واریانس از کل Outer Train میومد.) فرمول فیتنس (Eq. 4 مقاله) عوض نشده:
         fitness(s) = Acc_CV(s) − λ·|s|/N
  2) اگه دیتاست نمونه‌ی تکراری/تقریباً یکسان داشته باشه (مثلاً SRBCT: دو ردیف با همبستگی
     0.9999999995)، تقسیم‌بندی داخلی با StratifiedGroupKFold انجام می‌شه تا دو نسخه‌ی یک نمونه
     هیچ‌وقت هم‌زمان در train و validation نباشن. بدون نمونه‌ی تکراری، تقسیم‌بندی دقیقاً همون
     RepeatedStratifiedKFold/StratifiedKFold قبلیه.
  3) evaluate_final_subset و evaluate_topk_subset حذف شدن (الان خطا می‌دن): هر دو یک زیرمجموعه‌ی
     ژنی رو که روی *همون* داده انتخاب شده بود با CV روی *همون* داده ارزیابی می‌کردن (selection
     bias؛ Ambroise & McLachlan 2002). ارزیابی معتبر فقط از src/nested_cv.py میاد.
"""

import math
import numpy as np
from sklearn.model_selection import (cross_val_score, StratifiedKFold, RepeatedStratifiedKFold,
                                     StratifiedGroupKFold)
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from joblib import Parallel, delayed

from ..preprocessing import FoldPreprocessor
import warnings

warnings.filterwarnings('ignore')


def levy_flight(shape, rng, beta=1.5):
    """پرواز لِوی (الگوریتم Mantegna) — برای SBOA (مرحله‌ی سوم اکتشاف، Eq. 5 مقاله).
    beta=1.5: مقدار استاندارد استفاده‌شده در اکثر مقالات متاهیوریستیک (از جمله SBOA اصلی)."""
    num = math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2))
    sigma_u = (num / den) ** (1 / beta)
    u = rng.normal(0, sigma_u, shape)
    v = rng.normal(0, 1, shape)
    return u / (np.abs(v) ** (1 / beta))


# ----------------------------------------------------------------------------------------
# تقسیم‌بندی CV (آگاه از نمونه‌های تکراری)
# ----------------------------------------------------------------------------------------
def has_replicates(groups):
    """True اگه حداقل دو نمونه در یک گروه باشن (نمونه‌ی تکراری/تقریباً یکسان)."""
    return groups is not None and len(np.unique(groups)) < len(groups)


def adaptive_n_splits(y, max_splits=10, groups=None):
    """تعداد fold ها رو بر اساس کوچیک‌ترین کلاس تنظیم می‌کنه تا خطا نده (مهم برای دیتاست‌های
    خیلی کوچیک). اگه گروه تکراری وجود داشته باشه، تعداد *گروه‌های* هر کلاس ملاکه."""
    y = np.asarray(y)
    _, counts = np.unique(y, return_counts=True)
    n = min(max_splits, int(counts.min()))
    if has_replicates(groups):
        groups = np.asarray(groups)
        n = min(n, min(len(np.unique(groups[y == c])) for c in np.unique(y)))
    return max(2, n)


def adaptive_cv(y, max_splits=10):
    return StratifiedKFold(n_splits=adaptive_n_splits(y, max_splits), shuffle=True, random_state=42)


def stratified_splits(y, n_splits, n_repeats=1, random_state=0, groups=None):
    """لیست (train_idx, val_idx) برای CV داخلی.
    بدون نمونه‌ی تکراری: دقیقاً StratifiedKFold (n_repeats=1) یا RepeatedStratifiedKFold — همون
    تقسیم‌بندی نسخه‌ی قبلی. با نمونه‌ی تکراری: StratifiedGroupKFold (هر تکرار با seed جدا) تا
    اعضای یک گروه هیچ‌وقت بین train و validation پخش نشن."""
    y = np.asarray(y)
    dummy = np.zeros(len(y))
    if not has_replicates(groups):
        if n_repeats == 1:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        else:
            cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                         random_state=random_state)
        return list(cv.split(dummy, y))
    groups = np.asarray(groups)
    splits = []
    for r in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state + r)
        splits.extend(sgkf.split(dummy, y, groups))
    return splits


# ----------------------------------------------------------------------------------------
# مدل
# ----------------------------------------------------------------------------------------
def make_svm(kernel="rbf", C=10.0, gamma="scale", degree=3, class_weight=None):
    return SVC(kernel=kernel, C=C, gamma=gamma, degree=degree, class_weight=class_weight,
               random_state=42, tol=1e-4)


def make_model(svm_cfg):
    """Pipeline[FoldPreprocessor, SVM] — باید روی داده‌ی *خام* fit بشه. هر جا این مدل با CV ارزیابی
    بشه (cross_val_score برای هر fold clone می‌کنه)، کل پیش‌پردازش فقط روی بخش آموزشی همون fold
    fit می‌شه و بخش validation/test فقط transform می‌شه (همون ستون‌ها و همون آماره‌ها)."""
    return make_pipeline(FoldPreprocessor(), make_svm(**svm_cfg))


def auto_select_kernel(X, y, candidates=None, verbose=True, n_repeats=3, groups=None):
    """
    روی ژن‌های فیلترشده، چند ترکیب kernel/C/class_weight رو با CV تکرارشونده امتحان می‌کنه و
    بهترین رو برمی‌گردونه. ⚠️ فقط باید با داده‌ی آموزشی (Outer Train) صدا زده بشه —
    src/nested_cv.py این رو تضمین می‌کنه. CV این تابع خودش «CV داخلی» روی Outer Train است.

      1) هم class_weight=None و هم 'balanced' امتحان می‌شه (دیتاست‌های نامتوازن مثل Colon).
      2) چند مقدار C امتحان می‌شه.
      3) میانگین چند تکرار CV گرفته می‌شه تا انتخاب به یک split شانسی وابسته نباشه.
      4) X باید *خام* باشه: پیش‌پردازش کامل داخل هر fold داخلی fit می‌شه (make_model)، و نمونه‌های
         تکراری (groups) با هم می‌مونن.
    """
    if candidates is None:
        candidates = []
        for cw in (None, "balanced"):
            for C in (1.0, 10.0, 100.0):
                candidates.append({"kernel": "rbf", "C": C, "gamma": "scale", "class_weight": cw})
                candidates.append({"kernel": "linear", "C": C, "gamma": "scale", "class_weight": cw})
            candidates.append({"kernel": "poly", "C": 10.0, "gamma": 0.001, "degree": 3, "class_weight": cw})

    Xv = np.asarray(X, dtype=float)
    n_splits = adaptive_n_splits(y, max_splits=5, groups=groups)
    split_sets = [stratified_splits(y, n_splits, 1, 100 + r, groups) for r in range(n_repeats)]

    best_score, best_cfg = -np.inf, candidates[0]
    for cfg in candidates:
        scores = []
        for splits in split_sets:
            try:
                scores.append(cross_val_score(make_model(cfg), Xv, y, cv=splits, n_jobs=1).mean())
            except Exception:
                scores.append(-np.inf)
        score = float(np.mean(scores))
        if verbose:
            cw_tag = cfg.get("class_weight") or "none"
            print(f"   ⚙️  kernel={cfg['kernel']:<7} C={cfg.get('C'):<6} gamma={cfg.get('gamma')} "
                  f"class_weight={cw_tag:<8}\tCV acc={score:.4f}")
        if score > best_score:
            best_score, best_cfg = score, cfg
    if verbose:
        print(f"   ✅ Auto-selected config: {best_cfg} (CV acc={best_score:.4f})")
    return best_cfg


class FitnessCache:
    """کش می‌کنه تا فیتنس یک زیرمجموعه‌ی ژنی که قبلاً محاسبه شده دوباره محاسبه نشه.

    فیتنس (Eq. 4 مقاله، بدون تغییر):  fitness(s) = Acc_CV(s) − penalty_coef · |s| / N

    Acc_CV با RepeatedStratifiedKFold (چند تقسیم‌بندی متفاوت، نه یک split ثابت — برای کم کردن
    overfit جستجو به نویز یک split) روی *همون داده‌ای که به بهینه‌ساز داده شده* (= ستون‌های
    خام Outer Train) حساب می‌شه؛ پیش‌پردازش داخل هر fold داخلی روی Inner Train fit می‌شه. ⚠️ این عدد فقط برای هدایت جستجوست و چون روی داده‌ی آموزشی و بعد از انتخاب
    حساب می‌شه، خوش‌بینانه است؛ هیچ‌وقت به‌عنوان دقت گزارش نمی‌شه — دقت گزارش‌شده فقط از
    پیش‌بینی Outer Test در src/nested_cv.py میاد.

    groups (اختیاری): شناسه‌ی گروه نمونه‌های تکراری؛ اعضای یک گروه با هم در یک fold می‌مونن."""

    def __init__(self, X, y, svm_cfg, penalty_coef, n_features_total, cv_splits=5, cv_repeats=2,
                 groups=None):
        self.X = X
        self.Xv = np.asarray(X, dtype=float)
        self.y = np.asarray(y)
        self.svm_cfg = svm_cfg
        self.penalty_coef = penalty_coef
        self.n_features_total = n_features_total
        self.cache = {}
        n_splits = adaptive_n_splits(self.y, max_splits=cv_splits, groups=groups)
        self.cv = stratified_splits(self.y, n_splits, cv_repeats, 42, groups)

    def _cv_accuracy(self, indices):
        return cross_val_score(make_model(self.svm_cfg), self.Xv[:, list(indices)], self.y,
                               cv=self.cv, n_jobs=1).mean()

    def _score_one(self, key):
        if key in self.cache:
            return self.cache[key]
        indices = list(key)
        if len(indices) < 2:
            self.cache[key] = 0.0
            return 0.0
        try:
            acc = self._cv_accuracy(indices)
            penalty = self.penalty_coef * (len(indices) / self.n_features_total)
            fitness = acc - penalty
        except Exception:
            fitness = 0.0
        self.cache[key] = fitness
        return fitness

    def batch_score(self, binary_positions, n_jobs=-1):
        """binary_positions: آرایه (N, n_features) صفر و یک. خروجی: آرایه فیتنس‌ها."""
        keys = [tuple(sorted(np.where(row == 1)[0].tolist())) for row in binary_positions]
        uncached = [k for k in set(keys) if k not in self.cache]
        if uncached:
            results = Parallel(n_jobs=n_jobs, prefer="threads")(
                delayed(self._score_one)(k) for k in uncached
            )
            for k, r in zip(uncached, results):
                self.cache[k] = r
        return np.array([self.cache[k] for k in keys])

    def raw_accuracy(self, indices):
        """دقت CV داخلی خام (بدون جریمه) — فقط برای دیباگ، نه گزارش."""
        if len(indices) < 2:
            return 0.0
        try:
            return self._cv_accuracy(indices)
        except Exception:
            return 0.0


_LEGACY_EVAL_MSG = (
    "{name} حذف شده: این تابع یک زیرمجموعه‌ی ژنی را که روی همین داده انتخاب شده بود، با CV روی "
    "همین داده ارزیابی می‌کرد (Data Leakage / selection bias). برای ارزیابی معتبر از "
    "src.nested_cv.run_nested استفاده کنید (برای حالت «K ژن برتر SHAP» آرگومان top_k را بدهید)."
)


def evaluate_topk_subset(*args, **kwargs):
    raise RuntimeError(_LEGACY_EVAL_MSG.format(name="evaluate_topk_subset"))


def evaluate_final_subset(*args, **kwargs):
    raise RuntimeError(_LEGACY_EVAL_MSG.format(name="evaluate_final_subset"))
