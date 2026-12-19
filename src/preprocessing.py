"""
پیش‌پردازش بدون نشت اطلاعات (Data Leakage) — همه‌چیز فقط روی بخش آموزشی همون fold fit می‌شه
(Outer Train برای فیلتر SHAP و مدل نهایی؛ Inner Train برای هر fold داخلی CV).

FoldPreprocessor
    به ترتیب و فقط با آماره‌های داده‌ی آموزشی:
      1) حذف ژن‌هایی که در *داده‌ی آموزشی* کاملاً خالی (all-NaN) هستن
      2) imputation با میانگین هر ژن در داده‌ی آموزشی
      3) حذف ژن‌هایی که در *داده‌ی آموزشی* واریانس صفر دارن
      4) استانداردسازی (z-score) با میانگین/انحراف معیار داده‌ی آموزشی (ddof=0، مثل StandardScaler)
    transform روی داده‌ی تست فقط همین آماره‌های ذخیره‌شده رو اعمال می‌کنه؛ هیچ آماره‌ای از تست
    محاسبه نمی‌شه. قبلاً (data_loader با scale=True) مراحل ۱ تا ۴ روی *کل* دیتاست، قبل از split،
    انجام می‌شد.

find_replicate_groups
    نمونه‌هایی که در عمل یک نمونه‌ان (کپی دقیق یا همبستگی پروفایل ≥ آستانه، مثلاً SRBCT ردیف ۹ و
    ۷۲ با r = 0.9999999995) رو در یک گروه می‌ذاره تا در تقسیم‌بندی‌ها (بیرونی و داخلی) هیچ‌وقت یکی
    در train و دیگری در test/validation قرار نگیره (هم‌پوشانی train/test). این مرحله از برچسب
    استفاده نمی‌کنه و هیچ آماره‌ای از آن وارد مدل نمی‌شه — فقط «واحد نمونه‌گیری مستقل» رو مشخص
    می‌کنه (مثل شناسه‌ی بیمار). مرکز/مقیاس هر ردیف فقط از مقادیر همون ردیف محاسبه می‌شه.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

REPLICATE_CORR_THRESHOLD = 0.999


class FoldPreprocessor(TransformerMixin, BaseEstimator):
    """یک estimator سازگار با scikit-learn (قابل clone و قرار گرفتن در Pipeline).

    دو جا استفاده می‌شه:
      - CV داخلی (فیتنس RIME-LF و انتخاب کرنل): Pipeline[FoldPreprocessor, SVC] با cross_val_score
        برای هر fold داخلی clone و فقط روی *Inner Train* همون fold fit می‌شه؛ Inner Validation فقط
        transform می‌شه (همون ستون‌ها، همون میانگین/انحراف معیار).
      - مدل نهایی هر fold بیرونی: همون Pipeline روی *کل Outer Train* fit می‌شه و Outer Test فقط
        transform/predict می‌شه.
    ورودی می‌تونه DataFrame (اسم ستون و index حفظ می‌شه) یا ndarray باشه."""

    def fit(self, X, y=None):
        is_df = isinstance(X, pd.DataFrame)
        if is_df and not X.columns.is_unique:
            raise ValueError("ستون‌های X باید اسم یکتا داشته باشن (data_loader این رو تضمین می‌کنه).")
        A = np.asarray(X, dtype=float)
        if A.ndim != 2:
            raise ValueError("FoldPreprocessor expects a 2-D input")
        nan_mask = np.isnan(A)
        observed = ~nan_mask.all(axis=0)                       # 1) all-NaN در train
        means = np.zeros(A.shape[1])
        if observed.any():
            means[observed] = np.nanmean(A[:, observed], axis=0)  # 2) میانگین train
        Af = np.where(nan_mask, means, A) if nan_mask.any() else A
        sd = Af.std(axis=0)                                     # ddof=0، مثل StandardScaler
        # 3) واریانس صفر در train. تلرانس نسبی لازمه: انحراف معیار یک ستون ثابت با گرد کردن
        # ممیز شناور ممکنه 1e-17 بشه (نه دقیقاً صفر) و تقسیم بر اون نویز رو بزرگ می‌کنه.
        tol = 10 * np.finfo(float).eps * np.maximum(1.0, np.abs(means))
        keep = observed & (sd > tol)
        self.keep_idx_ = np.flatnonzero(keep)
        self.n_features_in_ = A.shape[1]
        self.n_dropped_all_nan_ = int((~observed).sum())
        self.n_dropped_constant_ = int((observed & ~keep).sum())
        self._input_is_df = is_df
        if is_df:
            self.columns_ = X.columns[keep]
            self.mean_ = pd.Series(means[keep], index=self.columns_)
            self.scale_ = pd.Series(sd[keep], index=self.columns_)
        else:
            self.columns_ = self.keep_idx_
            self.mean_ = means[keep]
            self.scale_ = sd[keep]
        return self

    def transform(self, X):
        mean = np.asarray(self.mean_, dtype=float)
        scale = np.asarray(self.scale_, dtype=float)
        if isinstance(X, pd.DataFrame):
            if self._input_is_df:
                A = X[self.columns_].to_numpy(dtype=float)       # انتخاب ستون با اسم
            else:
                A = X.to_numpy(dtype=float)[:, self.keep_idx_]
        else:
            A = np.asarray(X, dtype=float)
            if A.shape[1] != self.n_features_in_:
                raise ValueError(f"expected {self.n_features_in_} columns, got {A.shape[1]}")
            A = A[:, self.keep_idx_]
        nan_mask = np.isnan(A)
        if nan_mask.any():                                       # 4) imputation با میانگین train
            A = np.where(nan_mask, mean, A)
        Z = (A - mean) / scale                                   # 5) z-score با آماره‌های train
        if isinstance(X, pd.DataFrame):
            cols = self.columns_ if self._input_is_df else X.columns[self.keep_idx_]
            return pd.DataFrame(Z, index=X.index, columns=cols)
        return Z


def find_replicate_groups(X, threshold=REPLICATE_CORR_THRESHOLD):
    """برچسب گروه برای هر نمونه (آرایه‌ی int به طول n). نمونه‌های بدون کپی، گروه یکتای خودشون
    رو دارن. اعضای یک گروه: همبستگی پیرسون پروفایل بیان ≥ threshold (یا کپی دقیق)."""
    A = np.asarray(X, dtype=float)
    n = A.shape[0]
    # NaN های هر ردیف با میانگین همون ردیف پر می‌شن (فقط برای تشخیص؛ از ردیف‌های دیگه استفاده نمی‌شه)
    row_mean = np.nanmean(A, axis=1, keepdims=True)
    A = np.where(np.isnan(A), row_mean, A)
    Z = A - A.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(Z, axis=1, keepdims=True)
    Z = np.divide(Z, norm, out=np.zeros_like(Z), where=norm > 0)
    C = Z @ Z.T

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ii, jj = np.where(np.triu(C >= threshold, k=1))
    for i, j in zip(ii, jj):
        parent[find(i)] = find(j)
    # کپی‌های دقیق (شامل ردیف‌های ثابت که همبستگی‌شون تعریف نشده)
    seen = {}
    for i in range(n):
        key = A[i].tobytes()
        if key in seen:
            parent[find(i)] = find(seen[key])
        else:
            seen[key] = i

    roots = [find(i) for i in range(n)]
    _, groups = np.unique(roots, return_inverse=True)
    return groups.astype(int)


def describe_replicates(groups):
    """لیست گروه‌هایی که بیش از یک عضو دارن (برای لاگ/گزارش)."""
    groups = np.asarray(groups)
    out = []
    for g in np.unique(groups):
        members = np.where(groups == g)[0]
        if len(members) > 1:
            out.append(members.tolist())
    return out
