"""
پیش‌پردازش بدون نشت اطلاعات (Data Leakage) — همه‌چیز فقط روی Outer Train fit می‌شه.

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

REPLICATE_CORR_THRESHOLD = 0.999


class FoldPreprocessor:
    def fit(self, X_train):
        X = pd.DataFrame(X_train).astype(float)
        if not X.columns.is_unique:
            raise ValueError("ستون‌های X باید اسم یکتا داشته باشن (data_loader این رو تضمین می‌کنه).")
        observed = X.notna().any(axis=0)
        X = X.loc[:, observed]
        means = X.mean(axis=0)
        Xf = X.fillna(means)
        sd = Xf.std(axis=0, ddof=0)
        keep = sd > 0
        self.columns_ = Xf.columns[keep]
        self.mean_ = means[keep]
        self.scale_ = sd[keep]
        self.n_input_features_ = X_train.shape[1]
        self.n_dropped_all_nan_ = int((~observed).sum())
        self.n_dropped_constant_ = int((~keep).sum())
        return self

    def transform(self, X):
        X = pd.DataFrame(X)[self.columns_].astype(float)
        X = X.fillna(self.mean_)
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X_train):
        return self.fit(X_train).transform(X_train)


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
