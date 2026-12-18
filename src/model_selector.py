"""
رجیستری بهینه‌سازها + اجرای هر الگوریتم با پروتکل بدون نشت (Nested CV).

⚠️ مسیر قدیمی حذف شد (Data Leakage): run_pipeline(X_reduced, y, ...) قبلاً
    - X_reduced رو می‌گرفت که *بیرون* و روی *کل* داده با SHAP فیلتر شده بود،
    - کرنل SVM رو روی *کل* داده انتخاب می‌کرد،
    - زیرمجموعه‌ی پیدا‌شده رو با evaluate_final_subset روی *همون* داده‌ای که باهاش انتخاب شده
      بود با CV ارزیابی می‌کرد.
  یعنی نمونه‌های «تست» در همه‌ی مراحل انتخاب دیده می‌شدن. چون این امضا (ورودی از قبل فیلترشده)
  ذاتاً آلوده است، run_pipeline حالا خطا می‌ده. به‌جاش:
      run_algorithm_nested(X_raw, y, dataset_name, algorithm=..., cfg=...)
  که X خام (همه‌ی ژن‌ها، بدون پیش‌پردازش) می‌گیره و کل پایپ‌لاین رو داخل هر fold بیرونی اجرا
  می‌کنه (src/nested_cv.py).
"""

from .optimizers.igwo_optimizer import IGWO_Optimizer
from .optimizers.rime_lf_optimizer import RIMELF_Optimizer
from .optimizers.rime_only_optimizer import RIMEOnly_Optimizer
from .optimizers.igo_optimizer import IGO_Optimizer
from .optimizers.isboa_optimizer import ISBOA_Optimizer

ALGORITHMS = {
    "IGWO": IGWO_Optimizer,
    "RIME-LF": RIMELF_Optimizer,
    "RIME": RIMEOnly_Optimizer,
    "IGO": IGO_Optimizer,
    "ISBOA": ISBOA_Optimizer,
}


def run_algorithm_nested(X_raw, y, dataset_name, algorithm="RIME-LF", cfg=None, n_runs=30,
                         checkpoint_dir=None, verbose=True, **kwargs):
    """هر الگوریتم wrapper با همون پروتکل nested مقاله. X_raw باید خروجی خام
    load_and_clean_data باشه (نه از قبل فیلتر/اسکیل‌شده)."""
    from .nested_cv import run_nested
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm نامعتبر: {algorithm!r} — یکی از {list(ALGORITHMS)} باشه")
    if cfg is None:
        raise ValueError("cfg لازمه (مثلاً main.CFG)")
    return run_nested(X_raw, y, dataset_name, cfg, n_runs=n_runs,
                      optimizer_class=ALGORITHMS[algorithm], variant=algorithm,
                      checkpoint_dir=checkpoint_dir, verbose=verbose, **kwargs)


def run_pipeline(*args, **kwargs):
    raise RuntimeError(
        "run_pipeline حذف شده چون ورودی‌اش (X_reduced) روی کل داده فیلتر شده بود و ارزیابی‌اش روی "
        "همان داده انجام می‌شد (Data Leakage). از src.model_selector.run_algorithm_nested یا "
        "src.nested_cv.run_nested با X خام استفاده کنید."
    )
