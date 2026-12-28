"""
اجرای موازی run های مستقل در چند پروسه (نه thread).

چرا پروسه: libsvm موقع fit/predict قفل GIL پایتون رو آزاد نمی‌کنه، پس n_jobs=-1 با joblib (thread)
عملاً موازی نیست. run های مختلف کاملاً مستقل‌اند (seed هر run = 1000·r و هیچ حالت مشترکی ندارن)،
پس اجرای هم‌زمانشون در پروسه‌های جدا دقیقاً همون نتایج اجرای سریالی رو می‌ده
(tests/test_protocols.py این رو چک می‌کنه)؛ فقط ترتیب تموم شدن run ها فرق می‌کنه.
"""

import contextlib
import io
import multiprocessing as mp

_STATE = {}


def _init(fn, kwargs, quiet):
    _STATE.update(fn=fn, kwargs=kwargs, quiet=quiet)


def _work(run_idx):
    fn, kwargs = _STATE["fn"], _STATE["kwargs"]
    if _STATE["quiet"]:
        with contextlib.redirect_stdout(io.StringIO()):
            return run_idx, fn(run_idx=run_idx, **kwargs)
    return run_idx, fn(run_idx=run_idx, **kwargs)


def map_runs(fn, run_ids, kwargs, n_procs=1, quiet=True):
    """برای هر r در run_ids، fn(run_idx=r, **kwargs) رو اجرا می‌کنه و (r, نتیجه) رو به ترتیب
    *تموم شدن* برمی‌گردونه (generator؛ فراخواننده بعد از هر نتیجه چک‌پوینت می‌کنه).
    fn باید تابع سطح ماژول باشه (قابل pickle). n_procs<=1 یعنی اجرای سریالی در همین پروسه."""
    run_ids = list(run_ids)
    if n_procs <= 1 or len(run_ids) <= 1:
        for r in run_ids:
            yield r, fn(run_idx=r, **kwargs)
        return
    ctx = mp.get_context("spawn")            # روی ویندوز تنها گزینه؛ روی لینوکس هم امن‌تر از fork
    with ctx.Pool(min(n_procs, len(run_ids)), initializer=_init,
                  initargs=(fn, kwargs, quiet)) as pool:
        for r, res in pool.imap_unordered(_work, run_ids):
            yield r, res
