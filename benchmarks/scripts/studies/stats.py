"""Статистическая обработка результатов вычислительных экспериментов.

Единица наблюдения — «испытуемый» (независимый случайный сценарий симулятора):
кадры и цели одного «испытуемого» сначала сводятся к одному числу (медиане),
и только затем сравниваются между «испытуемыми». Это исключает трактовку
соседних кадров одного движения как независимых наблюдений.

* доверительные интервалы — перцентильный бутстреп по «испытуемым» (10 000 повторов);
* парные сравнения — критерий Уилкоксона (знаковых рангов) на одинаковых сценариях;
* поправка на множественные сравнения — Холм;
* размер эффекта — ранговая бисериальная корреляция r (−1…1) и медиана парной разности.

Статистическая значимость на симуляторе не доказывает эффективности для людей.
"""
from __future__ import annotations

import math

import numpy as np


def describe(x) -> dict:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(a) == 0:
        return {"n": 0}
    q1, q3 = np.percentile(a, [25, 75])
    return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "iqr": float(q3 - q1),
            "min": float(a.min()), "max": float(a.max()), "p90": float(np.percentile(a, 90)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99))}


def bootstrap_ci(x, stat=np.median, n: int = 10000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(a) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    s = np.apply_along_axis(stat, 1, a[idx]) if stat not in (np.mean, np.median) else stat(a[idx], axis=1)
    return float(np.percentile(s, 100 * alpha / 2)), float(np.percentile(s, 100 * (1 - alpha / 2)))


def paired(a, b, seed: int = 0) -> dict:
    """Парное сравнение b относительно a (одинаковые сценарии): разность b − a."""
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    d = b - a
    out = {"n": int(len(d)), "median_a": float(np.median(a)) if len(a) else np.nan,
           "median_b": float(np.median(b)) if len(b) else np.nan,
           "median_diff": float(np.median(d)) if len(d) else np.nan}
    out["rel_change_pct"] = (out["median_b"] - out["median_a"]) / out["median_a"] * 100 if out["median_a"] else np.nan
    out["diff_ci95"] = bootstrap_ci(d, np.median, seed=seed)
    nz = d[d != 0]
    if len(nz) >= 5:
        res = wilcoxon(nz)
        ranks = _ranks(np.abs(nz))
        wp, wm = ranks[nz > 0].sum(), ranks[nz < 0].sum()
        out.update(p=float(res.pvalue), r_rb=float((wp - wm) / (wp + wm)))
    else:
        out.update(p=float("nan"), r_rb=float("nan"))
    return out


def _ranks(a: np.ndarray) -> np.ndarray:
    from scipy.stats import rankdata

    return rankdata(a)


def holm(pvals: list[float]) -> list[float]:
    """Поправка Холма (возвращает скорректированные p в исходном порядке)."""
    p = np.asarray(pvals, float)
    order = np.argsort(np.where(np.isfinite(p), p, np.inf))
    m = int(np.isfinite(p).sum())
    adj = np.full_like(p, np.nan)
    running = 0.0
    for rank, i in enumerate(order):
        if not np.isfinite(p[i]):
            continue
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def cluster_bootstrap_rate(hits_by_subject: list[np.ndarray], n: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Доля попаданий с ДИ, учитывающим зависимость целей внутри «испытуемого» (бутстреп по испытуемым)."""
    rng = np.random.default_rng(seed)
    hs = [np.asarray(h, float) for h in hits_by_subject if len(h)]
    tot = np.concatenate(hs)
    est = float(tot.mean())
    k = len(hs)
    reps = []
    for _ in range(n):
        pick = rng.integers(0, k, k)
        reps.append(np.concatenate([hs[i] for i in pick]).mean())
    return est, float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))
