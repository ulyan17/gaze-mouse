"""Статистические показатели точности и качества распознавания.

Все функции работают с numpy-массивами и не требуют SciPy:

* ``error_stats`` — средняя, медиана, RMSE, СКО, P90, P95, максимум;
* ``hit_rate`` + ``wilson_ci`` — доля попаданий и её доверительный интервал
  Уилсона;
* ``bootstrap_ci`` — бутстреп-интервал (фиксированное зерно, воспроизводимо);
* ``poisson_rate_ci`` — точный (Гарвуд) интервал частоты редких событий,
  например ложных кликов в минуту;
* ``classification`` — Precision, Recall, F1;
* ``angular_error_deg`` — угловая ошибка только при **измеренных** размерах
  экрана и расстоянии до глаз.
"""
from __future__ import annotations

import math

import numpy as np

DEFAULT_RADII = (25, 50, 60, 75, 100, 150)


def error_stats(errors) -> dict:
    e = np.asarray([x for x in errors if x is not None and np.isfinite(x)], dtype=float)
    if e.size == 0:
        return {"n": 0, "mean": None, "median": None, "rmse": None, "sd": None, "p90": None, "p95": None, "max": None}
    return {
        "n": int(e.size),
        "mean": float(e.mean()),
        "median": float(np.median(e)),
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "sd": float(e.std(ddof=1)) if e.size > 1 else 0.0,
        "p90": float(np.percentile(e, 90)),
        "p95": float(np.percentile(e, 95)),
        "max": float(e.max()),
    }


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def hit_rate(errors, radius: float, failures: int = 0) -> dict:
    """Доля попаданий; неудачные попытки (``failures``) считаются промахами."""
    e = np.asarray([x for x in errors if x is not None and np.isfinite(x)], dtype=float)
    n = int(e.size) + int(failures)
    k = int((e <= radius).sum())
    lo, hi = wilson_ci(k, n)
    return {"radius": float(radius), "hits": k, "n": n, "rate": k / n if n else 0.0, "ci95": [lo, hi]}


def hit_rates(errors, radii=DEFAULT_RADII, failures: int = 0) -> list[dict]:
    return [hit_rate(errors, r, failures) for r in radii]


def bootstrap_ci(values, stat=np.median, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size < 2:
        return (None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, (n_boot, v.size))
    s = np.apply_along_axis(stat, 1, v[idx])
    return (float(np.percentile(s, 100 * alpha / 2)), float(np.percentile(s, 100 * (1 - alpha / 2))))


def _poisson_cdf(k: int, mu: float) -> float:
    term = math.exp(-mu)
    s = term
    for i in range(1, k + 1):
        term *= mu / i
        s += term
    return min(1.0, s)


def poisson_rate_ci(k: int, exposure: float, conf: float = 0.95) -> tuple[float, float]:
    """Точный интервал Гарвуда для числа событий ``k`` за время ``exposure`` (например, минут)."""
    if exposure <= 0:
        return (0.0, float("inf"))
    a = (1 - conf) / 2

    def solve(target, kk, lo, hi):
        for _ in range(200):
            mid = (lo + hi) / 2
            if _poisson_cdf(kk, mid) > target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else solve(1 - a, k - 1, 0.0, k + 50 * math.sqrt(k + 1) + 50)
    upper = solve(a, k, 0.0, k + 50 * math.sqrt(k + 1) + 50)
    return (lower / exposure, upper / exposure)


def classification(tp: int, fp: int, fn: int, tn: int | None = None) -> dict:
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else None
    out = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1}
    if rec is not None:
        out["recall_ci95"] = list(wilson_ci(tp, tp + fn))
    return out


def angular_error_deg(error_px: float, px_per_mm: float, distance_mm: float) -> float:
    return math.degrees(math.atan2(error_px / px_per_mm, distance_mm))


def region_of(x: float, y: float, w: int, h: int, grid: int = 3) -> str:
    cx = min(grid - 1, max(0, int(x / w * grid)))
    cy = min(grid - 1, max(0, int(y / h * grid)))
    names_y = ["верх", "середина", "низ"] if grid == 3 else [str(i) for i in range(grid)]
    names_x = ["лево", "центр", "право"] if grid == 3 else [str(i) for i in range(grid)]
    return f"{names_y[cy]}-{names_x[cx]}"


def center_or_periphery(x: float, y: float, w: int, h: int) -> str:
    """Центральная область — эллипс с полуосями 25 % ширины и высоты вокруг центра экрана."""
    u, v = (x - w / 2) / (0.25 * w), (y - h / 2) / (0.25 * h)
    return "центр" if u * u + v * v <= 1.0 else "периферия"
