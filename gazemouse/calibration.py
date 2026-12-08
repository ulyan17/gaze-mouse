"""Модель отображения «признаки взгляда → координаты экрана» и её калибровка.

Модель — регрессия с L2-регуляризацией (ridge):

    экран_x, экран_y = W · φ(z)

где z — признаки (см. :mod:`gazemouse.features`), нормированные на
фиксированные характерные масштабы, а φ(z) — полином 2-й степени по двум
главным признакам (смещение радужки по x и y, либо поворот головы в режиме
«head») плюс линейные члены остальных (поза головы, положение лица в кадре).

Нормировка на *фиксированные* масштабы (а не на дисперсию выборки) важна:
за время калибровки голова почти не двигается, и стандартизация по выборке
раздула бы шум этих признаков. С фиксированным масштабом регуляризация
естественно подавляет признаки, которые при калибровке не менялись.

Робастность: в каждой точке отбрасываются первые ``settle`` секунд
(перевод взгляда) и выбросы (> 2.5 MAD от медианы).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# характерные масштабы признаков (для нормировки)
SCALES = {
    "gaze": np.array([0.08, 0.04, 0.08, 0.15, 0.08, 0.25, 0.25]),
    "hybrid": np.array([0.08, 0.04, 0.08, 0.15, 0.08, 0.25, 0.25]),
    "head": np.array([0.10, 0.06, 0.20, 0.20]),
}


def calibration_targets(n: int, w: int, h: int, margin: float) -> list[tuple[int, int]]:
    """Точки калибровки: сетка 3x3 (n=9), 4x4 (n=16) или 5 точек."""
    if n == 5:
        rel = [(0.5, 0.5), (0, 0), (1, 0), (0, 1), (1, 1)]
    else:
        k = 4 if n >= 16 else 3
        g = np.linspace(0, 1, k)
        rel = [(x, y) for y in g for x in g]
        # «змейка» — меньше длинных перескоков взгляда
        rows = [rel[i * k:(i + 1) * k] for i in range(k)]
        rel = [p for i, r in enumerate(rows) for p in (r if i % 2 == 0 else r[::-1])]
    mx, my = margin * w, margin * h
    return [(int(mx + x * (w - 2 * mx)), int(my + y * (h - 2 * my))) for x, y in rel]


def validation_targets(n: int, w: int, h: int, margin: float, seed: int = 7) -> list[tuple[int, int]]:
    """Точки проверки — НЕ совпадают с калибровочными (честная оценка)."""
    rng = np.random.default_rng(seed)
    base = [(0.42, 0.56), (0.25, 0.3), (0.75, 0.3), (0.3, 0.75), (0.7, 0.72),
            (0.15, 0.55), (0.85, 0.5), (0.5, 0.15), (0.5, 0.88)]
    pts = base[:n] if n <= len(base) else base + [tuple(rng.uniform(0.1, 0.9, 2)) for _ in range(n - len(base))]
    mx, my = margin * w, margin * h
    return [(int(mx + x * (w - 2 * mx)), int(my + y * (h - 2 * my))) for x, y in pts]


def robust_samples(samples: np.ndarray, k: float = 2.5) -> np.ndarray:
    """Отбросить выбросы по медианному абсолютному отклонению (покомпонентно)."""
    if len(samples) < 5:
        return samples
    med = np.median(samples, axis=0)
    mad = np.median(np.abs(samples - med), axis=0) + 1e-9
    keep = np.all(np.abs(samples - med) <= k * 1.4826 * mad + 1e-6, axis=1)
    return samples[keep] if keep.sum() >= 3 else samples


@dataclass
class GazeModel:
    mode: str = "gaze"
    screen_w: int = 1920
    screen_h: int = 1080
    ridge: float = 1e-3
    mean: np.ndarray | None = None
    weights: np.ndarray | None = None      # (n_terms, 2)
    offset: np.ndarray = field(default_factory=lambda: np.zeros(2))  # коррекция дрейфа
    metrics: dict = field(default_factory=dict)
    created: str = ""

    # ------------------------------------------------------------------
    def _design(self, X: np.ndarray) -> np.ndarray:
        Z = (np.atleast_2d(X) - self.mean) / SCALES[self.mode][: X.shape[-1]]
        a, b = Z[:, 0], Z[:, 1]
        cols = [np.ones(len(Z)), a, b, a * a, b * b, a * b]
        cols += [Z[:, j] for j in range(2, Z.shape[1])]
        if self.mode != "head" and Z.shape[1] >= 5:
            # взаимодействие «взгляд × поворот головы» — компенсация поворота
            cols += [a * Z[:, 3], b * Z[:, 4]]
        return np.stack(cols, axis=1)

    @property
    def fitted(self) -> bool:
        return self.weights is not None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "GazeModel":
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        self.mean = X.mean(axis=0)
        A = self._design(X)
        # не штрафуем свободный член
        reg = np.eye(A.shape[1]) * self.ridge * len(A)
        reg[0, 0] = 0.0
        self.weights = np.linalg.solve(A.T @ A + reg, A.T @ Y)
        self.offset = np.zeros(2)
        self.created = time.strftime("%Y-%m-%d %H:%M:%S")
        pred = self.predict_many(X)
        err = np.linalg.norm(pred - Y, axis=1)
        self.metrics["train_rmse_px"] = float(np.sqrt(np.mean(err ** 2)))
        self.metrics["train_samples"] = int(len(X))
        return self

    def predict_many(self, X: np.ndarray) -> np.ndarray:
        return self._design(np.asarray(X, float)) @ self.weights + self.offset

    def predict(self, x: np.ndarray, clip: bool = True) -> tuple[float, float]:
        p = self.predict_many(np.asarray(x, float)[None, :])[0]
        if clip:
            p[0] = min(max(p[0], 0), self.screen_w - 1)
            p[1] = min(max(p[1], 0), self.screen_h - 1)
        return float(p[0]), float(p[1])

    def drift_correct(self, x: np.ndarray, true_xy: tuple[float, float]) -> None:
        """Однточечная коррекция дрейфа: пользователь смотрит на известную точку."""
        p = self.predict_many(np.asarray(x, float)[None, :])[0]
        self.offset = self.offset + (np.asarray(true_xy, float) - p)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "mode": self.mode, "screen_w": self.screen_w, "screen_h": self.screen_h,
            "ridge": self.ridge, "mean": self.mean.tolist(), "weights": self.weights.tolist(),
            "offset": self.offset.tolist(), "metrics": self.metrics, "created": self.created,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GazeModel":
        m = cls(mode=d["mode"], screen_w=d["screen_w"], screen_h=d["screen_h"], ridge=d.get("ridge", 1e-3))
        m.mean = np.array(d["mean"])
        m.weights = np.array(d["weights"])
        m.offset = np.array(d.get("offset", [0, 0]), float)
        m.metrics = d.get("metrics", {})
        m.created = d.get("created", "")
        return m

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "GazeModel | None":
        path = Path(path)
        if not path.exists():
            return None
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            print(f"[calibration] профиль повреждён ({exc}); нужна повторная калибровка")
            return None


# ----------------------------------------------------------------------
def accuracy_report(targets: np.ndarray, preds: np.ndarray, radius_px: float,
                    screen_w_px: int, screen_w_cm: float, distance_cm: float) -> dict:
    """Метрики точности.

    * ``hit_rate`` — доля проб, в которых оценка взгляда попала в круг радиуса
      ``radius_px`` вокруг цели (основной показатель «точность позиционирования»);
    * ``mean_error_px`` / ``median_error_px`` — средняя/медианная ошибка;
    * ``mean_error_deg`` — та же ошибка в угловых градусах при заданном
      расстоянии до экрана.
    """
    targets, preds = np.asarray(targets, float), np.asarray(preds, float)
    err = np.linalg.norm(preds - targets, axis=1)
    px_per_cm = screen_w_px / max(screen_w_cm, 1e-6)
    err_deg = np.degrees(np.arctan((err / px_per_cm) / distance_cm))
    return {
        "n": int(len(err)),
        "radius_px": float(radius_px),
        "hit_rate": float(np.mean(err <= radius_px)) if len(err) else 0.0,
        "mean_error_px": float(np.mean(err)) if len(err) else math.nan,
        "median_error_px": float(np.median(err)) if len(err) else math.nan,
        "p90_error_px": float(np.percentile(err, 90)) if len(err) else math.nan,
        "mean_error_deg": float(np.mean(err_deg)) if len(err) else math.nan,
        "errors_px": err.tolist(),
    }
