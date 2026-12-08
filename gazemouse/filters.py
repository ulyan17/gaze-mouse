"""Фильтрация координат взгляда для устранения дрожания курсора.

* :class:`OneEuroFilter` — адаптивный ФНЧ (Casiez et al., CHI 2012): при
  медленном движении сильно сглаживает (убирает дрожание), при быстром
  (саккада) — почти не сглаживает (нет запаздывания).
* :class:`Kalman2D` — фильтр Калмана с моделью постоянной скорости.
* :class:`EMA` — экспоненциальное скользящее среднее (простейший вариант).
* :class:`DeadZone` — стабилизатор фиксации: курсор не двигается, пока
  взгляд остаётся в пределах небольшого радиуса.
* :class:`GazeSmoother` — цепочка «фильтр → мёртвая зона», собираемая из конфига.
"""
from __future__ import annotations

import math

import numpy as np


class _LowPass:
    def __init__(self) -> None:
        self.y: float | None = None

    def __call__(self, x: float, alpha: float) -> float:
        self.y = x if self.y is None else alpha * x + (1.0 - alpha) * self.y
        return self.y


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """One Euro Filter для одной координаты."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0) -> None:
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._x, self._dx = _LowPass(), _LowPass()
        self._t: float | None = None
        self._prev: float | None = None

    def reset(self) -> None:
        self._x, self._dx = _LowPass(), _LowPass()
        self._t = self._prev = None

    def __call__(self, x: float, t: float) -> float:
        if self._t is None:
            self._t, self._prev = t, x
            self._dx(0.0, 1.0)
            return self._x(x, 1.0)
        dt = max(t - self._t, 1e-4)
        self._t = t
        dx = (x - self._prev) / dt
        self._prev = x
        edx = self._dx(dx, _alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x(x, _alpha(cutoff, dt))


class OneEuro2D:
    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        self.fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x: float, y: float, t: float) -> tuple[float, float]:
        return self.fx(x, t), self.fy(y, t)


class Kalman2D:
    """Фильтр Калмана: состояние [x, y, vx, vy], модель постоянной скорости."""

    def __init__(self, process_noise: float = 50.0, measurement_noise: float = 2500.0) -> None:
        self.q, self.r = process_noise, measurement_noise
        self.reset()

    def reset(self) -> None:
        self.x: np.ndarray | None = None
        self.P = np.eye(4) * 1e4
        self.t: float | None = None

    def __call__(self, mx: float, my: float, t: float) -> tuple[float, float]:
        z = np.array([mx, my])
        if self.x is None:
            self.x = np.array([mx, my, 0.0, 0.0])
            self.t = t
            return mx, my
        dt = max(t - self.t, 1e-4)
        self.t = t
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        # шум процесса для модели «белое ускорение»
        g = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        Q = g @ g.T * self.q * 1000.0
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R = np.eye(2) * self.r
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        return float(self.x[0]), float(self.x[1])


class EMA:
    def __init__(self, alpha: float = 0.25) -> None:
        self.alpha = alpha
        self.v: np.ndarray | None = None

    def reset(self) -> None:
        self.v = None

    def __call__(self, x: float, y: float, t: float) -> tuple[float, float]:
        p = np.array([x, y])
        self.v = p if self.v is None else self.alpha * p + (1 - self.alpha) * self.v
        return float(self.v[0]), float(self.v[1])


class Identity:
    def reset(self) -> None:
        pass

    def __call__(self, x: float, y: float, t: float) -> tuple[float, float]:
        return x, y


class DeadZone:
    """Стабилизатор фиксации.

    Пока точка остаётся в круге радиуса ``radius`` вокруг «якоря», выход не
    меняется. При выходе за круг якорь сдвигается так, чтобы точка оказалась
    на его границе — движение остаётся плавным, без скачков.
    """

    def __init__(self, radius: float) -> None:
        self.radius = radius
        self.anchor: np.ndarray | None = None

    def reset(self) -> None:
        self.anchor = None

    def __call__(self, x: float, y: float) -> tuple[float, float]:
        p = np.array([x, y], dtype=float)
        if self.anchor is None or self.radius <= 0:
            self.anchor = p
        else:
            d = p - self.anchor
            dist = float(np.hypot(*d))
            if dist > self.radius:
                self.anchor = self.anchor + d * (1.0 - self.radius / dist)
        return float(self.anchor[0]), float(self.anchor[1])


class GazeSmoother:
    """Цепочка фильтров, собранная из :class:`~gazemouse.config.Config`."""

    def __init__(self, cfg) -> None:
        kind = cfg.filter_type
        if kind == "one_euro":
            self.f = OneEuro2D(cfg.one_euro_min_cutoff, cfg.one_euro_beta, cfg.one_euro_d_cutoff)
        elif kind == "kalman":
            self.f = Kalman2D(cfg.kalman_process_noise, cfg.kalman_measurement_noise)
        elif kind == "ema":
            self.f = EMA(cfg.ema_alpha)
        else:
            self.f = Identity()
        self.dz = DeadZone(cfg.deadzone_px)

    def reset(self) -> None:
        self.f.reset()
        self.dz.reset()

    def __call__(self, x: float, y: float, t: float) -> tuple[float, float]:
        fx, fy = self.f(x, y, t)
        return self.dz(fx, fy)
