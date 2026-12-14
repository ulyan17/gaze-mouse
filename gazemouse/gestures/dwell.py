"""Клик удержанием взгляда (Dwell Click) — работает независимо от моргания.

Алгоритм:

* «якорь» — центр масс точек взгляда с начала удержания;
* пока точки внутри круга ``radius`` вокруг якоря — копится время;
* кратковременный выход за круг (или отсутствие данных, например при
  моргании) короче ``tolerance_ms`` не сбрасывает удержание — это допуск на
  естественные микродвижения глаз;
* по истечении ``time_ms`` формируется событие в точке якоря;
* после срабатывания повторный клик в той же точке невозможен: нужно увести
  взгляд дальше ``radius·rearm_factor`` (повторная активация), плюс общая
  блокировка ``lockout_ms``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DwellEvent:
    x: float
    y: float
    t: float
    duration_ms: float


class DwellDetector:
    def __init__(self, time_ms: float = 1000.0, radius_px: float = 60.0, tolerance_ms: float = 150.0,
                 rearm_factor: float = 1.5, lockout_ms: float = 600.0) -> None:
        self.time_ms, self.radius, self.tolerance_ms = time_ms, radius_px, tolerance_ms
        self.rearm_factor, self.lockout_ms = rearm_factor, lockout_ms
        self.reset()

    @classmethod
    def from_settings(cls, ds) -> "DwellDetector":
        return cls(ds.time_ms, ds.radius_px, ds.tolerance_ms, ds.rearm_factor, ds.lockout_ms)

    def reset(self) -> None:
        self.anchor: np.ndarray | None = None
        self._sum = np.zeros(2)
        self._n = 0
        self.t_start = 0.0
        self.t_last_in = 0.0
        self.fired_at: np.ndarray | None = None   # точка последнего срабатывания (ожидание повторной активации)
        self.lock_until = 0.0
        self.progress = 0.0

    def update(self, point, t: float) -> DwellEvent | None:
        tol = self.tolerance_ms / 1000.0
        if point is None:
            if self.anchor is not None and t - self.t_last_in > tol:
                self.anchor, self.progress = None, 0.0
            return None
        p = np.asarray(point, float)
        if self.fired_at is not None:
            if np.hypot(*(p - self.fired_at)) > self.radius * self.rearm_factor:
                self.fired_at = None
            else:
                self.progress = 0.0
                return None
        if t < self.lock_until:
            self.progress = 0.0
            return None
        if self.anchor is None:
            self._start(p, t)
            return None
        if np.hypot(*(p - self.anchor)) <= self.radius:
            self._sum += p
            self._n += 1
            self.anchor = self._sum / self._n
            self.t_last_in = t
        elif t - self.t_last_in > tol:
            self._start(p, t)
            return None
        held = (t - self.t_start) * 1000.0
        self.progress = min(1.0, held / self.time_ms)
        if held >= self.time_ms:
            ev = DwellEvent(float(self.anchor[0]), float(self.anchor[1]), t, held)
            self.fired_at = self.anchor.copy()
            self.lock_until = t + self.lockout_ms / 1000.0
            self.anchor, self.progress = None, 0.0
            return ev
        return None

    def _start(self, p: np.ndarray, t: float) -> None:
        self.anchor = p.copy()
        self._sum, self._n = p.copy(), 1
        self.t_start = self.t_last_in = t
        self.progress = 0.0
