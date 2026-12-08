"""«Виртуальный пользователь» для сквозного тестирования без камеры.

Подменяет камеру и MediaPipe: генерирует синтетические 478 точек лица, где
положение радужек соответствует точке экрана, на которую «смотрит»
пользователь (цель калибровки/теста, если она есть), с шумом и редкими
естественными морганиями. Подмигивания можно запланировать.

ВАЖНО: это инструмент проверки кода. Цифры точности, полученные с
виртуальным пользователем, НЕ являются результатами испытаний системы.
"""
from __future__ import annotations

import time

import numpy as np

from gazemouse.features import extract
from gazemouse.tracker import FrameResult
from tests.test_features import H, W, face


class VirtualUser:
    def __init__(self, screen, seed=0, noise=0.004) -> None:
        self.sw, self.sh = screen
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.engine = None
        self.look = (self.sw / 2, self.sh / 2)
        self.winks: list[tuple[float, float, str]] = []   # (t_start, dur, "left"|"right"|"both")
        self.t0 = time.perf_counter()
        self.next_blink = 3.0

    def gaze_point(self, t):
        tgt = getattr(self.engine, "target", None) if self.engine else None
        if tgt is not None:
            return tgt
        # медленное блуждание по экрану
        return (self.sw * (0.5 + 0.35 * np.sin(t * 0.5)), self.sh * (0.5 + 0.3 * np.sin(t * 0.37 + 1)))

    def frame(self) -> FrameResult:
        t = time.perf_counter() - self.t0
        x, y = self.gaze_point(t)
        u, v = x / self.sw - 0.5, y / self.sh - 0.5
        dx = -0.5 * u + self.rng.normal(0, self.noise)
        dy = 0.35 * v + self.rng.normal(0, self.noise)
        er = el = 1.0
        if self.next_blink <= t < self.next_blink + 0.12:
            er = el = 0.15
        elif t >= self.next_blink + 0.12:
            self.next_blink = t + self.rng.uniform(3, 6)
        for ts, d, eye in self.winks:
            if ts <= t < ts + d:
                if eye in ("right", "both"):
                    er = 0.12
                if eye in ("left", "both"):
                    el = 0.12
        p = face(iris_dx=dx, iris_dy=dy)
        if er < 1 or el < 1:
            p = self._close(p, er, el)
        now = time.perf_counter()
        f = extract(p, W, H)
        img = np.full((H, W, 3), 90, np.uint8)
        return FrameResult(img, now, now + 0.008, f, p)

    @staticmethod
    def _close(p, er, el):
        from gazemouse import landmarks as L

        p = p.copy()
        for idx, k in ((L.RIGHT_EYE_EAR, er), (L.LEFT_EYE_EAR, el)):
            cy = p[idx[0], 1]
            for j in (1, 2, 4, 5):
                p[idx[j], 1] = cy + (p[idx[j], 1] - cy) * k
        return p


class FakeCamera:
    def __init__(self, user: VirtualUser, fps=30) -> None:
        self.user, self.period = user, 1 / fps
        self.width, self.height = W, H
        self._seq = 0
        self._last = time.perf_counter()

    def read(self, last_seq=-1, timeout=1.0):
        wait = self.period - (time.perf_counter() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.perf_counter()
        self._seq += 1
        return np.zeros((H, W, 3), np.uint8), self._last, self._seq

    def release(self):
        pass


class FakeTracker:
    backend = "virtual"

    def __init__(self, user: VirtualUser) -> None:
        self.user = user

    def process(self, frame, t_capture):
        r = self.user.frame()
        return FrameResult(r.frame, t_capture, r.t_inference, r.features, r.points)

    def close(self):
        pass
