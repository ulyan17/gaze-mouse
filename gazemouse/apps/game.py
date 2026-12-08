"""Игра «Лови цели» — тренировка и одновременно измерение скорости наведения.

Цель появляется в случайном месте. Чтобы её «поймать», нужно удержать на ней
взгляд 0.35 с (или кликнуть морганием). На каждую цель — 4 с. С ростом счёта
цели уменьшаются. Для каждой пробы сохраняются расстояние, размер цели и
время наведения — по ним строится график в духе закона Фиттса.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .. import ui
from ..blink import LEFT_CLICK
from .base import FullscreenApp

HOLD_S, TIMEOUT_S = 0.35, 4.0


class GameApp(FullscreenApp):
    title = "Игра: лови цели взглядом"
    stage = "game"
    hint = "Задержите взгляд на цели · Esc — выход"

    def on_start(self) -> None:
        self.rng = np.random.default_rng()
        self.score = 0
        self.misses = 0
        self.trials: list[dict] = []
        self.particles: list[tuple] = []
        self.prev = (self.sw // 2, self.sh // 2)
        self._spawn()

    def _radius(self) -> int:
        return int(max(self.sw / 30, self.sw / 12 - self.score * 4))

    def _spawn(self) -> None:
        r = self._radius()
        m = r + 80
        while True:
            p = (int(self.rng.uniform(m, self.sw - m)), int(self.rng.uniform(m + 60, self.sh - m)))
            if np.hypot(p[0] - self.prev[0], p[1] - self.prev[1]) > self.sw * 0.2:
                break
        self.target, self.r = p, r
        self.t_spawn = time.perf_counter()
        self.hold_since: float | None = None

    def _hit(self, how: str) -> None:
        now = time.perf_counter()
        d = float(np.hypot(self.target[0] - self.prev[0], self.target[1] - self.prev[1]))
        self.trials.append({"hit": True, "time_s": now - self.t_spawn, "distance_px": d,
                            "radius_px": self.r, "how": how})
        self.score += 1
        for _ in range(24):
            ang, sp = self.rng.uniform(0, 2 * np.pi), self.rng.uniform(150, 450)
            self.particles.append((now, self.target, (np.cos(ang) * sp, np.sin(ang) * sp)))
        self.prev = self.target
        self._spawn()

    def on_click(self, kind, xy, st) -> None:
        if kind == LEFT_CLICK and xy is not None and np.hypot(xy[0] - self.target[0], xy[1] - self.target[1]) <= self.r * 1.2:
            self._hit("click")

    def on_frame(self, st, canvas, tl) -> None:
        now = time.perf_counter()
        g = None if st.paused else st.filtered
        inside = g is not None and np.hypot(g[0] - self.target[0], g[1] - self.target[1]) <= self.r
        if inside:
            self.hold_since = self.hold_since or now
            if now - self.hold_since >= HOLD_S:
                self._hit("dwell")
        else:
            self.hold_since = None
        if now - self.t_spawn > TIMEOUT_S:
            d = float(np.hypot(self.target[0] - self.prev[0], self.target[1] - self.prev[1]))
            self.trials.append({"hit": False, "time_s": TIMEOUT_S, "distance_px": d, "radius_px": self.r, "how": ""})
            self.misses += 1
            self.prev = self.target
            self._spawn()
        # отрисовка
        left = 1 - (now - self.t_spawn) / TIMEOUT_S
        cv2.circle(canvas, self.target, self.r, (60, 60, 70), -1, cv2.LINE_AA)
        cv2.ellipse(canvas, self.target, (self.r, self.r), -90, 0, 360 * left, ui.WARN, 4, cv2.LINE_AA)
        cv2.circle(canvas, self.target, int(self.r * 0.55), ui.BAD, -1, cv2.LINE_AA)
        cv2.circle(canvas, self.target, int(self.r * 0.25), ui.WHITE, -1, cv2.LINE_AA)
        if self.hold_since:
            cv2.circle(canvas, self.target, self.r + 6, ui.GOOD, 3, cv2.LINE_AA)
        alive = []
        for t0, (x, y), (vx, vy) in self.particles:
            a = now - t0
            if a < 0.6:
                alive.append((t0, (x, y), (vx, vy)))
                cv2.circle(canvas, (int(x + vx * a), int(y + vy * a + 300 * a * a)), 5, ui.WARN, -1)
        self.particles = alive
        hits = [t for t in self.trials if t["hit"]]
        avg = np.mean([t["time_s"] for t in hits]) if hits else 0
        tl.add(f"Счёт: {self.score}   Промахи: {self.misses}   Среднее время: {avg:.2f} с",
               (self.sw // 2, 20), 30, ui.TEXT, "ma", True)

    def on_finish(self) -> None:
        hits = [t for t in self.trials if t["hit"]]
        self.result = {
            "score": self.score, "misses": self.misses, "trials": self.trials,
            "hit_rate": len(hits) / len(self.trials) if self.trials else None,
            "mean_time_s": float(np.mean([t["time_s"] for t in hits])) if hits else None,
            "duration_s": time.perf_counter() - self.t_start,
        }
        self.session.save_json("game.json", self.result)
