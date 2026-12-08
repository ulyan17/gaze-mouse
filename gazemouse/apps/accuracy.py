"""Тест точности позиционирования.

15 целей (сетка 5×3, случайный порядок). Каждая показывается 2 с; за
последнюю секунду собираются оценки взгляда (после фильтра). Попадание —
медианная оценка лежит в круге радиуса R вокруг цели (R = 1/12 ширины
экрана, ≈160 px на Full HD — примерно размер крупной иконки/кнопки).
Метрика «точность позиционирования» = доля попаданий.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .. import ui
from ..calibration import accuracy_report
from ..mouse import screen_width_cm
from .base import FullscreenApp


class AccuracyTest(FullscreenApp):
    title = "Тест точности"
    stage = "accuracy"
    hint = "Смотрите на появляющиеся цели. Esc — прервать"

    SHOW_S, COLLECT_S = 2.0, 1.0

    def on_start(self) -> None:
        cfg = self.engine.cfg
        self.radius = float(cfg.target_radius_px or self.sw / 12)
        self.width_cm = cfg.screen_width_cm or screen_width_cm() or 34.5
        xs, ys = np.linspace(0.1, 0.9, 5), np.linspace(0.15, 0.85, 3)
        pts = [(int(x * self.sw), int(y * self.sh)) for y in ys for x in xs]
        rng = np.random.default_rng(int(time.time()) % 1000)
        self.targets = [pts[i] for i in rng.permutation(len(pts))]
        self.i, self.t_target = 0, time.perf_counter() + 1.5  # 1.5 с на подготовку
        self.samples: list[list] = [[] for _ in self.targets]
        self.raw: list[list] = [[] for _ in self.targets]
        self.done_at: float | None = None
        self.time_limit = None

    def on_frame(self, st, canvas, tl) -> None:
        now = time.perf_counter()
        if self.done_at is not None:
            self._draw_summary(canvas, tl)
            if now - self.done_at > 7:
                self.running = False
            return
        if now < self.t_target:
            tl.add("Приготовьтесь…", (self.sw // 2, self.sh // 2), 40, ui.TEXT, "mm", True)
            return
        el = now - self.t_target
        tgt = self.targets[self.i]
        self.engine.target = tgt
        cv2.circle(canvas, tgt, int(self.radius), (60, 60, 70), 1, cv2.LINE_AA)
        rad = 22 if el < self.SHOW_S - self.COLLECT_S else int(16 + 4 * np.sin(el * 12))
        cv2.circle(canvas, tgt, rad, ui.ACCENT, -1, cv2.LINE_AA)
        cv2.circle(canvas, tgt, 4, ui.WHITE, -1, cv2.LINE_AA)
        tl.add(f"Цель {self.i + 1} из {len(self.targets)}", (self.sw // 2, 20), 26, ui.TEXT_DIM, "ma")
        if el >= self.SHOW_S - self.COLLECT_S and st.new_frame and not self.engine.blink.any_closed:
            if st.filtered is not None:
                self.samples[self.i].append(st.filtered)
            if st.raw is not None:
                self.raw[self.i].append(st.raw)
        if el >= self.SHOW_S:
            self.i += 1
            self.t_target = now
            if self.i >= len(self.targets):
                self._finish()

    def _finish(self) -> None:
        self.engine.target = None
        self.done_at = time.perf_counter()
        tg, pr, items = [], [], []
        for tgt, s, r in zip(self.targets, self.samples, self.raw):
            if len(s) < 3:
                items.append({"target": tgt, "pred": None, "n": len(s)})
                continue
            med = np.median(np.array(s), axis=0)
            s_arr, r_arr = np.array(s), np.array(r) if len(r) else np.zeros((0, 2))
            items.append({
                "target": tgt, "pred": med.tolist(), "n": len(s),
                "jitter_filtered_px": float(np.mean(np.std(s_arr, axis=0))),
                "jitter_raw_px": float(np.mean(np.std(r_arr, axis=0))) if len(r_arr) > 2 else None,
                "samples": s_arr.tolist(), "raw_samples": r_arr.tolist(),
            })
            tg.append(tgt)
            pr.append(med)
        rep = accuracy_report(np.array(tg), np.array(pr), self.radius, self.sw, self.width_cm,
                              self.engine.cfg.viewing_distance_cm) if tg else {"hit_rate": 0.0, "n": 0}
        rep["n_targets"] = len(self.targets)
        rep["n_missing"] = len(self.targets) - len(tg)
        # пропуск (лицо потеряно) считаем промахом
        rep["hit_rate_all"] = rep.get("hit_rate", 0.0) * len(tg) / len(self.targets)
        jf = [it["jitter_filtered_px"] for it in items if it.get("jitter_filtered_px") is not None]
        jr = [it["jitter_raw_px"] for it in items if it.get("jitter_raw_px") is not None]
        rep["jitter_filtered_px"] = float(np.mean(jf)) if jf else None
        rep["jitter_raw_px"] = float(np.mean(jr)) if jr else None
        self.report, self.items = rep, items
        self.result = {"report": rep, "items": items, "screen": [self.sw, self.sh], "radius_px": self.radius,
                       "filter": self.engine.cfg.filter_type, "mode": self.engine.cfg.tracking_mode}
        self.session.save_json("accuracy.json", self.result)
        self._shot_pending = True

    def _draw_summary(self, canvas, tl) -> None:
        for it in self.items:
            tx, ty = it["target"]
            if it["pred"] is None:
                cv2.drawMarker(canvas, (tx, ty), ui.BAD, cv2.MARKER_TILTED_CROSS, 30, 3)
                continue
            px, py = map(int, it["pred"])
            hit = np.hypot(px - tx, py - ty) <= self.radius
            cv2.circle(canvas, (tx, ty), int(self.radius), ui.GOOD if hit else ui.BAD, 2, cv2.LINE_AA)
            for s in it["samples"][::2]:
                cv2.circle(canvas, (int(s[0]), int(s[1])), 2, ui.FILT, -1)
            cv2.line(canvas, (tx, ty), (px, py), ui.WHITE, 2, cv2.LINE_AA)
            cv2.drawMarker(canvas, (tx, ty), ui.WHITE, cv2.MARKER_CROSS, 20, 2)
        r = self.report
        hr = r.get("hit_rate_all", 0) * 100
        tl.add(f"Точность позиционирования: {hr:.0f} %", (self.sw // 2, 60), 44,
               ui.GOOD if hr >= 85 else ui.WARN, "ma", True)
        if r.get("n"):
            jit = ""
            if r.get("jitter_raw_px") and r.get("jitter_filtered_px"):
                jit = f"   ·   дрожание: {r['jitter_raw_px']:.0f} → {r['jitter_filtered_px']:.0f} px (фильтр)"
            tl.add(f"ошибка: средняя {r['mean_error_px']:.0f} px ({r['mean_error_deg']:.1f}°), "
                   f"медиана {r['median_error_px']:.0f} px{jit}", (self.sw // 2, 120), 26, ui.TEXT_DIM, "ma")
        if getattr(self, "_shot_pending", False) and time.perf_counter() - self.done_at > 0.4:
            self._shot_pending = False
            self._need_shot = True

    def run(self) -> dict:
        # перехватываем кадр итогов для скриншота
        orig = self.on_frame

        def wrapped(st, canvas, tl):
            orig(st, canvas, tl)
            if getattr(self, "_need_shot", False):
                self._need_shot = False
                img = canvas.copy()
                tl.render(img, keep=True)
                self.session.screenshot("accuracy_result", img)

        self.on_frame = wrapped
        return super().run()
