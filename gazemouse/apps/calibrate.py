"""Калибровка и проверка точности.

Порядок:
1. Экран-инструкция; ждём, пока лицо найдено и детектор морганий набрал
   базовый уровень (≈0.5 с), затем обратный отсчёт.
2. Точка плавно «перелетает» к следующей позиции и сжимается — взгляд
   следует за ней (так проще людям с нарушениями моторики глаз). Затем
   ``calib_collect_s`` секунд собираются признаки (только при открытых глазах).
3. Точки, где собрано мало отсчётов (моргнул, отвернулся), повторяются.
4. Обучение регрессии; проверка на *других* точках; экран результатов.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .. import ui
from ..calibration import (GazeModel, accuracy_report, calibration_targets, robust_samples,
                           validation_targets)
from ..config import PROFILE_PATH
from ..mouse import screen_width_cm
from .base import WIN

MIN_SAMPLES = 8


def _ease(a: float) -> float:
    return a * a * (3 - 2 * a)


class Calibrator:
    def __init__(self, engine, screen: tuple[int, int], auto: bool = False) -> None:
        self.engine, self.cfg, self.session = engine, engine.cfg, engine.session
        self.sw, self.sh = screen
        self.auto = auto  # демо-режим: не ждать клавиш
        r = self.cfg.target_radius_px or self.sw / 12
        self.radius = float(r)
        self.width_cm = self.cfg.screen_width_cm or screen_width_cm() or 34.5

    # ------------------------------------------------------------------
    def _frame(self, draw_fn, stage: str):
        st = self.engine.step()
        canvas = np.full((self.sh, self.sw, 3), ui.BG, np.uint8)
        tl = ui.TextLayer()
        draw_fn(st, canvas, tl)
        if st.frame is not None:
            cam = st.frame.copy()
            ui.draw_face_overlay(cam, st.points, st.closed_r, st.closed_l)
            cam = cv2.resize(cv2.flip(cam, 1), (224, 126))
            canvas[self.sh - 150:self.sh - 24, self.sw - 248:self.sw - 24] = cam
        tl.render(canvas)
        cv2.imshow(WIN, canvas)
        if st.new_frame:
            self.session.write_video(stage, canvas, fps=max(min(st.fps, 30.0), 10.0))
        key = cv2.waitKey(1) & 0xFF
        return st, canvas, key

    def _intro(self) -> bool:
        ready_since = None
        t0 = time.perf_counter()
        while True:
            def draw(st, c, tl):
                tl.add("Калибровка", (self.sw // 2, self.sh // 2 - 200), 54, ui.TEXT, "mm", True)
                lines = [
                    "Сядьте удобно, на расстоянии 50–70 см от экрана, лицо хорошо освещено.",
                    f"На экране по очереди появятся {self.cfg.calib_points} точек. Следите за точкой глазами,",
                    "старайтесь не двигать головой и не моргать, пока точка пульсирует.",
                    "Esc — отмена",
                ]
                for i, s in enumerate(lines):
                    tl.add(s, (self.sw // 2, self.sh // 2 - 110 + i * 40), 28, ui.TEXT_DIM, "mm")
                ok = st.face and self.engine.blink.ready
                msg = "Лицо найдено — начинаем…" if ok else "Ищу лицо… посмотрите в камеру"
                tl.add(msg, (self.sw // 2, self.sh // 2 + 90), 32, ui.GOOD if ok else ui.WARN, "mm", True)
            st, canvas, key = self._frame(draw, "calibration")
            if key == 27:
                return False
            ok = st.face and self.engine.blink.ready
            ready_since = (ready_since or st.t) if ok else None
            if ready_since and st.t - ready_since > 2.0:
                return True
            if key == 32 and ok:
                return True
            if time.perf_counter() - t0 > 120:
                return False

    def _collect(self, targets, settle: float, collect: float, stage: str, prev=None):
        """Показать точки, вернуть списки собранных векторов признаков по каждой точке."""
        out = []
        prev = prev or (self.sw // 2, self.sh // 2)
        for i, tgt in enumerate(targets):
            samples, preds = [], []
            t0 = None
            while True:
                now = time.perf_counter()
                t0 = t0 or now
                el = now - t0
                if el < settle:
                    a = _ease(min(el / (settle * 0.6), 1.0))
                    pos = (prev[0] + (tgt[0] - prev[0]) * a, prev[1] + (tgt[1] - prev[1]) * a)
                    rad = int(40 - 26 * min(el / settle, 1.0))
                    col = ui.WHITE
                else:
                    pos, rad = tgt, int(12 + 4 * np.sin((el - settle) * 12))
                    col = ui.ACCENT
                self.engine.target = tgt

                def draw(st, c, tl, pos=pos, rad=rad, col=col):
                    cv2.circle(c, (int(pos[0]), int(pos[1])), rad, col, -1, cv2.LINE_AA)
                    cv2.circle(c, (int(pos[0]), int(pos[1])), 3, ui.BG, -1, cv2.LINE_AA)
                    tl.add(f"{i + 1} / {len(targets)}", (24, 14), 24, ui.TEXT_DIM)
                    if not st.face:
                        tl.add("Лицо потеряно", (self.sw // 2, 40), 30, ui.BAD, "ma", True)
                st, canvas, key = self._frame(draw, stage)
                if key == 27:
                    self.engine.target = None
                    return None
                if el >= settle and st.new_frame and st.features is not None and not self.engine.blink.any_closed:
                    samples.append(st.features.vector(self.cfg.tracking_mode))
                    if st.raw is not None:
                        preds.append(st.raw)
                if el >= settle + collect:
                    break
            out.append({"target": tgt, "samples": samples, "preds": preds})
            prev = tgt
        self.engine.target = None
        return out

    # ------------------------------------------------------------------
    def run(self) -> GazeModel | None:
        ui.make_fullscreen(WIN)
        self.session.stage = "calibration"
        old_model = self.engine.model
        while True:
            self.engine.set_model(None)
            if not self._intro():
                self.engine.set_model(old_model)
                return old_model
            targets = calibration_targets(self.cfg.calib_points, self.sw, self.sh, self.cfg.calib_margin)
            data = self._collect(targets, self.cfg.calib_settle_s, self.cfg.calib_collect_s, "calibration")
            if data is None:
                self.engine.set_model(old_model)
                return old_model
            # повтор точек с недостаточным числом отсчётов
            bad = [d["target"] for d in data if len(d["samples"]) < MIN_SAMPLES]
            if bad:
                redo = self._collect(bad, self.cfg.calib_settle_s, self.cfg.calib_collect_s, "calibration")
                if redo:
                    for r in redo:
                        for d in data:
                            if d["target"] == r["target"]:
                                d["samples"] += r["samples"]
            X, Y, per_point = [], [], []
            for d in data:
                if len(d["samples"]) < 3:
                    continue
                s = robust_samples(np.array(d["samples"]))
                X.append(s)
                Y.append(np.tile(d["target"], (len(s), 1)))
                per_point.append({"target": d["target"], "n_raw": len(d["samples"]), "n_used": len(s)})
            if len(per_point) < max(5, len(targets) - 2):
                self._message("Слишком мало данных — лицо терялось или глаза были закрыты. Повторим.", 4)
                continue
            model = GazeModel(mode=self.cfg.tracking_mode, screen_w=self.sw, screen_h=self.sh,
                              ridge=self.cfg.calib_ridge).fit(np.vstack(X), np.vstack(Y))
            for pp, xs in zip(per_point, X):
                pr = model.predict_many(xs)
                pp["pred_mean"] = pr.mean(axis=0).tolist()
                pp["pred_std"] = pr.std(axis=0).tolist()
            self.engine.set_model(model)

            # --- проверка на новых точках ---
            self.session.stage = "validation"
            vt = validation_targets(self.cfg.validation_points, self.sw, self.sh, 0.12)
            vdata = self._collect(vt, 0.9, 1.0, "calibration", prev=targets[-1])
            if vdata is None:  # проверку прервали — модель всё равно сохраняем
                model.save(PROFILE_PATH)
                return model
            rep, vpoints = self._validation_report(vdata)
            model.metrics.update({k: v for k, v in rep.items() if k != "errors_px"})
            choice = self._results(per_point, vpoints, rep)
            if choice == "redo":
                continue
            model.save(PROFILE_PATH)
            self.session.save_json("calibration.json", {
                "screen": [self.sw, self.sh], "mode": model.mode, "radius_px": self.radius,
                "screen_width_cm": self.width_cm, "viewing_distance_cm": self.cfg.viewing_distance_cm,
                "calibration_points": per_point, "validation_points": vpoints,
                "validation": rep, "model": model.to_dict(),
            })
            return model
        self.engine.set_model(old_model)
        return old_model

    def _validation_report(self, vdata):
        tg, pr, vpoints = [], [], []
        for d in vdata:
            if len(d["preds"]) < 3:
                continue
            p = np.median(np.array(d["preds"]), axis=0)
            tg.append(d["target"])
            pr.append(p)
            vpoints.append({"target": d["target"], "pred": p.tolist(), "n": len(d["preds"]),
                            "samples": np.array(d["preds"]).tolist()})
        rep = accuracy_report(np.array(tg), np.array(pr), self.radius, self.sw, self.width_cm,
                              self.cfg.viewing_distance_cm) if tg else {"hit_rate": 0.0, "n": 0}
        return rep, vpoints

    def _message(self, text: str, seconds: float) -> None:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < seconds:
            self._frame(lambda st, c, tl: tl.add(text, (self.sw // 2, self.sh // 2), 32, ui.WARN, "mm", True),
                        "calibration")

    def _results(self, per_point, vpoints, rep) -> str:
        t0 = time.perf_counter()
        shot = None
        while True:
            def draw(st, c, tl):
                for pp in per_point:
                    tx, ty = map(int, pp["target"])
                    px, py = map(int, pp["pred_mean"])
                    cv2.circle(c, (tx, ty), 6, ui.TEXT_DIM, -1, cv2.LINE_AA)
                    cv2.line(c, (tx, ty), (px, py), ui.TEXT_DIM, 1, cv2.LINE_AA)
                    cv2.circle(c, (px, py), 4, ui.TEXT_DIM, 1, cv2.LINE_AA)
                for vp in vpoints:
                    tx, ty = map(int, vp["target"])
                    px, py = map(int, vp["pred"])
                    hit = np.hypot(px - tx, py - ty) <= self.radius
                    col = ui.GOOD if hit else ui.BAD
                    cv2.circle(c, (tx, ty), int(self.radius), col, 2, cv2.LINE_AA)
                    for s in vp["samples"][::3]:
                        cv2.circle(c, (int(s[0]), int(s[1])), 2, ui.RAW, -1)
                    cv2.line(c, (tx, ty), (px, py), ui.WHITE, 2, cv2.LINE_AA)
                    cv2.circle(c, (px, py), 8, ui.FILT, -1, cv2.LINE_AA)
                    cv2.drawMarker(c, (tx, ty), ui.WHITE, cv2.MARKER_CROSS, 22, 2)
                hr = rep.get("hit_rate", 0) * 100
                ok = hr >= 85
                tl.add("Результаты калибровки", (self.sw // 2, 30), 40, ui.TEXT, "ma", True)
                tl.add(f"Точность (попадание в радиус {self.radius:.0f} px): {hr:.0f} %",
                       (self.sw // 2, 84), 34, ui.GOOD if ok else ui.WARN, "ma", True)
                if rep.get("n"):
                    tl.add(f"Средняя ошибка {rep['mean_error_px']:.0f} px ≈ {rep['mean_error_deg']:.1f}°   ·   "
                           f"медиана {rep['median_error_px']:.0f} px   ·   проверочных точек: {rep['n']}",
                           (self.sw // 2, 130), 24, ui.TEXT_DIM, "ma")
                tl.add("Enter / Пробел — сохранить     R — повторить калибровку     "
                       "(серые — калибровочные точки, круги — зоны проверки, точки — оценки взгляда)",
                       (self.sw // 2, self.sh - 40), 20, ui.TEXT_DIM, "ma")
            st, canvas, key = self._frame(draw, "calibration")
            if shot is None and time.perf_counter() - t0 > 0.5:
                shot = self.session.screenshot("calibration_result", canvas)
            if key in (13, 32):
                return "ok"
            if key in (ord("r"), ord("R")):
                return "redo"
            if key == 27 or (self.auto and time.perf_counter() - t0 > 8):
                return "ok"


def run_calibration(engine, screen, auto: bool = False):
    return Calibrator(engine, screen, auto).run()
