"""Общая основа полноэкранных демо-приложений."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .. import ui
from ..blink import DOUBLE_CLICK, LEFT_CLICK, RIGHT_CLICK
from ..engine import EngineState, GazeEngine

WIN = "GazeMouse"


class FullscreenApp:
    title = "Приложение"
    stage = "app"
    hint = ""
    thumb_top = False  # миниатюра камеры сверху справа (если снизу мешает)

    def __init__(self, engine: GazeEngine, screen: tuple[int, int], time_limit: float | None = None) -> None:
        self.engine, self.session = engine, engine.session
        self.sw, self.sh = screen
        self.time_limit = time_limit
        self.running = True
        self.result: dict = {}
        self._flash: tuple[float, str] | None = None
        self.t_start = 0.0

    # --- переопределяемые методы -------------------------------------------
    def on_start(self) -> None: ...

    def on_frame(self, st: EngineState, canvas: np.ndarray, tl: ui.TextLayer) -> None: ...

    def on_click(self, kind: str, xy, st: EngineState) -> None: ...

    def on_key(self, key: int) -> None: ...

    def on_finish(self) -> None: ...

    # ----------------------------------------------------------------------
    def flash(self, text: str, dur: float = 1.2) -> None:
        self._flash = (time.perf_counter() + dur, text)

    def gaze(self, st: EngineState):
        return st.filtered

    def run(self) -> dict:
        ui.make_fullscreen(WIN)
        self.session.stage = self.stage
        self.t_start = time.perf_counter()
        self.on_start()
        snap_taken = False
        while self.running:
            st = self.engine.step()
            canvas = np.full((self.sh, self.sw, 3), ui.BG, np.uint8)
            tl = ui.TextLayer()
            for ev in st.events:
                xy = st.click_points.get(id(ev))
                if ev.kind in (LEFT_CLICK, RIGHT_CLICK, DOUBLE_CLICK):
                    self.flash(self.engine.describe(ev))
                    self.on_click(ev.kind, xy, st)
            self.on_frame(st, canvas, tl)
            self._chrome(st, canvas, tl)
            tl.render(canvas)
            ui.draw_gaze_cursor(canvas, self.gaze(st), getattr(self, "cursor_progress", 0.0))
            cv2.imshow(WIN, canvas)
            if st.new_frame:
                self.session.write_video(self.stage, canvas, fps=max(min(st.fps, 30.0), 10.0))
            elapsed = time.perf_counter() - self.t_start
            if not snap_taken and elapsed > (self.time_limit or 30) * 0.6:
                self.session.screenshot(self.stage, canvas)
                snap_taken = True
            if self.time_limit and elapsed > self.time_limit:
                self.running = False
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q"), ord("й"), ord("Й")):
                self.running = False
            elif key in (ord("s"), ord("S")):
                self.session.screenshot(self.stage + "_manual", canvas)
                self.flash("Скриншот сохранён")
            elif key in (ord("c"), ord("C")):
                if self.engine.drift_correct((self.sw / 2, self.sh / 2)):
                    self.flash("Дрейф скорректирован по центру экрана")
            elif key != 255:
                self.on_key(key)
            if ui.window_closed(WIN):
                self.running = False
        self.on_finish()
        return self.result

    def _chrome(self, st: EngineState, canvas: np.ndarray, tl: ui.TextLayer) -> None:
        """Заголовок, миниатюра камеры, подсказка, всплывающие сообщения."""
        tl.add(self.title, (24, 14), 30, ui.TEXT, bold=True)
        if self.hint:
            tl.add(self.hint, (24, self.sh - 34), 20, ui.TEXT_DIM)
        if self.time_limit:
            left = max(0, self.time_limit - (time.perf_counter() - self.t_start))
            tl.add(f"{left:4.0f} с", (self.sw - 24, 14), 26, ui.TEXT_DIM, "ra")
        # миниатюра камеры в правом нижнем углу
        if st.frame is not None:
            cam = st.frame.copy()
            ui.draw_face_overlay(cam, st.points, st.closed_r, st.closed_l)
            cam = cv2.resize(cv2.flip(cam, 1), (256, 144))
            y0 = 64 if self.thumb_top else self.sh - 144 - 60
            x0 = self.sw - 256 - 24
            canvas[y0:y0 + 144, x0:x0 + 256] = cam
            status = "лицо: OK" if st.face else "лицо не найдено"
            tl.add(f"{status} · {st.fps:.0f} FPS · {st.latency_ms:.0f} мс", (x0, y0 + 148), 15,
                   ui.TEXT_DIM if st.face else ui.BAD)
        if st.paused:
            tl.add("ПАУЗА — долго закройте глаза (>2 с), чтобы продолжить", (self.sw // 2, 60), 28, ui.WARN, "ma", True)
        if self._flash and time.perf_counter() < self._flash[0]:
            tl.add(self._flash[1], (self.sw // 2, self.sh - 110), 34, ui.ACCENT, "ma", True)
