"""Главное меню: плитки выбираются взглядом (задержка 1.5 с) или цифрами 1–6."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .. import ui
from ..blink import LEFT_CLICK
from .base import WIN, FullscreenApp


class Launcher(FullscreenApp):
    title = "GazeMouse — управление компьютером взглядом"
    stage = "menu"
    hint = "Задержите взгляд на плитке 1.5 с, подмигните левым глазом или нажмите цифру · Esc — выход"

    ITEMS = [("1", "Калибровка", "calibrate"), ("2", "Управление курсором", "mouse"),
             ("3", "Рисование", "draw"), ("4", "Клавиатура", "type"),
             ("5", "Игра", "game"), ("6", "Тест точности", "test")]

    def on_start(self) -> None:
        self.choice = None
        cols, rows = 3, 2
        mx, top = 80, 170
        gw = (self.sw - 2 * mx - (cols - 1) * 30) / cols
        gh = (self.sh - top - 140 - (rows - 1) * 30) / rows
        self.buttons = []
        for i, (num, label, act) in enumerate(self.ITEMS):
            r, c = divmod(i, cols)
            rect = (mx + c * (gw + 30), top + r * (gh + 30), gw, gh)
            self.buttons.append(ui.DwellButton(rect, f"{num}. {label}", lambda a=act: self._choose(a), 1.5, size=40))

    def _choose(self, act: str) -> None:
        self.choice = act
        self.running = False

    def on_key(self, key: int) -> None:
        for num, _, act in self.ITEMS:
            if key == ord(num):
                self._choose(act)

    def on_click(self, kind, xy, st) -> None:
        if kind == LEFT_CLICK:
            for b in self.buttons:
                if b.contains(xy):
                    b.update(xy, st.t, clicked=True)

    def on_frame(self, st, canvas, tl) -> None:
        g = None if st.paused else st.filtered
        self.cursor_progress = 0.0
        for b in self.buttons:
            b.update(g, st.t)
            b.draw(canvas, tl, st.t)
            self.cursor_progress = max(self.cursor_progress, b.progress)
        if self.engine.model is None:
            tl.add("Калибровка ещё не выполнена — нажмите 1", (self.sw // 2, 80), 30, ui.WARN, "ma", True)
        else:
            m = self.engine.model.metrics
            hr = m.get("hit_rate")
            txt = f"Профиль калибровки от {self.engine.model.created}"
            if hr is not None:
                txt += f" · точность на проверке {hr * 100:.0f} %"
            tl.add(txt, (self.sw // 2, 80), 24, ui.TEXT_DIM, "ma")


def splash(engine, screen, title: str, lines: list[str], seconds: float = 5.0) -> bool:
    """Заставка между этапами демо. Пробел — сразу дальше, Esc — пропустить всё."""
    sw, sh = screen
    ui.make_fullscreen(WIN)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        st = engine.step()
        c = np.full((sh, sw, 3), ui.BG, np.uint8)
        tl = ui.TextLayer()
        tl.add(title, (sw // 2, sh // 2 - 140), 56, ui.TEXT, "mm", True)
        for i, s in enumerate(lines):
            tl.add(s, (sw // 2, sh // 2 - 40 + i * 44), 30, ui.TEXT_DIM, "mm")
        left = seconds - (time.perf_counter() - t0)
        tl.add(f"Начало через {left:.0f} с (Пробел — сразу)", (sw // 2, sh - 120), 26, ui.ACCENT, "mm")
        tl.render(c)
        cv2.imshow(WIN, c)
        if st.new_frame:
            engine.session.write_video("splash", c, fps=max(min(st.fps, 30.0), 10.0))
        k = cv2.waitKey(1) & 0xFF
        if k == 32:
            return True
        if k == 27:
            return False
    return True
