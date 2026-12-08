"""Рисование взглядом.

* Перо следует за взглядом; «левый клик» (подмигивание левым глазом или
  волевое моргание) — поднять/опустить перо.
* Палитра и кнопки сверху выбираются задержкой взгляда (1 с).
* Правый клик — следующий цвет, двойной — очистить холст.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from .. import ui
from ..blink import DOUBLE_CLICK, LEFT_CLICK, RIGHT_CLICK
from .base import FullscreenApp

COLORS = [((224, 125, 37), "синий"), ((48, 114, 244), "оранжевый"), ((148, 184, 0), "бирюзовый"),
          ((0, 166, 242), "жёлтый"), ((172, 127, 238), "розовый"), ((255, 255, 255), "белый")]


class DrawApp(FullscreenApp):
    title = "Рисование взглядом"
    stage = "draw"
    hint = "Подмигните левым глазом — перо вверх/вниз · правым — цвет · долгое моргание — очистить · Esc — выход"

    def on_start(self) -> None:
        self.canvas_img = np.full((self.sh, self.sw, 3), (32, 32, 36), np.uint8)
        self.pen_down = False
        self.color_i = 0
        self.thickness = 8
        self.last_pt = None
        self.strokes = 0
        bw, bh, y = 160, 70, 70
        self.buttons = []
        for i, (col, name) in enumerate(COLORS):
            self.buttons.append(ui.DwellButton((24 + i * (bw + 10), y, bw, bh), name,
                                               lambda i=i: self._set_color(i), 1.0, col, 20))
        x = 24 + len(COLORS) * (bw + 10) + 30
        self.buttons.append(ui.DwellButton((x, y, 200, bh), "Перо вкл/выкл", self._toggle, 1.0, size=24))
        self.buttons.append(ui.DwellButton((x + 210, y, 160, bh), "Очистить", self._clear, 1.2, size=24))
        self.buttons.append(ui.DwellButton((self.sw - 184, y, 160, bh), "Выход", self._exit, 1.5, size=24))
        self.toolbar_h = y + bh + 10

    def _set_color(self, i: int) -> None:
        self.color_i = i
        self.flash(f"Цвет: {COLORS[i][1]}")

    def _toggle(self) -> None:
        self.pen_down = not self.pen_down
        self.last_pt = None
        if self.pen_down:
            self.strokes += 1
        self.flash("Перо опущено — рисуем" if self.pen_down else "Перо поднято")

    def _clear(self) -> None:
        self.canvas_img[:] = (32, 32, 36)
        self.flash("Холст очищен")

    def _exit(self) -> None:
        self.running = False

    def on_click(self, kind, xy, st) -> None:
        if xy is not None and xy[1] < self.toolbar_h:
            for b in self.buttons:
                if b.contains(xy):
                    b.update(xy, st.t, clicked=True)
                    return
        if kind == LEFT_CLICK:
            self._toggle()
        elif kind == RIGHT_CLICK:
            self._set_color((self.color_i + 1) % len(COLORS))
        elif kind == DOUBLE_CLICK:
            self._clear()

    def on_key(self, key: int) -> None:
        if key == 32:
            self._toggle()

    def on_frame(self, st, canvas, tl) -> None:
        g = st.filtered
        in_toolbar = g is not None and g[1] < self.toolbar_h
        if self.pen_down and g is not None and not in_toolbar and not self.engine.blink.any_closed and not st.paused:
            p = (int(g[0]), int(g[1]))
            if self.last_pt is not None:
                cv2.line(self.canvas_img, self.last_pt, p, COLORS[self.color_i][0], self.thickness, cv2.LINE_AA)
            self.last_pt = p
        else:
            self.last_pt = None if in_toolbar else self.last_pt
        canvas[:] = self.canvas_img
        cv2.rectangle(canvas, (0, 0), (self.sw, self.toolbar_h), ui.BG, -1)
        self.cursor_progress = 0.0
        for b in self.buttons:
            b.update(g if not st.paused else None, st.t)
            b.draw(canvas, tl, st.t)
            self.cursor_progress = max(self.cursor_progress, b.progress)
        state = "ПЕРО ОПУЩЕНО" if self.pen_down else "перо поднято"
        tl.add(state, (self.sw - 24, self.toolbar_h + 12), 24, ui.GOOD if self.pen_down else ui.TEXT_DIM, "ra", True)
        cv2.circle(canvas, (self.sw - 40, self.toolbar_h + 70), 18, COLORS[self.color_i][0], -1, cv2.LINE_AA)

    def on_finish(self) -> None:
        self.session.screenshot("drawing", self.canvas_img)
        self.result = {"strokes": self.strokes, "duration_s": time.perf_counter() - self.t_start}
        self.session.save_json("draw.json", self.result)
