"""Экранная клавиатура: печать текста взглядом.

Клавиша нажимается задержкой взгляда (по умолчанию 0.9 с, кольцо прогресса)
или клик-морганием, когда взгляд на клавише. Есть русская и английская
раскладки. Скорость печати (символов в минуту) и число исправлений
сохраняются в ``typing.json``.
"""
from __future__ import annotations

import time

from .. import ui
from ..blink import DOUBLE_CLICK, LEFT_CLICK
from .base import FullscreenApp

LAYOUTS = {
    "RU": ["ЙЦУКЕНГШЩЗХ", "ФЫВАПРОЛДЖЭ", "ЯЧСМИТЬБЮ.,"],
    "EN": ["QWERTYUIOP-", "ASDFGHJKL'!", "ZXCVBNM.,?:"],
}


class KeyboardApp(FullscreenApp):
    title = "Печать взглядом"
    stage = "typing"
    thumb_top = True
    hint = "Задержите взгляд на клавише или подмигните левым глазом · Esc — выход"

    def __init__(self, *a, phrase: str | None = "ПРИВЕТ МИР", dwell_s: float = 0.9, **kw) -> None:
        super().__init__(*a, **kw)
        self.phrase, self.dwell_s = phrase, dwell_s

    def on_start(self) -> None:
        self.text = ""
        self.layout = "RU"
        self.keys_pressed = 0
        self.backspaces = 0
        self.first_key_t: float | None = None
        self.phrase_done_t: float | None = None
        self._build()

    def _build(self) -> None:
        rows = LAYOUTS[self.layout]
        top = int(self.sh * 0.32)
        avail_h = self.sh - top - 90
        kh = int(avail_h / 4) - 10
        kw = int((self.sw - 48 - 11 * 10) / 12)
        self.buttons = []
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                rect = (24 + c * (kw + 10), top + r * (kh + 10), kw, kh)
                self.buttons.append(ui.DwellButton(rect, ch, lambda ch=ch: self._type(ch), self.dwell_s, size=44))
        # 12-я колонка: Backspace (две строки) и Enter
        x12 = 24 + 11 * (kw + 10)
        self.buttons.append(ui.DwellButton((x12, top, kw, kh * 2 + 10), "⌫", self._back, self.dwell_s, size=44))
        self.buttons.append(ui.DwellButton((x12, top + 2 * (kh + 10), kw, kh), "↵", lambda: self._type("\n"),
                                           self.dwell_s, size=44))
        y4 = top + 3 * (kh + 10)
        self.buttons.append(ui.DwellButton((24, y4, kw * 2 + 10, kh), "RU/EN", self._lang, self.dwell_s, size=30))
        self.buttons.append(ui.DwellButton((24 + 2 * (kw + 10), y4, kw * 6 + 50, kh), "Пробел",
                                           lambda: self._type(" "), self.dwell_s, size=34))
        self.buttons.append(ui.DwellButton((24 + 8 * (kw + 10), y4, kw * 2 + 10, kh), "Очистить",
                                           self._clear, 1.3, size=28))
        self.buttons.append(ui.DwellButton((24 + 10 * (kw + 10), y4, kw * 2 + 10, kh), "Выход",
                                           self._exit, 1.5, size=28))

    def _type(self, ch: str) -> None:
        now = time.perf_counter()
        self.first_key_t = self.first_key_t or now
        self.text += ch
        self.keys_pressed += 1
        if self.phrase and self.phrase_done_t is None and self.text.strip().upper().endswith(self.phrase):
            self.phrase_done_t = now
            self.flash(f"Фраза набрана за {now - self.first_key_t:.1f} с!", 3)

    def _back(self) -> None:
        self.text = self.text[:-1]
        self.backspaces += 1

    def _lang(self) -> None:
        self.layout = "EN" if self.layout == "RU" else "RU"
        self._build()

    def _clear(self) -> None:
        self.text = ""

    def _exit(self) -> None:
        self.running = False

    def on_click(self, kind, xy, st) -> None:
        if kind not in (LEFT_CLICK, DOUBLE_CLICK) or xy is None:
            return
        for b in self.buttons:
            if b.contains(xy):
                b.update(xy, st.t, clicked=True)
                return

    def on_frame(self, st, canvas, tl) -> None:
        # поле текста
        y0, y1 = 70, int(self.sh * 0.32) - 20
        import cv2

        cv2.rectangle(canvas, (24, y0), (self.sw - 300, y1), (52, 52, 60), -1)
        if self.phrase:
            tl.add(f"Задание: наберите «{self.phrase}»", (36, y0 + 8), 22, ui.TEXT_DIM)
        lines = (self.text + "▏").split("\n")[-2:]
        for i, line in enumerate(lines):
            tl.add(line[-48:], (36, y0 + 44 + i * 64), 52, ui.WHITE, bold=True)
        g = None if st.paused else st.filtered
        self.cursor_progress = 0.0
        for b in self.buttons:
            b.update(g, st.t)
            b.draw(canvas, tl, st.t)
            self.cursor_progress = max(self.cursor_progress, b.progress)
        if self.first_key_t:
            mins = (time.perf_counter() - self.first_key_t) / 60
            cpm = len(self.text) / mins if mins > 0.05 else 0
            tl.add(f"{cpm:.1f} симв/мин · исправлений: {self.backspaces}", (self.sw - 312, y0 + 8), 22,
                   ui.TEXT_DIM, "ra")

    def on_finish(self) -> None:
        dur = (time.perf_counter() - self.first_key_t) if self.first_key_t else 0.0
        self.result = {
            "text": self.text, "chars": len(self.text), "keys_pressed": self.keys_pressed,
            "backspaces": self.backspaces, "typing_time_s": dur,
            "chars_per_min": len(self.text) / (dur / 60) if dur > 3 else None,
            "phrase": self.phrase,
            "phrase_time_s": (self.phrase_done_t - self.first_key_t) if self.phrase_done_t else None,
            "dwell_s": self.dwell_s,
        }
        self.session.save_json("typing.json", self.result)
