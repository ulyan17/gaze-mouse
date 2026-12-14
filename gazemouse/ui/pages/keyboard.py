"""Виртуальная клавиатура, управляемая взглядом (удержанием или намеренным морганием).

Режимы: ввод в поле программы, тренировка набора с заданиями и метриками,
плавающая клавиатура для ввода в другое приложение (окно не забирает фокус).
"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QPlainTextEdit, QSpinBox, QVBoxLayout, QWidget

from ...paths import exports_dir, resource_dir
from ...textinput.keyboard_model import LAYOUT_RU, LAYOUTS, TextBuffer, TypingMetrics, WordPredictor
from ..widgets import ROUTER, Card, DwellButton, confirm, label


def load_phrases() -> list[str]:
    p = resource_dir() / "phrases_ru.txt"
    if not p.exists():
        return ["ПРИВЕТ МИР"]
    return [x.strip() for x in p.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]


class KeyboardWidget(QWidget):
    def __init__(self, ctl, training: bool = False, external: bool = False) -> None:
        super().__init__()
        self.ctl, self.training, self.external = ctl, training, external
        self.buf = TextBuffer()
        self.pred = WordPredictor(resource_dir())
        self.layout_name = "ru"
        self.shift = True
        self.metrics = TypingMetrics()
        self.phrases = load_phrases()
        self.phrase_i = 0
        self.dwell_ms = ctl.settings.ui.internal_dwell_ms
        v = QVBoxLayout(self)
        v.setSpacing(8)
        top = QHBoxLayout()
        self.task = label("", "h2")
        top.addWidget(self.task, 1)
        self.stats = label("", "muted")
        top.addWidget(self.stats)
        v.addLayout(top)
        if not external:
            self.view = QPlainTextEdit()
            self.view.setReadOnly(True)
            f = QFont(self.font())
            f.setPointSize(26)
            self.view.setFont(f)
            self.view.setMinimumHeight(110)
            self.view.setMaximumHeight(170)
            self.view.setAccessibleName("Набранный текст")
            v.addWidget(self.view)
        self.sugg_row = QHBoxLayout()
        self.sugg = []
        for _ in range(3):
            b = DwellButton("", always=external)
            b.clicked.connect(lambda _=False, bb=b: self._complete(bb.text()))
            self.sugg.append(b)
            self.sugg_row.addWidget(b)
        v.addLayout(self.sugg_row)
        self.grid = QGridLayout()
        self.grid.setSpacing(6)
        v.addLayout(self.grid, 1)
        ctrl = QHBoxLayout()
        self.ctrl_buttons = {}
        specs = [("shift", "⇧ Регистр"), ("lang", "RU / EN"), ("sym", "123 ,."), ("space", "Пробел"),
                 ("bs", "⌫ Символ"), ("bsw", "⌫ Слово"), ("enter", "↵ Строка"), ("undo", "↶ Отмена")]
        if not external:
            specs += [("copy", "⧉ Копировать"), ("save", "💾 Сохранить"), ("clear", "✕ Очистить")]
        for key, text in specs:
            b = DwellButton(text, always=external)
            b.setMinimumHeight(70)
            b.clicked.connect(lambda _=False, k=key: self._control(k))
            ctrl.addWidget(b, 3 if key == "space" else 1)
            self.ctrl_buttons[key] = b
        v.addLayout(ctrl)
        self._build_keys()
        self._refresh()

    # --- раскладка ----------------------------------------------------------------
    def _build_keys(self) -> None:
        while self.grid.count():
            w = self.grid.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        rows = LAYOUTS[self.layout_name]
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                t = ch if (self.shift or self.layout_name == "sym") else ch.lower()
                b = DwellButton(t, role="key", dwell_ms=self.dwell_ms, always=self.external)
                b.setMinimumSize(60, 70)
                b.setAccessibleName(f"Клавиша {t}")
                b.clicked.connect(lambda _=False, s=t: self._type(s))
                self.grid.addWidget(b, r, c + (1 if r == 2 else 0))

    def set_dwell(self, ms: float) -> None:
        self.dwell_ms = ms
        self._build_keys()

    # --- действия --------------------------------------------------------------------
    def _select_ms(self) -> float:
        return (time.perf_counter() - ROUTER._since) * 1000.0

    def _emit_external(self, text: str = "", key: str | None = None) -> None:
        be = self.ctl.backend_info.backend
        try:
            if key:
                be.key(key)
            else:
                be.type_text(text)
        except NotImplementedError as exc:
            self.ctl.message.emit(f"Ввод в другие программы недоступен: {exc}")

    def _type(self, s: str) -> None:
        self.metrics.key(select_ms=self._select_ms())
        if self.external:
            self._emit_external(s)
        self.buf.insert(s)
        if self.shift and self.layout_name != "sym" and s.strip():
            self.shift = False
            self._build_keys()
        self._refresh()

    def _complete(self, word: str) -> None:
        if not word or word == "подсказка слова":
            return
        self.metrics.key(select_ms=self._select_ms())
        cw = self.buf.current_word()
        if self.external:
            for _ in cw:
                self._emit_external(key="backspace")
            self._emit_external(word + " ")
        self.buf.complete(word if self.shift or cw.isupper() or not cw else word.lower())
        self._refresh()

    def _control(self, k: str) -> None:
        b = self.buf
        if k == "shift":
            self.shift = not self.shift
            self._build_keys()
        elif k == "lang":
            self.layout_name = "en" if self.layout_name == "ru" else "ru"
            self._build_keys()
        elif k == "sym":
            self.layout_name = "sym" if self.layout_name != "sym" else "ru"
            self._build_keys()
        elif k == "space":
            self._type(" ")
            self.pred.learn(b.text)
            return
        elif k == "enter":
            self._type("\n")
            return
        elif k == "bs":
            if b.backspace():
                self.metrics.correction(1)
                if self.external:
                    self._emit_external(key="backspace")
        elif k == "bsw":
            before = len(b.text)
            if b.delete_word():
                self.metrics.correction(before - len(b.text))
                if self.external:
                    for _ in range(before - len(b.text)):
                        self._emit_external(key="backspace")
        elif k == "undo":
            if b.undo():
                self.metrics.correction(0)
        elif k == "copy":
            QGuiApplication.clipboard().setText(b.text)
            self.ctl.message.emit("Текст скопирован в буфер обмена")
        elif k == "save":
            p = exports_dir() / time.strftime("text_%Y%m%d_%H%M%S.txt")
            p.write_text(b.text, encoding="utf-8")
            self.ctl.message.emit(f"Текст сохранён: {p}")
        elif k == "clear":
            if b.text and confirm(self, "Очистить весь набранный текст?", "Очистить", "Отмена"):
                b.clear()
        self._refresh()

    def next_phrase(self) -> None:
        self.phrase_i = (self.phrase_i + 1) % len(self.phrases)
        self.buf = TextBuffer()
        self.metrics = TypingMetrics(target=self.phrases[self.phrase_i])
        self._refresh()

    def start_training(self) -> None:
        self.training = True
        self.metrics = TypingMetrics(target=self.phrases[self.phrase_i])
        self.buf = TextBuffer()
        self._refresh()

    def _refresh(self) -> None:
        if not self.external:
            self.view.setPlainText(self.buf.text + "▏")
            self.view.verticalScrollBar().setValue(self.view.verticalScrollBar().maximum())
        words = self.pred.suggest(self.buf.current_word())
        for b, w in zip(self.sugg, words + [""] * 3):
            b.setText(w or "подсказка слова")
            b.setEnabled(bool(w))
        self.ctrl_buttons["lang"].setText("RU → EN" if self.layout_name == "ru" else "EN → RU")
        self.ctrl_buttons["shift"].setText("⇧ Регистр: ПРОПИСНЫЕ" if self.shift else "⇧ Регистр: строчные")
        m = self.metrics.summary(self.buf.text)
        if self.training and self.metrics.target:
            done = " — ✓ выполнено!" if m.get("done") else ""
            self.task.setText(f"Наберите: «{self.metrics.target}»{done}")
        else:
            self.task.setText(f"Раскладка: {LAYOUT_RU[self.layout_name]}")
        parts = []
        if m["cpm"]:
            parts.append(f"{m['cpm']:.1f} симв/мин, {m['wpm']:.1f} слов/мин")
        parts.append(f"исправлений: {m['corrections']}")
        if m["mean_select_ms"]:
            parts.append(f"выбор клавиши {m['mean_select_ms'] / 1000:.1f} с")
        if m.get("char_error_rate") is not None and self.training:
            parts.append(f"ошибок {m['char_error_rate'] * 100:.0f} %")
        self.stats.setText(" · ".join(parts))


class FloatingKeyboard(QWidget):
    """Клавиатура поверх других окон для ввода в выбранное приложение; окно не забирает фокус ввода."""

    def __init__(self, ctl) -> None:
        super().__init__(None, Qt.Tool | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus)
        self.setWindowTitle("Gaze Mouse — клавиатура")
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        v = QVBoxLayout(self)
        v.addWidget(label("Ввод в активное приложение. Сначала выберите поле ввода в нужной программе.", "muted"))
        v.addWidget(KeyboardWidget(ctl, external=True))
        self.resize(1200, 460)


class KeyboardPage(QWidget):
    def __init__(self, ctl, win) -> None:
        super().__init__()
        self.ctl = ctl
        v = QVBoxLayout(self)
        row = QHBoxLayout()
        self.kb = KeyboardWidget(ctl)
        b_train = DwellButton("🎯  Тренировка набора")
        b_train.clicked.connect(self.kb.start_training)
        b_next = DwellButton("⏭  Следующее задание")
        b_next.clicked.connect(self.kb.next_phrase)
        b_float = DwellButton("⧉  Ввод в другую программу")
        b_float.clicked.connect(self.open_floating)
        row.addWidget(b_train)
        row.addWidget(b_next)
        row.addWidget(b_float)
        row.addStretch(1)
        row.addWidget(label("Время выбора клавиши, мс:"))
        self.dwell = QSpinBox()
        self.dwell.setRange(300, 3000)
        self.dwell.setSingleStep(100)
        self.dwell.setValue(int(ctl.settings.ui.internal_dwell_ms))
        self.dwell.valueChanged.connect(lambda v: self.kb.set_dwell(v))
        row.addWidget(self.dwell)
        v.addLayout(row)
        v.addWidget(self.kb, 1)
        self.floating = None

    def open_floating(self) -> None:
        if self.floating is None:
            self.floating = FloatingKeyboard(self.ctl)
        self.floating.show()
        self.ctl.message.emit("Плавающая клавиатура открыта. Ввод в другие программы проверен только на "
                              "тестовом бэкенде; в Windows используется SendInput (Unicode), в X11 — xdotool.")
