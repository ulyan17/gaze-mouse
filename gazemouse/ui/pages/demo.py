"""Демонстрационные режимы внутри программы (события не передаются другим окнам).

1. «Выбор целей» — круглые цели разных размеров; навести взгляд и подтвердить
   (удержание 800 мс или намеренное моргание). Регистрируются попадания,
   промахи, время наведения, время подтверждения, ошибка позиционирования.
2. «Управление объектом» — шар движется к точке взгляда с ограниченной
   скоростью и собирает появляющиеся звёзды; три уровня сложности.
3. «Набор текста» — клавиатура в режиме тренировки с заданиями.
4. «Рисование взглядом» — переход на страницу рисования.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget

from ...research import metrics as M
from ...safety import AppState
from ..widgets import DwellButton, GazeCanvas, draw_gaze_cursor, draw_ring, label, logical_to_phys, qcolor
from .keyboard import KeyboardWidget


class TargetsDemo(GazeCanvas):
    SIZES = (28, 48, 80)
    CONFIRM_MS = 800
    TIMEOUT_S = 6.0

    def __init__(self, ctl) -> None:
        super().__init__()
        self.ctl = ctl
        self.rng = np.random.default_rng()
        self.trials: list[dict] = []
        self.reset()

    def reset(self) -> None:
        self.trials = []
        self._spawn(time.perf_counter())

    def _spawn(self, t: float) -> None:
        r = float(self.rng.choice(self.SIZES))
        w, h = max(self.width(), 400), max(self.height(), 300)
        self.target = QPointF(self.rng.uniform(r + 30, w - r - 30), self.rng.uniform(r + 60, h - r - 30))
        self.r = r
        self.t_spawn = t
        self.t_enter: float | None = None
        self.inside_since: float | None = None

    def _finish(self, t: float, hit: bool, how: str) -> None:
        err = math.hypot(self.gaze.x() - self.target.x(), self.gaze.y() - self.target.y()) if self.gaze else None
        self.trials.append({"hit": hit, "radius": self.r, "aim_s": (self.t_enter - self.t_spawn) if self.t_enter else None,
                            "confirm_s": (t - self.t_enter) if (self.t_enter and hit) else None,
                            "error_px": err, "how": how})
        self.ctl.sounds.play("point" if hit else "warn")
        self._spawn(t)

    def confirm(self) -> None:
        if self.gaze is None:
            return
        t = time.perf_counter()
        inside = math.hypot(self.gaze.x() - self.target.x(), self.gaze.y() - self.target.y()) <= self.r
        self._finish(t, inside, "моргание")

    def tick(self, s) -> None:
        t = time.perf_counter()
        if self.gaze is not None and not s.eyes_closed:
            inside = math.hypot(self.gaze.x() - self.target.x(), self.gaze.y() - self.target.y()) <= self.r
            if inside:
                self.t_enter = self.t_enter or t
                self.inside_since = self.inside_since or t
                if (t - self.inside_since) * 1000 >= self.CONFIRM_MS:
                    self._finish(t, True, "удержание")
            else:
                self.inside_since = None
        if t - self.t_spawn > self.TIMEOUT_S:
            self._finish(t, False, "время вышло")
        if self.ctl.source_kind == "synthetic":
            g = self.mapToGlobal(self.target.toPoint())
            self.ctl.set_sim_target_global(logical_to_phys(g.x(), g.y()))
        self.update()

    def stats(self) -> str:
        n = len(self.trials)
        if not n:
            return "Наведите взгляд на цель и удерживайте его или подтвердите морганием."
        hits = [x for x in self.trials if x["hit"]]
        aim = [x["aim_s"] for x in self.trials if x["aim_s"] is not None]
        conf = [x["confirm_s"] for x in hits if x["confirm_s"] is not None]
        err = M.error_stats([x["error_px"] for x in hits])
        return (f"Попаданий {len(hits)} из {n} · промахов {n - len(hits)} · время наведения {np.mean(aim):.2f} с · "
                f"подтверждение {np.mean(conf) if conf else 0:.2f} с · ошибка (медиана) "
                f"{err['median'] or 0:.0f} px" if aim else f"Попаданий {len(hits)} из {n}")

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), qcolor("canvas"))
        p.setPen(Qt.NoPen)
        p.setBrush(qcolor("target"))
        p.drawEllipse(self.target, self.r, self.r)
        p.setBrush(qcolor("canvas"))
        p.drawEllipse(self.target, self.r * 0.45, self.r * 0.45)
        p.setBrush(qcolor("target"))
        p.drawEllipse(self.target, self.r * 0.18, self.r * 0.18)
        if self.inside_since:
            draw_ring(p, self.target, self.r + 10, (time.perf_counter() - self.inside_since) * 1000 / self.CONFIRM_MS,
                      qcolor("ok"), 7)
        left = max(0.0, 1 - (time.perf_counter() - self.t_spawn) / self.TIMEOUT_S)
        p.fillRect(QRectF(0, 0, self.width() * left, 6), qcolor("warn"))
        p.setPen(qcolor("text"))
        p.drawText(QRectF(10, 12, self.width() - 20, 30), Qt.AlignLeft, self.stats())
        if self.gaze is not None:
            draw_gaze_cursor(p, self.gaze, self.indicator, frozen=self.gaze_frozen)
        p.end()


class ObjectDemo(GazeCanvas):
    LEVELS = {"Лёгкий": (260.0, 46), "Средний": (420.0, 32), "Сложный": (650.0, 22)}

    def __init__(self, ctl) -> None:
        super().__init__()
        self.ctl = ctl
        self.rng = np.random.default_rng()
        self.level = "Лёгкий"
        self.reset()

    def reset(self) -> None:
        self.pos = QPointF(300, 300)
        self.score = 0
        self.t0 = time.perf_counter()
        self.last_t = self.t0
        self.items: list[QPointF] = []
        self.duration = 60.0

    def tick(self, s) -> None:
        t = time.perf_counter()
        dt = min(0.1, t - self.last_t)
        self.last_t = t
        speed, size = self.LEVELS[self.level]
        if t - self.t0 > self.duration:
            self.update()
            return
        if self.gaze is not None and not s.eyes_closed and s.tracking_ok:
            d = QPointF(self.gaze.x() - self.pos.x(), self.gaze.y() - self.pos.y())
            n = math.hypot(d.x(), d.y())
            if n > 2:
                step = min(n, speed * dt)
                self.pos = QPointF(self.pos.x() + d.x() / n * step, self.pos.y() + d.y() / n * step)
        while len(self.items) < 3:
            w, h = max(self.width(), 400), max(self.height(), 300)
            self.items.append(QPointF(self.rng.uniform(40, w - 40), self.rng.uniform(70, h - 40)))
        keep = []
        for it in self.items:
            if math.hypot(it.x() - self.pos.x(), it.y() - self.pos.y()) < size + 18:
                self.score += 1
                self.ctl.sounds.play("point")
            else:
                keep.append(it)
        self.items = keep
        if self.ctl.source_kind == "synthetic" and self.items:
            g = self.mapToGlobal(self.items[0].toPoint())
            self.ctl.set_sim_target_global(logical_to_phys(g.x(), g.y()))
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), qcolor("canvas"))
        speed, size = self.LEVELS[self.level]
        for it in self.items:
            p.setPen(Qt.NoPen)
            p.setBrush(qcolor("warn"))
            star = [QPointF(it.x() + (18 if k % 2 == 0 else 8) * math.cos(math.pi / 5 * k - math.pi / 2),
                            it.y() + (18 if k % 2 == 0 else 8) * math.sin(math.pi / 5 * k - math.pi / 2)) for k in range(10)]
            p.drawPolygon(star)
        p.setBrush(qcolor("accent"))
        p.drawEllipse(self.pos, size, size)
        left = max(0.0, self.duration - (time.perf_counter() - self.t0))
        p.setPen(qcolor("text"))
        txt = f"Уровень: {self.level} · собрано: {self.score} · осталось {left:.0f} с"
        if left <= 0:
            txt = f"Время вышло! Собрано звёзд: {self.score}. Нажмите «Начать заново»."
        p.drawText(QRectF(10, 10, self.width() - 20, 30), Qt.AlignLeft, txt)
        if self.gaze is not None:
            draw_gaze_cursor(p, self.gaze, self.indicator, frozen=self.gaze_frozen)
        p.end()


class DemoPage(QWidget):
    def __init__(self, ctl, win) -> None:
        super().__init__()
        self.ctl, self.win = ctl, win
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        self.b_back = DwellButton("←  К списку демонстраций")
        self.b_back.clicked.connect(lambda: self.open(None))
        self.b_full = DwellButton("⛶  Полноэкранный режим")
        self.b_full.clicked.connect(win.toggle_fullscreen)
        self.b_reset = DwellButton("↻  Начать заново")
        self.b_reset.clicked.connect(self.restart)
        self.level = QComboBox()
        for k in ObjectDemo.LEVELS:
            self.level.addItem(k)
        self.level.currentTextChanged.connect(self._level)
        top.addWidget(self.b_back)
        top.addWidget(self.b_reset)
        top.addWidget(self.level)
        top.addStretch(1)
        top.addWidget(self.b_full)
        v.addLayout(top)
        self.stack = QStackedWidget()
        hub = QWidget()
        g = QGridLayout(hub)
        g.setSpacing(16)
        tiles = [("targets", "◎  Выбор целей\nНаведите взгляд на круглую цель и подтвердите выбор"),
                 ("object", "●  Управление объектом\nВедите шар взглядом и собирайте звёзды"),
                 ("text", "⌨  Набор текста\nНаберите предложенные слова и фразы"),
                 ("draw", "✎  Рисование взглядом\nРисуйте и обводите фигуры")]
        for i, (k, t) in enumerate(tiles):
            b = DwellButton(t, role="tile")
            b.clicked.connect(lambda _=False, kk=k: self.open(kk))
            g.addWidget(b, i // 2, i % 2)
        g.addWidget(label("Демонстрации работают только внутри программы: клики и движения не передаются другим окнам. "
                          "Для презентации включите полноэкранный режим (F11).", "muted"), 2, 0, 1, 2)
        self.stack.addWidget(hub)
        self.targets = TargetsDemo(ctl)
        self.object = ObjectDemo(ctl)
        self.text = KeyboardWidget(ctl, training=True)
        self.text.start_training()
        for w in (self.targets, self.object, self.text):
            self.stack.addWidget(w)
        v.addWidget(self.stack, 1)
        self.current = None
        ctl.engine_event.connect(self._on_event)
        self.open(None)

    def _level(self, name: str) -> None:
        self.object.level = name
        self.object.reset()

    def restart(self) -> None:
        if self.current == "targets":
            self.targets.reset()
        elif self.current == "object":
            self.object.reset()
        elif self.current == "text":
            self.text.next_phrase()

    def open(self, key) -> None:
        if key == "draw":
            self.win.show_page("draw")
            return
        self.current = key
        w = {"targets": self.targets, "object": self.object, "text": self.text}.get(key)
        self.stack.setCurrentIndex(0 if w is None else self.stack.indexOf(w))
        self.b_back.setVisible(key is not None)
        self.b_reset.setVisible(key is not None)
        self.level.setVisible(key == "object")
        if self.ctl.engine is not None and self.ctl.snapshot.app_state in ("preview", "demo"):
            self.ctl.engine.set_mode(AppState.DEMO if key else AppState.PREVIEW)
        if key is None:
            self.ctl.set_sim_target_global(None)

    def on_show(self) -> None:
        self.open(self.current)

    def _on_event(self, ev) -> None:
        if not self.isVisible() or self.current != "targets":
            return
        if ev.kind == "gesture" and ev.data.get("handled") == "internal" and ev.data.get("action") in ("left_click", "confirm"):
            self.targets.confirm()

    def on_snapshot(self, s) -> None:
        gp = self.ctl.gaze_logical()
        for w in (self.targets, self.object):
            w.indicator = self.ctl.settings.ui.gaze_indicator_px
            w.set_gaze_global(gp, s.eyes_closed)
        if self.current == "targets":
            self.targets.tick(s)
        elif self.current == "object":
            self.object.tick(s)
