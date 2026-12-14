"""Плавающая панель действий, выбираемых взглядом (поверх всех окон, не забирает фокус).

Кнопки работают всегда — и в режиме управления системной мышью: область
панели исключена из системных кликов, её кнопки выбираются удержанием
взгляда или подтверждаются морганием внутри программы. Выбор «Правый клик»
делает следующий подтверждённый жест правым кликом, затем панель
возвращается к основному действию.
"""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ..control.actions import ACTION_RU, DOUBLE, DRAG, LEFT, RIGHT, SCROLL, ZOOM
from .widgets import DwellButton, label


class ControlPanel(QWidget):
    def __init__(self, ctl) -> None:
        super().__init__(None, Qt.Tool | Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus)
        self.ctl = ctl
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setWindowTitle("Gaze Mouse — панель")
        v = QVBoxLayout(self)
        v.setContentsMargins(10, 10, 10, 10)
        self.state = label("", "value")
        v.addWidget(self.state)
        row = QHBoxLayout()
        self.buttons = {}
        dwell = max(ctl.settings.ui.internal_dwell_ms, 800)
        for key, text in [(LEFT, "Левый"), (RIGHT, "Правый"), (DOUBLE, "Двойной"), (DRAG, "Перетащить"),
                          (SCROLL, "Прокрутка"), (ZOOM, "Лупа"), ("cancel", "Отмена"), ("pause", "Пауза"),
                          ("stop", "■ Стоп")]:
            b = DwellButton(text, role="danger" if key == "stop" else None, dwell_ms=dwell, always=True)
            b.setMinimumSize(118, 84)
            b.clicked.connect(lambda _=False, k=key: self._act(k))
            row.addWidget(b)
            self.buttons[key] = b
        v.addLayout(row)
        ctl.updated.connect(self._on_snapshot)
        self.adjustSize()

    def place(self) -> None:
        m = QGuiApplication.primaryScreen().availableGeometry()
        self.adjustSize()
        self.move(m.x() + (m.width() - self.width()) // 2, m.y() + m.height() - self.height() - 8)
        QTimer.singleShot(50, self.ctl.update_exclusion)

    def moveEvent(self, e):
        super().moveEvent(e)
        self.ctl.update_exclusion()

    def _act(self, key: str) -> None:
        e = self.ctl.engine
        if e is None:
            return
        if key == "stop":
            self.ctl.stop_control("Остановлено с панели")
        elif key == "pause":
            self.ctl.toggle_pause()
        elif key == "cancel":
            e.cancel_action()
        elif key == ZOOM:
            self.ctl.open_magnifier(self.ctl.snapshot.gaze)
        else:
            e.arm(key)
            self.ctl.message.emit(f"Следующий жест выполнит: {ACTION_RU[key]}")

    def _on_snapshot(self, s) -> None:
        mode = {"drag": " · идёт перетаскивание", "scroll": " · режим прокрутки"}.get(s.controller_mode, "")
        armed = f" · выбрано: {ACTION_RU.get(s.armed, s.armed)}" if s.armed else ""
        self.state.setText(f"{s.app_state_ru}{mode}{armed}")
        self.buttons["pause"].setText("▶ Продолжить" if s.app_state == "paused" else "‖ Пауза")
        for k, b in self.buttons.items():
            b.setProperty("role", "primary" if s.armed == k else ("danger" if k == "stop" else None))
            b.style().unpolish(b)
            b.style().polish(b)
