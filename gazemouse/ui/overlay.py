"""Индикатор взгляда поверх рабочего стола.

Основной режим — прозрачное окно на весь экран, пропускающее мышь насквозь.
Прозрачность окон требует композитного менеджера; в X11 без него такое окно
закрасило бы экран чёрным, поэтому программа проверяет наличие композитора
(владелец выделения ``_NET_WM_CM_S0``) и при его отсутствии переключается на
запасной режим: маленькое окно в форме кольца (маска), которое следует за
взглядом, и отдельная полоса состояния вверху экрана.

Состояние (отсчёт, пауза, потеря отслеживания) всегда пишется текстом,
а не только цветом.
"""
from __future__ import annotations

import ctypes

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QPainter, QRegion
from PySide6.QtWidgets import QWidget

from .widgets import draw_gaze_cursor, phys_to_logical


def compositing_available() -> bool:
    if QGuiApplication.platformName() != "xcb":
        return True   # Windows (DWM), Wayland — композиция есть всегда
    try:
        x11 = ctypes.CDLL("libX11.so.6")
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XInternAtom.restype = ctypes.c_ulong
        x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        x11.XGetSelectionOwner.restype = ctypes.c_ulong
        x11.XGetSelectionOwner.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        d = x11.XOpenDisplay(None)
        if not d:
            return False
        try:
            return x11.XGetSelectionOwner(d, x11.XInternAtom(d, b"_NET_WM_CM_S0", 0)) != 0
        finally:
            x11.XCloseDisplay(d)
    except OSError:
        return False


def state_text(s) -> str:
    if s.app_state == "countdown":
        return f"Управление через {s.countdown:.0f}"
    if s.app_state == "paused":
        return "ПАУЗА — посмотрите на панель и выберите «Продолжить»"
    if s.app_state == "tracking_lost":
        return "⚠ " + (s.reason or "Потеря отслеживания")
    return ""


FLAGS = Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus


class GazeOverlay(QWidget):
    """Прозрачный слой на весь экран (при наличии композиции)."""

    def __init__(self, ctl, screen) -> None:
        super().__init__(None, FLAGS)
        self.ctl = ctl
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setGeometry(screen.geometry())
        self.primary = screen == QGuiApplication.primaryScreen()
        ctl.updated.connect(lambda s: self.update())

    def paintEvent(self, e):
        s = self.ctl.snapshot
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if s.gaze is not None and s.app_state in ("active", "countdown", "paused", "tracking_lost"):
            g = phys_to_logical(*s.gaze)
            local = QPointF(g.x() - self.geometry().x(), g.y() - self.geometry().y())
            if self.rect().contains(local.toPoint()):
                draw_gaze_cursor(p, local, self.ctl.settings.ui.gaze_indicator_px, s.dwell_progress,
                                 frozen=s.eyes_closed or s.app_state != "active")
        text = state_text(s)
        if text and self.primary:
            _banner(p, QRectF(self.width() / 2 - 460, 30, 920, 70), text, self.font())
        p.end()


def _banner(p: QPainter, r: QRectF, text: str, font) -> None:
    f = QFont(font)
    f.setPointSize(22)
    f.setBold(True)
    p.setFont(f)
    p.setBrush(QColor(0, 0, 0, 200))
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(r, 14, 14)
    p.setPen(QColor(255, 255, 255))
    p.drawText(r, Qt.AlignCenter, text)


class GazeFollower(QWidget):
    """Запасной режим без композиции: окно-кольцо, перемещающееся за взглядом."""

    def __init__(self, ctl) -> None:
        super().__init__(None, FLAGS)
        self.ctl = ctl
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self._size = 0
        ctl.updated.connect(self._follow)

    def _follow(self, s) -> None:
        if not self.isVisible():
            return
        size = self.ctl.settings.ui.gaze_indicator_px + 32
        if size != self._size:
            self._size = size
            self.resize(size, size)
            outer = QRegion(QRect(0, 0, size, size), QRegion.Ellipse)
            inner = QRegion(QRect(9, 9, size - 18, size - 18), QRegion.Ellipse)
            dot = QRegion(QRect(size // 2 - 3, size // 2 - 3, 6, 6), QRegion.Ellipse)
            self.setMask(outer.subtracted(inner).united(dot))
        if s.gaze is not None:
            g = phys_to_logical(*s.gaze)
            self.move(int(g.x() - size / 2), int(g.y() - size / 2))
        self.update()

    def paintEvent(self, e):
        s = self.ctl.snapshot
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(20, 20, 20))
        c = QPointF(self.width() / 2, self.height() / 2)
        draw_gaze_cursor(p, c, self.width() - 32, 0.0, frozen=s.eyes_closed or s.app_state != "active")
        from .widgets import draw_ring, qcolor
        draw_ring(p, c, self.width() / 2 - 5, s.dwell_progress, qcolor("ok"), 8)
        p.end()


class StatusBanner(QWidget):
    """Запасной режим без композиции: полоса состояния вверху основного экрана."""

    def __init__(self, ctl) -> None:
        super().__init__(None, FLAGS)
        self.ctl = ctl
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        g = QGuiApplication.primaryScreen().geometry()
        self.setGeometry(g.x() + g.width() // 2 - 460, g.y() + 24, 920, 70)
        ctl.updated.connect(self._upd)
        self._want = False

    def set_wanted(self, v: bool) -> None:
        self._want = v
        self._upd(self.ctl.snapshot)

    def _upd(self, s) -> None:
        show = self._want and bool(state_text(s))
        if show != self.isVisible():
            self.setVisible(show)
        if show:
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        _banner(p, QRectF(self.rect()), state_text(self.ctl.snapshot), self.font())
        p.end()
