"""Общие виджеты интерфейса и выбор элементов взглядом.

:class:`GazeRouter` получает точку взгляда (в физических пикселях рабочего
стола), переводит её в логические координаты Qt и находит зарегистрированный
элемент под взглядом. Элемент активируется удержанием взгляда (кольцо
прогресса) или намеренным морганием. Повторная активация — только после того,
как взгляд покинул элемент (защита от многократного срабатывания).

Перевод координат: в Qt 6 левый верхний угол экрана задаётся в «родных»
пикселях, а размер — в логических, поэтому
``логическая = угол + (физическая − угол) / devicePixelRatio``.
"""
from __future__ import annotations

import math
import time
import weakref

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QGuiApplication, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout,
                               QWidget)

from .theme import palette

_THEME = {"name": "light"}


def set_theme_name(name: str) -> None:
    _THEME["name"] = name


def pal() -> dict:
    return palette(_THEME["name"])


def qcolor(key: str, alpha: int | None = None) -> QColor:
    c = QColor(pal()[key])
    if alpha is not None:
        c.setAlpha(alpha)
    return c


# ----------------------------------------------------------------------
def phys_to_logical(x: float, y: float) -> QPointF:
    for s in QGuiApplication.screens():
        g = s.geometry()
        dpr = s.devicePixelRatio()
        w, h = g.width() * dpr, g.height() * dpr
        if g.x() <= x < g.x() + w and g.y() <= y < g.y() + h:
            return QPointF(g.x() + (x - g.x()) / dpr, g.y() + (y - g.y()) / dpr)
    return QPointF(x, y)


def logical_to_phys(x: float, y: float) -> tuple[float, float]:
    for s in QGuiApplication.screens():
        g = s.geometry()
        if g.contains(int(x), int(y)):
            dpr = s.devicePixelRatio()
            return g.x() + (x - g.x()) * dpr, g.y() + (y - g.y()) * dpr
    return x, y


def logical_rect_to_phys(r) -> tuple[float, float, float, float]:
    x0, y0 = logical_to_phys(r.x(), r.y())
    x1, y1 = logical_to_phys(r.x() + r.width(), r.y() + r.height())
    return x0, y0, x1, y1


def draw_ring(p: QPainter, center: QPointF, radius: float, progress: float, color: QColor, width: float = 6.0) -> None:
    if progress <= 0:
        return
    pen = QPen(color, width)
    pen.setCapStyle(Qt.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    rect = QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius)
    p.drawArc(rect, 90 * 16, -int(360 * 16 * min(1.0, progress)))


def draw_gaze_cursor(p: QPainter, pt: QPointF, size: float, progress: float = 0.0, frozen: bool = False) -> None:
    c = qcolor("gaze")
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor(0, 0, 0, 160), 4))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(pt, size / 2, size / 2)
    pen = QPen(c, 3, Qt.DashLine if frozen else Qt.SolidLine)
    p.setPen(pen)
    p.drawEllipse(pt, size / 2, size / 2)
    p.setBrush(c)
    p.setPen(Qt.NoPen)
    p.drawEllipse(pt, 3, 3)
    draw_ring(p, pt, size / 2 + 8, progress, qcolor("accent"), 6)


# ----------------------------------------------------------------------
class GazeTarget:
    """Примесь для элементов, выбираемых взглядом."""

    gaze_always = False        # работать и в режиме управления системной мышью (панель, лупа)
    gaze_dwell_ms: float | None = None

    def gaze_hit(self, pos: QPointF) -> bool:
        return self.rect().contains(pos.toPoint())

    def gaze_progress(self, value: float) -> None:
        pass

    def gaze_activate(self, pos: QPointF) -> None:
        pass


class GazeRouter:
    def __init__(self) -> None:
        self._targets: list[weakref.ref] = []
        self.dwell_ms = 1000.0
        self.current = None
        self._since = 0.0
        self._blocked = None          # элемент, который нужно покинуть перед повторной активацией
        self.on_activate = None       # обратный вызов (звук)
        self.point: QPointF | None = None
        # Окна, перекрывающие остальной интерфейс (мастер калибровки, протокол, подтверждение).
        # Пока такое окно открыто, взгляд активирует только его элементы: кнопки окон под ним
        # не видны пользователю и не должны срабатывать от взгляда на это место экрана.
        self._exclusive: list[weakref.ref] = []

    def register(self, w) -> None:
        self._targets.append(weakref.ref(w))

    def push_exclusive(self, window) -> None:
        self.pop_exclusive(window)
        self._exclusive.append(weakref.ref(window))

    def pop_exclusive(self, window) -> None:
        self._exclusive = [r for r in self._exclusive if r() is not None and r() is not window]

    def exclusive_window(self):
        for r in reversed(self._exclusive):
            w = r()
            try:
                if w is not None and w.isVisible():
                    return w
            except RuntimeError:
                continue
        return None

    def targets(self):
        out = []
        alive = []
        for r in self._targets:
            w = r()
            if w is None:
                continue
            alive.append(r)
            out.append(w)
        self._targets = alive
        return out

    def hit(self, pt: QPointF, always_only: bool = False):
        top = self.exclusive_window()
        for w in reversed(self.targets()):
            try:
                if not w.isVisible() or not w.isEnabled() or not w.window().isVisible() or w.window().isMinimized():
                    continue
                if top is not None and w.window() is not top:
                    continue
                if always_only and not w.gaze_always:
                    continue
                local = QPointF(w.mapFromGlobal(pt.toPoint()))
                if w.gaze_hit(local):
                    return w, local
            except RuntimeError:  # объект Qt уже удалён
                continue
        return None, None

    def update(self, pt: QPointF | None, t: float, enabled: bool = True, always_only: bool = False) -> None:
        self.point = pt
        w, local = (None, None) if (pt is None or not enabled) else self.hit(pt, always_only)
        if w is not self.current:
            if self.current is not None:
                try:
                    self.current.gaze_progress(0.0)
                except RuntimeError:
                    pass
            self.current, self._since = w, t
            if self._blocked is not None and w is not self._blocked:
                self._blocked = None
        if w is None or w is self._blocked:
            return
        dwell = w.gaze_dwell_ms or self.dwell_ms
        prog = (t - self._since) * 1000.0 / dwell
        w.gaze_progress(min(1.0, prog))
        if prog >= 1.0:
            self._fire(w, local)

    def confirm(self, pt: QPointF | None = None, always_only: bool = False) -> bool:
        """Намеренное моргание: активировать элемент под взглядом сразу."""
        pt = pt or self.point
        if pt is None:
            return False
        w, local = self.hit(pt, always_only)
        if w is None:
            return False
        self._fire(w, local)
        return True

    def _fire(self, w, local) -> None:
        w.gaze_progress(0.0)
        self._blocked = w
        self.current = w
        if self.on_activate:
            self.on_activate()
        w.gaze_activate(local)


ROUTER = GazeRouter()


class DwellButton(QPushButton, GazeTarget):
    """Кнопка с кольцом прогресса, нажимаемая взглядом. Крупная, с подписью (не только значком)."""

    def __init__(self, text: str = "", parent=None, role: str | None = None, dwell_ms: float | None = None,
                 always: bool = False) -> None:
        super().__init__(text, parent)
        self._progress = 0.0
        self.gaze_dwell_ms = dwell_ms
        self.gaze_always = always
        if role:
            self.setProperty("role", role)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(text.replace("\n", " "))
        ROUTER.register(self)

    def gaze_progress(self, value: float) -> None:
        if abs(value - self._progress) > 0.01 or value == 0.0:
            self._progress = value
            self.update()

    def gaze_activate(self, pos) -> None:
        self.animateClick()

    def paintEvent(self, e):
        super().paintEvent(e)
        if self._progress > 0:
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            r = self.rect().adjusted(3, 3, -3, -3)
            pen = QPen(qcolor("focus"), 5)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            path = QPainterPath()
            path.addRoundedRect(QRectF(r), 10, 10)
            length = path.length()
            pen.setDashPattern([max(0.01, length * self._progress / 5), 10000])
            p.setPen(pen)
            p.drawPath(path)
            p.end()


class Card(QFrame):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setProperty("role", "card")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(18, 14, 18, 14)
        self.lay.setSpacing(8)


def label(text: str = "", role: str | None = None, wrap: bool = True) -> QLabel:
    lb = QLabel(text)
    if role:
        lb.setProperty("role", role)
    lb.setWordWrap(wrap)
    return lb


SYMBOL = {"ok": "✓", "warn": "⚠", "bad": "✕", "info": "•", "off": "○"}


class StatusCard(Card):
    """Состояние с текстом и символом — не только цветом."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.title = label(title, "muted")
        self.value = label("—", "value")
        self.lay.addWidget(self.title)
        self.lay.addWidget(self.value)
        self.setMinimumHeight(96)

    def set(self, text: str, level: str = "info") -> None:
        color = {"ok": "ok", "warn": "warn", "bad": "danger", "info": "text", "off": "muted"}[level]
        self.value.setText(f"{SYMBOL[level]} {text}")
        self.value.setStyleSheet(f"color: {pal()[color]};")
        self.setAccessibleDescription(f"{self.title.text()}: {text}")


class RollingPlot(QWidget):
    """Простой график нескольких рядов во времени (например, EAR правого и левого глаза)."""

    def __init__(self, series: list[tuple[str, str]], y_range=(0.0, 0.45), seconds: float = 10.0) -> None:
        super().__init__()
        self.series = series
        self.y0, self.y1 = y_range
        self.seconds = seconds
        self.data: dict[str, list[tuple[float, float]]] = {n: [] for n, _ in series}
        self.lines: list[tuple[float, str]] = []
        self.setMinimumHeight(160)

    def add(self, t: float, values: dict) -> None:
        for n, _ in self.series:
            if values.get(n) is not None:
                self.data[n].append((t, float(values[n])))
            self.data[n] = [(a, b) for a, b in self.data[n] if t - a <= self.seconds]
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(40, 8, -8, -22)
        p.fillRect(self.rect(), qcolor("surface"))
        p.setPen(QPen(qcolor("border"), 1))
        p.drawRect(r)
        p.setPen(qcolor("muted"))
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() * 0.75))
        p.setFont(f)
        for frac in (0.0, 0.5, 1.0):
            v = self.y0 + (self.y1 - self.y0) * frac
            y = r.bottom() - frac * r.height()
            p.drawText(QRectF(0, y - 8, 36, 16), Qt.AlignRight | Qt.AlignVCenter, f"{v:.2f}")
        for v, key in self.lines:
            y = r.bottom() - (v - self.y0) / (self.y1 - self.y0) * r.height()
            p.setPen(QPen(qcolor(key), 1, Qt.DashLine))
            p.drawLine(r.left(), int(y), r.right(), int(y))
        tmax = max((d[-1][0] for d in self.data.values() if d), default=0.0)
        for (n, key), dash in zip(self.series, (Qt.SolidLine, Qt.DashDotLine, Qt.DotLine)):
            pts = self.data[n]
            if len(pts) < 2:
                continue
            path = QPainterPath()
            for i, (t, v) in enumerate(pts):
                x = r.right() - (tmax - t) / self.seconds * r.width()
                y = r.bottom() - (min(max(v, self.y0), self.y1) - self.y0) / (self.y1 - self.y0) * r.height()
                path.moveTo(x, y) if i == 0 else path.lineTo(x, y)
            p.setPen(QPen(qcolor(key), 2, dash))
            p.drawPath(path)
        x = r.left() + 6
        for n, key in self.series:
            p.setPen(qcolor(key))
            p.drawText(QPointF(x, r.bottom() + 16), f"— {n}")
            x += 140
        p.end()


def bgr_to_qimage(img) -> QImage:
    h, w = img.shape[:2]
    rgb = img[:, :, ::-1].copy()
    return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class CameraView(QWidget):
    """Видеопоток с ориентирами глаз, центрами радужек и направлением взгляда."""

    def __init__(self) -> None:
        super().__init__()
        self.snap = None
        self.mirror = True
        self.show_overlay = True
        self.setMinimumSize(QSize(360, 220))
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_snapshot(self, snap, mirror: bool = True) -> None:
        self.snap, self.mirror = snap, mirror
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(20, 22, 26))
        s = self.snap
        if s is None or s.preview is None:
            p.setPen(QColor(230, 230, 230))
            msg = (s.camera_message if s is not None else "") or "Нет изображения с камеры"
            p.drawText(self.rect(), Qt.AlignCenter | Qt.TextWordWrap, msg)
            p.end()
            return
        img = bgr_to_qimage(s.preview)
        if self.mirror:
            img = img.flipped(Qt.Orientation.Horizontal) if hasattr(img, "flipped") else img.mirrored(True, False)
        k = min(self.width() / img.width(), self.height() / img.height())
        w, h = img.width() * k, img.height() * k
        ox, oy = (self.width() - w) / 2, (self.height() - h) / 2
        p.drawImage(QRectF(ox, oy, w, h), img)

        def tr(x, y):
            if self.mirror:
                x = img.width() - x
            return QPointF(ox + x * k, oy + y * k)

        ov = s.overlay
        if ov and self.show_overlay:
            p.setPen(QPen(QColor(80, 220, 255), 1.5))
            for contour in ov["contours"]:
                path = QPainterPath()
                for i, (x, y) in enumerate(contour):
                    q = tr(x, y)
                    path.moveTo(q) if i == 0 else path.lineTo(q)
                path.closeSubpath()
                p.drawPath(path)
            for (c, r), center in zip(ov["iris"], ov["centers"]):
                q = tr(*c)
                p.setPen(QPen(QColor(255, 210, 60), 2))
                p.drawEllipse(q, r * k, r * k)
                p.setBrush(QColor(255, 60, 60))
                p.setPen(Qt.NoPen)
                p.drawEllipse(q, 2.5, 2.5)
                p.setBrush(Qt.NoBrush)
                # направление: от центра глаза к центру радужки (увеличено в 4 раза)
                cc = tr(*center)
                d = QPointF(q.x() - cc.x(), q.y() - cc.y())
                p.setPen(QPen(QColor(120, 255, 120), 2))
                p.drawLine(cc, QPointF(cc.x() + 4 * d.x(), cc.y() + 4 * d.y()))
        p.setPen(QColor(255, 255, 255))
        state = "лицо найдено" if s.face_found else "лицо не найдено"
        if s.n_faces > 1:
            state = f"лиц в кадре: {s.n_faces}"
        p.fillRect(QRectF(ox, oy + h - 26, w, 26), QColor(0, 0, 0, 150))
        p.drawText(QRectF(ox + 8, oy + h - 26, w - 16, 26), Qt.AlignVCenter | Qt.AlignLeft,
                   f"{state} · {s.fps:.0f} кадр/с · обработка {s.latency_ms:.0f} мс")
        p.end()


class ConfirmDialog(QDialog):
    """Подтверждение крупными кнопками «Да»/«Нет», доступными для выбора взглядом."""

    def __init__(self, text: str, parent=None, yes: str = "Да", no: str = "Нет") -> None:
        super().__init__(parent)
        self.setWindowTitle("Подтверждение")
        self.setModal(True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 24)
        lay.setSpacing(18)
        lb = label(text, "h2")
        lay.addWidget(lb)
        row = QHBoxLayout()
        b_no = DwellButton(f"✕  {no}", always=True)
        b_yes = DwellButton(f"✓  {yes}", role="danger", always=True)
        b_no.setMinimumSize(220, 90)
        b_yes.setMinimumSize(220, 90)
        b_no.clicked.connect(self.reject)
        b_yes.clicked.connect(self.accept)
        row.addWidget(b_no)
        row.addSpacing(40)
        row.addWidget(b_yes)
        lay.addLayout(row)
        b_no.setDefault(True)

    def showEvent(self, e):
        ROUTER.push_exclusive(self)
        super().showEvent(e)

    def hideEvent(self, e):
        ROUTER.pop_exclusive(self)
        super().hideEvent(e)


def confirm(parent, text: str, yes: str = "Да", no: str = "Нет") -> bool:
    return ConfirmDialog(text, parent, yes, no).exec() == QDialog.Accepted


class GazeCanvas(QWidget, GazeTarget):
    """Основа для демонстраций: знает точку взгляда в своих координатах и рисует индикатор."""

    gaze_always = False

    def __init__(self) -> None:
        super().__init__()
        self.gaze: QPointF | None = None      # в координатах виджета
        self.gaze_frozen = False
        self.indicator = 36
        self.setMouseTracking(False)

    def set_gaze_global(self, pt: QPointF | None, frozen: bool = False) -> None:
        if pt is None:
            self.gaze = None
        else:
            q = QPointF(self.mapFromGlobal(pt.toPoint()))
            self.gaze = q if self.rect().adjusted(-40, -40, 40, 40).contains(q.toPoint()) else None
        self.gaze_frozen = frozen

    def gaze_hit(self, pos):
        return False   # демонстрации обрабатывают взгляд сами, а не через маршрутизатор
