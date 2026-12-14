"""Режим точного наведения: двухэтапный выбор с экранной лупой.

1. Пользователь приблизительно указывает область (точка взгляда в момент
   вызова лупы).
2. Область вокруг неё (по умолчанию 320×200 логических пикселей) снимается
   и показывается увеличенной (2×–4×) в центре экрана.
3. Пользователь уточняет взгляд внутри увеличенного изображения (перекрестие).
4. Удержание взгляда или намеренное моргание подтверждает клик; координаты
   переводятся обратно: ``исходная = угол_области + (взгляд − угол_окна)/k``.

Кнопка «Отмена» закрывает лупу без клика. Пока лупа открыта, её область
исключена из системных кликов.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QVBoxLayout, QWidget

from ..gestures.dwell import DwellDetector
from .widgets import DwellButton, draw_ring, label, logical_to_phys, phys_to_logical, qcolor


def zoom_to_original(region: QRect, view: QRectF, k: float, pt: QPointF) -> QPointF:
    return QPointF(region.x() + (pt.x() - view.x()) / k, region.y() + (pt.y() - view.y()) / k)


class ZoomView(QWidget):
    def __init__(self, mag) -> None:
        super().__init__()
        self.mag = mag
        self.setMinimumSize(640, 400)

    def paintEvent(self, e):
        m = self.mag
        p = QPainter(self)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(20, 20, 20))
        if m.pixmap is not None:
            p.drawPixmap(self.rect(), m.pixmap)
        p.setPen(QPen(QColor(255, 255, 255, 70), 1))
        for i in range(1, 8):
            x = self.width() * i / 8
            y = self.height() * i / 8
            p.drawLine(int(x), 0, int(x), self.height())
            p.drawLine(0, int(y), self.width(), int(y))
        if m.local is not None:
            c = m.local
            p.setPen(QPen(qcolor("gaze"), 3))
            p.drawLine(QPointF(c.x() - 24, c.y()), QPointF(c.x() + 24, c.y()))
            p.drawLine(QPointF(c.x(), c.y() - 24), QPointF(c.x(), c.y() + 24))
            draw_ring(p, c, 30, m.dwell.progress, qcolor("ok"), 6)
        p.end()


class Magnifier(QWidget):
    def __init__(self, ctl) -> None:
        super().__init__(None, Qt.Tool | Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus)
        self.ctl = ctl
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.zoom = 3.0
        self.region = QRect()
        self.pixmap = None
        self.local: QPointF | None = None
        self.dwell = DwellDetector(1200, 35, 200, 1.5, 800)
        v = QVBoxLayout(self)
        top = QHBoxLayout()
        top.addWidget(label("Точное наведение: посмотрите на нужное место и удерживайте взгляд или моргните", "h2"))
        self.factor = QComboBox()
        for k in (2.0, 3.0, 4.0):
            self.factor.addItem(f"Увеличение {k:.0f}×", k)
        self.factor.setCurrentIndex(1)
        self.factor.currentIndexChanged.connect(self._refactor)
        top.addWidget(self.factor)
        v.addLayout(top)
        self.view = ZoomView(self)
        v.addWidget(self.view, 1)
        row = QHBoxLayout()
        b_cancel = DwellButton("✕  Отмена", always=True)
        b_cancel.setMinimumHeight(80)
        b_cancel.clicked.connect(self.close)
        row.addStretch(1)
        row.addWidget(b_cancel)
        row.addStretch(1)
        v.addLayout(row)
        ctl.updated.connect(self._on_snapshot)
        ctl.engine_event.connect(self._on_event)

    def open_at(self, point_phys) -> None:
        lp = phys_to_logical(*point_phys)
        scr = QGuiApplication.screenAt(lp.toPoint()) or QGuiApplication.primaryScreen()
        g = scr.geometry()
        w, h = int(1000 / self.zoom), int(620 / self.zoom)
        x = int(min(max(lp.x() - w / 2, g.x()), g.right() - w))
        y = int(min(max(lp.y() - h / 2, g.y()), g.bottom() - h))
        self.region = QRect(x, y, w, h)
        self.pixmap = scr.grabWindow(0, x - g.x(), y - g.y(), w, h)
        self.setGeometry(g.x() + (g.width() - 1040) // 2, g.y() + (g.height() - 800) // 2, 1040, 800)
        self.dwell.reset()
        self.show()
        self.raise_()

    def _refactor(self) -> None:
        self.zoom = float(self.factor.currentData())
        if self.region.isValid():
            c = self.region.center()
            self.open_at(logical_to_phys(c.x(), c.y()))

    def _view_rect(self) -> QRectF:
        tl = self.view.mapToGlobal(self.view.rect().topLeft())
        return QRectF(tl.x(), tl.y(), self.view.width(), self.view.height())

    def _on_snapshot(self, s) -> None:
        if not self.isVisible():
            return
        gp = self.ctl.gaze_logical()
        vr = self._view_rect()
        self.local = None
        if gp is not None and vr.contains(gp) and not s.eyes_closed:
            self.local = QPointF(gp.x() - vr.x(), gp.y() - vr.y())
            if self.dwell.update((self.local.x(), self.local.y()), time.perf_counter()) is not None:
                self._click()
        else:
            self.dwell.update(None, time.perf_counter())
        self.view.update()

    def _on_event(self, ev) -> None:
        if self.isVisible() and ev.kind == "gesture" and ev.data.get("handled") == "internal" and self.local is not None:
            if ev.data.get("action") in ("left_click", "confirm", "double_click"):
                self._click()

    def _click(self) -> None:
        if self.local is None or self.ctl.engine is None:
            return
        k = self.view.width() / max(self.region.width(), 1)
        orig = QPointF(self.region.x() + self.local.x() / k, self.region.y() + self.local.y() / k)
        px, py = logical_to_phys(orig.x(), orig.y())
        e = self.ctl.engine
        self.hide()
        self.ctl.update_exclusion()

        def do():
            if e.supervisor.controlling:
                res = e.controller.perform("confirm", px, py, e.now())
                e._after_action(res, e.now())
            else:
                e._push("message", text=f"Точка выбрана: ({px:.0f}, {py:.0f}); клик не выполнен — управление не активно")
        e.post(do)

    def closeEvent(self, ev):
        self.ctl.update_exclusion()
        super().closeEvent(ev)
