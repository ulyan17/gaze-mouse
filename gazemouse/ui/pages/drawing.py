"""Рисование взглядом.

Траектория взгляда и линия рисунка разделены: линия добавляется, только когда
«перо опущено», взгляд над полотном, отслеживание достоверно, глаза открыты и
управление не на паузе. Точки линии сглаживаются фильтром One Euro и
прореживаются (не ближе 3 px). Упражнение «обведи фигуру» считает среднее
отклонение нарисованных точек от контура и долю контура, пройденную линией.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ...filtering import OneEuro2D
from ...paths import exports_dir
from ..widgets import DwellButton, GazeCanvas, confirm, draw_gaze_cursor, label, qcolor

COLORS = [("Чёрный", "#111111"), ("Синий", "#1F5FD1"), ("Красный", "#C62828"), ("Зелёный", "#1B7F3A"),
          ("Оранжевый", "#E07B00"), ("Фиолетовый", "#7B3FB8")]
WIDTHS = [("Тонкая", 3), ("Средняя", 8), ("Толстая", 16)]
SHAPES = ["круг", "квадрат", "треугольник"]


def shape_points(kind: str, cx: float, cy: float, r: float, n: int = 240) -> np.ndarray:
    t = np.linspace(0, 1, n, endpoint=False)
    if kind == "круг":
        return np.stack([cx + r * np.cos(2 * np.pi * t), cy + r * np.sin(2 * np.pi * t)], 1)
    if kind == "квадрат":
        corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]) * r + [cx, cy]
    else:
        corners = np.array([[0, -1], [0.866, 0.5], [-0.866, 0.5], [0, -1]]) * r + [cx, cy]
    seg = len(corners) - 1
    out = []
    for k in range(n):
        u = k / n * seg
        i = int(u)
        f = u - i
        out.append(corners[i] * (1 - f) + corners[i + 1] * f)
    return np.array(out)


def tracing_score(drawn: np.ndarray, contour: np.ndarray, tol: float = 25.0) -> dict:
    if len(drawn) == 0:
        return {"mean_dev": None, "coverage": 0.0}
    d = np.linalg.norm(drawn[:, None, :] - contour[None, :, :], axis=2)
    return {"mean_dev": float(d.min(axis=1).mean()), "coverage": float((d.min(axis=0) <= tol).mean())}


class Canvas(GazeCanvas):
    def __init__(self, page) -> None:
        super().__init__()
        self.page = page
        self.strokes: list[dict] = []
        self.redo: list[dict] = []
        self.current: dict | None = None
        self.trail: list[QPointF] = []
        self.show_trail = True
        self.shape: str | None = None
        self.smoother = OneEuro2D(1.0, 0.01)
        self.setMinimumSize(600, 400)

    def contour(self) -> np.ndarray | None:
        if not self.shape:
            return None
        r = min(self.width(), self.height()) * 0.3
        return shape_points(self.shape, self.width() / 2, self.height() / 2, r)

    def feed(self, pt: QPointF | None, ok: bool, t: float) -> None:
        if pt is not None:
            self.trail.append(pt)
            self.trail = self.trail[-60:]
        pg = self.page
        if not (pg.pen_down and ok and pt is not None and self.rect().contains(pt.toPoint())):
            if self.current is not None:
                self.current = None
                self.smoother.reset()
            return
        x, y = self.smoother(pt.x(), pt.y(), t)
        if self.current is None:
            self.current = {"points": [], "color": pg.color, "width": pg.pen_width, "eraser": pg.eraser}
            self.strokes.append(self.current)
            self.redo.clear()
        pts = self.current["points"]
        if not pts or math.hypot(x - pts[-1][0], y - pts[-1][1]) >= 3:
            pts.append((x, y))
        self.update()

    def undo(self) -> None:
        if self.strokes:
            self.redo.append(self.strokes.pop())
            self.current = None
            self.update()

    def redo_last(self) -> None:
        if self.redo:
            self.strokes.append(self.redo.pop())
            self.update()

    def clear(self) -> None:
        self.strokes.clear()
        self.redo.clear()
        self.current = None
        self.update()

    def render_image(self) -> QImage:
        img = QImage(self.size(), QImage.Format_ARGB32)
        img.fill(QColor("#FFFFFF"))
        p = QPainter(img)
        self._paint_strokes(p)
        p.end()
        return img

    def _paint_strokes(self, p: QPainter) -> None:
        p.setRenderHint(QPainter.Antialiasing)
        for s in self.strokes:
            pts = s["points"]
            if not pts:
                continue
            pen = QPen(QColor("#FFFFFF") if s["eraser"] else QColor(s["color"]), s["width"] * (3 if s["eraser"] else 1))
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            path = QPainterPath(QPointF(*pts[0]))
            for q in pts[1:]:
                path.lineTo(QPointF(*q))
            if len(pts) == 1:
                p.drawPoint(QPointF(*pts[0]))
            p.drawPath(path)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#FFFFFF"))
        p.setPen(QPen(qcolor("border"), 2))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))
        c = self.contour()
        if c is not None:
            p.setPen(QPen(QColor(150, 150, 150), 3, Qt.DashLine))
            path = QPainterPath(QPointF(*c[0]))
            for q in c[1:]:
                path.lineTo(QPointF(*q))
            path.closeSubpath()
            p.drawPath(path)
        self._paint_strokes(p)
        if self.show_trail and len(self.trail) > 1:
            p.setPen(QPen(QColor(31, 95, 209, 90), 2))
            for a, b in zip(self.trail, self.trail[1:]):
                p.drawLine(a, b)
        if self.gaze is not None:
            draw_gaze_cursor(p, self.gaze, self.indicator, frozen=self.gaze_frozen)
        p.end()


class DrawingPage(QWidget):
    def __init__(self, ctl, win) -> None:
        super().__init__()
        self.ctl = ctl
        self.pen_down = False
        self.eraser = False
        self.color = COLORS[1][1]
        self.pen_width = WIDTHS[1][1]
        v = QVBoxLayout(self)
        tools = QHBoxLayout()
        self.b_pen = DwellButton("✎  Начать рисование", role="primary")
        self.b_pen.clicked.connect(self.toggle_pen)
        self.b_move = DwellButton("✥  Перемещение")
        self.b_move.clicked.connect(self.move_mode)
        self.b_eraser = DwellButton("⌫  Ластик")
        self.b_eraser.clicked.connect(self.toggle_eraser)
        b_undo = DwellButton("↶  Отменить")
        b_redo = DwellButton("↷  Повторить")
        b_clear = DwellButton("✕  Очистить")
        b_save = DwellButton("💾  PNG")
        self.b_shape = DwellButton("◯  Упражнение")
        for b in (self.b_pen, self.b_move, self.b_eraser, b_undo, b_redo, b_clear, b_save, self.b_shape):
            tools.addWidget(b)
        v.addLayout(tools)
        row2 = QHBoxLayout()
        self.color_btns = []
        for name, col in COLORS:
            b = DwellButton(name)
            b.setStyleSheet(f"border-left: 14px solid {col};")
            b.clicked.connect(lambda _=False, c=col, n=name: self.set_color(c, n))
            row2.addWidget(b)
        for name, w in WIDTHS:
            b = DwellButton(name)
            b.clicked.connect(lambda _=False, ww=w, n=name: self.set_width(ww, n))
            row2.addWidget(b)
        v.addLayout(row2)
        self.status = label("", "muted")
        v.addWidget(self.status)
        self.canvas = Canvas(self)
        v.addWidget(self.canvas, 1)
        b_undo.clicked.connect(self.canvas.undo)
        b_redo.clicked.connect(self.canvas.redo_last)
        b_clear.clicked.connect(self.clear)
        b_save.clicked.connect(self.save)
        self.b_shape.clicked.connect(self.next_shape)
        self._status()

    def toggle_pen(self) -> None:
        self.pen_down = not self.pen_down
        self.b_pen.setText("■  Остановить рисование" if self.pen_down else "✎  Начать рисование")
        self._status()

    def move_mode(self) -> None:
        self.pen_down = False
        self.b_pen.setText("✎  Начать рисование")
        self._status()

    def toggle_eraser(self) -> None:
        self.eraser = not self.eraser
        self.b_eraser.setText("✎  Перо" if self.eraser else "⌫  Ластик")
        self._status()

    def set_color(self, c: str, name: str) -> None:
        self.color, self.eraser = c, False
        self.color_name = name
        self._status()

    def set_width(self, w: int, name: str) -> None:
        self.pen_width = w
        self._status()

    def clear(self) -> None:
        if self.canvas.strokes and confirm(self, "Очистить полотно? Рисунок будет удалён.", "Очистить", "Отмена"):
            self.canvas.clear()

    def save(self) -> None:
        p = exports_dir() / time.strftime("drawing_%Y%m%d_%H%M%S.png")
        self.canvas.render_image().save(str(p))
        self.ctl.message.emit(f"Рисунок сохранён: {p}")

    def next_shape(self) -> None:
        cur = self.canvas.shape
        self.canvas.shape = None if cur == SHAPES[-1] else (SHAPES[SHAPES.index(cur) + 1] if cur else SHAPES[0])
        self.canvas.clear()
        self.b_shape.setText(f"◯  Упражнение: {self.canvas.shape}" if self.canvas.shape else "◯  Упражнение")
        self._status()

    def _status(self) -> None:
        mode = "ластик" if self.eraser else "перо"
        st = "РИСОВАНИЕ" if self.pen_down else "перемещение без рисования"
        txt = f"Режим: {st} · инструмент: {mode} · толщина {self.pen_width} px"
        c = self.canvas.contour() if hasattr(self, "canvas") else None
        if c is not None:
            drawn = np.array([q for s in self.canvas.strokes if not s["eraser"] for q in s["points"]])
            sc = tracing_score(drawn, c)
            if sc["mean_dev"] is not None:
                txt += f" · отклонение от контура {sc['mean_dev']:.0f} px, пройдено {sc['coverage'] * 100:.0f} % контура"
            else:
                txt += f" · обведите {self.canvas.shape} по пунктиру"
        self.status.setText(txt)

    def on_snapshot(self, s) -> None:
        gp = self.ctl.gaze_logical()
        self.canvas.indicator = self.ctl.settings.ui.gaze_indicator_px
        self.canvas.set_gaze_global(gp, s.eyes_closed)
        ok = s.tracking_ok and not s.eyes_closed and s.app_state not in ("paused", "tracking_lost")
        local = self.canvas.gaze
        self.canvas.feed(local, ok, s.t)
        if self.ctl.source_kind == "synthetic" and self.pen_down and self.canvas.shape:
            c = self.canvas.contour()
            k = int(time.perf_counter() * 12) % len(c)
            g = self.canvas.mapToGlobal(QPointF(*c[k]).toPoint())
            from ..widgets import logical_to_phys
            self.ctl.set_sim_target_global(logical_to_phys(g.x(), g.y()))
        self._status()
        self.canvas.update()
