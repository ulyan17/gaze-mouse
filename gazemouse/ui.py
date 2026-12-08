"""Отрисовка интерфейса: русский текст, панель HUD, полноэкранные окна, кнопки.

OpenCV ``putText`` не поддерживает кириллицу, поэтому текст рисуется через
Pillow с системным TrueType-шрифтом (Segoe UI / Arial на Windows, DejaVu на Linux).
"""
from __future__ import annotations

import os
import sys
import time
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import landmarks as L

# --- палитра (BGR) ---
BG = (24, 24, 28)
PANEL = (40, 40, 46)
TEXT = (235, 235, 235)
TEXT_DIM = (160, 160, 160)
ACCENT = (224, 125, 37)      # синий #257de0
RAW = (48, 114, 244)         # оранжевый #f47230 — «сырая» оценка
FILT = (148, 184, 0)         # бирюзовый #00b894 — после фильтра
GOOD = (23, 138, 0)
WARN = (0, 166, 242)
BAD = (71, 70, 236)
WHITE = (255, 255, 255)

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\tahoma.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
]
_BOLD_CANDIDATES = [
    r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    for path in (_BOLD_CANDIDATES if bold else []) + _FONT_CANDIDATES:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def text_size(text: str, size: int, bold: bool = False) -> tuple[int, int]:
    box = font(size, bold).getbbox(text)
    return box[2] - box[0], box[3] - box[1]


class TextLayer:
    """Накопить надписи и нарисовать их за одно преобразование OpenCV↔PIL."""

    def __init__(self) -> None:
        self.items: list[tuple] = []

    def add(self, text: str, xy: tuple[int, int], size: int = 20, color=TEXT,
            anchor: str = "la", bold: bool = False) -> None:
        self.items.append((str(text), (int(xy[0]), int(xy[1])), size, color, anchor, bold))

    def render(self, img: np.ndarray, keep: bool = False) -> np.ndarray:
        if not self.items:
            return img
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        for text, xy, size, color, anchor, bold in self.items:
            d.text(xy, text, font=font(size, bold), fill=(color[2], color[1], color[0]), anchor=anchor)
        img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        if not keep:
            self.items.clear()
        return img


def put_text(img, text, xy, size=20, color=TEXT, anchor="la", bold=False):
    t = TextLayer()
    t.add(text, xy, size, color, anchor, bold)
    return t.render(img)


# ----------------------------------------------------------------------
def make_fullscreen(name: str) -> None:
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def make_topmost(name: str) -> None:
    try:
        cv2.setWindowProperty(name, cv2.WND_PROP_TOPMOST, 1)
    except Exception:  # noqa: BLE001 — свойство есть не во всех сборках OpenCV
        pass


def window_closed(name: str) -> bool:
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def draw_gaze_cursor(img, pt, progress: float = 0.0, color=ACCENT, r: int = 22) -> None:
    if pt is None:
        return
    x, y = int(pt[0]), int(pt[1])
    cv2.circle(img, (x, y), r, color, 2, cv2.LINE_AA)
    cv2.circle(img, (x, y), 4, color, -1, cv2.LINE_AA)
    if progress > 0:
        cv2.ellipse(img, (x, y), (r + 8, r + 8), -90, 0, 360 * min(progress, 1.0), WHITE, 4, cv2.LINE_AA)


class DwellButton:
    """Кнопка, нажимаемая задержкой взгляда (или кликом-морганием)."""

    def __init__(self, rect, label: str, action, dwell_s: float = 1.0, color=PANEL, size: int = 34) -> None:
        self.rect = tuple(int(v) for v in rect)  # x, y, w, h
        self.label, self.action, self.dwell_s, self.color, self.size = label, action, dwell_s, color, size
        self._enter: float | None = None
        self.progress = 0.0
        self.flash_until = 0.0

    def contains(self, pt) -> bool:
        if pt is None:
            return False
        x, y, w, h = self.rect
        return x <= pt[0] <= x + w and y <= pt[1] <= y + h

    def update(self, pt, t: float, clicked: bool = False) -> bool:
        """Вернуть True, если кнопка сработала в этом кадре."""
        if self.contains(pt):
            if clicked:
                self._fire(t)
                return True
            if self._enter is None:
                self._enter = t
            self.progress = (t - self._enter) / self.dwell_s
            if self.progress >= 1.0:
                self._fire(t)
                return True
        else:
            self._enter, self.progress = None, 0.0
        return False

    def _fire(self, t: float) -> None:
        self._enter, self.progress = None, 0.0
        self.flash_until = t + 0.25
        if self.action:
            self.action()

    def draw(self, img, tl: TextLayer, t: float) -> None:
        x, y, w, h = self.rect
        hot = self.progress > 0
        col = ACCENT if t < self.flash_until else ((70, 70, 80) if hot else self.color)
        cv2.rectangle(img, (x, y), (x + w, y + h), col, -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (90, 90, 100), 2)
        if hot:
            cv2.rectangle(img, (x, y + h - 8), (x + int(w * min(self.progress, 1)), y + h), ACCENT, -1)
        lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
        tl.add(self.label, (x + w // 2, y + h // 2), self.size, (25, 25, 25) if lum > 170 else TEXT, "mm", bold=True)


# ----------------------------------------------------------------------
def draw_face_overlay(frame: np.ndarray, points: np.ndarray | None, closed_r: bool, closed_l: bool) -> None:
    """Контуры глаз и радужки поверх кадра камеры (кадр НЕ зеркальный)."""
    if points is None:
        return
    h, w = frame.shape[:2]
    p = (points[:, :2] * [w, h]).astype(int)
    for contour, closed in ((L.RIGHT_EYE_CONTOUR, closed_r), (L.LEFT_EYE_CONTOUR, closed_l)):
        cv2.polylines(frame, [p[list(contour)]], True, BAD if closed else FILT, 1, cv2.LINE_AA)
    for iris in (L.RIGHT_IRIS, L.LEFT_IRIS):
        c = p[iris[0]]
        r = int(np.mean(np.linalg.norm(p[list(iris[1:])] - c, axis=1)))
        cv2.circle(frame, tuple(c), max(r, 1), ACCENT, 1, cv2.LINE_AA)
        cv2.circle(frame, tuple(c), 2, WHITE, -1, cv2.LINE_AA)
    cv2.circle(frame, tuple(p[L.NOSE_TIP]), 3, WARN, -1, cv2.LINE_AA)


class Hud:
    """Панель состояния: камера, EAR, мини-карта экрана, задержка, события."""

    W, H = 960, 590

    def __init__(self, screen_w: int, screen_h: int) -> None:
        self.sw, self.sh = screen_w, screen_h
        self.ear_hist: list[tuple[float, float, float]] = []
        self.trail_raw: list[tuple[float, float]] = []
        self.trail_f: list[tuple[float, float]] = []
        self.last_events: list[tuple[float, str]] = []

    def add_event(self, t: float, text: str) -> None:
        self.last_events.append((t, text))
        self.last_events = self.last_events[-4:]

    def render(self, st, title: str = "GazeMouse", extra: list[str] | None = None) -> np.ndarray:
        img = np.full((self.H, self.W, 3), BG, np.uint8)
        tl = TextLayer()
        # камера
        if st.frame is not None:
            cam = st.frame.copy()
            draw_face_overlay(cam, st.points, st.closed_r, st.closed_l)
            cam = cv2.flip(cam, 1)
            img[0:360, 0:640] = cv2.resize(cam, (640, 360))
        if not st.face:
            tl.add("Лицо не найдено — сядьте напротив камеры", (320, 180), 22, BAD, "mm", True)

        # правая панель
        x0 = 650
        tl.add(title, (x0, 8), 22, TEXT, bold=True)
        state = "ПАУЗА" if st.paused else ("РАБОТА" if st.calibrated else "НЕТ КАЛИБРОВКИ")
        col = WARN if st.paused or not st.calibrated else GOOD
        tl.add(state, (x0, 38), 20, col, bold=True)
        lines = [
            f"FPS: {st.fps:5.1f}",
            f"Обработка кадра: {st.latency_ms:5.1f} мс",
            f"Режим: {st.mode}   клики: {st.scheme}",
            f"Фильтр: {st.filter_name}",
        ] + (extra or [])
        for i, s in enumerate(lines):
            tl.add(s, (x0, 68 + i * 24), 17, TEXT_DIM)

        # мини-карта экрана
        mx, my, mw = x0, 68 + len(lines) * 24 + 8, 300
        mh = int(mw * self.sh / self.sw)
        cv2.rectangle(img, (mx, my), (mx + mw, my + mh), (90, 90, 100), 1)
        if st.raw is not None:
            self.trail_raw = (self.trail_raw + [st.raw])[-40:]
        if st.filtered is not None:
            self.trail_f = (self.trail_f + [st.filtered])[-40:]
        for trail, color in ((self.trail_raw, RAW), (self.trail_f, FILT)):
            pts = [(int(mx + p[0] / self.sw * mw), int(my + p[1] / self.sh * mh)) for p in trail]
            for a, b in zip(pts, pts[1:]):
                cv2.line(img, a, b, color, 1, cv2.LINE_AA)
            if pts:
                cv2.circle(img, pts[-1], 5, color, -1, cv2.LINE_AA)
        tl.add("● сырой взгляд", (mx, my + mh + 6), 15, RAW)
        tl.add("● после фильтра", (mx + 150, my + mh + 6), 15, FILT)

        # последние события
        ey = my + mh + 34
        tl.add("События:", (x0, ey), 17, TEXT, bold=True)
        for i, (t, s) in enumerate(reversed(self.last_events)):
            tl.add(s, (x0, ey + 24 + i * 22), 16, ACCENT if i == 0 else TEXT_DIM)

        # график EAR за 6 с
        if st.ear is not None:
            self.ear_hist.append((st.t, st.ear[0], st.ear[1]))
        self.ear_hist = [e for e in self.ear_hist if st.t - e[0] <= 6.0]
        gx, gy, gw, gh = 10, 380, 620, 160
        cv2.rectangle(img, (gx, gy), (gx + gw, gy + gh), (60, 60, 68), 1)
        tl.add("EAR (раскрытие глаз), 6 с", (gx + 6, gy + 4), 15, TEXT_DIM)
        if st.ear_thr is not None:
            yt = int(gy + gh - st.ear_thr / 0.45 * gh)
            cv2.line(img, (gx, yt), (gx + gw, yt), BAD, 1)
            tl.add("порог", (gx + gw - 50, yt - 18), 14, BAD)
        if len(self.ear_hist) > 1:
            t_end = self.ear_hist[-1][0]
            for k, color in ((1, (0, 200, 255)), (2, (255, 160, 60))):
                pts = np.array([(gx + gw - (t_end - e[0]) / 6.0 * gw,
                                 gy + gh - min(e[k], 0.45) / 0.45 * gh) for e in self.ear_hist], np.int32)
                cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA)
        tl.add("правый", (gx + 6, gy + gh - 22), 14, (0, 200, 255))
        tl.add("левый", (gx + 70, gy + gh - 22), 14, (255, 160, 60))
        tl.add("P — пауза · C — коррекция дрейфа (взгляд в центр) · S — скриншот · Q — выход · F9/F10 — пауза/выход", (10, 560), 14, TEXT_DIM)
        return tl.render(img)


def fps_counter():
    times: list[float] = []

    def tick() -> float:
        now = time.perf_counter()
        times.append(now)
        while times and now - times[0] > 1.0:
            times.pop(0)
        return float(len(times))

    return tick


def is_windows() -> bool:
    return sys.platform.startswith("win")
