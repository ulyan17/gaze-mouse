"""Геометрический симулятор «виртуального пользователя» для проверки без веб-камеры.

Модель строит трёхмерную голову с двумя глазными яблоками, поворачивает глаза
на точку экрана, применяет поворот и смещение головы, проецирует точки
центральной проекцией камеры и выдаёт массив из 478 ориентиров в формате
MediaPipe (нормированные x, y, относительная глубина z).

Что моделируется:

* глазное яблоко (радиус 12 мм), центр радужки на оптической оси на 10.5 мм
  от центра вращения, угол каппа между оптической и зрительной осями
  (индивидуален для «испытуемого»);
* веки, следующие за вертикальным положением взгляда, и их закрывание при
  моргании (форма профиля закрытия/открытия);
* перевод взгляда: латентность 180–250 мс и саккада ≈ 50 мс;
* фиксационный тремор и дрейф, медленные покачивания головы;
* шум ориентиров в пикселях (раздельно для радужки, век и лица);
* потеря лица, второе лицо в кадре.

ВАЖНО: симулятор — инструмент проверки программы и сравнения алгоритмов
в контролируемых условиях. Полученные на нём числа **не являются**
результатами испытаний с людьми и не подтверждают точность на реальной камере.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .vision import landmarks as L
from .vision.camera import Frame, FrameSource
from .vision.detector import Detection


# ----------------------------------------------------------------------
@dataclass
class ScreenGeometry:
    width_px: int = 1920
    height_px: int = 1080
    width_mm: float = 344.0          # 15.6″ 16:9
    height_mm: float = 193.5
    camera_above_mm: float = 10.0    # камера над верхним краем экрана

    def to_world(self, px: float, py: float) -> np.ndarray:
        """Пиксель экрана → точка в системе координат камеры (мм).

        Камера в начале координат, плоскость экрана Z = 0; X — вправо по кадру
        камеры (это **левая** сторона экрана с точки зрения пользователя), Y — вниз.
        """
        sx = self.width_mm / self.width_px
        sy = self.height_mm / self.height_px
        return np.array([self.width_mm / 2.0 - px * sx, self.camera_above_mm + py * sy, 0.0])


@dataclass
class CameraModel:
    width: int = 1280
    height: int = 720
    hfov_deg: float = 66.0

    @property
    def f(self) -> float:
        return self.width / (2.0 * math.tan(math.radians(self.hfov_deg) / 2.0))

    def project(self, P: np.ndarray) -> np.ndarray:
        Z = np.maximum(P[:, 2], 1.0)
        u = self.f * P[:, 0] / Z + self.width / 2.0
        v = self.f * P[:, 1] / Z + self.height / 2.0
        return np.stack([u, v], axis=1)


@dataclass
class VirtualSubject:
    """Индивидуальные параметры «испытуемого»."""
    kappa_deg: tuple[float, float] = (5.0, 1.5)   # горизонтальная (к носу) и вертикальная составляющие
    eye_half_width_mm: float = 14.0
    upper_lid_mm: float = -5.2                    # высота верхнего века над линией углов (вверх — минус)
    lower_lid_mm: float = 4.6
    iris_radius_mm: float = 5.9
    ipd_mm: float = 62.0
    lid_follow: float = 0.55                      # насколько веко следует за взглядом по вертикали

    @classmethod
    def random(cls, rng: np.random.Generator) -> "VirtualSubject":
        return cls(
            kappa_deg=(float(rng.normal(5.0, 1.5)), float(rng.normal(1.5, 1.0))),
            eye_half_width_mm=float(rng.normal(14.0, 0.8)),
            upper_lid_mm=float(rng.normal(-5.2, 0.8)),
            lower_lid_mm=float(rng.normal(4.6, 0.5)),
            iris_radius_mm=float(rng.normal(5.9, 0.25)),
            ipd_mm=float(rng.normal(62.0, 3.0)),
            lid_follow=float(rng.uniform(0.35, 0.7)),
        )


@dataclass
class HeadState:
    yaw: float = 0.0      # градусы, та же система знаков, что и в vision.head_pose
    pitch: float = 0.0
    roll: float = 0.0
    x: float = 0.0        # мм, положение середины между глазами в системе камеры
    y: float = 70.0
    z: float = 600.0


def rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    a, b, c = math.radians(-yaw), math.radians(pitch), math.radians(roll)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def _rot_small(v: np.ndarray, ax_deg: float, ay_deg: float) -> np.ndarray:
    """Повернуть вектор на малые углы вокруг Y (ax) и X (ay)."""
    a, b = math.radians(ax_deg), math.radians(ay_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return Rx @ Ry @ v


# точки лица в системе координат головы (мм), начало — середина между центрами глазных яблок
FACE_POINTS_MM = {
    L.NOSE_TIP: (0.0, 42.0, -32.0),
    L.FOREHEAD: (0.0, -62.0, -18.0),
    L.CHIN: (0.0, 112.0, -12.0),
    L.FACE_LEFT_EDGE: (-72.0, 18.0, 32.0),
    L.FACE_RIGHT_EDGE: (72.0, 18.0, 32.0),
    L.MOUTH_RIGHT: (-24.0, 72.0, -18.0),
    L.MOUTH_LEFT: (24.0, 72.0, -18.0),
}


def _filler_points(n: int = 478, seed: int = 1234) -> np.ndarray:
    """Прочие точки сетки — на эллипсоиде лица (нужны только для рамки лица)."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(-1.2, 1.2, n)
    ph = rng.uniform(-1.1, 1.3, n)
    return np.stack([72 * np.sin(th) * np.cos(ph * 0.5), 25 + 88 * np.sin(ph), 30 - 45 * np.cos(th) * np.cos(ph)], axis=1)


_FILLER = _filler_points()


@dataclass
class SimState:
    t: float
    faces: list[np.ndarray]                    # нормированные ориентиры (478, 3) для каждого лица
    true_gaze_px: tuple[float, float] | None   # точка экрана, на которую смотрит «пользователь»
    target_px: tuple[float, float] | None
    openness: tuple[float, float]              # правый, левый (0 — закрыт)
    head: HeadState
    face_visible: bool


class GazeBehaviour:
    """Перевод взгляда к цели: латентность + саккада с профилем минимального рывка."""

    def __init__(self, rng: np.random.Generator, start=(960.0, 540.0)) -> None:
        self.rng = rng
        self.pos = np.array(start, float)
        self._from = self.pos.copy()
        self._to = self.pos.copy()
        self._t_start = -1.0
        self._dur = 0.05
        self._target = None

    def update(self, target, t: float) -> np.ndarray:
        dt = 0.0 if getattr(self, "_t_prev", None) is None else max(0.0, t - self._t_prev)
        self._t_prev = t
        if target is not None:
            tgt = np.asarray(target, float)
            if self._target is None or np.hypot(*(tgt - self._target)) > 1.0:
                self._target = tgt
                amp = float(np.hypot(*(tgt - self.pos)))
                if amp < 90 and self._t_start < 0:
                    # плавное прослеживание медленно движущейся цели (без латентности саккады)
                    step = min(amp, 900.0 * max(dt, 1 / 60))
                    if amp > 1e-6:
                        self.pos = self.pos + (tgt - self.pos) / amp * step
                    return self.pos
                self._from, self._to = self.pos.copy(), tgt
                if self._t_start < 0 or self._t_start <= t:
                    self._t_start = t + self.rng.uniform(0.18, 0.25)   # латентность новой саккады
                self._dur = 0.025 + 0.00003 * amp  # ~50 мс для 800 px
        if self._t_start >= 0 and t >= self._t_start:
            s = min(1.0, (t - self._t_start) / self._dur)
            s = s ** 3 * (10 - 15 * s + 6 * s * s)
            self.pos = self._from + (self._to - self._from) * s
            if s >= 1.0:
                self._t_start = -1.0
        return self.pos


@dataclass
class Gesture:
    t_start: float
    duration: float
    eyes: str  # "both" | "left" | "right"


class SimulatedUser:
    def __init__(self, screen: ScreenGeometry | None = None, camera: CameraModel | None = None,
                 subject: VirtualSubject | None = None, seed: int = 0, noise: float = 1.0,
                 natural_blinks_per_min: float = 15.0, head_sway: float = 1.0) -> None:
        self.screen = screen or ScreenGeometry()
        self.camera = camera or CameraModel()
        self.rng = np.random.default_rng(seed)
        self.subject = subject or VirtualSubject()
        self.noise = noise
        self.blink_rate = natural_blinks_per_min
        self.head_sway = head_sway
        self.target_fn: Callable[[float], tuple | None] = lambda t: (self.screen.width_px / 2, self.screen.height_px / 2)
        self.head_fn: Callable[[float], HeadState] = lambda t: HeadState()
        self.gestures: list[Gesture] = []
        self.lost: list[tuple[float, float]] = []
        self.extra_face: list[tuple[float, float]] = []
        self.behaviour = GazeBehaviour(self.rng, (self.screen.width_px / 2, self.screen.height_px / 2))
        self._next_blink = self.rng.exponential(60.0 / max(self.blink_rate, 1e-6)) if self.blink_rate > 0 else 1e18
        self._blink: tuple[float, float] | None = None
        self._sway = np.zeros(5)
        self._drift = np.zeros(2)
        self._last_t: float | None = None
        self.natural_blinks: list[tuple[float, float]] = []

    # --- сценарий ---------------------------------------------------------
    def gesture(self, t_start: float, duration: float, eyes: str = "both") -> None:
        self.gestures.append(Gesture(t_start, duration, eyes))

    def lose_face(self, t0: float, t1: float) -> None:
        self.lost.append((t0, t1))

    def add_second_face(self, t0: float, t1: float) -> None:
        self.extra_face.append((t0, t1))

    # --- модель -------------------------------------------------------------
    @staticmethod
    def _closure_profile(t: float, t0: float, dur: float) -> float:
        """Раскрытие глаза 0…1 во время эпизода закрытия длительностью ``dur``."""
        if not (t0 <= t < t0 + dur + 0.12):
            return 1.0
        close_t, open_t = min(0.07, dur * 0.4), 0.12
        if t < t0 + close_t:
            return 1.0 - (t - t0) / close_t
        if t < t0 + dur:
            return 0.0
        return min(1.0, (t - t0 - dur) / open_t)

    def openness(self, t: float) -> tuple[float, float]:
        r = l = 1.0
        if self.blink_rate > 0:
            if self._blink is None and t >= self._next_blink:
                dur = float(np.clip(self.rng.lognormal(math.log(0.15), 0.3), 0.07, 0.32))
                self._blink = (t, dur)
                self.natural_blinks.append((t, dur))
            if self._blink is not None:
                o = self._closure_profile(t, *self._blink)
                r = l = o
                if t > self._blink[0] + self._blink[1] + 0.12:
                    self._blink = None
                    self._next_blink = t + max(0.6, self.rng.exponential(60.0 / self.blink_rate))
        for g in self.gestures:
            o = self._closure_profile(t, g.t_start, g.duration)
            if g.eyes in ("both", "right"):
                r = min(r, o)
            if g.eyes in ("both", "left"):
                l = min(l, o)
        return r, l

    def _eye_points(self, side: str, E: np.ndarray, d: np.ndarray, openness: float, dy_mm: float,
                    pts: dict) -> None:
        s = self.subject
        hw = s.eye_half_width_mm
        sign = -1.0 if side == "right" else 1.0      # правый глаз пользователя — слева в кадре
        outer = E + np.array([sign * (hw + 0.5), -1.0, -6.5])
        inner = E + np.array([-sign * (hw - 0.5), 0.5, -7.5])
        up_open = s.upper_lid_mm + s.lid_follow * dy_mm
        low = s.lower_lid_mm + 0.25 * dy_mm
        up = low + openness * (up_open - low)
        if side == "right":
            contour = L.RIGHT_EYE_CONTOUR
            first, last = outer, inner
        else:
            contour = L.LEFT_EYE_CONTOUR
            first, last = inner, outer
        pts[contour[0]] = first
        pts[contour[8]] = last
        for k in range(1, 8):
            tt = k / 8.0
            base = first + (last - first) * tt
            bulge = math.sin(math.pi * tt)
            pts[contour[k]] = base + np.array([0.0, up * bulge, -4.5 * bulge])            # верхнее веко
            pts[contour[8 + k]] = (last + (first - last) * tt) + np.array([0.0, low * bulge, -3.5 * bulge])
        iris_idx = L.RIGHT_IRIS if side == "right" else L.LEFT_IRIS
        c = E + 10.5 * d
        if openness < 0.5:  # закрытое веко: оценка радужки смещается вниз (как у MediaPipe)
            c = c + np.array([0.0, (0.5 - openness) * 4.0, 0.0])
        a = np.cross(d, np.array([0.0, 1.0, 0.0]))
        a /= max(np.linalg.norm(a), 1e-9)
        b = np.cross(d, a)
        r = s.iris_radius_mm
        pts[iris_idx[0]] = c
        for idx, off in zip(iris_idx[1:], (a, -b, -a, b)):
            pts[idx] = c + r * off

    def _face(self, head: HeadState, gaze_px, op: tuple[float, float], rng_noise: float) -> np.ndarray:
        R = rotation(head.yaw, head.pitch, head.roll)
        H = np.array([head.x, head.y, head.z])
        s = self.subject
        S = self.screen.to_world(*gaze_px)
        pts: dict[int, np.ndarray] = {}
        for side, ex, o in (("right", -s.ipd_mm / 2, op[0]), ("left", s.ipd_mm / 2, op[1])):
            E = np.array([ex, 0.0, 0.0])
            Ew = H + R @ E
            v = (S - Ew) / np.linalg.norm(S - Ew)
            vh = R.T @ v
            kx = s.kappa_deg[0] * (1.0 if side == "right" else -1.0)
            dh = _rot_small(vh, kx, s.kappa_deg[1])
            dh /= np.linalg.norm(dh)
            dy_mm = float(dh[1] * 12.0)
            self._eye_points(side, E, dh, o, dy_mm, pts)
        for i, q in FACE_POINTS_MM.items():
            pts[i] = np.array(q)
        P = _FILLER.copy()
        for i, q in pts.items():
            P[i] = q
        Pw = (R @ P.T).T + H
        uv = self.camera.project(Pw)
        # шум ориентиров, px
        sig = np.full(len(uv), 0.5)
        for idx in L.RIGHT_IRIS + L.LEFT_IRIS:
            sig[idx] = 0.45
        for idx in L.RIGHT_EYE_CONTOUR + L.LEFT_EYE_CONTOUR:
            sig[idx] = 0.35
        if min(op) < 0.5:
            for idx in L.RIGHT_IRIS + L.LEFT_IRIS:
                sig[idx] = 1.5
        uv = uv + self.rng.normal(0.0, 1.0, uv.shape) * sig[:, None] * rng_noise
        w, h = self.camera.width, self.camera.height
        z = (Pw[:, 2] - head.z) * self.camera.f / (head.z * w)
        return np.stack([uv[:, 0] / w, uv[:, 1] / h, z], axis=1)

    def state(self, t: float) -> SimState:
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        target = self.target_fn(t)
        g = self.behaviour.update(target, t)
        # фиксационный дрейф (≈0.1–0.2°) и покачивание головы
        self._drift += self.rng.normal(0, 1.0, 2) * math.sqrt(max(dt, 1e-3)) * 6.0 - self._drift * min(1.0, dt * 2.0)
        gaze = (float(g[0] + self._drift[0]), float(g[1] + self._drift[1]))
        base = self.head_fn(t)
        sway_sigma = np.array([0.4, 0.3, 0.2, 1.0, 0.8]) * self.head_sway
        self._sway += self.rng.normal(0, 1.0, 5) * sway_sigma * math.sqrt(max(dt, 1e-3)) - self._sway * min(1.0, dt * 0.5)
        head = HeadState(base.yaw + self._sway[0], base.pitch + self._sway[1], base.roll + self._sway[2],
                         base.x + self._sway[3], base.y + self._sway[4], base.z)
        op = self.openness(t)
        visible = not any(a <= t < b for a, b in self.lost)
        faces = []
        if visible:
            faces.append(self._face(head, gaze, op, self.noise))
        if any(a <= t < b for a, b in self.extra_face):
            other = HeadState(yaw=10, x=head.x + 180, y=head.y + 10, z=head.z + 150)
            faces.append(self._face(other, (960, 540), (1.0, 1.0), self.noise))
        return SimState(t, faces, gaze if visible else None, tuple(target) if target is not None else None,
                        op, head, visible)


# ----------------------------------------------------------------------
def render_face(state: SimState, w: int, h: int) -> np.ndarray:
    """Схематичное изображение «кадра камеры» по ориентирам (для интерфейса и проверки качества)."""
    import cv2

    img = np.full((h, w, 3), (92, 98, 104), np.uint8)
    for k, pts in enumerate(state.faces):
        p = pts[:, :2] * np.array([w, h])
        hull = cv2.convexHull(p.astype(np.int32))
        cv2.fillConvexPoly(img, hull, (150, 170, 196) if k == 0 else (130, 150, 170), cv2.LINE_AA)
        for contour, iris in ((L.RIGHT_EYE_CONTOUR, L.RIGHT_IRIS), (L.LEFT_EYE_CONTOUR, L.LEFT_IRIS)):
            poly = p[list(contour)].astype(np.int32)
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA)
            eye = np.zeros_like(img)
            cv2.fillPoly(eye, [poly], (235, 235, 235), cv2.LINE_AA)
            c = p[iris[0]]
            r = float(np.mean(np.linalg.norm(p[list(iris[1:])] - c, axis=1)))
            cv2.circle(eye, (int(c[0]), int(c[1])), max(1, int(r)), (70, 95, 120), -1, cv2.LINE_AA)
            cv2.circle(eye, (int(c[0]), int(c[1])), max(1, int(r * 0.45)), (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(eye, (int(c[0] + r * 0.3), int(c[1] - r * 0.3)), max(1, int(r * 0.15)), (250, 250, 250), -1)
            img[mask > 0] = eye[mask > 0]
            cv2.polylines(img, [poly], True, (60, 70, 90), 1, cv2.LINE_AA)
        for a, b in ((L.MOUTH_RIGHT, L.MOUTH_LEFT),):
            cv2.line(img, tuple(p[a].astype(int)), tuple(p[b].astype(int)), (90, 90, 150), 2, cv2.LINE_AA)
        cv2.circle(img, tuple(p[L.NOSE_TIP].astype(int)), 3, (120, 130, 160), -1, cv2.LINE_AA)
    return img


class SyntheticSource(FrameSource):
    """Источник кадров на основе :class:`SimulatedUser` в реальном времени."""

    name = "synthetic"

    def __init__(self, user: SimulatedUser, fps: float = 30.0, render: bool = True) -> None:
        super().__init__()
        self.user, self.render = user, render
        self.nominal_fps = fps
        self._period = 1.0 / fps
        self._t0 = 0.0
        self._next = 0.0

    def _open(self) -> bool:
        self._t0 = time.perf_counter()
        self._next = self._t0
        self.info.update({"backend": "synthetic", "width": self.user.camera.width,
                          "height": self.user.camera.height, "reported_fps": self.nominal_fps})
        return True

    def _grab(self):
        wait = self._next - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        self._next = max(self._next + self._period, time.perf_counter() - self._period)
        t = time.perf_counter()
        st = self.user.state(t - self._t0)
        img = render_face(st, self.user.camera.width // 2, self.user.camera.height // 2) if self.render else None
        if img is not None:
            import cv2
            img = cv2.resize(img, (self.user.camera.width, self.user.camera.height), interpolation=cv2.INTER_LINEAR)
        return True, img, {"sim": st}

    def _publish(self, image, meta=None, t=None):  # размер кадра известен, даже если картинки нет
        self.info["width"], self.info["height"] = self.user.camera.width, self.user.camera.height
        super()._publish(image, meta, t)


def offline_frames(user: SimulatedUser, duration_s: float, fps: float = 30.0, t0: float = 0.0,
                   jitter_ms: float = 0.0, render: bool = False, drop_prob: float = 0.0):
    """Генератор кадров в «виртуальном времени» (без ожидания) — для тестов и экспериментов."""
    n = int(round(duration_s * fps))
    rng = np.random.default_rng(12345)
    t = t0
    seq = 0
    for _ in range(n):
        t += 1.0 / fps + (rng.normal(0, jitter_ms / 1000.0) if jitter_ms else 0.0)
        if drop_prob and rng.random() < drop_prob:
            user.state(t)  # время идёт, кадр потерян
            continue
        st = user.state(t)
        seq += 1
        img = render_face(st, user.camera.width, user.camera.height) if render else None
        yield Frame(img, t, seq, user.camera.width, user.camera.height, {"sim": st, "virtual": True})


class SimulatedDetector:
    """Детектор, возвращающий ориентиры симулятора (вместо MediaPipe)."""

    name = "simulated"

    def detect(self, frame: Frame) -> Detection:
        st: SimState | None = frame.meta.get("sim")
        det = Detection(timings_ms={"convert": 0.0, "mediapipe": 0.0})
        if st is None:
            return det
        for f in st.faces:
            det.faces.append(f)
            det.blendshapes.append({})
            det.matrices.append(None)
        return det

    def close(self) -> None:
        pass
