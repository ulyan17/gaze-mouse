"""Геометрия глаз: локальная система координат глаза и признаки положения радужки.

Для каждого глаза (обозначения из ТЗ):

* ``p_L``, ``p_R`` — углы глаза: левый и правый **в кадре** (для обоих глаз
  одинаково, поэтому оси двух глаз сонаправлены);
* ``p_U``, ``p_D`` — середины верхнего и нижнего века;
* ``p_I`` — центр радужки (точки 468 / 473 MediaPipe).

Оси: ``e_x = (p_R − p_L)/‖p_R − p_L‖``, ``e_y = (−e_x,y, e_x,x)`` (вниз по кадру).

Признаки:

* ``g_x = ((p_I − p_L)·e_x) / ‖p_R − p_L‖`` — горизонтальное положение радужки
  (≈ 0.5 в центре);
* ``g_y = ((p_I − m)·e_y) / ‖p_R − p_L‖``, где ``m`` — середина отрезка углов.
  Вертикаль нормируется на **ширину** глаза, а не на высоту: высота при
  закрывании глаза стремится к нулю, деление на неё неустойчиво;
* ``g_y,lid = ((p_I − p_U)·e_y) / max(h, 0.2·w)`` — положение между веками с
  ограниченным снизу знаменателем; при почти закрытом глазе признак помечается
  недостоверным.

Центр радужки — не центр зрачка и не зрительная ось: это видимая проекция
центра радужной оболочки. Прогноз точки на экране строится регрессией
(см. :mod:`gazemouse.gaze`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import landmarks as L
from .head_pose import HeadPose, estimate_head_pose


@dataclass
class EyeMeasurement:
    side: str                 # "right" | "left" — анатомически
    p_left: np.ndarray        # угол глаза, левый в кадре, px
    p_right: np.ndarray
    p_up: np.ndarray
    p_down: np.ndarray
    iris: np.ndarray          # центр радужки, px
    iris_radius: float        # px
    width: float              # ‖p_R − p_L‖, px
    opening: float            # вертикальное раскрытие (среднее двух вертикалей EAR), px
    ear: float
    gx: float
    gy: float
    gy_lid: float
    openness_ratio: float     # opening / width
    quality: float            # 0…1
    valid: bool
    contour: np.ndarray = field(repr=False, default=None)

    @property
    def center(self) -> np.ndarray:
        return (self.p_left + self.p_right) / 2.0


@dataclass
class FaceMeasurement:
    right: EyeMeasurement
    left: EyeMeasurement
    head: HeadPose
    frame_w: int
    frame_h: int
    iod_px: float               # расстояние между центрами глаз в кадре, px
    face_center: tuple[float, float]   # нормированные координаты 0…1
    bbox: tuple[int, int, int, int]    # x, y, w, h в px
    points_px: np.ndarray = field(repr=False, default=None)
    blendshapes: dict = field(default_factory=dict)

    @property
    def quality(self) -> float:
        return float(max(self.right.quality, self.left.quality) * 0.5 + min(self.right.quality, self.left.quality) * 0.5)

    @property
    def valid(self) -> bool:
        return self.right.valid or self.left.valid

    @property
    def scale(self) -> float:
        """Межзрачковое расстояние в кадре / ширина кадра — относительный масштаб лица."""
        return self.iod_px / max(self.frame_w, 1)


def eye_aspect_ratio(p: np.ndarray, idx) -> float:
    p1, p2, p3, p4, p5, p6 = (p[i] for i in idx)
    horiz = float(np.linalg.norm(p1 - p4))
    if horiz < 1e-6:
        return 0.0
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horiz))


def _measure_eye(p: np.ndarray, side: str) -> EyeMeasurement:
    if side == "right":
        a_idx, b_idx = L.RIGHT_EYE_OUTER, L.RIGHT_EYE_INNER
        top, bottom, iris, ear_idx, contour = L.RIGHT_EYE_TOP, L.RIGHT_EYE_BOTTOM, L.RIGHT_IRIS, L.RIGHT_EYE_EAR, L.RIGHT_EYE_CONTOUR
    else:
        a_idx, b_idx = L.LEFT_EYE_INNER, L.LEFT_EYE_OUTER
        top, bottom, iris, ear_idx, contour = L.LEFT_EYE_TOP, L.LEFT_EYE_BOTTOM, L.LEFT_IRIS, L.LEFT_EYE_EAR, L.LEFT_EYE_CONTOUR
    pa, pb = p[a_idx], p[b_idx]
    # «левый в кадре» угол определяем по фактическим координатам (устойчиво к сильному повороту)
    p_l, p_r = (pa, pb) if pa[0] <= pb[0] else (pb, pa)
    width = float(np.linalg.norm(p_r - p_l))
    w_safe = max(width, 1e-6)
    ex = (p_r - p_l) / w_safe
    ey = np.array([-ex[1], ex[0]])
    p_i = p[iris[0]]
    ring = p[list(iris[1:])]
    r = float(np.mean(np.linalg.norm(ring - p_i, axis=1)))
    p_u, p_d = p[top], p[bottom]
    v1 = float(np.linalg.norm(p[ear_idx[1]] - p[ear_idx[5]]))
    v2 = float(np.linalg.norm(p[ear_idx[2]] - p[ear_idx[4]]))
    opening = (v1 + v2) / 2.0
    ear = eye_aspect_ratio(p, ear_idx)
    mid = (p_l + p_r) / 2.0
    gx = float((p_i - p_l) @ ex) / w_safe
    gy = float((p_i - mid) @ ey) / w_safe
    gy_lid = float((p_i - p_u) @ ey) / max(opening, 0.2 * w_safe)
    ratio = opening / w_safe

    # показатели качества (мягкие, 0…1)
    q_size = float(np.clip((width - 8.0) / 12.0, 0.0, 1.0))           # глаз шире 20 px — полностью достоверно
    q_inside = float(np.clip(1.0 - max(0.0, abs(gx - 0.5) - 0.35) / 0.1, 0.0, 1.0)) * \
        float(np.clip(1.0 - max(0.0, abs(gy) - 0.25) / 0.1, 0.0, 1.0))
    rr = r / w_safe
    q_radius = 1.0 if 0.08 <= rr <= 0.45 else 0.3
    q_open = float(np.clip((ratio - 0.06) / 0.08, 0.0, 1.0))
    quality = q_size * q_inside * q_radius * q_open
    finite = bool(np.all(np.isfinite([gx, gy, gy_lid, ear, r, width])))
    valid = finite and width > 4.0 and quality > 0.25
    return EyeMeasurement(side, p_l, p_r, p_u, p_d, p_i, r, width, opening, ear, gx, gy, gy_lid, ratio,
                          float(quality if finite else 0.0), valid, p[list(contour)])


def measure_face(points_norm: np.ndarray, frame_w: int, frame_h: int, blendshapes: dict | None = None,
                 matrix: np.ndarray | None = None, head_method: str = "geometric") -> FaceMeasurement | None:
    """478 нормированных точек MediaPipe → измерения глаз и позы головы.

    Возвращает ``None``, если точек меньше 478 или среди нужных есть NaN/Inf.
    """
    if points_norm is None:
        return None
    pts = np.asarray(points_norm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < L.N_LANDMARKS or pts.shape[1] < 2:
        return None
    if not np.all(np.isfinite(pts[L.REQUIRED, :2])):
        return None
    p = pts[:, :2] * np.array([frame_w, frame_h], dtype=np.float64)
    right = _measure_eye(p, "right")
    left = _measure_eye(p, "left")
    head = estimate_head_pose(pts, frame_w, frame_h, matrix=matrix, method=head_method)
    iod = float(np.linalg.norm(right.center - left.center))
    xy = p[np.isfinite(p).all(axis=1)]
    x0, y0 = np.min(xy, axis=0)
    x1, y1 = np.max(xy, axis=0)
    c = ((x0 + x1) / 2.0 / frame_w, (y0 + y1) / 2.0 / frame_h)
    return FaceMeasurement(right, left, head, int(frame_w), int(frame_h), iod, (float(c[0]), float(c[1])),
                           (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), p, dict(blendshapes or {}))
