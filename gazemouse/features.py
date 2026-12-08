"""Извлечение признаков взгляда из 478 точек MediaPipe Face Mesh.

Признаки:
* положение центра радужки относительно углов глаза (по осям глаза,
  нормировано на ширину глаза) — основной сигнал направления взгляда;
* раскрытие век (верхнее веко опускается при взгляде вниз — помогает
  оценивать вертикаль, где смещение радужки мало);
* поворот головы (рыскание/тангаж) и положение лица в кадре — компенсируют
  движения головы;
* EAR (Eye Aspect Ratio) каждого глаза — для детекции морганий.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import landmarks as L


@dataclass
class EyeFeatures:
    gx: float          # горизонтальное смещение радужки (−0.5…0.5 примерно)
    gy: float          # вертикальное смещение радужки
    lid: float         # раскрытие век / ширина глаза
    ear: float         # Eye Aspect Ratio
    iris_px: tuple     # центр радужки в пикселях кадра
    iris_r_px: float   # радиус радужки в пикселях


@dataclass
class FaceFeatures:
    right: EyeFeatures
    left: EyeFeatures
    yaw: float         # поворот головы влево/вправо (безразмерный)
    pitch: float       # наклон головы вверх/вниз (безразмерный)
    face_x: float      # центр лица в кадре, 0..1
    face_y: float
    face_scale: float  # ширина лица / ширина кадра (≈ обратна расстоянию)
    nose_x: float
    nose_y: float
    blink_scores: dict = field(default_factory=dict)  # блендшейпы MediaPipe (если есть)

    # ------------------------------------------------------------------
    @property
    def gaze_xy(self) -> tuple[float, float]:
        """Среднее смещение радужек двух глаз."""
        return ((self.right.gx + self.left.gx) / 2.0, (self.right.gy + self.left.gy) / 2.0)

    def vector(self, mode: str = "gaze") -> np.ndarray:
        """Вектор признаков для регрессии «признаки → экран»."""
        gx, gy = self.gaze_xy
        lid = (self.right.lid + self.left.lid) / 2.0
        if mode == "head":
            return np.array([self.yaw, self.pitch, self.nose_x, self.nose_y], dtype=np.float64)
        if mode == "hybrid":
            return np.array([gx, gy, lid, self.yaw * 1.5, self.pitch * 1.5, self.face_x, self.face_y], dtype=np.float64)
        return np.array([gx, gy, lid, self.yaw, self.pitch, self.face_x, self.face_y], dtype=np.float64)


def _ear(p: np.ndarray, idx: tuple) -> float:
    p1, p2, p3, p4, p5, p6 = (p[i] for i in idx)
    horiz = np.linalg.norm(p1 - p4)
    if horiz < 1e-6:
        return 0.0
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * horiz))


def _eye(p: np.ndarray, corner_a: int, corner_b: int, top: int, bottom: int,
         iris: tuple, ear_idx: tuple) -> EyeFeatures:
    """corner_a — левый в кадре угол, corner_b — правый в кадре угол."""
    a, b = p[corner_a], p[corner_b]
    width = float(np.linalg.norm(b - a))
    width = max(width, 1e-6)
    u = (b - a) / width                     # ось глаза (вправо по кадру)
    v = np.array([-u[1], u[0]])             # перпендикуляр (вниз по кадру)
    mid = (a + b) / 2.0
    c = p[iris[0]]
    d = c - mid
    gx = float(d @ u) / width
    gy = float(d @ v) / width
    lid = float(np.linalg.norm(p[top] - p[bottom])) / width
    ring = p[list(iris[1:])]
    r = float(np.mean(np.linalg.norm(ring - c, axis=1)))
    return EyeFeatures(gx=gx, gy=gy, lid=lid, ear=_ear(p, ear_idx),
                       iris_px=(float(c[0]), float(c[1])), iris_r_px=r)


def extract(points_norm: np.ndarray, frame_w: int, frame_h: int,
            blink_scores: dict | None = None) -> FaceFeatures | None:
    """points_norm — массив (N, 2|3) нормированных координат MediaPipe."""
    if points_norm is None or len(points_norm) < 478:
        return None
    p = np.asarray(points_norm, dtype=np.float64)[:, :2] * np.array([frame_w, frame_h], dtype=np.float64)

    right = _eye(p, L.RIGHT_EYE_OUTER, L.RIGHT_EYE_INNER, L.RIGHT_EYE_TOP, L.RIGHT_EYE_BOTTOM,
                 L.RIGHT_IRIS, L.RIGHT_EYE_EAR)
    left = _eye(p, L.LEFT_EYE_INNER, L.LEFT_EYE_OUTER, L.LEFT_EYE_TOP, L.LEFT_EYE_BOTTOM,
                L.LEFT_IRIS, L.LEFT_EYE_EAR)

    fl, fr = p[L.FACE_LEFT_EDGE], p[L.FACE_RIGHT_EDGE]
    top, chin, nose = p[L.FOREHEAD], p[L.CHIN], p[L.NOSE_TIP]
    face_w = max(float(np.linalg.norm(fr - fl)), 1e-6)
    face_h = max(float(np.linalg.norm(chin - top)), 1e-6)
    # рыскание: насколько нос смещён от середины между краями лица
    yaw = float((nose[0] - (fl[0] + fr[0]) / 2.0) / face_w)
    # тангаж: положение носа между лбом и подбородком (0.5 ≈ прямо)
    pitch = float((nose[1] - top[1]) / face_h - 0.5)
    center = (fl + fr) / 2.0

    return FaceFeatures(
        right=right, left=left, yaw=yaw, pitch=pitch,
        face_x=float(center[0] / frame_w), face_y=float(center[1] / frame_h),
        face_scale=float(face_w / frame_w),
        nose_x=float(nose[0] / frame_w), nose_y=float(nose[1] / frame_h),
        blink_scores=dict(blink_scores or {}),
    )
