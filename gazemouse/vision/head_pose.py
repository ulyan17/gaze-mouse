"""Оценка положения и ориентации головы.

Три метода (сравниваются в ``tools/run_experiments.py``):

1. ``geometric`` (по умолчанию) — оси головы строятся непосредственно по
   трёхмерным ориентирам MediaPipe: ось X — от внешнего угла одного глаза к
   внешнему углу другого, вспомогательная ось «вниз» — от лба (10) к
   подбородку (152), ось Z — их векторное произведение. Не требует
   параметров камеры.
2. ``solvepnp`` — ``cv2.solvePnP`` по 6 точкам обобщённой модели лица.
   Матрица камеры приближённая (фокус ≈ ширина кадра), поэтому найденный
   вектор переноса **не является физическим расстоянием**.
3. ``matrix`` — матрица преобразования лица MediaPipe (если детектор её
   вернул); при расхождении с геометрическим методом более 20° используется
   геометрический.

Система координат: X — вправо по кадру, Y — вниз, Z — от камеры.
Углы в градусах: ``yaw > 0`` — нос смещается вправо по кадру (пользователь
поворачивает голову влево); ``pitch > 0`` — наклон головы вниз; ``roll > 0`` —
правый по кадру конец линии глаз ниже левого.

Перенос ``tx, ty`` — положение середины между глазами относительно центра
кадра в долях кадра; ``scale`` — межглазное расстояние / ширина кадра
(относительный масштаб, растёт при приближении к камере).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import landmarks as L


@dataclass
class HeadPose:
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    tx: float = 0.0
    ty: float = 0.0
    scale: float = 0.0
    method: str = "geometric"
    valid: bool = False

    def as_array(self) -> np.ndarray:
        return np.array([self.yaw, self.pitch, self.roll, self.tx, self.ty, self.scale], dtype=np.float64)

    def describe_ru(self) -> str:
        def side(v, pos, neg):
            return f"{abs(v):.0f}° {pos if v > 0 else neg}" if abs(v) >= 1 else "0°"
        return (f"поворот {side(self.yaw, 'влево', 'вправо')}, наклон {side(self.pitch, 'вниз', 'вверх')}, "
                f"боковой наклон {abs(self.roll):.0f}°")


# Обобщённая модель лица (мм; X вправо по кадру, Y вниз, Z от камеры).
# Пропорции — усреднённые антропометрические, не индивидуальные.
GENERIC_MODEL_MM = {
    L.NOSE_TIP: (0.0, 0.0, 0.0),
    L.CHIN: (0.0, 82.5, 16.0),
    L.RIGHT_EYE_OUTER: (-56.0, -42.5, 34.0),
    L.LEFT_EYE_OUTER: (56.0, -42.5, 34.0),
    L.MOUTH_RIGHT: (-37.5, 37.5, 31.0),
    L.MOUTH_LEFT: (37.5, 37.5, 31.0),
}


def _norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def angles_from_axes(x_axis: np.ndarray, z_axis: np.ndarray) -> tuple[float, float, float]:
    yaw = math.degrees(math.atan2(-z_axis[0], z_axis[2]))
    pitch = math.degrees(math.atan2(-z_axis[1], math.hypot(z_axis[0], z_axis[2])))
    roll = math.degrees(math.atan2(x_axis[1], x_axis[0]))
    return yaw, pitch, roll


def _geometric(P: np.ndarray) -> tuple[float, float, float]:
    x_axis = _norm(P[L.LEFT_EYE_OUTER] - P[L.RIGHT_EYE_OUTER])
    down = _norm(P[L.CHIN] - P[L.FOREHEAD])
    z_axis = _norm(np.cross(x_axis, down))
    return angles_from_axes(x_axis, z_axis)




def _solvepnp(P2: np.ndarray, w: int, h: int) -> tuple[float, float, float] | None:
    import cv2

    ids = list(GENERIC_MODEL_MM)
    obj = np.array([GENERIC_MODEL_MM[i] for i in ids], dtype=np.float64)
    img = np.array([P2[i] for i in ids], dtype=np.float64)
    K = np.array([[w, 0, w / 2.0], [0, w, h / 2.0], [0, 0, 1]], dtype=np.float64)
    flag = getattr(cv2, "SOLVEPNP_SQPNP", cv2.SOLVEPNP_ITERATIVE)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=flag)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return angles_from_axes(R[:, 0], R[:, 2])


def _from_matrix(M: np.ndarray) -> tuple[float, float, float]:
    # MediaPipe: канонические координаты с осью Y вверх и Z к наблюдателю → переводим в наши
    C = np.diag([1.0, -1.0, -1.0])
    R = C @ M[:3, :3] @ C
    return angles_from_axes(_norm(R[:, 0]), _norm(R[:, 2]))


def estimate_head_pose(points_norm: np.ndarray, frame_w: int, frame_h: int, matrix: np.ndarray | None = None,
                       method: str = "geometric") -> HeadPose:
    pts = np.asarray(points_norm, dtype=np.float64)
    P3 = np.zeros((pts.shape[0], 3))
    P3[:, 0] = pts[:, 0] * frame_w
    P3[:, 1] = pts[:, 1] * frame_h
    if pts.shape[1] >= 3:
        P3[:, 2] = pts[:, 2] * frame_w
    P2 = P3[:, :2]
    r_c = (P2[L.RIGHT_EYE_OUTER] + P2[L.RIGHT_EYE_INNER]) / 2.0
    l_c = (P2[L.LEFT_EYE_OUTER] + P2[L.LEFT_EYE_INNER]) / 2.0
    mid = (r_c + l_c) / 2.0
    tx, ty = mid[0] / frame_w - 0.5, mid[1] / frame_h - 0.5
    scale = float(np.linalg.norm(l_c - r_c)) / max(frame_w, 1)

    geo = _geometric(P3)
    angles, used = geo, "geometric"
    try:
        if method == "solvepnp":
            r = _solvepnp(P2, frame_w, frame_h)
            if r is not None:
                angles, used = r, "solvepnp"
        elif method == "matrix" and matrix is not None:
            r = _from_matrix(matrix)
            if max(abs(a - b) for a, b in zip(r, geo)) < 20.0:
                angles, used = r, "matrix"
    except Exception:  # noqa: BLE001 — остаётся геометрическая оценка
        pass
    yaw, pitch, roll = angles
    valid = all(math.isfinite(v) for v in (yaw, pitch, roll, tx, ty, scale)) and max(abs(yaw), abs(pitch)) < 75
    return HeadPose(float(yaw), float(pitch), float(roll), float(tx), float(ty), float(scale), used, bool(valid))
