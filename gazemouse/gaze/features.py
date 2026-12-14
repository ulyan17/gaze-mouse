"""Векторы признаков для модели «признаки → экран».

Три набора признаков соответствуют вариантам сравнения из ТЗ (раздел 10):

* **A** — без компенсации головы: абсолютные координаты центров радужек в
  кадре (нормированные на размер кадра). Базовый вариант, чувствительный к
  любому смещению головы;
* **B** — геометрическая нормализация: положение радужки в локальной системе
  координат глаза (``g_x``, ``g_y``) и относительное раскрытие век;
* **C** — B + признаки положения головы относительно калибровочной позиции
  (``Δyaw, Δpitch, Δroll, Δtx, Δty, Δln(scale)``).

Значения двух глаз усредняются с весами, равными показателю качества
измерения глаза; если один глаз недостоверен, используется другой.

Признаки нормируются на **фиксированные характерные масштабы**, а не на
дисперсию выборки: во время калибровки голова почти неподвижна, и
стандартизация по выборке раздула бы шум признаков позы.
"""
from __future__ import annotations

import numpy as np

FEATURE_NAMES = {
    "A": ["iris_x", "iris_y"],
    "B": ["gx", "gy", "open"],
    "C": ["gx", "gy", "open", "d_yaw", "d_pitch", "d_roll", "d_tx", "d_ty", "d_lnscale"],
}
SCALES = {
    "A": np.array([0.006, 0.006]),
    "B": np.array([0.05, 0.03, 0.04]),
    "C": np.array([0.05, 0.03, 0.04, 8.0, 8.0, 8.0, 0.05, 0.05, 0.08]),
}
# число «глазных» признаков в начале вектора (для полиномиальных членов)
EYE_DIMS = {"A": 2, "B": 2, "C": 2}


def _weighted(a: float, b: float, wa: float, wb: float) -> float:
    s = wa + wb
    if s <= 1e-9:
        return (a + b) / 2.0
    return (a * wa + b * wb) / s


def combined_eye(face) -> dict | None:
    r, l = face.right, face.left
    wr = r.quality if r.valid else 0.0
    wl = l.quality if l.valid else 0.0
    if wr + wl <= 1e-6:
        return None
    return {
        "gx": _weighted(r.gx, l.gx, wr, wl),
        "gy": _weighted(r.gy, l.gy, wr, wl),
        "open": _weighted(r.openness_ratio, l.openness_ratio, wr, wl),
        "iris_x": _weighted(r.iris[0], l.iris[0], wr, wl) / face.frame_w,
        "iris_y": _weighted(r.iris[1], l.iris[1], wr, wl) / face.frame_h,
        "quality": max(wr, wl) * 0.5 + min(wr, wl) * 0.5,
    }


# «Сырая» строка измерений кадра: из неё строится вектор любого набора признаков.
RAW_FIELDS = ["gx", "gy", "open", "yaw", "pitch", "roll", "tx", "ty", "scale", "iris_x", "iris_y", "quality"]
RAW_INDEX = {n: i for i, n in enumerate(RAW_FIELDS)}
POSE_FIELDS = ["yaw", "pitch", "roll", "tx", "ty", "scale"]


def raw_row(face) -> np.ndarray | None:
    """Измерения кадра в виде строки ``RAW_FIELDS`` или ``None``, если глаза недостоверны."""
    if face is None:
        return None
    e = combined_eye(face)
    if e is None or not face.head.valid:
        return None
    h = face.head
    v = np.array([e["gx"], e["gy"], e["open"], h.yaw, h.pitch, h.roll, h.tx, h.ty, h.scale,
                  e["iris_x"], e["iris_y"], e["quality"]], dtype=np.float64)
    return v if np.all(np.isfinite(v)) else None


def reference_pose(R: np.ndarray) -> dict:
    """Калибровочная (опорная) поза головы — медиана по выборке."""
    R = np.atleast_2d(R)
    return {k: float(np.median(R[:, RAW_INDEX[k]])) for k in POSE_FIELDS}


def features_from_raw(R: np.ndarray, feature_set: str, ref: dict | None = None) -> np.ndarray:
    R = np.atleast_2d(np.asarray(R, float))
    c = RAW_INDEX
    if feature_set == "A":
        return R[:, [c["iris_x"], c["iris_y"]]]
    eye = R[:, [c["gx"], c["gy"], c["open"]]]
    if feature_set == "B":
        return eye
    if feature_set == "C":
        ref = ref or reference_pose(R)
        d = np.stack([
            R[:, c["yaw"]] - ref["yaw"], R[:, c["pitch"]] - ref["pitch"], R[:, c["roll"]] - ref["roll"],
            R[:, c["tx"]] - ref["tx"], R[:, c["ty"]] - ref["ty"],
            np.log(np.maximum(R[:, c["scale"]], 1e-6)) - np.log(max(ref["scale"], 1e-6)),
        ], axis=1)
        return np.concatenate([eye, d], axis=1)
    raise ValueError(f"неизвестный набор признаков {feature_set!r}")


def feature_vector(face, feature_set: str, ref: dict | None = None) -> np.ndarray | None:
    r = raw_row(face)
    return None if r is None else features_from_raw(r, feature_set, ref)[0]


def stability_vector_raw(r: np.ndarray) -> np.ndarray:
    """Глазные признаки в единицах характерного масштаба — для критерия устойчивости фиксации."""
    return np.array([r[RAW_INDEX["gx"]] / SCALES["B"][0], r[RAW_INDEX["gy"]] / SCALES["B"][1]])
