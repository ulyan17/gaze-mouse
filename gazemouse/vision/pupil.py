"""Экспериментальное уточнение центра зрачка средствами OpenCV.

ТЗ требует определять положение глаз «с применением MediaPipe и OpenCV».
Основной сигнал — центр радужки MediaPipe. Этот модуль — дополнительный метод
поиска тёмного зрачка внутри найденной радужки:

1. вырезается область 2.4 r × 2.4 r вокруг центра радужки;
2. блики (пиксели ярче 235) закрашиваются ``cv2.inpaint``;
3. локальное выравнивание освещённости (CLAHE) и размытие;
4. порог по нижнему перцентилю яркости внутри круга радужки (адаптивно к
   освещению) + морфологическое открытие/закрытие;
5. поиск контуров, выбор ближайшего к центру с правдоподобной площадью;
6. аппроксимация эллипсом (``cv2.fitEllipse``) и проверка эксцентриситета.

На веб-камере зрачок часто неразличим на фоне тёмной радужки (карие глаза,
низкое разрешение), поэтому метод **выключен по умолчанию** и включается
только в настройках «экспериментально». Сравнение с центром радужки —
``tools/compare_pupil.py``; результат на реальных записях не подтверждён
(см. ``docs/experiments_ru.md``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


@dataclass
class PupilEstimate:
    center: tuple[float, float]          # px в координатах кадра
    axes: tuple[float, float]            # полуоси эллипса, px
    angle: float
    confidence: float                    # 0…1


def refine_pupil(gray: np.ndarray, iris_center, iris_radius: float) -> PupilEstimate | None:
    if cv2 is None or gray is None or iris_radius < 3:
        return None
    cx, cy = float(iris_center[0]), float(iris_center[1])
    half = int(max(6, round(iris_radius * 1.2)))
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    x1, y1 = x0 + 2 * half, y0 + 2 * half
    if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0]:
        return None
    roi = gray[y0:y1, x0:x1].copy()
    if roi.ndim == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # масштабирование маленьких областей, чтобы морфология имела смысл
    k = max(1.0, 48.0 / roi.shape[0])
    if k > 1.0:
        roi = cv2.resize(roi, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    glare = (roi >= 235).astype(np.uint8)
    if glare.any():
        roi = cv2.inpaint(roi, cv2.dilate(glare, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)
    roi = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(roi)
    roi = cv2.GaussianBlur(roi, (5, 5), 0)
    h, w = roi.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rr = iris_radius * k
    inside = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 <= (rr * 0.95) ** 2
    if inside.sum() < 20:
        return None
    thr = np.percentile(roi[inside], 18)
    mask = ((roi <= thr) & inside).astype(np.uint8) * 255
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    iris_area = np.pi * rr * rr
    best, best_score = None, 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if not (0.03 * iris_area <= area <= 0.55 * iris_area) or len(c) < 5:
            continue
        (ex, ey), (ma, mi), ang = cv2.fitEllipse(c)
        if min(ma, mi) <= 0:
            continue
        ecc = min(ma, mi) / max(ma, mi)
        dist = np.hypot(ex - w / 2, ey - h / 2) / rr
        if ecc < 0.55 or dist > 0.6:
            continue
        score = ecc * (1.0 - dist)
        if score > best_score:
            best, best_score = (ex, ey, ma, mi, ang), score
    if best is None:
        return None
    ex, ey, ma, mi, ang = best
    return PupilEstimate((x0 + ex / k, y0 + ey / k), (ma / 2 / k, mi / 2 / k), float(ang), float(best_score))
