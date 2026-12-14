"""Оценка условий съёмки и рекомендации пользователю на русском языке.

Показатели вычисляются по области лица (если оно найдено) или по всему кадру:

* освещённость — средняя яркость (0…255);
* контраст — стандартное отклонение яркости;
* резкость — дисперсия лапласиана;
* засветка — доля пикселей ярче 250;
* положение и размер лица — по ограничивающему прямоугольнику и
  межглазному расстоянию;
* видимость глаз — по показателям качества измерения каждого глаза.

Сообщения не выводятся по одному кадру: монитор качества требует, чтобы
проблема держалась ``persist_s`` секунд (иначе каждое моргание вызывало бы
сообщение «глаз закрыт»).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


@dataclass
class QualityIssue:
    code: str
    text: str
    severity: int  # 1 — совет, 2 — предупреждение, 3 — отслеживание невозможно


@dataclass
class QualityReport:
    brightness: float = float("nan")
    contrast: float = float("nan")
    sharpness: float = float("nan")
    overexposed: float = float("nan")
    face_found: bool = False
    issues: list[QualityIssue] = field(default_factory=list)

    @property
    def score(self) -> float:
        if not self.face_found:
            return 0.0
        worst = max((i.severity for i in self.issues), default=0)
        return {0: 1.0, 1: 0.85, 2: 0.6, 3: 0.2}[worst]

    def messages(self) -> list[str]:
        return [i.text for i in sorted(self.issues, key=lambda i: -i.severity)]


def image_metrics(image: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> dict:
    if image is None or cv2 is None:
        return {}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if roi is not None:
        x, y, w, h = roi
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
        if x1 - x0 > 8 and y1 - y0 > 8:
            gray = gray[y0:y1, x0:x1]
    if gray.size > 160_000:  # для скорости — уменьшаем
        k = (gray.size / 160_000) ** 0.5
        gray = cv2.resize(gray, (int(gray.shape[1] / k), int(gray.shape[0] / k)), interpolation=cv2.INTER_AREA)
    return {
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "overexposed": float((gray >= 250).mean()),
    }


def assess(metrics: dict, face=None, n_faces: int = 0) -> QualityReport:
    """Мгновенная оценка по метрикам изображения и измерениям лица."""
    m = metrics or {}
    rep = QualityReport(face_found=face is not None,
                        brightness=m.get("brightness", float("nan")), contrast=m.get("contrast", float("nan")),
                        sharpness=m.get("sharpness", float("nan")), overexposed=m.get("overexposed", float("nan")))
    add = rep.issues.append
    if n_faces > 1:
        add(QualityIssue("multi_face", "В кадре несколько лиц — управление приостановлено", 3))
    if face is None:
        add(QualityIssue("no_face", "Лицо не найдено — посмотрите в камеру", 3))
        if m and rep.brightness < 50:
            add(QualityIssue("dark", "Недостаточное освещение", 2))
        return rep
    if m:
        if rep.brightness < 70:
            add(QualityIssue("dark", "Недостаточное освещение лица", 2))
        elif rep.brightness > 215 or rep.overexposed > 0.08:
            add(QualityIssue("bright", "Сильная засветка лица — уберите яркий свет из-за спины или сбоку", 2))
        if rep.contrast < 22:
            add(QualityIssue("contrast", "Низкий контраст изображения", 1))
        if rep.sharpness < 25:
            add(QualityIssue("blur", "Изображение нечёткое — протрите объектив или уменьшите движение", 1))
    s = face.scale
    if s < 0.055:   # дальше ~90 см при типичном угле обзора веб-камеры 60–70°
        add(QualityIssue("far", "Расположитесь немного ближе к камере", 2))
    elif s > 0.17:  # ближе ~30 см
        add(QualityIssue("near", "Отодвиньтесь немного от камеры", 2))
    cx, cy = face.face_center
    if abs(cx - 0.5) > 0.25 or abs(cy - 0.5) > 0.28:
        add(QualityIssue("offcenter", "Переместитесь ближе к центру кадра", 1))
    hp = face.head
    if hp.valid and (abs(hp.yaw) > 25 or abs(hp.pitch) > 25):
        add(QualityIssue("pose", "Поверните голову к экрану", 2))
    if not face.right.valid:
        add(QualityIssue("right_eye", "Правый глаз закрыт или перекрыт", 2))
    if not face.left.valid:
        add(QualityIssue("left_eye", "Левый глаз закрыт или перекрыт", 2))
    return rep


class QualityMonitor:
    """Метрики изображения считаются раз в ``image_every`` кадров; сообщение показывается,
    если проблема держится не меньше ``persist_s`` секунд (кроме нескольких лиц — сразу)."""

    IMMEDIATE = {"multi_face"}

    def __init__(self, persist_s: float = 1.0, image_every: int = 5) -> None:
        self.persist_s = persist_s
        self.image_every = max(1, image_every)
        self._since: dict[str, float] = {}
        self._n = 0
        self._metrics: dict = {}
        self.current = QualityReport()

    def update(self, image, face, n_faces: int, t: float | None = None) -> QualityReport:
        t = time.perf_counter() if t is None else t
        if image is not None and self._n % self.image_every == 0:
            self._metrics = image_metrics(image, face.bbox if face is not None else None)
        self._n += 1
        rep = assess(self._metrics, face, n_faces)
        codes = {i.code for i in rep.issues}
        self._since = {c: v for c, v in self._since.items() if c in codes}
        for c in codes:
            self._since.setdefault(c, t)
        rep.issues = [i for i in rep.issues if i.code in self.IMMEDIATE or t - self._since[i.code] >= self.persist_s]
        self.current = rep
        return rep
