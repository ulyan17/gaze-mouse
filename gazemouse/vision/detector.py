"""Детектор ориентиров лица.

Основной детектор — MediaPipe **Face Landmarker** (Tasks API). Причины выбора
(сравнение с устаревшим Face Mesh, см. ``docs/algorithms_ru.md``):

* в актуальном mediapipe (проверено на 1.4.0) модуль ``solutions.face_mesh``
  отсутствует, работает только Tasks API;
* Face Landmarker выдаёт те же 478 точек (включая радужки) и дополнительно
  блендшейпы и матрицу преобразования лица (используется для позы головы);
* модель — один файл ``face_landmarker.task`` (~3.6 МБ), удобный для
  распространения вместе с программой.

Детектор возвращает **все** найденные лица (до ``num_faces``), чтобы модуль
безопасности мог приостановить управление, если в кадре несколько человек.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..paths import MODEL_URL, find_model, model_candidates


class DetectorError(RuntimeError):
    """Ошибка инициализации детектора с сообщением для пользователя."""


@dataclass
class Detection:
    faces: list[np.ndarray] = field(default_factory=list)        # (478, 3) нормированные координаты
    blendshapes: list[dict] = field(default_factory=list)
    matrices: list[np.ndarray | None] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)


class MediaPipeDetector:
    name = "mediapipe"

    def __init__(self, model_path: str | None = None, num_faces: int = 2,
                 blendshapes: bool = True, matrices: bool = True) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision
        except Exception as exc:  # noqa: BLE001
            raise DetectorError("Библиотека MediaPipe не установлена или повреждена. "
                                "Запустите установку заново (start.bat / start.sh).") from exc
        path = model_path or find_model()
        if path is None:
            places = "\n".join(f"  • {p}" for p in model_candidates()[:3])
            raise DetectorError(
                "Не найдена модель MediaPipe face_landmarker.task.\n"
                f"Скачайте её по адресу {MODEL_URL}\nи положите в одно из мест:\n{places}\n"
                "Скрипт start.bat / start.sh делает это автоматически при установке.")
        self.model_path = str(path)
        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=self.model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max(1, int(num_faces)),
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=blendshapes,
            output_facial_transformation_matrixes=matrices,
        )
        try:
            self._lm = vision.FaceLandmarker.create_from_options(opts)
        except Exception as exc:  # noqa: BLE001
            raise DetectorError(f"Не удалось загрузить модель MediaPipe ({exc.__class__.__name__}). "
                                "Возможно, файл модели повреждён — удалите его и запустите установку заново.") from exc
        self._t0: float | None = None
        self._last_ms = -1

    def detect(self, frame) -> Detection:
        import cv2

        t0 = time.perf_counter()
        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        t1 = time.perf_counter()
        if self._t0 is None:
            self._t0 = frame.t
        ts = int((frame.t - self._t0) * 1000.0)
        ts = max(ts, self._last_ms + 1)  # метки времени VIDEO-режима должны строго возрастать
        self._last_ms = ts
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._lm.detect_for_video(img, ts)
        t2 = time.perf_counter()
        det = Detection()
        for i, lms in enumerate(res.face_landmarks or []):
            det.faces.append(np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float64))
            bs = {}
            if res.face_blendshapes and i < len(res.face_blendshapes):
                bs = {c.category_name: float(c.score) for c in res.face_blendshapes[i]}
            det.blendshapes.append(bs)
            mat = None
            if res.facial_transformation_matrixes and i < len(res.facial_transformation_matrixes):
                mat = np.asarray(res.facial_transformation_matrixes[i], dtype=np.float64).reshape(4, 4)
            det.matrices.append(mat)
        det.timings_ms = {"convert": (t1 - t0) * 1000.0, "mediapipe": (t2 - t1) * 1000.0}
        return det

    def close(self) -> None:
        try:
            self._lm.close()
        except Exception:  # noqa: BLE001
            pass
