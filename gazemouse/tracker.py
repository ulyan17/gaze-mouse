"""Захват видео с веб-камеры и детекция лица/радужек MediaPipe.

Поддерживаются два бэкенда MediaPipe:

* **Tasks API** (``mediapipe.tasks.vision.FaceLandmarker``, mediapipe ≥ 0.10) —
  основной. Модель ``face_landmarker.task`` (~3.6 МБ) скачивается
  автоматически при первом запуске в ``~/.gazemouse``.
* **Solutions API** (``mediapipe.solutions.face_mesh``) — запасной, для старых
  версий mediapipe, где он ещё есть.
"""
from __future__ import annotations

import sys
import threading
import time
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

from .config import APP_DIR, MODEL_PATH, MODEL_URL
from .features import FaceFeatures, extract


def ensure_model(path=MODEL_PATH, url: str = MODEL_URL) -> str:
    if path.exists() and path.stat().st_size > 1_000_000:
        return str(path)
    APP_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[tracker] скачиваю модель MediaPipe FaceLandmarker → {path}")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(url, tmp)
    except OSError as exc:
        raise RuntimeError(
            f"Не удалось скачать модель MediaPipe ({exc}). Скачайте файл вручную по ссылке\n  {url}\n"
            f"и положите его сюда: {path}") from exc
    tmp.replace(path)
    return str(path)


@dataclass
class FrameResult:
    frame: np.ndarray               # BGR кадр (не зеркальный)
    t_capture: float                # время получения кадра (perf_counter)
    t_inference: float              # время окончания инференса
    features: FaceFeatures | None
    points: np.ndarray | None       # (478, 3) нормированные координаты


class Camera:
    """Захват в отдельном потоке: всегда отдаём самый свежий кадр (минимум задержки)."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30,
                 source: str | None = None) -> None:
        self.source = source
        if source:
            self.cap = cv2.VideoCapture(source)
        elif sys.platform.startswith("win"):
            self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow — быстрее открывается
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(index)
        else:
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Не удалось открыть камеру {source or index}. Проверьте, что камера подключена "
                "и не занята другой программой (Zoom, Teams, браузер)."
            )
        if not source:
            if sys.platform.startswith("win"):
                # MJPG позволяет многим веб-камерам давать 30 кадр/с в 720p через DirectShow
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._frame: np.ndarray | None = None
        self._t = 0.0
        self._seq = 0
        self._lock = threading.Lock()
        self._running = True
        self._video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                if self.source:  # видеофайл закончился
                    self._running = False
                    break
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame, self._t = frame, time.perf_counter()
                self._seq += 1
            if self.source:
                time.sleep(1.0 / self._video_fps)  # воспроизводим файл в реальном темпе

    def read(self, last_seq: int = -1, timeout: float = 1.0) -> tuple[np.ndarray | None, float, int]:
        """Вернуть кадр новее ``last_seq`` (ждёт до ``timeout`` секунд)."""
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            with self._lock:
                if self._frame is not None and self._seq != last_seq:
                    return self._frame.copy(), self._t, self._seq
            if not self._running:
                return None, 0.0, last_seq
            time.sleep(0.002)
        return None, 0.0, last_seq

    @property
    def alive(self) -> bool:
        return self._running

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


class FaceTracker:
    def __init__(self) -> None:
        self.backend = None
        self._t0 = time.perf_counter()
        self._last_ts = -1
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            import mediapipe as mp

            self._mp = mp
            opts = vision.FaceLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=True,
            )
            self._lm = vision.FaceLandmarker.create_from_options(opts)
            self.backend = "tasks"
        except Exception as exc:  # noqa: BLE001 — пробуем запасной вариант
            try:
                import mediapipe as mp

                self._fm = mp.solutions.face_mesh.FaceMesh(
                    max_num_faces=1, refine_landmarks=True,
                    min_detection_confidence=0.5, min_tracking_confidence=0.5)
                self.backend = "solutions"
            except Exception:
                raise RuntimeError(f"MediaPipe не инициализирован: {exc}") from exc

    def process(self, frame_bgr: np.ndarray, t_capture: float) -> FrameResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pts, blend = None, {}
        if self.backend == "tasks":
            ts = int((t_capture - self._t0) * 1000)
            ts = max(ts, self._last_ts + 1)  # метки времени должны строго возрастать
            self._last_ts = ts
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._lm.detect_for_video(img, ts)
            if res.face_landmarks:
                pts = np.array([[p.x, p.y, p.z] for p in res.face_landmarks[0]], dtype=np.float32)
                if res.face_blendshapes:
                    blend = {c.category_name: float(c.score) for c in res.face_blendshapes[0]
                             if c.category_name in ("eyeBlinkLeft", "eyeBlinkRight")}
        else:
            res = self._fm.process(rgb)
            if res.multi_face_landmarks:
                pts = np.array([[p.x, p.y, p.z] for p in res.multi_face_landmarks[0].landmark], dtype=np.float32)
        t_inf = time.perf_counter()
        feats = extract(pts, w, h, blend) if pts is not None else None
        return FrameResult(frame_bgr, t_capture, t_inf, feats, pts)

    def close(self) -> None:
        if self.backend == "tasks":
            self._lm.close()
        elif self.backend == "solutions":
            self._fm.close()
