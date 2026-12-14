"""Получение видеопотока.

Принципы:

* захват идёт в отдельном потоке, хранится **только последний кадр** —
  очередь устаревших кадров не накапливается, задержка не растёт;
* все отметки времени — монотонные (``time.perf_counter``);
* измеряются фактическая частота кадров, пропуски (интервал больше 1.8
  медианного) и возраст кадра на момент выдачи;
* при потере камеры источник переходит в состояние «переподключение» и
  повторяет попытки с нарастающей паузой; пользователю показывается
  сообщение на русском языке, исключения Python наружу не выбрасываются.
"""
from __future__ import annotations

import os
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import numpy as np

try:  # OpenCV нужен для реальной камеры и видеофайлов; синтетический источник работает без него
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


class CameraStatus(str, Enum):
    STOPPED = "stopped"
    OPENING = "opening"
    RUNNING = "running"
    RECONNECTING = "reconnecting"
    ERROR = "error"
    ENDED = "ended"


STATUS_TEXT = {
    CameraStatus.STOPPED: "Камера отключена",
    CameraStatus.OPENING: "Подключение к камере…",
    CameraStatus.RUNNING: "Камера работает",
    CameraStatus.RECONNECTING: "Камера временно недоступна — переподключение…",
    CameraStatus.ERROR: "Камера недоступна",
    CameraStatus.ENDED: "Видеозапись закончилась",
}


@dataclass
class Frame:
    image: np.ndarray | None
    t: float                      # время получения кадра, perf_counter (монотонное)
    seq: int                      # порядковый номер кадра источника
    width: int
    height: int
    meta: dict = field(default_factory=dict)


@dataclass
class SourceStats:
    frames: int = 0
    dropped: int = 0
    reconnects: int = 0
    fps: float = 0.0
    last_t: float = 0.0

    def age_ms(self, now: float | None = None) -> float:
        if not self.last_t:
            return float("inf")
        return ((now or time.perf_counter()) - self.last_t) * 1000.0


class FrameSource:
    """Базовый класс источника кадров с потоком «последний кадр»."""

    name = "source"
    nominal_fps = 30.0

    def __init__(self) -> None:
        self.status = CameraStatus.STOPPED
        self.message = STATUS_TEXT[self.status]
        self.info: dict = {}
        self.stats = SourceStats()
        self._frame: Frame | None = None
        self._cond = threading.Condition()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._intervals: deque[float] = deque(maxlen=90)
        self._seq = 0

    # --- интерфейс --------------------------------------------------------
    def start(self) -> "FrameSource":
        if self._thread is not None:
            return self
        self._stop.clear()
        self._set_status(CameraStatus.OPENING)
        self._thread = threading.Thread(target=self._run, name=f"{self.name}-capture", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._close()
        self._set_status(CameraStatus.STOPPED)

    def latest(self, after_seq: int = -1, timeout: float = 0.5) -> Frame | None:
        """Самый свежий кадр с номером больше ``after_seq`` (ждёт не дольше ``timeout``)."""
        deadline = time.perf_counter() + timeout
        with self._cond:
            while True:
                f = self._frame
                if f is not None and f.seq > after_seq:
                    return f
                left = deadline - time.perf_counter()
                if left <= 0 or self._stop.is_set():
                    return None
                self._cond.wait(left)

    @property
    def running(self) -> bool:
        return self._thread is not None and not self._stop.is_set()

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    # --- для наследников ---------------------------------------------------
    def _open(self) -> bool:
        raise NotImplementedError

    def _grab(self) -> tuple[bool, np.ndarray | None, dict]:
        raise NotImplementedError

    def _close(self) -> None:
        pass

    def _set_status(self, st: CameraStatus, message: str | None = None) -> None:
        self.status = st
        self.message = message or STATUS_TEXT[st]

    def _publish(self, image: np.ndarray | None, meta: dict | None = None, t: float | None = None) -> None:
        t = time.perf_counter() if t is None else t
        st = self.stats
        if st.last_t:
            dt = t - st.last_t
            if dt > 0:
                self._intervals.append(dt)
                if len(self._intervals) >= 10:
                    med = statistics.median(self._intervals)
                    if med > 0 and dt > 1.8 * med:
                        st.dropped += max(1, int(round(dt / med)) - 1)
                    st.fps = 1.0 / med if med > 0 else 0.0
        st.last_t = t
        st.frames += 1
        self._seq += 1
        h, w = (image.shape[:2] if image is not None else (int(self.info.get("height", 0)), int(self.info.get("width", 0))))
        frame = Frame(image, t, self._seq, w, h, meta or {})
        with self._cond:
            self._frame = frame
            self._cond.notify_all()

    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            try:
                ok = self._open()
            except Exception as exc:  # noqa: BLE001 — сообщение пользователю, без трассировки
                ok = False
                self.info["last_error"] = repr(exc)
            if not ok:
                if self.status == CameraStatus.ENDED:
                    return
                self._set_status(CameraStatus.RECONNECTING if self.stats.frames else CameraStatus.ERROR,
                                 self.info.get("user_message"))
                self._stop.wait(backoff)
                backoff = min(backoff * 2, 5.0)
                continue
            backoff = 0.5
            if self.stats.frames:
                self.stats.reconnects += 1
            self._set_status(CameraStatus.RUNNING)
            fail_since = None
            while not self._stop.is_set():
                try:
                    ok, img, meta = self._grab()
                except Exception as exc:  # noqa: BLE001
                    ok, img, meta = False, None, {}
                    self.info["last_error"] = repr(exc)
                if ok:
                    fail_since = None
                    self._publish(img, meta)
                    continue
                if self.status == CameraStatus.ENDED:
                    return
                now = time.perf_counter()
                fail_since = fail_since or now
                if now - fail_since > 1.0:  # кадров нет больше секунды — переподключаемся
                    self._set_status(CameraStatus.RECONNECTING)
                    break
                time.sleep(0.01)
            self._close()


# ----------------------------------------------------------------------
def _api_order(backend: str) -> list[tuple[str, int]]:
    if cv2 is None:
        return []
    table = {
        "msmf": getattr(cv2, "CAP_MSMF", 1400),
        "dshow": getattr(cv2, "CAP_DSHOW", 700),
        "v4l2": getattr(cv2, "CAP_V4L2", 200),
        "any": getattr(cv2, "CAP_ANY", 0),
    }
    if backend != "auto":
        return [(backend, table[backend])]
    if sys.platform.startswith("win"):
        # DirectShow открывается быстрее и поддерживает MJPG; Media Foundation — запасной
        return [("dshow", table["dshow"]), ("msmf", table["msmf"])]
    if sys.platform.startswith("linux"):
        return [("v4l2", table["v4l2"]), ("any", table["any"])]
    return [("any", table["any"])]


def permission_hint(index: int) -> str:
    """Подсказка, почему камера могла не открыться."""
    if sys.platform.startswith("linux"):
        dev = Path(f"/dev/video{index}")
        if not dev.exists():
            return f"Камера {index} не найдена. Проверьте подключение камеры."
        if not os.access(dev, os.R_OK | os.W_OK):
            return ("Нет прав доступа к камере. Добавьте пользователя в группу video: "
                    "sudo usermod -aG video $USER, затем выйдите из системы и войдите снова.")
        return "Камера не отвечает. Возможно, она занята другой программой."
    if sys.platform.startswith("win"):
        return ("Камера не открылась. Проверьте, что она подключена и не занята другой программой "
                "(Zoom, Teams, браузер), и что доступ разрешён: Параметры → Конфиденциальность "
                "и защита → Камера → «Разрешить классическим приложениям доступ к камере».")
    return "Камера не открылась. Проверьте подключение и разрешения."


class OpenCVCamera(FrameSource):
    name = "camera"

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: int = 30,
                 backend: str = "auto") -> None:
        super().__init__()
        self.index, self.req = index, (int(width), int(height), int(fps))
        self.backend = backend
        self.nominal_fps = float(fps)
        self._cap = None

    def _open(self) -> bool:
        if cv2 is None:
            self.info["user_message"] = "Библиотека OpenCV не установлена."
            return False
        w, h, fps = self.req
        for name, api in _api_order(self.backend):
            cap = cv2.VideoCapture(self.index, api)
            if not cap.isOpened():
                cap.release()
                continue
            if w > 640 and name in ("dshow", "v4l2"):
                # MJPG позволяет многим камерам давать 30 кадр/с в 720p/1080p
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            t0 = time.perf_counter()
            img = None
            while time.perf_counter() - t0 < 2.0 and not self._stop.is_set():
                ok, img = cap.read()
                if ok and img is not None:
                    break
                img = None
                time.sleep(0.02)
            if img is None:
                cap.release()
                continue
            self._cap = cap
            self.info.update({
                "backend": name, "index": self.index,
                "requested": f"{w}×{h} @ {fps}",
                "width": int(img.shape[1]), "height": int(img.shape[0]),
                "reported_fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            })
            self.info.pop("user_message", None)
            return True
        self.info["user_message"] = permission_hint(self.index)
        return False

    def _grab(self):
        ok, img = self._cap.read()
        return bool(ok and img is not None), img, {}

    def _close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None


class VideoFileSource(FrameSource):
    """Видеофайл как источник (воспроизводимые испытания). ``realtime=False`` — максимально быстро."""

    name = "video"

    def __init__(self, path: str | Path, realtime: bool = True, loop: bool = False) -> None:
        super().__init__()
        self.path, self.realtime, self.loop = str(path), realtime, loop
        self._cap = None
        self._period = 1 / 30
        self._next = 0.0

    def _open(self) -> bool:
        if cv2 is None or not Path(self.path).exists():
            self.info["user_message"] = f"Файл не найден: {self.path}"
            self._set_status(CameraStatus.ERROR, self.info["user_message"])
            return False
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            self.info["user_message"] = "Не удалось открыть видеофайл"
            return False
        fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._period = 1.0 / fps
        self.nominal_fps = fps
        self.info.update({"backend": "file", "path": self.path, "reported_fps": fps,
                          "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})
        self._next = time.perf_counter()
        return True

    def _grab(self):
        if self.realtime:
            wait = self._next - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            self._next = max(self._next + self._period, time.perf_counter() - self._period)
        ok, img = self._cap.read()
        if not ok:
            if self.loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, img = self._cap.read()
            if not ok:
                self._set_status(CameraStatus.ENDED)
                return False, None, {}
        return True, img, {}

    def _close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


# ----------------------------------------------------------------------
def camera_name(index: int) -> str:
    p = Path(f"/sys/class/video4linux/video{index}/name")
    try:
        if p.exists():
            return p.read_text(encoding="utf-8", errors="replace").strip() or f"Камера {index}"
    except OSError:
        pass
    return f"Камера {index}"


def enumerate_cameras(max_index: int = 6, backend: str = "auto") -> list[dict]:
    """Найти доступные камеры (открывает каждую на короткое время — вызывать не из потока интерфейса)."""
    found = []
    if cv2 is None:
        return found
    for i in range(max_index):
        if sys.platform.startswith("linux") and not Path(f"/dev/video{i}").exists():
            continue
        for name, api in _api_order(backend):
            cap = cv2.VideoCapture(i, api)
            ok = cap.isOpened() and cap.read()[0]
            if ok:
                found.append({"index": i, "name": camera_name(i), "backend": name,
                              "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                              "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})
            cap.release()
            if ok:
                break
    return found


def probe_modes(index: int, backend: str = "auto",
                modes=((640, 480, 30), (1280, 720, 30), (1280, 720, 60), (1920, 1080, 30), (640, 480, 60),
                       (1280, 720, 24))) -> list[dict]:
    """Проверить, какие режимы камера реально выдаёт (запрошенное ≠ фактическое)."""
    out = []
    for w, h, fps in modes:
        cam = OpenCVCamera(index, w, h, fps, backend)
        cam.start()
        t0 = time.perf_counter()
        last = -1
        n = 0
        while time.perf_counter() - t0 < 2.5:
            f = cam.latest(last, timeout=0.5)
            if f is None:
                continue
            last = f.seq
            n += 1
        cam.stop()
        out.append({"requested": (w, h, fps), "actual": (cam.info.get("width"), cam.info.get("height")),
                    "fps_measured": round(cam.stats.fps, 1), "frames": n, "backend": cam.info.get("backend")})
    return out
