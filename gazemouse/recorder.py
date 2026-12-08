"""Запись сессии: видео, скриншоты, журналы кадров и событий, метрики.

Структура папки сессии ``sessions/ГГГГММДД_ЧЧММСС/``::

    frames.csv        — по строке на кадр: время, признаки, EAR, сырой/фильтрованный взгляд, задержки
    events.csv        — моргания/подмигивания и клики
    calibration.json  — модель + метрики калибровки и проверки
    accuracy.json     — результаты теста точности
    game.json, typing.json — результаты демо
    video_*.mp4       — видео окон приложения, HUD и (опционально) всего экрана
    screenshots/*.png — скриншоты (автоматические и по клавише S)
"""
from __future__ import annotations

import csv
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

FRAME_FIELDS = [
    "t", "stage", "face", "gx", "gy", "lid", "yaw", "pitch", "face_x", "face_y", "face_scale",
    "ear_r", "ear_l", "closed_r", "closed_l", "blink_r", "blink_l",
    "raw_x", "raw_y", "filt_x", "filt_y", "target_x", "target_y",
    "lat_inference_ms", "lat_total_ms", "paused",
]
EVENT_FIELDS = ["t", "stage", "kind", "eye", "duration_s", "x", "y"]


class Session:
    def __init__(self, root: str | Path = "sessions", enabled: bool = True, name: str | None = None) -> None:
        self.enabled = enabled
        self.t0 = time.perf_counter()
        self.stage = "init"
        self.dir = Path(root) / (name or time.strftime("%Y%m%d_%H%M%S"))
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._sizes: dict[str, tuple[int, int]] = {}
        self._clock: dict[str, list] = {}
        self._screen_thread: threading.Thread | None = None
        self._screen_stop = threading.Event()
        self._lock = threading.Lock()
        if not enabled:
            return
        (self.dir / "screenshots").mkdir(parents=True, exist_ok=True)
        self._ff = open(self.dir / "frames.csv", "w", newline="", encoding="utf-8")
        self._fw = csv.DictWriter(self._ff, FRAME_FIELDS, extrasaction="ignore")
        self._fw.writeheader()
        self._ef = open(self.dir / "events.csv", "w", newline="", encoding="utf-8")
        self._ew = csv.DictWriter(self._ef, EVENT_FIELDS)
        self._ew.writeheader()
        print(f"[session] запись в {self.dir.resolve()}")

    def rel(self, t: float) -> float:
        return t - self.t0

    # --- журналы ---------------------------------------------------------
    def log_frame(self, row: dict) -> None:
        if self.enabled:
            row = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}
            row.setdefault("stage", self.stage)
            self._fw.writerow(row)
            self._rows = getattr(self, "_rows", 0) + 1
            if self._rows % 150 == 0:
                self._ff.flush()

    def log_event(self, t: float, kind: str, eye: str = "", duration: float = 0.0, xy=None) -> None:
        if self.enabled:
            x, y = (xy if xy is not None else ("", ""))
            self._ew.writerow({"t": round(self.rel(t), 4), "stage": self.stage, "kind": kind, "eye": eye,
                               "duration_s": round(duration, 3), "x": x if x == "" else int(x),
                               "y": y if y == "" else int(y)})
            self._ef.flush()

    def save_json(self, name: str, data: dict) -> Path | None:
        if not self.enabled:
            return None
        path = self.dir / name
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_np_default), encoding="utf-8")
        return path

    # --- видео и скриншоты --------------------------------------------------
    VIDEO_FPS = 25.0

    def write_video(self, stream: str, img: np.ndarray, fps: float | None = None) -> None:
        """Записать кадр в поток. Видео пишется с постоянной частотой 25 кадр/с по
        реальному времени: при медленной обработке кадры дублируются, поэтому
        ролик воспроизводится в реальном темпе. Паузы > 0.5 с (переход между
        этапами) вырезаются."""
        if not self.enabled or img is None:
            return
        fps = self.VIDEO_FPS
        now = time.perf_counter()
        with self._lock:
            clk = self._clock.setdefault(stream, [now, 0])  # [начало, записано кадров]
            if now - (clk[0] + clk[1] / fps) > 0.5:
                clk[0] = now - clk[1] / fps   # большой разрыв — не заполняем его
            need = min(int((now - clk[0]) * fps) + 1 - clk[1], 13)
            if need <= 0:
                return                        # обработка быстрее 25 кадр/с — кадр не нужен
            clk[1] += need
            w = self._writers.get(stream)
            if w is None:
                h, wd = img.shape[:2]
                scale = min(1.0, 1280 / wd)   # ограничим размер файлов
                size = (int(wd * scale) // 2 * 2, int(h * scale) // 2 * 2)
                w = cv2.VideoWriter(str(self.dir / f"video_{stream}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                self._writers[stream], self._sizes[stream] = w, size
            size = self._sizes[stream]
            frame = img if (img.shape[1], img.shape[0]) == size else cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            for _ in range(need):
                w.write(frame)

    def screenshot(self, name: str, img: np.ndarray) -> Path | None:
        if not self.enabled or img is None:
            return None
        path = self.dir / "screenshots" / f"{time.strftime('%H%M%S')}_{name}.png"
        cv2.imwrite(str(path), img)
        print(f"[session] скриншот {path.name}")
        return path

    def start_screen_capture(self, fps: int, cursor_fn=None, gaze_fn=None) -> bool:
        """Запись всего экрана (для режима управления курсором). Нужен пакет mss."""
        if not self.enabled or self._screen_thread is not None:
            return False
        try:
            import mss  # noqa: F401
        except ImportError:
            print("[session] пакет mss не установлен — запись экрана отключена")
            return False
        self._screen_stop.clear()

        def loop() -> None:
            import mss

            with mss.mss() as sct:
                mon = sct.monitors[1]
                period = 1.0 / fps
                while not self._screen_stop.is_set():
                    t = time.perf_counter()
                    img = np.ascontiguousarray(np.array(sct.grab(mon))[:, :, :3])
                    if gaze_fn is not None:
                        g = gaze_fn()
                        if g is not None:
                            cv2.circle(img, (int(g[0]), int(g[1])), 26, (0, 184, 148)[::-1], 3, cv2.LINE_AA)
                    if cursor_fn is not None:
                        cx, cy = cursor_fn()
                        _draw_arrow(img, cx - mon["left"], cy - mon["top"])
                    self.write_video("screen", img, fps)
                    time.sleep(max(0.0, period - (time.perf_counter() - t)))

        self._screen_thread = threading.Thread(target=loop, daemon=True)
        self._screen_thread.start()
        return True

    def stop_screen_capture(self) -> None:
        if self._screen_thread is not None:
            self._screen_stop.set()
            self._screen_thread.join(timeout=2.0)
            self._screen_thread = None

    def close(self) -> None:
        if not self.enabled:
            return
        self.stop_screen_capture()
        with self._lock:
            for w in self._writers.values():
                w.release()
            self._writers.clear()
        for f in (self._ff, self._ef):
            try:
                f.close()
            except Exception:  # noqa: BLE001
                pass


def _draw_arrow(img: np.ndarray, x: int, y: int) -> None:
    """Нарисовать указатель мыши (mss не захватывает курсор)."""
    pts = np.array([[0, 0], [0, 26], [7, 20], [12, 31], [17, 29], [12, 18], [21, 18]], np.int32) + [x, y]
    cv2.fillPoly(img, [pts], (255, 255, 255))
    cv2.polylines(img, [pts], True, (0, 0, 0), 2, cv2.LINE_AA)


def _np_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o))
