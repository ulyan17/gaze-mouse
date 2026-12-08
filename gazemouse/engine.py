"""Ядро обработки: кадр камеры → признаки → координаты взгляда → события.

Конвейер одного шага :meth:`GazeEngine.step`::

    камера ─► MediaPipe FaceLandmarker ─► признаки (features.py)
                                           │
              ┌────────────────────────────┼─────────────────────────┐
              ▼                            ▼                         ▼
     детектор морганий (blink.py)   регрессия (calibration.py)   журнал (recorder.py)
              │                            │
              │                            ▼
              │                 фильтр One Euro + мёртвая зона (filters.py)
              ▼                            ▼
          события кликов ──────────► точка взгляда на экране

Пока хотя бы один глаз закрыт, точка взгляда «замораживается»: оценка по
закрытому глазу недостоверна, а клик должен прийтись туда, куда пользователь
смотрел *до* моргания (буфер истории, ``click_lookback_s``).
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .blink import EVENT_NAMES_RU, TOGGLE_PAUSE, BlinkDetector, BlinkEvent
from .calibration import GazeModel
from .config import PROFILE_PATH, Config
from .filters import GazeSmoother
from .recorder import Session
from .tracker import Camera, FaceTracker


@dataclass
class EngineState:
    t: float = 0.0
    frame: np.ndarray | None = None
    points: np.ndarray | None = None
    features: object = None
    face: bool = False
    raw: tuple[float, float] | None = None
    filtered: tuple[float, float] | None = None
    events: list = field(default_factory=list)       # список BlinkEvent
    click_points: dict = field(default_factory=dict)  # id(event) → (x, y)
    closed_r: bool = False
    closed_l: bool = False
    ear: tuple[float, float] | None = None
    ear_thr: float | None = None
    paused: bool = False
    calibrated: bool = False
    fps: float = 0.0
    latency_ms: float = 0.0
    mode: str = "gaze"
    scheme: str = "wink"
    filter_name: str = ""
    new_frame: bool = False


class GazeEngine:
    def __init__(self, cfg: Config, session: Session | None = None, video: str | None = None) -> None:
        self.cfg = cfg
        self.session = session or Session(enabled=False)
        self.camera = Camera(cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps, source=video)
        self.tracker = FaceTracker()
        self.model: GazeModel | None = GazeModel.load(PROFILE_PATH)
        if self.model is not None and self.model.mode != cfg.tracking_mode:
            print(f"[engine] профиль калибровки для режима «{self.model.mode}», нужен «{cfg.tracking_mode}» — откалибруйтесь заново")
            self.model = None
        self.smoother = GazeSmoother(cfg)
        self.blink = BlinkDetector(cfg)
        self.history: deque = deque(maxlen=90)   # (t, x, y) отфильтрованные точки
        self.paused = False
        self.target: tuple[float, float] | None = None  # текущая цель (для журнала в тестах)
        self._seq = -1
        self._episodes_logged = 0
        self._frame_times: deque = deque(maxlen=60)
        self._last = EngineState()
        print(f"[engine] камера {self.camera.width}x{self.camera.height}, MediaPipe backend: {self.tracker.backend}")

    # ------------------------------------------------------------------
    def set_model(self, model: GazeModel | None) -> None:
        self.model = model
        self.smoother.reset()
        self.history.clear()

    def point_before(self, t: float) -> tuple[float, float] | None:
        """Отфильтрованная точка взгляда на момент ``t`` (для клика после моргания)."""
        best = None
        for ht, x, y in self.history:
            if ht <= t:
                best = (x, y)
            else:
                break
        if best is None and self.history:
            best = self.history[0][1:]
        return best

    def step(self, timeout: float = 0.5) -> EngineState:
        frame, t_cap, seq = self.camera.read(self._seq, timeout=timeout)
        st = EngineState(paused=self.paused, calibrated=self.model is not None, mode=self.cfg.tracking_mode,
                         scheme=self.cfg.click_scheme, filter_name=self.cfg.filter_type)
        if frame is None:
            st.frame, st.t = self._last.frame, time.perf_counter()
            st.filtered, st.raw = self._last.filtered, self._last.raw
            st.fps = self._last.fps
            return st
        self._seq = seq
        st.new_frame = True
        res = self.tracker.process(frame, t_cap)
        t = res.t_inference
        st.t, st.frame, st.points, st.features = t, frame, res.points, res.features
        self._frame_times.append(t)
        if len(self._frame_times) > 1:
            st.fps = (len(self._frame_times) - 1) / max(self._frame_times[-1] - self._frame_times[0], 1e-6)
        f = res.features
        row = {"t": round(self.session.rel(t), 4), "face": int(f is not None), "paused": int(self.paused)}
        if self.target is not None:
            row.update(target_x=int(self.target[0]), target_y=int(self.target[1]))

        if f is not None:
            st.face = True
            ear_r, ear_l = f.right.ear, f.left.ear
            st.ear = (ear_r, ear_l)
            events = self.blink.update(ear_r, ear_l, t, f.blink_scores)
            st.closed_r, st.closed_l = self.blink.right.closed, self.blink.left.closed
            thr = [s.thresholds()[0] for s in (self.blink.right, self.blink.left) if s.ready]
            st.ear_thr = float(np.mean(thr)) if thr else None
            gx, gy = f.gaze_xy
            row.update(gx=gx, gy=gy, lid=(f.right.lid + f.left.lid) / 2, yaw=f.yaw, pitch=f.pitch,
                       face_x=f.face_x, face_y=f.face_y, face_scale=f.face_scale, ear_r=ear_r, ear_l=ear_l,
                       closed_r=int(st.closed_r), closed_l=int(st.closed_l),
                       blink_r=f.blink_scores.get("eyeBlinkRight", ""), blink_l=f.blink_scores.get("eyeBlinkLeft", ""))

            if self.model is not None:
                raw = self.model.predict(f.vector(self.cfg.tracking_mode))
                st.raw = raw
                row.update(raw_x=raw[0], raw_y=raw[1])
                if not self.blink.any_closed:
                    filt = self.smoother(raw[0], raw[1], t)
                    self.history.append((t, filt[0], filt[1]))
                    st.filtered = filt
                else:
                    st.filtered = self._last.filtered
                if st.filtered is not None:
                    row.update(filt_x=st.filtered[0], filt_y=st.filtered[1])

            for ev in events:
                if ev.kind == TOGGLE_PAUSE:
                    self.paused = not self.paused
                    st.paused = self.paused
                xy = self.point_before(ev.t_start - self.cfg.click_lookback_s)
                st.click_points[id(ev)] = xy
                st.events.append(ev)
                self.session.log_event(t, ev.kind, ev.eye, ev.duration, xy)
            # все эпизоды закрытия глаз (включая естественные моргания) — для статистики
            for ev in self.blink.history[self._episodes_logged:]:
                self.session.log_event(t, "episode_" + ev.kind, ev.eye, ev.duration)
            self._episodes_logged = len(self.blink.history)
        else:
            st.filtered = self._last.filtered

        t_end = time.perf_counter()
        st.latency_ms = (t_end - t_cap) * 1000.0
        row.update(lat_inference_ms=(res.t_inference - t_cap) * 1000.0, lat_total_ms=st.latency_ms)
        self.session.log_frame(row)
        self._last = st
        return st

    def describe(self, ev: BlinkEvent) -> str:
        return f"{EVENT_NAMES_RU.get(ev.kind, ev.kind)} ({ev.duration:.2f} с)"

    def drift_correct(self, true_xy: tuple[float, float]) -> bool:
        f = self._last.features
        if self.model is None or f is None:
            return False
        self.model.drift_correct(f.vector(self.cfg.tracking_mode), true_xy)
        self.smoother.reset()
        return True

    def close(self) -> None:
        self.camera.release()
        self.tracker.close()
