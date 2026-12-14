"""Вычислительный конвейер Gaze Mouse.

Один шаг :meth:`GazeEngine.process` обрабатывает один кадр::

    кадр ─► детектор ориентиров (MediaPipe) ─► измерение глаз и позы головы
          ─► оценка качества ─► признаки ─► модель калибровки ─► стабилизатор
          ─► автомат моргания / удержание взгляда ─► модуль безопасности
          ─► действия мыши (только в состоянии ACTIVE) ─► снимок состояния

Конвейер работает в собственном потоке и не зависит от интерфейса:
интерфейс читает последний снимок (:meth:`snapshot`) и забирает события
(:meth:`drain_events`). Команды из других потоков выполняются в начале
следующего шага (:meth:`post`); аварийная остановка — немедленно.

Пока глаза закрываются или закрыты, точка взгляда «замораживается»:
координаты по закрытому глазу недостоверны, а клик должен прийтись туда,
куда пользователь смотрел **до** моргания (буфер истории, ``lookback_ms``).
"""
from __future__ import annotations

import atexit
import queue
import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .config import Settings
from .control.actions import DOUBLE, LEFT, RIGHT, MouseController
from .control.backends import MouseBackend
from .control.monitors import Monitor, VirtualDesktop
from .filtering import GazeStabilizer
from .gaze import features as F
from .gestures import blink as B
from .gestures.blink_calibration import BlinkCalibration
from .gestures.dwell import DwellDetector
from .safety import STATE_RU, AppState, SafetySupervisor
from .vision import landmarks as L
from .vision.camera import CameraStatus, FrameSource
from .vision.eye import measure_face
from .vision.quality import QualityMonitor

GESTURE_TO_ACTION = {B.LEFT_CLICK: LEFT, B.RIGHT_CLICK: RIGHT, B.DOUBLE_CLICK: DOUBLE, B.CONFIRM: "confirm"}
DWELL_TO_ACTION = {"left": "confirm", "right": RIGHT, "double": DOUBLE}


@dataclass
class EngineEvent:
    kind: str           # gesture | dwell | action | state | message | calibration | blink_calibration
    t: float
    data: dict = field(default_factory=dict)


@dataclass
class Snapshot:
    t: float = 0.0
    seq: int = 0
    camera_status: str = CameraStatus.STOPPED.value
    camera_message: str = ""
    camera_info: dict = field(default_factory=dict)
    camera_fps: float = 0.0
    dropped: int = 0
    preview: np.ndarray | None = None
    preview_scale: float = 1.0
    overlay: dict | None = None
    face_found: bool = False
    n_faces: int = 0
    eyes: dict = field(default_factory=dict)
    head: dict = field(default_factory=dict)
    quality: list = field(default_factory=list)
    raw_gaze: tuple | None = None
    gaze: tuple | None = None
    gaze_state: str = ""
    confidence: float = 0.0
    tracking_ok: bool = False
    blink_state: str = B.OPEN
    eyes_closed: bool = False
    dwell_progress: float = 0.0
    dwell_anchor: tuple | None = None
    app_state: str = AppState.PREVIEW.value
    app_state_ru: str = STATE_RU[AppState.PREVIEW]
    reason: str = ""
    countdown: float = 0.0
    controller_mode: str = "normal"
    armed: str | None = None
    fps: float = 0.0
    latency_ms: float = 0.0
    latency_p95_ms: float = 0.0
    frame_age_ms: float = 0.0
    timings: dict = field(default_factory=dict)
    calibration: dict | None = None
    blink_calibration: dict | None = None
    calibrated: bool = False
    pose_warning: list = field(default_factory=list)


class GazeEngine:
    def __init__(self, settings: Settings, source: FrameSource, detector, backend: MouseBackend,
                 desktop: VirtualDesktop, monitor: Monitor | None = None, profile=None, logger=None) -> None:
        self.settings = settings
        self.source, self.detector, self.backend = source, detector, backend
        self.desktop = desktop
        self.monitor = monitor or desktop.primary
        self.profile = profile
        self.logger = logger
        self.mapper = None
        self.supervisor = SafetySupervisor(settings.control, on_release=self._release)
        self.supervisor.add_listener(self._on_state)
        self.controller = MouseController(backend, desktop, settings.control)
        self.quality = QualityMonitor()
        self.calibration = None          # CalibrationSession
        self.blink_calibration: BlinkCalibration | None = None
        self.exclusion: list[tuple[float, float, float, float]] = []   # области панелей (глобальные px)
        self.target: tuple[float, float] | None = None               # контрольная цель (для журнала)
        self.extra_log: dict = {}
        self._rebuild(settings)
        self._events: deque[EngineEvent] = deque(maxlen=500)
        self._cmds: queue.Queue = queue.Queue()
        self._snap = Snapshot()
        self._snap_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last_seq = -1
        self._proc_times: deque[float] = deque(maxlen=300)
        self._frame_ts: deque[float] = deque(maxlen=60)
        self._history: deque[tuple[float, float, float]] = deque(maxlen=120)
        self._last_t: float | None = None
        self._low_conf_since: float | None = None
        self.frames = 0
        if profile is not None:
            self._apply_profile(profile)
        atexit.register(self._release)

    # --- настройка ----------------------------------------------------------------
    def _rebuild(self, s: Settings) -> None:
        m = self.monitor
        self.stabilizer = GazeStabilizer(s.filter, (m.x, m.y, m.x + m.width, m.y + m.height))
        levels = None
        old = getattr(self, "blink", None)
        if old is not None and old.right.calibrated:
            levels = (old.right.levels, old.left.levels)
        self.blink = B.BlinkStateMachine(s.blink, levels)
        self.dwell = DwellDetector.from_settings(s.dwell)
        self.supervisor.cs = s.control
        self.controller.cs = s.control

    def _apply_profile(self, profile) -> None:
        self.profile = profile
        try:
            self.mapper = profile.mapper() if profile is not None else None
        except ValueError:
            self.mapper = None
        bl = profile.blink_levels() if profile is not None else None
        if bl is not None:
            self.blink.set_levels(bl.right, bl.left)
        self.stabilizer.reset()

    def post(self, fn) -> None:
        """Выполнить ``fn()`` в потоке обработки перед следующим кадром."""
        self._cmds.put(fn)

    def set_profile(self, profile) -> None:
        self.post(lambda: self._apply_profile(profile))

    def set_monitor(self, monitor: Monitor) -> None:
        def f():
            self.monitor = monitor
            self._rebuild(self.settings)
        self.post(f)

    def apply_settings(self, settings: Settings) -> None:
        def f():
            self.settings = settings
            self._rebuild(settings)
        self.post(f)

    def set_exclusion_rects(self, rects) -> None:
        self.exclusion = [tuple(r) for r in rects]

    # --- команды управления (потокобезопасны) ----------------------------------------
    def request_activation(self) -> tuple[bool, str]:
        if self.mapper is None:
            return False, "Сначала выполните калибровку"
        if not self.backend.real:
            self._push("message", text="Системная мышь недоступна: используется тестовый режим без перемещения курсора")
        return self.supervisor.request_activation(self.now(), True)

    def emergency_stop(self, reason: str = "Управление остановлено") -> None:
        self.supervisor.emergency_stop(reason)

    def toggle_pause(self) -> None:
        self.supervisor.toggle_pause(self.now())

    def arm(self, action: str | None) -> None:
        self.post(lambda: self.controller.arm(action))

    def cancel_action(self) -> None:
        self.post(lambda: self._push("action", text=self.controller.cancel()))

    def perform_at_gaze(self, action: str) -> None:
        """Немедленно выполнить действие в точке взгляда (например, из панели в режиме «панель»)."""
        def f():
            p = self._snap.gaze
            if p is not None and self.supervisor.controlling:
                res = self.controller.perform(action, p[0], p[1], self.now())
                self._after_action(res, self.now())
        self.post(f)

    def start_calibration(self, session) -> None:
        def f():
            self.calibration = session
            self.supervisor.set_mode(AppState.CALIBRATION)
        self.post(f)

    def cancel_calibration(self) -> None:
        def f():
            self.calibration = None
            self.supervisor.set_mode(AppState.PREVIEW)
        self.post(f)

    def start_blink_calibration(self, bc: BlinkCalibration) -> None:
        def f():
            self.blink_calibration = bc
            self.supervisor.set_mode(AppState.CALIBRATION, "Калибровка моргания")
        self.post(f)

    def set_mode(self, state: AppState, reason: str = "") -> None:
        self.post(lambda: self.supervisor.set_mode(state, reason))

    def set_logger(self, logger) -> None:
        self.post(lambda: setattr(self, "logger", logger))

    # --- события и снимки ----------------------------------------------------------
    def now(self) -> float:
        """Время в шкале кадров (в реальном режиме — perf_counter, в виртуальном — время симуляции)."""
        return self._last_t if self._last_t is not None else time.perf_counter()

    def _push(self, kind: str, t: float | None = None, **data) -> None:
        ev = EngineEvent(kind, self.now() if t is None else t, data)
        self._events.append(ev)
        if self.logger is not None and kind in ("gesture", "dwell", "action", "state"):
            self.logger.log_event(ev.t, kind, action=data.get("action", ""), gesture=data.get("gesture", ""),
                                  duration_ms=data.get("duration_ms"), latency_ms=data.get("latency_ms"),
                                  x=(data.get("point") or (None, None))[0], y=(data.get("point") or (None, None))[1],
                                  detail=data.get("text", data.get("state", "")))

    def drain_events(self) -> list[EngineEvent]:
        out = []
        while self._events:
            out.append(self._events.popleft())
        return out

    def snapshot(self) -> Snapshot:
        with self._snap_lock:
            return self._snap

    def _on_state(self, st: AppState, reason: str) -> None:
        self._push("state", state=st.value, text=STATE_RU[st], reason=reason)

    def _release(self) -> None:
        try:
            self.controller.cancel()
        except Exception:  # noqa: BLE001
            try:
                self.backend.release_all()
            except Exception:  # noqa: BLE001
                pass

    # --- поток ------------------------------------------------------------------------
    def start(self) -> "GazeEngine":
        self.source.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="gaze-engine", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.supervisor.emergency_stop("Программа завершает работу")
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self._release()
        self.source.stop()
        try:
            self.detector.close()
        except Exception:  # noqa: BLE001
            pass
        if self.logger is not None:
            self.logger.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            frame = self.source.latest(self._last_seq, timeout=0.25)
            if frame is None:
                self._run_cmds()
                self._idle()
                continue
            self._last_seq = frame.seq
            try:
                self.process(frame)
            except Exception as exc:  # noqa: BLE001 — ошибка кадра не должна останавливать программу
                self._release()
                self._push("message", text=f"Ошибка обработки кадра ({exc.__class__.__name__}); работа продолжается")

    def _idle(self) -> None:
        st = self.source.status
        ok = st == CameraStatus.RUNNING and self.source.stats.age_ms() < 1000
        if not ok:
            self.supervisor.on_camera(False, self.source.message)
            self.blink.tracking_lost(self.now(), "camera")
        snap = Snapshot(**{**self._snap.__dict__})
        snap.camera_status, snap.camera_message = st.value, self.source.message
        snap.app_state = self.supervisor.state.value
        snap.app_state_ru, snap.reason = STATE_RU[self.supervisor.state], self.supervisor.reason
        snap.face_found = snap.face_found and ok
        snap.tracking_ok = snap.tracking_ok and ok
        with self._snap_lock:
            self._snap = snap

    def _run_cmds(self) -> None:
        while True:
            try:
                fn = self._cmds.get_nowait()
            except queue.Empty:
                return
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                self._push("message", text=f"Команда не выполнена ({exc.__class__.__name__})")

    def point_before(self, t: float) -> tuple[float, float] | None:
        best = None
        for ht, x, y in self._history:
            if ht <= t:
                best = (x, y)
            else:
                break
        if best is None and self._history:
            best = self._history[0][1:]
        return best

    def _in_exclusion(self, p) -> bool:
        if p is None:
            return False
        return any(x0 <= p[0] < x1 and y0 <= p[1] < y1 for x0, y0, x1, y1 in self.exclusion)

    def _after_action(self, res, t: float) -> None:
        if res.flood:
            self.supervisor.pause(res.text)
        if res.request == "zoom":
            self._push("zoom", t, point=self._snap.gaze)
        if res.text:
            self._push("action", t, text=res.text, done=res.done)

    # --- обработка кадра ----------------------------------------------------------------
    def process(self, frame) -> Snapshot:
        self._run_cmds()
        s = self.settings
        t_start = time.perf_counter()
        t = frame.t
        age_ms = 0.0 if frame.meta.get("virtual") else max(0.0, (t_start - frame.t) * 1000.0)
        tm: dict[str, float] = {}
        self.supervisor.on_camera(True)

        det = self.detector.detect(frame)
        tm.update(det.timings_ms)
        t1 = time.perf_counter()
        faces = det.faces
        n_faces = len(faces)
        idx = 0
        if n_faces > 1:
            iod = [abs(f[L.LEFT_EYE_OUTER, 0] - f[L.RIGHT_EYE_OUTER, 0]) for f in faces]
            order = np.argsort(iod)[::-1]
            idx = int(order[0])
            # второе лицо заметно меньше (далеко позади) — активный пользователь однозначен
            if iod[order[1]] < 0.6 * iod[order[0]]:
                n_faces = 1
        face = None
        if faces:
            face = measure_face(faces[idx], frame.width, frame.height,
                                det.blendshapes[idx] if det.blendshapes else None,
                                det.matrices[idx] if det.matrices else None, s.tracking.head_pose_method)
        tm["features"] = (time.perf_counter() - t1) * 1000.0
        t2 = time.perf_counter()
        qrep = self.quality.update(frame.image, face, n_faces, t)
        tm["quality"] = (time.perf_counter() - t2) * 1000.0
        raw = F.raw_row(face)

        # --- моргание ---
        t3 = time.perf_counter()
        blink_ok = (face is not None and n_faces <= 1 and min(face.right.width, face.left.width) > 8
                    and face.head.valid and abs(face.head.yaw) < 35 and abs(face.head.pitch) < 35)
        gestures: list[B.GestureEvent] = []
        if blink_ok:
            gestures = self.blink.update(t, face.right.ear, face.left.ear, face.blendshapes)
        else:
            if not self.blink.lost:
                self.blink.tracking_lost(t, "face" if face is None else "quality")
        closed = self.blink.eyes_closed or self.blink.lost
        tm["gesture"] = (time.perf_counter() - t3) * 1000.0

        if self.blink_calibration is not None:
            if blink_ok:
                step = self.blink_calibration.update(t, face.right.ear, face.left.ear)
            else:
                step = self.blink_calibration.update(t, None, None)
            if step == "done":
                res = self.blink_calibration.result
                self.blink.set_levels(res.right, res.left)
                self._push("blink_calibration", t, result=res)
                self.blink_calibration = None
                self.supervisor.set_mode(AppState.PREVIEW)

        if self.calibration is not None:
            ph = self.calibration.update(t, raw, closed)
            if ph in ("results", "failed"):
                self._push("calibration", t, phase=ph, session=self.calibration)
                self.calibration = None
                self.supervisor.set_mode(AppState.PREVIEW)

        # --- точка взгляда ---
        t4 = time.perf_counter()
        raw_xy = None
        out = None
        conf = 0.0
        pose_warn: list[str] = []
        if self.mapper is not None and raw is not None and not closed:
            lx, ly = self.mapper.predict(raw)
            raw_xy = self.monitor.to_global(lx, ly)
            pc, pose_warn = self.mapper.pose_confidence(raw)
            conf = pc * min(1.0, 0.4 + float(raw[F.RAW_INDEX["quality"]]))
            tm["regression"] = (time.perf_counter() - t4) * 1000.0
            t5 = time.perf_counter()
            out = self.stabilizer(raw_xy[0], raw_xy[1], t, age_ms)
            tm["filter"] = (time.perf_counter() - t5) * 1000.0
        else:
            out = self.stabilizer.hold()
            if self.blink.eyes_closed and self._snap.confidence:
                conf = self._snap.confidence
        if out is not None and out.accepted:
            self._history.append((t, out.x, out.y))
        gaze = (out.x, out.y) if out is not None else None
        if conf < s.tracking.min_confidence and raw is not None and self.mapper is not None:
            self._low_conf_since = self._low_conf_since or t
            if t - self._low_conf_since > 3.0 and pose_warn:
                self._push("message", t, text="Положение головы вне калиброванного диапазона — вернитесь в исходную "
                                              "позицию или повторите калибровку", code="pose_range")
                self._low_conf_since = t + 10.0
        else:
            self._low_conf_since = None

        tracking_ok = (self.mapper is not None and blink_ok and (raw is not None or self.blink.eyes_closed)
                       and age_ms <= s.control.max_frame_age_ms)
        self.supervisor.on_frame(t, tracking_ok, n_faces, age_ms)

        # --- удержание взгляда ---
        system = self.supervisor.controlling
        use_dwell = system and (s.dwell.enabled_in_control or s.blink.scheme == "dwell")
        dwell_ev = None
        if use_dwell:
            dwell_ev = self.dwell.update(None if (closed or self._in_exclusion(gaze)) else gaze, t)
        else:
            self.dwell.reset()

        # --- действия ---
        t6 = time.perf_counter()
        if system and s.control.auto_pause_physical_input and self.controller.physical_input(t):
            self.supervisor.pause("Обнаружено использование физической мыши — управление приостановлено")
            system = False
        if system and gaze is not None and out.accepted and self.supervisor.allows_motion(conf, s.tracking.min_confidence):
            if self.controller.mode == "scroll":
                dt = 0.0 if self._last_t is None else min(t - self._last_t, 0.1)
                self.controller.scroll_update(gaze[0], gaze[1], dt)
            else:
                self.controller.move(gaze[0], gaze[1], t)
        for ev in gestures:
            anchor = self.point_before(ev.t_start - s.blink.lookback_ms / 1000.0) or gaze
            data = {"action": ev.action, "gesture": ev.gesture, "duration_ms": ev.duration_ms,
                    "latency_ms": ev.latency_ms, "point": anchor, "t_start": ev.t_start, "t_end": ev.t_end}
            if ev.action == B.TOGGLE_PAUSE:
                self.supervisor.toggle_pause(t)
                self._push("gesture", t, **data, handled="pause")
                continue
            if system and not self._in_exclusion(anchor) and anchor is not None:
                if self.supervisor.allows_clicks(conf if conf else self._snap.confidence, s.tracking.min_confidence):
                    res = self.controller.perform(GESTURE_TO_ACTION[ev.action], anchor[0], anchor[1], t)
                    self._after_action(res, t)
                    self._push("gesture", t, **data, handled="system")
                else:
                    self._push("gesture", t, **data, handled="blocked_low_confidence")
            else:
                self._push("gesture", t, **data, handled="internal")
        if dwell_ev is not None:
            p = (dwell_ev.x, dwell_ev.y)
            res = self.controller.perform(DWELL_TO_ACTION.get(s.dwell.action, "confirm"), p[0], p[1], t)
            self._after_action(res, t)
            self._push("dwell", t, point=p, duration_ms=dwell_ev.duration_ms, handled="system")
        tm["mouse"] = (time.perf_counter() - t6) * 1000.0

        # --- статистика и снимок ---
        t_end = time.perf_counter()
        proc_ms = (t_end - t_start) * 1000.0
        tm["total"] = proc_ms
        self._proc_times.append(proc_ms)
        self._frame_ts.append(t)
        self._last_t = t
        self.frames += 1
        fps = 0.0
        if len(self._frame_ts) > 2:
            span = self._frame_ts[-1] - self._frame_ts[0]
            fps = (len(self._frame_ts) - 1) / span if span > 0 else 0.0
        t7 = time.perf_counter()
        snap = self._make_snapshot(frame, face, n_faces, qrep, raw_xy, gaze, out, conf, tracking_ok, fps, age_ms,
                                   tm, pose_warn)
        tm["snapshot"] = (time.perf_counter() - t7) * 1000.0
        tm["total"] = (time.perf_counter() - t_start) * 1000.0
        self._proc_times[-1] = tm["total"]
        proc_ms = tm["total"]
        with self._snap_lock:
            self._snap = snap
        if self.logger is not None:
            self._log(frame, face, raw, raw_xy, out, conf, tracking_ok, n_faces, fps, age_ms, proc_ms, gestures)
        return snap

    def _make_snapshot(self, frame, face, n_faces, qrep, raw_xy, gaze, out, conf, tracking_ok, fps, age_ms, tm,
                       pose_warn) -> Snapshot:
        snap = Snapshot(t=frame.t, seq=frame.seq)
        src = self.source
        snap.camera_status, snap.camera_message = src.status.value, src.message
        snap.camera_info, snap.camera_fps, snap.dropped = dict(src.info), src.stats.fps, src.stats.dropped
        if frame.image is not None:
            import cv2

            h, w = frame.image.shape[:2]
            k = 360.0 / max(w, 1)
            # уменьшенная копия только для показа: INTER_LINEAR в ~10 раз быстрее INTER_AREA при нецелом
            # коэффициенте (640→360: 0.2 мс против 2 мс), а сглаживание здесь не нужно
            snap.preview = cv2.resize(frame.image, (int(w * k), int(h * k)), interpolation=cv2.INTER_LINEAR)
            snap.preview_scale = k
        snap.face_found, snap.n_faces = face is not None, n_faces
        if face is not None:
            k = snap.preview_scale if frame.image is not None else 1.0
            snap.overlay = {
                "contours": [(face.right.contour * k).tolist(), (face.left.contour * k).tolist()],
                "iris": [((face.right.iris * k).tolist(), face.right.iris_radius * k),
                         ((face.left.iris * k).tolist(), face.left.iris_radius * k)],
                "centers": [(face.right.center * k).tolist(), (face.left.center * k).tolist()],
                "frame_size": (frame.width, frame.height), "scale": k,
            }
            r, l = face.right, face.left
            snap.eyes = {"ear_r": r.ear, "ear_l": l.ear, "open_r": self.blink.right.openness,
                         "open_l": self.blink.left.openness, "gx_r": r.gx, "gy_r": r.gy, "gx_l": l.gx, "gy_l": l.gy,
                         "q_r": r.quality, "q_l": l.quality, "valid_r": r.valid, "valid_l": l.valid,
                         "width_r": r.width, "width_l": l.width, "iris_r": r.iris_radius, "iris_l": l.iris_radius}
            h = face.head
            snap.head = {"yaw": h.yaw, "pitch": h.pitch, "roll": h.roll, "tx": h.tx, "ty": h.ty, "scale": h.scale,
                         "method": h.method, "text": h.describe_ru()}
        snap.quality = qrep.messages()
        snap.raw_gaze, snap.gaze = raw_xy, gaze
        snap.gaze_state = out.state if out is not None else ""
        snap.confidence, snap.tracking_ok = conf, tracking_ok
        snap.blink_state, snap.eyes_closed = self.blink.state, self.blink.eyes_closed
        snap.dwell_progress, snap.dwell_anchor = self.dwell.progress, (
            tuple(self.dwell.anchor) if self.dwell.anchor is not None else None)
        sv = self.supervisor
        snap.app_state, snap.app_state_ru, snap.reason = sv.state.value, STATE_RU[sv.state], sv.reason
        snap.countdown = sv.countdown_left(frame.t)
        snap.controller_mode, snap.armed = self.controller.mode, self.controller.armed
        snap.fps = fps
        pts = list(self._proc_times)
        snap.latency_ms = statistics.median(pts) if pts else 0.0
        snap.latency_p95_ms = float(np.percentile(pts, 95)) if len(pts) > 5 else snap.latency_ms
        snap.frame_age_ms, snap.timings = age_ms, tm
        snap.calibration = self.calibration.view() if self.calibration is not None else None
        snap.blink_calibration = self.blink_calibration.view(frame.t) if self.blink_calibration is not None else None
        snap.calibrated = self.mapper is not None
        snap.pose_warning = pose_warn
        return snap

    def _log(self, frame, face, raw, raw_xy, out, conf, tracking_ok, n_faces, fps, age_ms, proc_ms, gestures) -> None:
        row = {"t": frame.t, "frame": frame.seq, "app_state": self.supervisor.state.value,
               "blink_state": self.blink.state, "confidence": conf, "tracking_ok": int(tracking_ok),
               "n_faces": n_faces, "fps": fps, "frame_age_ms": age_ms, "processing_ms": proc_ms,
               "filter": self.settings.filter.method, "dwell_progress": self.dwell.progress,
               "action": ";".join(g.action for g in gestures)}
        if self.mapper is not None:
            row["model"] = self.mapper.selection.get("chosen", "")
            row["feature_set"] = self.mapper.feature_set
        if face is not None:
            row.update(ear_r=face.right.ear, ear_l=face.left.ear, gx_r=face.right.gx, gy_r=face.right.gy,
                       gx_l=face.left.gx, gy_l=face.left.gy, quality_r=face.right.quality, quality_l=face.left.quality,
                       yaw=face.head.yaw, pitch=face.head.pitch, roll=face.head.roll, tx=face.head.tx,
                       ty=face.head.ty, scale=face.head.scale)
        if raw is not None:
            row.update(gx=raw[0], gy=raw[1], open=raw[2])
        if raw_xy is not None:
            row.update(raw_x=raw_xy[0], raw_y=raw_xy[1])
        if out is not None:
            row.update(filt_x=out.x, filt_y=out.y, gaze_state=out.state)
        if self.target is not None:
            row.update(target_x=self.target[0], target_y=self.target[1])
            if raw_xy is not None:
                row["error_px"] = float(np.hypot(raw_xy[0] - self.target[0], raw_xy[1] - self.target[1]))
        row.update(self.extra_log)
        self.logger.log_frame(row)
