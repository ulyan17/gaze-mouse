"""Связующее звено интерфейса и вычислительного конвейера.

:class:`AppController` создаёт источник кадров, детектор, бэкенд мыши и
конвейер, хранит профиль и настройки, раз в 33 мс забирает снимок состояния
и события конвейера (обработка видео идёт в отдельном потоке, интерфейс не
блокируется), передаёт их окнам и управляет выбором элементов взглядом.
"""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QGuiApplication

from ..config import Settings
from ..control.backends import create_backend
from ..control.hotkeys import GlobalHotkey
from ..control.monitors import VirtualDesktop, enumerate_monitors
from ..engine import GazeEngine, Snapshot
from ..profiles import Profile, ProfileError, ProfileStore
from ..safety import AppState
from .sounds import Sounds
from .widgets import ROUTER, logical_rect_to_phys, phys_to_logical


class AppController(QObject):
    updated = Signal(object)            # Snapshot
    engine_event = Signal(object)       # EngineEvent
    message = Signal(str)
    profile_changed = Signal()
    settings_changed = Signal()
    state_changed = Signal(str)

    def __init__(self, app, args) -> None:
        super().__init__()
        self.app, self.args = app, args
        self.settings, issues = Settings.load()
        self.issues = issues
        self.store = ProfileStore()
        self.monitors = enumerate_monitors()
        self.desktop = VirtualDesktop(self.monitors)
        self.monitor = self.desktop.primary
        self.backend_info = create_backend(getattr(args, "backend", "auto"))
        self.source_kind = getattr(args, "source", "camera") or "camera"
        self.sim_user = None
        self.sim_point = None
        self.engine: GazeEngine | None = None
        self.error = ""
        self.snapshot = Snapshot()
        self.sounds = Sounds(self.settings.ui.sounds)
        ROUTER.dwell_ms = self.settings.ui.internal_dwell_ms
        ROUTER.on_activate = lambda: self.sounds.play("click")
        self.profile: Profile | None = None
        self._load_initial_profile()
        self.panel = None
        self.overlays = []
        self.magnifier = None
        self.calibration_window = None
        self.protocol_window = None
        self.main_window = None
        self._last_state = ""
        self._bc_cue = ""
        self.hotkey = GlobalHotkey(self.settings.control.hotkey, self._hotkey_stop).start()
        self.build_engine()
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.timer.start()

    # --- профили --------------------------------------------------------------
    def _load_initial_profile(self) -> None:
        profiles = self.store.list()
        pid = self.settings.active_profile
        p = next((x for x in profiles if x.id == pid), None) or (profiles[0] if profiles else None)
        if p is None:
            p = self.store.create("Профиль 1")
        self.profile = p
        self.settings.active_profile = p.id
        cal = p.calibration or {}
        mid = (cal.get("monitor") or {}).get("id")
        if mid and self.desktop.by_id(mid):
            self.monitor = self.desktop.by_id(mid)

    def select_profile(self, pid: str) -> None:
        try:
            p = self.store.load(pid)
        except ProfileError as exc:
            self.message.emit(str(exc))
            return
        self.profile = p
        self.settings.active_profile = p.id
        self.settings.save()
        if self.engine is not None:
            self.engine.set_profile(p)
        self.profile_changed.emit()

    def save_profile(self) -> None:
        if self.profile is not None:
            self.store.save(self.profile)
            if self.engine is not None:
                self.engine.set_profile(self.profile)
            self.profile_changed.emit()

    def compatibility(self) -> list[str]:
        if self.profile is None or not self.profile.calibrated:
            return []
        info = dict(self.snapshot.camera_info or {})
        info.setdefault("index", self.settings.camera.index)
        return self.profile.compatibility(self.monitor, info if info.get("width") else None)

    # --- конвейер --------------------------------------------------------------
    def build_engine(self) -> None:
        from ..simulation import CameraModel, ScreenGeometry, SimulatedDetector, SimulatedUser, SyntheticSource
        from ..vision.camera import OpenCVCamera, VideoFileSource
        from ..vision.detector import DetectorError, MediaPipeDetector

        if self.engine is not None:
            self.engine.stop()
            self.engine = None
        s = self.settings
        self.error = ""
        if self.source_kind == "synthetic":
            m = self.monitor
            self.sim_user = SimulatedUser(ScreenGeometry(m.width, m.height), CameraModel(s.camera.width, s.camera.height),
                                          seed=int(time.time()) % 1000)
            self.sim_user.target_fn = self._sim_target
            source = SyntheticSource(self.sim_user, fps=s.camera.fps)
            detector = SimulatedDetector()
        else:
            if self.source_kind == "video" and getattr(self.args, "video", None):
                source = VideoFileSource(self.args.video, realtime=True, loop=True)
            else:
                idx = self.args.camera if getattr(self.args, "camera", None) is not None else s.camera.index
                source = OpenCVCamera(idx, s.camera.width, s.camera.height, s.camera.fps, s.camera.backend)
            try:
                detector = MediaPipeDetector(num_faces=2 if s.camera.detect_multiple_faces else 1)
            except DetectorError as exc:
                self.error = str(exc)
                self.message.emit(self.error)
                return
        self.engine = GazeEngine(s, source, detector, self.backend_info.backend, self.desktop, self.monitor,
                                 self.profile)
        self.engine.start()

    def _sim_target(self, t: float):
        e = self.engine
        if e is not None and e.calibration is not None:
            return e.calibration.current_target()
        if self.sim_point is not None:
            return self.sim_point
        m = self.monitor
        return (m.width * (0.5 + 0.32 * math.sin(t * 0.21)), m.height * (0.5 + 0.28 * math.sin(t * 0.17 + 1.0)))

    def set_sim_target_global(self, pt) -> None:
        """Синтетический режим: куда «смотрит» виртуальный пользователь (глобальные физические px)."""
        if pt is None:
            self.sim_point = None
        else:
            self.sim_point = self.monitor.to_local(pt[0], pt[1])

    def sim_gesture(self, duration: float, eyes: str = "both", delay: float = 0.3) -> None:
        if self.sim_user is not None and self.engine is not None:
            src = self.engine.source
            t = time.perf_counter() - getattr(src, "_t0", time.perf_counter())
            self.sim_user.gesture(t + delay, duration, eyes)

    def apply_settings(self, new: Settings) -> None:
        old = self.settings
        camera_changed = old.camera != new.camera
        hotkey_changed = old.control.hotkey != new.control.hotkey
        self.settings = new
        new.save()
        self.sounds.enabled = new.ui.sounds
        ROUTER.dwell_ms = new.ui.internal_dwell_ms
        if camera_changed or self.engine is None:
            self.build_engine()
        else:
            self.engine.apply_settings(new)
        if hotkey_changed:
            self.hotkey.stop()
            self.hotkey = GlobalHotkey(new.control.hotkey, self._hotkey_stop).start()
        self.settings_changed.emit()

    def set_monitor(self, mid: str) -> None:
        m = self.desktop.by_id(mid)
        if m is not None:
            self.monitor = m
            if self.engine is not None:
                self.engine.set_monitor(m)

    # --- управление ------------------------------------------------------------
    def start_control(self) -> None:
        if self.engine is None:
            self.message.emit(self.error or "Камера не подключена")
            return
        ok, msg = self.engine.request_activation()
        if not ok:
            self.message.emit(msg)
            return
        if not self.backend_info.backend.real:
            self.message.emit(self.backend_info.message)
        self.show_control_ui(True)

    def stop_control(self, reason: str = "Управление остановлено") -> None:
        if self.engine is not None:
            self.engine.emergency_stop(reason)
        self.sounds.play("stop")

    def toggle_pause(self) -> None:
        if self.engine is not None:
            self.engine.toggle_pause()

    def _hotkey_stop(self) -> None:
        # вызывается из потока глобальной клавиши — модуль безопасности потокобезопасен
        if self.engine is not None:
            self.engine.emergency_stop("Аварийная клавиша")

    def show_control_ui(self, visible: bool) -> None:
        from .control_panel import ControlPanel
        from .overlay import GazeFollower, GazeOverlay, StatusBanner, compositing_available

        if visible and self.panel is None:
            self.panel = ControlPanel(self)
        if visible and not self.overlays:
            if compositing_available():
                self.overlays = [GazeOverlay(self, s) for s in QGuiApplication.screens()]
            else:
                # без композитного менеджера прозрачные окна непрозрачны — кольцо за взглядом и полоса состояния
                self.overlays = [GazeFollower(self), StatusBanner(self)]
                self.message.emit("Композитный менеджер окон не найден: индикатор взгляда показан упрощённо")
        if self.panel is not None:
            self.panel.setVisible(visible)
            if visible:
                self.panel.place()
        for o in self.overlays:
            if hasattr(o, "set_wanted"):
                o.set_wanted(visible)
            else:
                o.setVisible(visible)
        self.update_exclusion()

    def update_exclusion(self) -> None:
        rects = []
        for w in (self.panel, self.magnifier):
            if w is not None and w.isVisible():
                rects.append(logical_rect_to_phys(w.frameGeometry()))
        if self.engine is not None:
            self.engine.set_exclusion_rects(rects)

    def open_magnifier(self, point_phys) -> None:
        from .magnifier import Magnifier

        if point_phys is None:
            point_phys = self.snapshot.gaze
        if point_phys is None:
            return
        if self.magnifier is None:
            self.magnifier = Magnifier(self)
        self.magnifier.open_at(point_phys)
        self.update_exclusion()

    # --- такт интерфейса -----------------------------------------------------------
    def gaze_logical(self):
        g = self.snapshot.gaze
        return phys_to_logical(g[0], g[1]) if g is not None else None

    def _tick(self) -> None:
        if self.engine is None:
            return
        snap = self.engine.snapshot()
        self.snapshot = snap
        now = time.perf_counter()
        state = snap.app_state
        controlling = state in (AppState.ACTIVE.value, AppState.COUNTDOWN.value)
        gp = self.gaze_logical()
        ROUTER.update(gp, now, enabled=snap.calibrated and gp is not None and not snap.eyes_closed,
                      always_only=controlling)
        for ev in self.engine.drain_events():
            self._handle_event(ev, controlling)
        if state != self._last_state:
            self._on_state(state)
            self._last_state = state
        if self.sim_user is not None and snap.blink_calibration:
            self._script_blink_calibration(snap.blink_calibration)
        self.updated.emit(snap)

    def _handle_event(self, ev, controlling: bool) -> None:
        k = ev.kind
        if k == "gesture" and ev.data.get("handled") == "internal":
            pt = ev.data.get("point")
            lp = phys_to_logical(*pt) if pt is not None else None
            if ev.data.get("action") in ("left_click", "confirm", "double_click"):
                ROUTER.confirm(lp, always_only=controlling)
        elif k == "zoom":
            self.open_magnifier(ev.data.get("point"))
        elif k == "blink_calibration":
            res = ev.data["result"]
            if self.profile is not None:
                self.profile.blink = res.to_dict()
                self.save_profile()
            self.sounds.play("success")
        elif k == "action":
            if ev.data.get("done"):
                self.sounds.play("click")
            self.message.emit(ev.data.get("text", ""))
        elif k == "message":
            self.message.emit(ev.data.get("text", ""))
        self.engine_event.emit(ev)

    def _on_state(self, state: str) -> None:
        if state == AppState.ACTIVE.value:
            self.sounds.play("success")
        elif state == AppState.TRACKING_LOST.value:
            self.sounds.play("warn")
        elif state in (AppState.PREVIEW.value, AppState.DEVICE_ERROR.value) and self._last_state in (
                AppState.ACTIVE.value, AppState.PAUSED.value, AppState.TRACKING_LOST.value, AppState.COUNTDOWN.value):
            self.show_control_ui(False)
        self.state_changed.emit(state)

    def _script_blink_calibration(self, view: dict) -> None:
        """Синтетический режим: виртуальный пользователь выполняет команды калибровки моргания."""
        cue = f"{view['step']}:{view['cue']}"
        if cue != self._bc_cue and view["cue"] == "close":
            eyes = {"closed": "both", "wink_left": "left", "wink_right": "right"}.get(view["step"])
            if eyes:
                self.sim_gesture(0.85 if eyes == "both" else 0.6, eyes, delay=0.15)
        self._bc_cue = cue

    def shutdown(self) -> None:
        if getattr(self, "_shut", False):
            return
        self._shut = True
        self.timer.stop()
        try:
            self.hotkey.stop()
        except Exception:  # noqa: BLE001
            pass
        if self.engine is not None:
            self.engine.stop()
        try:
            self.backend_info.backend.release_all()
        except Exception:  # noqa: BLE001
            pass
        self.settings.save()
