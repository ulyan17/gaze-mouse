"""Интеграционные тесты полного конвейера на симуляторе (без камеры и без реальной мыши)."""
import threading

import pytest

from gazemouse.config import Settings
from gazemouse.control.backends import RecordingBackend
from gazemouse.control.monitors import Monitor, VirtualDesktop
from gazemouse.engine import GazeEngine
from gazemouse.safety import AppState
from gazemouse.simulation import SimulatedDetector, SimulatedUser, SyntheticSource

from .conftest import advance, run_calibration


@pytest.fixture
def rig():
    s = Settings()
    s.control.countdown_s = 1.0
    u = SimulatedUser(seed=21)
    mon = Monitor("m", "Экран", 0, 0, 1920, 1080, 1.0, True)
    be = RecordingBackend()
    eng = GazeEngine(s, SyntheticSource(u), SimulatedDetector(), be, VirtualDesktop([mon]), mon)
    sess = run_calibration(eng, u, s)
    eng.mapper = sess.mapper
    return eng, u, be, s


def activate(eng, u):
    ok, _ = eng.request_activation()
    assert ok
    advance(eng, u, 1.5)
    assert eng.supervisor.state == AppState.ACTIVE


def test_no_control_without_explicit_activation(rig):
    eng, u, be, _ = rig
    t = u._t_end
    u.gesture(t + 1.0, 0.8)
    advance(eng, u, 3)
    assert be.events == [] and eng.supervisor.state == AppState.PREVIEW


def test_long_blink_clicks_at_gaze_before_blink(rig):
    eng, u, be, _ = rig
    activate(eng, u)
    t = u._t_end
    u.target_fn = lambda tt: (500, 400)
    u.gesture(t + 2.0, 0.8)
    advance(eng, u, 4)
    clicks = be.clicks()
    assert len(clicks) == 1 and clicks[0][0] == "left"
    x, y = clicks[0][1]
    assert abs(x - 500) < 150 and abs(y - 400) < 150


def test_natural_blinks_produce_no_clicks(rig):
    eng, u, be, _ = rig
    activate(eng, u)
    u.blink_rate = 40.0      # частые естественные моргания
    u.target_fn = lambda tt: (960 + 400 * __import__("math").sin(tt * 0.3), 540)
    ev, _ = advance(eng, u, 60)
    assert be.clicks() == []
    assert len(u.natural_blinks) > 20


def test_face_loss_stops_motion_and_releases_drag(rig):
    eng, u, be, _ = rig
    activate(eng, u)
    eng.arm("drag")
    t = u._t_end
    u.gesture(t + 1.0, 0.8)
    advance(eng, u, 2.5)
    assert "left" in be.pressed and eng.controller.mode == "drag"
    t = u._t_end
    u.lose_face(t, t + 2)
    n_moves = sum(e.kind == "move" for e in be.events)
    advance(eng, u, 1.0)
    assert eng.supervisor.state == AppState.TRACKING_LOST
    assert not be.pressed and eng.controller.mode == "normal"       # перетаскивание отменено
    assert sum(e.kind == "move" for e in be.events) == n_moves      # курсор не двигался
    advance(eng, u, 2.0)
    assert eng.supervisor.state == AppState.ACTIVE                  # восстановление после возврата лица


def test_second_face_pauses(rig):
    eng, u, be, _ = rig
    activate(eng, u)
    t = u._t_end
    u.add_second_face(t + 0.5, t + 3)
    u.gesture(t + 1.0, 0.8)
    advance(eng, u, 2.5)
    assert eng.supervisor.state == AppState.TRACKING_LOST
    assert be.clicks() == []


def test_emergency_stop_from_other_thread(rig):
    eng, u, be, _ = rig
    activate(eng, u)
    th = threading.Thread(target=eng.emergency_stop)
    th.start()
    th.join()
    assert eng.supervisor.state == AppState.PREVIEW
    t = u._t_end
    u.gesture(t + 0.5, 0.8)
    advance(eng, u, 2)
    assert be.clicks() == []


def test_exclusion_rect_gesture_goes_to_interface(rig):
    eng, u, be, _ = rig
    activate(eng, u)
    eng.set_exclusion_rects([(0, 0, 1920, 1080)])
    t = u._t_end
    u.gesture(t + 1.0, 0.8)
    ev, _ = advance(eng, u, 3)
    assert be.clicks() == []
    assert any(e.kind == "gesture" and e.data["handled"] == "internal" for e in ev)


def test_dwell_scheme_clicks_without_blinking(rig):
    eng, u, be, s = rig
    s.blink.scheme = "dwell"
    s.dwell.time_ms = 800
    eng.apply_settings(s)
    activate(eng, u)
    u.blink_rate = 0
    u.target_fn = lambda tt: (700, 500)
    advance(eng, u, 2.5)
    assert be.clicks() and be.clicks()[0][0] == "left"


def test_variable_fps_and_dropped_frames(rig):
    eng, u, be, _ = rig
    activate(eng, u)
    ev, snaps = advance(eng, u, 5, fps=20, jitter_ms=8, drop_prob=0.15)
    assert eng.supervisor.state == AppState.ACTIVE
    assert all(sn.gaze is None or (0 <= sn.gaze[0] < 1920 and 0 <= sn.gaze[1] < 1080) for sn in snaps)


def test_stop_releases_buttons(rig):
    eng, u, be, _ = rig
    activate(eng, u)
    eng.controller.begin_drag(100, 100, u._t_end)
    assert be.pressed
    eng.stop()
    assert not be.pressed


def test_threaded_run_with_synthetic_source(settings, monitor, desktop):
    import time

    u = SimulatedUser(seed=2)
    eng = GazeEngine(settings, SyntheticSource(u, fps=30, render=False), SimulatedDetector(), RecordingBackend(),
                     desktop, monitor).start()
    try:
        time.sleep(1.5)
        snap = eng.snapshot()
        assert snap.face_found and snap.fps > 15 and snap.camera_status == "running"
        assert snap.app_state == "preview" and snap.latency_ms < 50
    finally:
        eng.stop()


def test_engine_calibration_via_engine(settings, monitor, desktop):
    u = SimulatedUser(seed=4)
    eng = GazeEngine(settings, SyntheticSource(u), SimulatedDetector(), RecordingBackend(), desktop, monitor)
    sess = run_calibration(eng, u, settings)
    assert sess.phase == "results" and sess.mapper is not None
    assert eng.supervisor.state.value == "preview"   # после калибровки — снова просмотр, не управление
