"""Общие фикстуры тестов.

Все тесты работают без веб-камеры, без MediaPipe-модели и без реальной мыши:
кадры даёт геометрический симулятор (gazemouse.simulation), события мыши —
тестовый бэкенд RecordingBackend. Пользовательский каталог подменяется
временным, чтобы тесты не трогали настройки и профили пользователя.
"""
import math
import os
import shutil
import subprocess
import time

import pytest


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("GAZEMOUSE_HOME", str(tmp_path / "home"))
    yield


@pytest.fixture
def monitor():
    from gazemouse.control.monitors import Monitor

    return Monitor("m1", "Экран", 0, 0, 1920, 1080, 1.0, True)


@pytest.fixture
def desktop(monitor):
    from gazemouse.control.monitors import VirtualDesktop

    return VirtualDesktop([monitor])


@pytest.fixture
def settings():
    from gazemouse.config import Settings

    return Settings()


@pytest.fixture
def backend():
    from gazemouse.control.backends import RecordingBackend

    return RecordingBackend()


@pytest.fixture(scope="session")
def xvfb():
    """Виртуальный X-сервер для проверки бэкенда X11 и глобальной клавиши (без влияния на систему)."""
    exe = shutil.which("Xvfb")
    if not exe:
        pytest.skip("Xvfb не установлен")
    disp = ":97"
    proc = subprocess.Popen([exe, disp, "-screen", "0", "1920x1080x24", "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)
    if proc.poll() is not None:
        pytest.skip("Xvfb не запустился")
    old = os.environ.get("DISPLAY")
    os.environ["DISPLAY"] = disp
    yield disp
    proc.terminate()
    proc.wait(timeout=5)
    if old is None:
        os.environ.pop("DISPLAY", None)
    else:
        os.environ["DISPLAY"] = old


def run_calibration(engine, user, settings, feature_set="C", seed=1, head_motion=True, max_s=300):
    """Пройти калибровку на симуляторе; вернуть завершённый сеанс."""
    from gazemouse.gaze.calibration import CalibrationSession
    from gazemouse.simulation import HeadState, offline_frames

    sess = CalibrationSession(settings.calibration, (engine.monitor.width, engine.monitor.height), feature_set,
                              "auto", seed=seed)
    engine.start_calibration(sess)
    user.target_fn = lambda t: sess.current_target() or (960, 540)
    t_head = [None]

    def head(t):
        if sess.phase == "head_motion" and head_motion:
            t_head[0] = t_head[0] or t
            tt = t - t_head[0]
            return HeadState(yaw=10 * math.sin(tt * 1.3), pitch=6 * math.sin(tt * 0.8))
        return HeadState()

    user.head_fn = head
    last = None
    for fr in offline_frames(user, max_s, 30, t0=getattr(user, "_t_end", 0.0)):
        engine.process(fr)
        last = fr
        if any(e.kind == "calibration" for e in engine.drain_events()):
            break
    user._t_end = last.t
    return sess


def advance(engine, user, seconds, fps=30, **kw):
    """Прогнать конвейер ``seconds`` секунд виртуального времени; вернуть события."""
    from gazemouse.simulation import offline_frames

    events, snaps = [], []
    t0 = getattr(user, "_t_end", 0.0)
    last = None
    for fr in offline_frames(user, seconds, fps, t0=t0, **kw):
        snaps.append(engine.process(fr))
        events += engine.drain_events()
        last = fr
    if last is not None:
        user._t_end = last.t
    return events, snaps
