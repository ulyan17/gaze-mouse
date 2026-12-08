"""Сквозной тест всех приложений с виртуальным пользователем (без камеры и окна).

Окна OpenCV подменяются заглушками, камера и MediaPipe — генератором
синтетических точек лица. Проверяется, что весь конвейер работает: калибровка,
тест точности, рисование, клавиатура, игра, управление курсором (без
реального курсора), запись журналов/видео/скриншотов и построение отчёта.

Запуск отдельно (≈1.5 мин):  pytest -m slow tests/test_end_to_end.py
"""
import json
import os

import cv2
import pytest

pytestmark = pytest.mark.slow


@pytest.fixture()
def headless(monkeypatch, tmp_path):
    for name in ("imshow", "namedWindow", "setWindowProperty", "moveWindow", "destroyWindow", "destroyAllWindows"):
        monkeypatch.setattr(cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a: -1)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a: 1.0)
    monkeypatch.setenv("GAZEMOUSE_HOME", str(tmp_path / "home"))
    return tmp_path


def test_full_pipeline(headless, monkeypatch):
    import importlib

    import gazemouse.config as config

    importlib.reload(config)
    monkeypatch.setattr(config, "PROFILE_PATH", headless / "home" / "calibration.json")
    import gazemouse.engine as engine_mod
    from gazemouse.apps import calibrate as cal_mod

    monkeypatch.setattr(engine_mod, "PROFILE_PATH", headless / "home" / "calibration.json")
    monkeypatch.setattr(cal_mod, "PROFILE_PATH", headless / "home" / "calibration.json")

    from tests.virtual_user import FakeCamera, FakeTracker, VirtualUser

    screen = (1920, 1080)
    user = VirtualUser(screen)
    monkeypatch.setattr(engine_mod, "Camera", lambda *a, **k: FakeCamera(user))
    monkeypatch.setattr(engine_mod, "FaceTracker", lambda: FakeTracker(user))

    from gazemouse.apps.accuracy import AccuracyTest
    from gazemouse.apps.desktop import run_desktop
    from gazemouse.apps.draw import DrawApp
    from gazemouse.apps.game import GameApp
    from gazemouse.apps.keyboard import KeyboardApp
    from gazemouse.config import Config
    from gazemouse.recorder import Session
    from gazemouse.report import build_report

    cfg = Config(calib_settle_s=0.4, calib_collect_s=0.5)
    session = Session(headless / "sessions", name="e2e")
    eng = engine_mod.GazeEngine(cfg, session)
    user.engine = eng

    model = cal_mod.run_calibration(eng, screen, auto=True)
    assert model is not None and (headless / "home" / "calibration.json").exists()

    AccuracyTest.SHOW_S, AccuracyTest.COLLECT_S = 1.2, 0.6
    acc = AccuracyTest(eng, screen).run()
    assert acc["report"]["n"] >= 12

    t = __import__("time").perf_counter() - user.t0
    user.winks = [(t + 1.0, 0.5, "left"), (t + 2.5, 0.5, "right"), (t + 4.0, 0.7, "both")]
    DrawApp(eng, screen, time_limit=6).run()
    KeyboardApp(eng, screen, time_limit=5).run()
    GameApp(eng, screen, time_limit=6).run()
    t = __import__("time").perf_counter() - user.t0
    user.winks = [(t + 1.0, 0.5, "left")]
    stats = run_desktop(eng, screen, time_limit=4, dry_run=True, record_screen=False)
    assert stats["left_click"] >= 1
    eng.close()
    session.close()

    sdir = session.dir
    for f in ("frames.csv", "events.csv", "calibration.json", "accuracy.json", "game.json", "typing.json",
              "draw.json", "desktop.json", "video_calibration.mp4", "video_accuracy.mp4", "video_hud.mp4"):
        assert (sdir / f).exists(), f
    assert list((sdir / "screenshots").glob("*calibration_result.png"))
    ev = (sdir / "events.csv").read_text(encoding="utf-8")
    assert "left_click" in ev and "right_click" in ev and "double_click" in ev
    rep = build_report(sdir)
    assert rep.exists()
    for p in ("calibration.png", "accuracy.png", "trajectory.png", "jitter.png", "ear_blinks.png", "latency.png"):
        assert (sdir / "plots" / p).exists(), p
    json.loads((sdir / "accuracy.json").read_text(encoding="utf-8"))
    os.environ.pop("GAZEMOUSE_HOME", None)
