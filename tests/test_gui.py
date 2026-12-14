"""Проверка интерфейса без дисплея (Qt offscreen) с синтетическим источником и тестовым бэкендом мыши."""
import os
import time
import types

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")
from PySide6.QtCore import QPointF, QRect, QRectF  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def pump(app, sec):
    t = time.perf_counter() + sec
    while time.perf_counter() < t:
        app.processEvents()
        time.sleep(0.01)


@pytest.fixture
def gui(app, tmp_path, monkeypatch):
    monkeypatch.setenv("GAZEMOUSE_HOME", str(tmp_path / "home"))
    from gazemouse.ui.app import apply_theme
    from gazemouse.ui.controller import AppController
    from gazemouse.ui.main_window import MainWindow

    args = types.SimpleNamespace(source="synthetic", backend="recording", camera=None, video=None)
    ctl = AppController(app, args)
    apply_theme(app, ctl.settings.ui)
    win = MainWindow(ctl)
    win.show()
    yield ctl, win
    ctl.shutdown()
    win.close()


def test_main_window_pages(app, gui):
    ctl, win = gui
    pump(app, 1.5)
    assert ctl.snapshot.face_found and ctl.snapshot.app_state == "preview"
    for key, _ in win.PAGES:
        win.show_page(key)
        pump(app, 0.15)
        assert win.stack.currentWidget() is win.pages[key]
    assert not ctl.backend_info.backend.real          # в тестах системный курсор не двигается
    assert "Синтетический" in win.banner.text()


def test_start_control_requires_calibration(app, gui):
    ctl, win = gui
    ctl.start_control()
    pump(app, 0.3)
    assert ctl.snapshot.app_state == "preview"


def test_router_dwell_confirm_and_rearm(app):
    from gazemouse.ui.widgets import ROUTER, DwellButton

    w = QtWidgets.QWidget()
    w.resize(400, 200)
    b = DwellButton("Тест", w, dwell_ms=300)
    b.setGeometry(10, 10, 200, 80)
    w.show()
    pump(app, 0.2)
    hits = []
    b.clicked.connect(lambda: hits.append(1))
    center = QPointF(b.mapToGlobal(b.rect().center()))
    t = 0.0
    while t < 0.5:
        ROUTER.update(center, t)
        t += 0.033
    pump(app, 0.3)
    assert len(hits) == 1
    while t < 1.5:                                   # взгляд остаётся — повторного нажатия нет
        ROUTER.update(center, t)
        t += 0.033
    pump(app, 0.3)
    assert len(hits) == 1
    ROUTER.update(QPointF(5000, 5000), t)            # ушли с кнопки
    assert ROUTER.confirm(center)                    # намеренное моргание — сразу
    pump(app, 0.3)
    assert len(hits) == 2
    w.close()


def test_keyboard_widget_editing_and_external(app, gui):
    from gazemouse.ui.pages.keyboard import KeyboardWidget

    ctl, _ = gui
    kb = KeyboardWidget(ctl)
    for ch in "ПРИВЕТ":
        kb._type(ch)
    kb._control("space")
    for ch in "МИ":
        kb._type(ch)
    assert kb.buf.text == "ПРИВЕТ МИ" or kb.buf.text.upper() == "ПРИВЕТ МИ"
    assert any(s.upper().startswith("МИ") for s in kb.pred.suggest("ми"))
    kb._control("bsw")
    assert kb.buf.text.rstrip().upper() == "ПРИВЕТ"
    kb._control("undo")
    assert kb.buf.text.upper().endswith("МИ")
    ext = KeyboardWidget(ctl, external=True)
    ext._type("Д")
    ext._control("bs")
    assert ctl.backend_info.backend.typed == ["Д", "<backspace>"]


def test_drawing_tracing_score_and_magnifier_math():
    from gazemouse.ui.magnifier import zoom_to_original
    from gazemouse.ui.pages.drawing import shape_points, tracing_score

    c = shape_points("круг", 300, 300, 100)
    perfect = tracing_score(c.copy(), c)
    assert perfect["mean_dev"] == pytest.approx(0, abs=1e-6) and perfect["coverage"] == 1.0
    off = tracing_score(c + 30, c)
    assert off["mean_dev"] > 10
    p = zoom_to_original(QRect(100, 200, 300, 200), QRectF(0, 0, 900, 600), 3.0, QPointF(450, 300))
    assert (p.x(), p.y()) == (250, 300)


def test_settings_page_roundtrip(app, gui):
    ctl, win = gui
    sp = win.pages["settings"]
    w = sp.editors[("dwell", "time_ms")]
    w.setValue(1500)
    s = sp.collect()
    assert s.dwell.time_ms == 1500
    assert s.blink.open_fraction > s.blink.close_fraction


def test_calibration_window_open_cancel(app, gui):
    from gazemouse.ui.calibration_window import CalibrationWindow

    ctl, win = gui
    cw = CalibrationWindow(ctl, 5, False, False)
    cw.show()
    pump(app, 0.5)
    cw._begin()
    pump(app, 1.0)
    assert ctl.snapshot.app_state == "calibration"
    cw._cancel()
    pump(app, 0.5)
    assert ctl.snapshot.app_state == "preview"
