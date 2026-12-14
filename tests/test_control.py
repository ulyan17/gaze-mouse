import ctypes
import time
from types import SimpleNamespace

import pytest

from gazemouse.config import ControlSettings
from gazemouse.control.actions import DOUBLE, DRAG, LEFT, RIGHT, SCROLL, MouseController
from gazemouse.control.backends import (RecordingBackend, X11Backend, create_backend, normalized_absolute,
                                        win32_structs)
from gazemouse.control.monitors import Monitor, VirtualDesktop, monitors_from_qt


def two_monitors():
    return VirtualDesktop([Monitor("A", "A", 0, 0, 1920, 1080, 1.25, True),
                           Monitor("B", "B", -2560, -200, 2560, 1440, 1.5, False)])


def test_virtual_desktop_negative_coordinates():
    d = two_monitors()
    assert d.bounds == (-2560, -200, 1920, 1240)
    assert d.monitor_at(-100, 100).id == "B"
    assert d.monitor_at(100, 100).id == "A"
    assert d.clamp(500, 1200) == (500, 1079)          # «дыра» под основным монитором — к ближайшему
    assert d.clamp(100, 1200) == (-1, 1200)           # ближе к краю соседнего монитора
    assert d.clamp(-3000, -500) == (-2560, -200)
    m = d.by_id("B")
    assert m.to_global(10, 20) == (-2550, -180) and m.to_local(-2550, -180) == (10, 20)


@pytest.mark.parametrize("dpr", [1.0, 1.25, 1.5, 2.0])
def test_monitors_from_qt_scaling(dpr):
    geo = SimpleNamespace(x=lambda: -1536, y=lambda: 0, width=lambda: int(1920 / dpr) if dpr != 1.25 else 1536,
                          height=lambda: int(1080 / dpr) if dpr != 1.25 else 864)
    scr = SimpleNamespace(geometry=lambda: geo, devicePixelRatio=lambda: dpr, name=lambda: "X")
    m = monitors_from_qt([scr])[0]
    assert m.scale == dpr and abs(m.width - 1920) <= 2 and abs(m.height - 1080) <= 2 and m.x == -1536


def test_win32_input_layout_and_normalization():
    M, K, I = win32_structs()
    assert ctypes.sizeof(I) == (40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28)
    v = (-2560, -200, 4480, 1440)
    assert normalized_absolute(-2560, -200, v) == (0, 0)
    assert normalized_absolute(1919, 1239, v) == (65535, 65535)
    nx, ny = normalized_absolute(0, 0, v)
    assert 0 < nx < 65535 and 0 < ny < 65535


def test_recording_backend_release_all():
    b = RecordingBackend()
    b.button("left", True)
    b.button("right", True)
    b.release_all()
    assert b.pressed == set()
    ups = [e for e in b.events if e.kind == "up"]
    assert {e.args[0] for e in ups} == {"left", "right"}


def test_create_backend_recording():
    info = create_backend("recording")
    assert not info.backend.real and "Тестовый" in info.message


def ctrl(**kw):
    b = RecordingBackend()
    return MouseController(b, VirtualDesktop([Monitor("m", "m", 0, 0, 1920, 1080)]), ControlSettings(**kw)), b


def test_one_shot_armed_action_returns_to_default():
    c, b = ctrl()
    c.arm(RIGHT)
    assert c.perform(LEFT, 100, 100, 0.0).text == "Правый клик"
    assert c.perform(LEFT, 200, 200, 1.0).text == "Левый клик"
    assert b.clicks() == [("right", (100, 100)), ("left", (200, 200))]
    c.arm(DOUBLE)
    c.perform("confirm", 300, 300, 2.0)
    assert [x[0] for x in b.clicks()[-2:]] == ["left", "left"]


def test_drag_and_cancel_release_buttons():
    c, b = ctrl()
    c.arm(DRAG)
    c.perform(LEFT, 100, 100, 0.0)
    assert c.mode == "drag" and "left" in b.pressed
    c.move(500, 500, 0.5)
    c.perform(LEFT, 500, 500, 1.0)
    assert c.mode == "normal" and not b.pressed
    c.arm(DRAG)
    c.perform(LEFT, 100, 100, 2.0)
    c.cancel()
    assert not b.pressed and c.mode == "normal" and c.armed is None


def test_click_flood_protection():
    c, b = ctrl(max_clicks=3, click_window_s=2.0)
    res = [c.perform(LEFT, 10, 10, 0.1 * i) for i in range(5)]
    assert [r.done for r in res] == [True, True, True, False, False]
    assert res[3].flood
    assert c.perform(LEFT, 10, 10, 5.0).done


def test_scroll_mode():
    c, b = ctrl(scroll_speed=1.0)
    c.arm(SCROLL)
    c.perform(LEFT, 960, 540, 0.0)
    assert c.mode == "scroll"
    steps = sum(c.scroll_update(960, 140, 1 / 30) for _ in range(60))   # взгляд выше якоря
    assert steps > 0 and all(e.args[0] > 0 for e in b.events if e.kind == "scroll")
    assert c.scroll_update(960, 560, 1 / 30) == 0                     # в мёртвой зоне — стоп
    c.perform(LEFT, 0, 0, 3.0)
    assert c.mode == "normal"


def test_relative_mode_moves_gradually():
    c, b = ctrl(mode="relative", relative_gain=3.0, relative_deadzone_px=50)
    c.move(960, 540, 0.0)          # первая точка задаёт курсор
    x, y = c.move(1600, 540, 0.033)
    assert 960 < x < 1600
    x2, _ = c.move(1000, 540, 0.066)   # внутри мёртвой зоны от курсора — без движения
    assert x2 == pytest.approx(x, abs=60)


def test_physical_input_detection():
    c, b = ctrl()
    c.move(500, 500, 0.0)
    assert not c.physical_input(0.1)
    b.pos = (900, 100)                 # пользователь сдвинул физическую мышь
    assert c.physical_input(0.2)


def test_x11_backend_under_xvfb(xvfb):
    b = X11Backend(xvfb)
    try:
        b.move(321, 234)
        assert b.position() == (321, 234)
        b.click("left")
        b.scroll(dy=2)
        b.button("left", True)
        b.release_all()
        assert not b.pressed
    finally:
        b.close()


def test_global_hotkey_under_xvfb(xvfb):
    from gazemouse.control.hotkeys import KEYSYM, GlobalHotkey

    fired = []
    hk = GlobalHotkey("F9", lambda: fired.append(1)).start()
    try:
        assert hk.ok
        x11 = ctypes.CDLL("libX11.so.6")
        xtst = ctypes.CDLL("libXtst.so.6")
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XKeysymToKeycode.restype = ctypes.c_ubyte
        xtst.XTestFakeKeyEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
        x11.XFlush.argtypes = [ctypes.c_void_p]
        d = x11.XOpenDisplay(xvfb.encode())
        code = x11.XKeysymToKeycode(d, KEYSYM["F9"])
        xtst.XTestFakeKeyEvent(d, code, 1, 0)
        xtst.XTestFakeKeyEvent(d, code, 0, 0)
        x11.XFlush(d)
        t0 = time.time()
        while not fired and time.time() - t0 < 2:
            time.sleep(0.02)
        assert fired
    finally:
        hk.stop()
