"""Управление системным курсором и кликами.

* Windows — напрямую через WinAPI (ctypes, без сторонних библиотек):
  ``SetCursorPos`` + ``SendInput``. Процесс помечается как DPI-aware, чтобы
  координаты совпадали с физическими пикселями при масштабе 125/150 %.
* Linux — через ``pynput`` (X11), запасной вариант — ``xdotool``.
* ``DryRunMouse`` — ничего не двигает (для тестов и демо-режимов).
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time


def _set_dpi_aware() -> None:
    if not sys.platform.startswith("win"):
        return
    import ctypes

    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE
    except Exception:  # noqa: BLE001
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass


def screen_size() -> tuple[int, int]:
    """Размер основного экрана в физических пикселях."""
    if sys.platform.startswith("win"):
        import ctypes

        _set_dpi_aware()
        u = ctypes.windll.user32
        return int(u.GetSystemMetrics(0)), int(u.GetSystemMetrics(1))
    try:
        from screeninfo import get_monitors

        m = next((m for m in get_monitors() if getattr(m, "is_primary", False)), None) or get_monitors()[0]
        return int(m.width), int(m.height)
    except Exception:  # noqa: BLE001
        pass
    if shutil.which("xdpyinfo"):
        out = subprocess.run(["xdpyinfo"], capture_output=True, text=True).stdout
        for line in out.splitlines():
            if "dimensions:" in line:
                w, h = line.split()[1].split("x")
                return int(w), int(h)
    return 1920, 1080


def screen_width_cm() -> float | None:
    """Физическая ширина экрана (Windows: GetDeviceCaps HORZSIZE)."""
    if not sys.platform.startswith("win"):
        return None
    try:
        import ctypes

        hdc = ctypes.windll.user32.GetDC(0)
        mm = ctypes.windll.gdi32.GetDeviceCaps(hdc, 4)  # HORZSIZE
        ctypes.windll.user32.ReleaseDC(0, hdc)
        return mm / 10.0 if mm > 50 else None
    except Exception:  # noqa: BLE001
        return None


class BaseMouse:
    def move(self, x: float, y: float) -> None: ...
    def click(self, button: str = "left") -> None: ...

    def double_click(self) -> None:
        self.click("left")
        time.sleep(0.06)
        self.click("left")

    def position(self) -> tuple[int, int]:
        return 0, 0


class DryRunMouse(BaseMouse):
    def __init__(self) -> None:
        self.pos = (0, 0)
        self.clicks: list[tuple[str, tuple[int, int]]] = []

    def move(self, x: float, y: float) -> None:
        self.pos = (int(x), int(y))

    def click(self, button: str = "left") -> None:
        self.clicks.append((button, self.pos))

    def position(self) -> tuple[int, int]:
        return self.pos


class WindowsMouse(BaseMouse):
    LEFTDOWN, LEFTUP, RIGHTDOWN, RIGHTUP = 0x0002, 0x0004, 0x0008, 0x0010

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        _set_dpi_aware()
        self.ct = ctypes
        self.user32 = ctypes.windll.user32

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                        ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong))]

        class _U(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("pad", ctypes.c_byte * 32)]

        class INPUT(ctypes.Structure):
            _fields_ = [("type", wintypes.DWORD), ("u", _U)]

        self.MOUSEINPUT, self.INPUT = MOUSEINPUT, INPUT

    def _send(self, flags: int) -> None:
        inp = self.INPUT(type=0)  # INPUT_MOUSE
        inp.u.mi = self.MOUSEINPUT(0, 0, 0, flags, 0, None)
        self.user32.SendInput(1, self.ct.byref(inp), self.ct.sizeof(self.INPUT))

    def move(self, x: float, y: float) -> None:
        self.user32.SetCursorPos(int(round(x)), int(round(y)))

    def click(self, button: str = "left") -> None:
        down, up = (self.LEFTDOWN, self.LEFTUP) if button == "left" else (self.RIGHTDOWN, self.RIGHTUP)
        self._send(down)
        time.sleep(0.02)
        self._send(up)

    def position(self) -> tuple[int, int]:
        from ctypes import wintypes

        pt = wintypes.POINT()
        self.user32.GetCursorPos(self.ct.byref(pt))
        return pt.x, pt.y


class PynputMouse(BaseMouse):
    def __init__(self) -> None:
        from pynput.mouse import Button, Controller

        self.c, self.Button = Controller(), Button

    def move(self, x: float, y: float) -> None:
        self.c.position = (int(x), int(y))

    def click(self, button: str = "left") -> None:
        self.c.click(self.Button.left if button == "left" else self.Button.right)

    def position(self) -> tuple[int, int]:
        x, y = self.c.position
        return int(x), int(y)


class XdotoolMouse(BaseMouse):
    def move(self, x: float, y: float) -> None:
        subprocess.Popen(["xdotool", "mousemove", str(int(x)), str(int(y))])

    def click(self, button: str = "left") -> None:
        subprocess.Popen(["xdotool", "click", "1" if button == "left" else "3"])


def create_mouse(dry_run: bool = False) -> BaseMouse:
    if dry_run:
        return DryRunMouse()
    if sys.platform.startswith("win"):
        return WindowsMouse()
    try:
        return PynputMouse()
    except Exception:  # noqa: BLE001
        if shutil.which("xdotool"):
            return XdotoolMouse()
    print("[mouse] нет доступа к управлению курсором (установите pynput или xdotool) — режим без движения")
    return DryRunMouse()
