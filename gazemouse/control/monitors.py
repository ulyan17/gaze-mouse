"""Мониторы и виртуальный рабочий стол.

Внутреннее соглашение программы: все экранные координаты — **физические
пиксели виртуального рабочего стола** (те же, что принимает Win32 SendInput
при осведомлённости о DPI и X11). Координаты дополнительного монитора могут
быть отрицательными (монитор слева или сверху от основного).

Модель взгляда обучается на одном выбранном мониторе и выдаёт координаты в
его локальной системе ``0…w, 0…h``; перевод в глобальные — сложением с
началом монитора.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass


@dataclass
class Monitor:
    id: str
    name: str
    x: int
    y: int
    width: int
    height: int
    scale: float = 1.0       # масштаб интерфейса ОС (1.0 = 100 %, 1.5 = 150 %)
    primary: bool = False

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.x + self.width, self.y + self.height

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.width and self.y <= y < self.y + self.height

    def to_global(self, lx: float, ly: float) -> tuple[float, float]:
        return self.x + lx, self.y + ly

    def to_local(self, gx: float, gy: float) -> tuple[float, float]:
        return gx - self.x, gy - self.y

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Monitor":
        return cls(**{k: d[k] for k in ("id", "name", "x", "y", "width", "height", "scale", "primary") if k in d})

    def describe(self) -> str:
        return f"{self.name}: {self.width}×{self.height}, масштаб {self.scale * 100:.0f} %" + (" (основной)" if self.primary else "")


class VirtualDesktop:
    def __init__(self, monitors: list[Monitor]) -> None:
        if not monitors:
            monitors = [Monitor("default", "Экран", 0, 0, 1920, 1080, 1.0, True)]
        self.monitors = monitors

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return (min(m.x for m in self.monitors), min(m.y for m in self.monitors),
                max(m.x + m.width for m in self.monitors), max(m.y + m.height for m in self.monitors))

    @property
    def primary(self) -> Monitor:
        return next((m for m in self.monitors if m.primary), self.monitors[0])

    def by_id(self, mid: str) -> Monitor | None:
        return next((m for m in self.monitors if m.id == mid), None)

    def monitor_at(self, x: float, y: float) -> Monitor | None:
        return next((m for m in self.monitors if m.contains(x, y)), None)

    def clamp(self, x: float, y: float) -> tuple[float, float]:
        """Ограничить точку ближайшим монитором (между мониторами бывают «дыры»)."""
        if self.monitor_at(x, y) is not None:
            return x, y
        best, bd = None, float("inf")
        for m in self.monitors:
            cx = min(max(x, m.x), m.x + m.width - 1)
            cy = min(max(y, m.y), m.y + m.height - 1)
            d = (cx - x) ** 2 + (cy - y) ** 2
            if d < bd:
                best, bd = (cx, cy), d
        return best


# ----------------------------------------------------------------------
def ensure_dpi_awareness() -> None:
    """Windows: включить осведомлённость о DPI для каждого монитора (физические пиксели)."""
    if not sys.platform.startswith("win"):
        return
    import ctypes

    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
        return
    except Exception:  # noqa: BLE001
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:  # noqa: BLE001
            pass


def _windows_monitors() -> list[Monitor]:
    import ctypes
    from ctypes import wintypes

    ensure_dpi_awareness()

    class MONITORINFOEXW(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                    ("dwFlags", wintypes.DWORD), ("szDevice", wintypes.WCHAR * 32)]

    out: list[Monitor] = []
    user32 = ctypes.windll.user32
    try:
        shcore = ctypes.windll.shcore
    except Exception:  # noqa: BLE001
        shcore = None
    PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)

    def cb(hmon, hdc, lprect, lparam):
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcMonitor
            scale = 1.0
            if shcore is not None:
                dx, dy = wintypes.UINT(), wintypes.UINT()
                if shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0:
                    scale = dx.value / 96.0
            out.append(Monitor(info.szDevice, info.szDevice.replace("\\\\.\\", ""), r.left, r.top,
                               r.right - r.left, r.bottom - r.top, scale, bool(info.dwFlags & 1)))
        return True

    user32.EnumDisplayMonitors(None, None, PROC(cb), 0)
    return out


def monitors_from_qt(screens) -> list[Monitor]:
    """Мониторы из QScreen. В Qt 6 левый верхний угол экрана хранится в «родных» пикселях,
    а размер — в логических; физический размер = логический × devicePixelRatio."""
    out = []
    for i, s in enumerate(screens):
        g = s.geometry()
        dpr = float(s.devicePixelRatio())
        out.append(Monitor(s.name() or f"screen{i}", s.name() or f"Экран {i + 1}", g.x(), g.y(),
                           int(round(g.width() * dpr)), int(round(g.height() * dpr)), dpr, i == 0))
    return out


def _xrandr_monitors() -> list[Monitor]:
    if not shutil.which("xrandr"):
        return []
    try:
        txt = subprocess.run(["xrandr", "--listmonitors"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in txt.splitlines()[1:]:
        # " 0: +*eDP-1 1920/344x1080/194+0+0  eDP-1"
        parts = line.split()
        if len(parts) < 3:
            continue
        geo = parts[2]
        try:
            wpart, rest = geo.split("x", 1)
            w = int(wpart.split("/")[0])
            hpart, x, y = rest.split("+")
            h = int(hpart.split("/")[0])
            name = parts[-1]
            out.append(Monitor(name, name, int(x), int(y), w, h, 1.0, "*" in parts[1]))
        except ValueError:
            continue
    return out


def enumerate_monitors() -> list[Monitor]:
    try:
        if sys.platform.startswith("win"):
            mons = _windows_monitors()
            if mons:
                return mons
        try:
            from PySide6.QtGui import QGuiApplication

            if QGuiApplication.instance() is not None:
                mons = monitors_from_qt(QGuiApplication.screens())
                if mons:
                    return mons
        except Exception:  # noqa: BLE001
            pass
        mons = _xrandr_monitors()
        if mons:
            return mons
    except Exception:  # noqa: BLE001
        pass
    return [Monitor("default", "Экран", 0, 0, 1920, 1080, 1.0, True)]
