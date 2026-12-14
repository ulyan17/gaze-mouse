"""Передача событий мыши и клавиатуры операционной системе.

* :class:`Win32Backend` — ``SendInput`` с ``MOUSEEVENTF_ABSOLUTE |
  MOUSEEVENTF_VIRTUALDESK`` (весь виртуальный рабочий стол, в том числе
  отрицательные координаты), колесо и горизонтальное колесо, ввод Unicode-
  символов. Каждое событие помечается ``dwExtraInfo = GAZE_SIGNATURE``, чтобы
  собственные синтетические события можно было отличить от физической мыши.
* :class:`X11Backend` — расширение XTest через ``ctypes`` (без сторонних
  пакетов). Работает в сеансе X11.
* :class:`YdotoolBackend` — **экспериментально** для Wayland: утилита
  ``ydotool`` с демоном ``ydotoold``, которым пользователь сам разрешил доступ
  к ``/dev/uinput``. Ограничения безопасности Wayland программа не обходит.
* :class:`RecordingBackend` — тестовый: ничего не передаёт ОС, только
  записывает события. Используется в автоматических тестах и при разработке.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

GAZE_SIGNATURE = 0x47415A45  # «GAZE»


class MouseBackend:
    name = "base"
    real = False                  # True — события уходят в операционную систему
    supports_hscroll = False
    supports_text = False

    def __init__(self) -> None:
        self.pressed: set[str] = set()
        self._lock = threading.RLock()
        self.last_move_t = 0.0

    # --- примитивы ----------------------------------------------------------
    def _move(self, x: int, y: int) -> None:
        raise NotImplementedError

    def _button(self, button: str, down: bool) -> None:
        raise NotImplementedError

    def _scroll(self, dy: int, dx: int) -> None:
        raise NotImplementedError

    def position(self) -> tuple[int, int] | None:
        return None

    # --- общий интерфейс -----------------------------------------------------
    def move(self, x: float, y: float) -> None:
        with self._lock:
            self._move(int(round(x)), int(round(y)))
            self.last_move_t = time.perf_counter()

    def button(self, button: str, down: bool) -> None:
        with self._lock:
            self._button(button, down)
            if down:
                self.pressed.add(button)
            else:
                self.pressed.discard(button)

    def click(self, button: str = "left", count: int = 1) -> None:
        for i in range(count):
            self.button(button, True)
            time.sleep(0.015)
            self.button(button, False)
            if i + 1 < count:
                time.sleep(0.06)

    def scroll(self, dy: int = 0, dx: int = 0) -> None:
        with self._lock:
            self._scroll(int(dy), int(dx) if self.supports_hscroll else 0)

    def release_all(self) -> None:
        """Отпустить все нажатые кнопки (ошибка, остановка, выход из программы)."""
        with self._lock:
            for b in list(self.pressed):
                try:
                    self._button(b, False)
                except Exception:  # noqa: BLE001
                    pass
            self.pressed.clear()

    def type_text(self, text: str) -> None:
        raise NotImplementedError("ввод текста в другие приложения не поддерживается")

    def key(self, name: str) -> None:
        raise NotImplementedError

    def close(self) -> None:
        self.release_all()


@dataclass
class RecordedEvent:
    t: float
    kind: str
    args: tuple = field(default_factory=tuple)


class RecordingBackend(MouseBackend):
    """Тестовый бэкенд: не воздействует на систему."""

    name = "recording"
    supports_hscroll = True
    supports_text = True

    def __init__(self, start=(0, 0)) -> None:
        super().__init__()
        self.pos = (int(start[0]), int(start[1]))
        self.events: list[RecordedEvent] = []
        self.typed: list[str] = []

    def _move(self, x, y):
        self.pos = (x, y)
        self.events.append(RecordedEvent(time.perf_counter(), "move", (x, y)))

    def _button(self, button, down):
        self.events.append(RecordedEvent(time.perf_counter(), "down" if down else "up", (button, self.pos)))

    def _scroll(self, dy, dx):
        self.events.append(RecordedEvent(time.perf_counter(), "scroll", (dy, dx)))

    def position(self):
        return self.pos

    def type_text(self, text: str) -> None:
        self.typed.append(text)

    def key(self, name: str) -> None:
        self.typed.append(f"<{name}>")

    # удобства для тестов
    def clicks(self) -> list[tuple[str, tuple[int, int]]]:
        out = []
        for e in self.events:
            if e.kind == "up":
                out.append(e.args)
        return out


# ----------------------------------------------------------------------
# Windows
def win32_structs():
    """Структуры INPUT для SendInput. Используются типы фиксированного размера (LONG/DWORD = 32 бита,
    WORD = 16 бит, ULONG_PTR = размер указателя), поэтому раскладка совпадает с Windows и проверяется
    тестами на любой ОС: sizeof(INPUT) = 40 байт в 64-битном процессе."""
    LONG, DWORD, WORD, ULONG_PTR = ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint16, ctypes.c_size_t

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", LONG), ("dy", LONG), ("mouseData", DWORD), ("dwFlags", DWORD), ("time", DWORD),
                    ("dwExtraInfo", ULONG_PTR)]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", WORD), ("wScan", WORD), ("dwFlags", DWORD), ("time", DWORD), ("dwExtraInfo", ULONG_PTR)]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", DWORD), ("wParamL", WORD), ("wParamH", WORD)]

    class _U(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", DWORD), ("u", _U)]

    return MOUSEINPUT, KEYBDINPUT, INPUT


def normalized_absolute(x: float, y: float, virtual: tuple[int, int, int, int]) -> tuple[int, int]:
    """Пиксель виртуального рабочего стола → нормированные координаты 0…65535 (MOUSEEVENTF_VIRTUALDESK)."""
    vx, vy, vw, vh = virtual
    return (int(round((x - vx) * 65535 / max(vw - 1, 1))), int(round((y - vy) * 65535 / max(vh - 1, 1))))


class Win32Backend(MouseBackend):
    name = "win32"
    real = True
    supports_hscroll = True
    supports_text = True

    MOVE, LEFTDOWN, LEFTUP, RIGHTDOWN, RIGHTUP = 0x0001, 0x0002, 0x0004, 0x0008, 0x0010
    MIDDLEDOWN, MIDDLEUP, WHEEL, HWHEEL, VIRTUALDESK, ABSOLUTE = 0x0020, 0x0040, 0x0800, 0x1000, 0x4000, 0x8000
    KEYUP, UNICODE = 0x0002, 0x0004
    VK = {"backspace": 0x08, "enter": 0x0D, "tab": 0x09, "escape": 0x1B, "delete": 0x2E,
          "left": 0x25, "right": 0x27, "ctrl": 0x11}

    def __init__(self) -> None:
        super().__init__()
        from ctypes import wintypes

        from .monitors import ensure_dpi_awareness

        ensure_dpi_awareness()
        MOUSEINPUT, KEYBDINPUT, INPUT = win32_structs()
        self.MOUSEINPUT, self.KEYBDINPUT, self.INPUT = MOUSEINPUT, KEYBDINPUT, INPUT
        self.user32 = ctypes.windll.user32
        self.user32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int]
        self.user32.SendInput.restype = ctypes.c_uint
        self.wintypes = wintypes

    def _virtual(self) -> tuple[int, int, int, int]:
        g = self.user32.GetSystemMetrics
        return g(76), g(77), max(g(78), 1), max(g(79), 1)   # SM_X/YVIRTUALSCREEN, SM_CX/CYVIRTUALSCREEN

    def _send_mouse(self, flags: int, dx: int = 0, dy: int = 0, data: int = 0) -> None:
        inp = self.INPUT(type=0)
        inp.u.mi = self.MOUSEINPUT(dx, dy, ctypes.c_uint32(data).value, flags, 0, GAZE_SIGNATURE)
        self.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(self.INPUT))

    def _move(self, x, y):
        nx, ny = normalized_absolute(x, y, self._virtual())
        self._send_mouse(self.MOVE | self.ABSOLUTE | self.VIRTUALDESK, nx, ny)
        pos = self.position()
        if pos is not None and (abs(pos[0] - x) > 1 or abs(pos[1] - y) > 1):
            self.user32.SetCursorPos(x, y)  # уточнение после округления нормированных координат

    def _button(self, button, down):
        flags = {("left", True): self.LEFTDOWN, ("left", False): self.LEFTUP,
                 ("right", True): self.RIGHTDOWN, ("right", False): self.RIGHTUP,
                 ("middle", True): self.MIDDLEDOWN, ("middle", False): self.MIDDLEUP}[(button, down)]
        self._send_mouse(flags)

    def _scroll(self, dy, dx):
        if dy:
            self._send_mouse(self.WHEEL, data=int(dy) * 120)
        if dx:
            self._send_mouse(self.HWHEEL, data=int(dx) * 120)

    def position(self):
        pt = self.wintypes.POINT()
        if self.user32.GetCursorPos(ctypes.byref(pt)):
            return pt.x, pt.y
        return None

    def _send_key(self, vk: int = 0, scan: int = 0, flags: int = 0) -> None:
        inp = self.INPUT(type=1)
        inp.u.ki = self.KEYBDINPUT(vk, scan, flags, 0, GAZE_SIGNATURE)
        self.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(self.INPUT))

    def type_text(self, text: str) -> None:
        for ch in text:
            if ch == "\n":
                self.key("enter")
                continue
            data = ch.encode("utf-16-le")
            for i in range(0, len(data), 2):
                code = int.from_bytes(data[i:i + 2], "little")
                self._send_key(0, code, self.UNICODE)
                self._send_key(0, code, self.UNICODE | self.KEYUP)

    def key(self, name: str) -> None:
        vk = self.VK[name]
        self._send_key(vk)
        self._send_key(vk, flags=self.KEYUP)


# ----------------------------------------------------------------------
# Linux X11
class X11Backend(MouseBackend):
    name = "x11"
    real = True
    supports_hscroll = True

    def __init__(self, display: str | None = None) -> None:
        super().__init__()
        self.x11 = ctypes.CDLL("libX11.so.6")
        self.xtst = ctypes.CDLL("libXtst.so.6")
        self.x11.XInitThreads()
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        self.x11.XDefaultRootWindow.restype = ctypes.c_ulong
        self.x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        self.x11.XFlush.argtypes = [ctypes.c_void_p]
        self.x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        self.x11.XQueryPointer.argtypes = [ctypes.c_void_p, ctypes.c_ulong] + [ctypes.c_void_p] * 7
        self.xtst.XTestFakeMotionEvent.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ulong]
        self.xtst.XTestFakeButtonEvent.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_ulong]
        self.d = self.x11.XOpenDisplay(display.encode() if display else None)
        if not self.d:
            raise OSError("не удалось подключиться к X-серверу")
        self.root = self.x11.XDefaultRootWindow(self.d)
        self.supports_text = shutil.which("xdotool") is not None

    def _move(self, x, y):
        self.xtst.XTestFakeMotionEvent(self.d, -1, int(x), int(y), 0)
        self.x11.XFlush(self.d)

    def _button(self, button, down):
        code = {"left": 1, "middle": 2, "right": 3}[button]
        self.xtst.XTestFakeButtonEvent(self.d, code, 1 if down else 0, 0)
        self.x11.XFlush(self.d)

    def _scroll(self, dy, dx):
        # кнопки 4/5 — колесо вверх/вниз, 6/7 — влево/вправо; положительный dy — прокрутка вверх
        for code, n in ((4 if dy > 0 else 5, abs(dy)), (6 if dx < 0 else 7, abs(dx))):
            for _ in range(n):
                self.xtst.XTestFakeButtonEvent(self.d, code, 1, 0)
                self.xtst.XTestFakeButtonEvent(self.d, code, 0, 0)
        self.x11.XFlush(self.d)

    def position(self):
        root, child = ctypes.c_ulong(), ctypes.c_ulong()
        rx, ry, wx, wy = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        mask = ctypes.c_uint()
        ok = self.x11.XQueryPointer(self.d, self.root, ctypes.byref(root), ctypes.byref(child), ctypes.byref(rx),
                                    ctypes.byref(ry), ctypes.byref(wx), ctypes.byref(wy), ctypes.byref(mask))
        return (rx.value, ry.value) if ok else None

    def type_text(self, text: str) -> None:
        if not self.supports_text:
            raise NotImplementedError("для ввода текста в другие программы установите xdotool")
        lines = text.split("\n")
        for i, part in enumerate(lines):
            if part:
                subprocess.run(["xdotool", "type", "--clearmodifiers", "--", part], timeout=10, check=False)
            if i < len(lines) - 1:
                self.key("enter")

    def key(self, name: str) -> None:
        keys = {"backspace": "BackSpace", "enter": "Return", "tab": "Tab", "escape": "Escape", "delete": "Delete"}
        if shutil.which("xdotool"):
            subprocess.run(["xdotool", "key", keys.get(name, name)], timeout=5, check=False)

    def close(self) -> None:
        super().close()
        if self.d:
            self.x11.XCloseDisplay(self.d)
            self.d = None


class YdotoolBackend(MouseBackend):
    """Экспериментально: Wayland через ydotool (требуется запущенный ydotoold и доступ к /dev/uinput)."""

    name = "ydotool"
    real = True

    def _run(self, *args: str) -> None:
        subprocess.run(["ydotool", *args], timeout=2, check=False, capture_output=True)

    def _move(self, x, y):
        self._run("mousemove", "--absolute", "-x", str(int(x)), "-y", str(int(y)))

    def _button(self, button, down):
        code = {"left": 0x00, "right": 0x01, "middle": 0x02}[button]
        self._run("click", hex((0x40 if down else 0x80) | code))

    def _scroll(self, dy, dx):
        self._run("mousemove", "--wheel", "-x", str(int(dx)), "-y", str(int(dy)))


# ----------------------------------------------------------------------
@dataclass
class BackendInfo:
    backend: MouseBackend
    session: str
    message: str
    verified: bool


def session_type() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    st = os.environ.get("XDG_SESSION_TYPE", "").lower()
    if st == "wayland" or (os.environ.get("WAYLAND_DISPLAY") and not st == "x11"):
        return "wayland"
    if os.environ.get("DISPLAY"):
        return "x11"
    return "unknown"


def create_backend(kind: str = "auto") -> BackendInfo:
    """Выбрать бэкенд. ``kind``: auto | recording | win32 | x11 | ydotool."""
    if kind == "recording":
        return BackendInfo(RecordingBackend(), session_type(), "Тестовый режим: курсор не перемещается", True)
    sess = session_type()
    try:
        if kind in ("auto", "win32") and sess == "windows":
            return BackendInfo(Win32Backend(), sess, "Windows: SendInput", False)
        if kind in ("auto", "x11") and sess == "x11":
            return BackendInfo(X11Backend(), sess, "Linux X11: XTest", True)
        if kind in ("auto", "ydotool") and sess == "wayland":
            if shutil.which("ydotool"):
                return BackendInfo(YdotoolBackend(), sess,
                                   "Wayland: экспериментальный режим через ydotool (не проверен)", False)
            return BackendInfo(RecordingBackend(), sess,
                               "Wayland: управление курсором недоступно без ydotool. Войдите в сеанс X11 "
                               "или настройте ydotool (см. docs/installation_ru.md). Демонстрации внутри "
                               "программы работают.", False)
    except Exception as exc:  # noqa: BLE001
        return BackendInfo(RecordingBackend(), sess, f"Управление курсором недоступно ({exc.__class__.__name__}); "
                                                     "работает только демонстрационный режим", False)
    return BackendInfo(RecordingBackend(), sess, "Управление курсором в этой системе не поддерживается", False)
