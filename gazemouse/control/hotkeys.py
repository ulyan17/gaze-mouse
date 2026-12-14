"""Глобальная аварийная клавиша, работающая независимо от обработки видео.

Отдельный поток с собственным циклом сообщений:

* Windows — ``RegisterHotKey`` + ``GetMessageW``;
* Linux X11 — ``XGrabKey`` на отдельном подключении к X-серверу.

Обработчик вызывается из этого потока и должен быть потокобезопасным
(модуль безопасности использует блокировку). Если зарегистрировать клавишу не
удалось (занята другой программой, Wayland), ``ok == False`` и интерфейс
сообщает об этом; кнопка «Стоп» и панель управления взглядом работают всегда.
"""
from __future__ import annotations

import ctypes
import sys
import threading
import time
from typing import Callable

VK = {"F9": 0x78, "F8": 0x77, "F7": 0x76, "Pause": 0x13}
KEYSYM = {"F9": 0xFFC6, "F8": 0xFFC5, "F7": 0xFFC4, "Pause": 0xFF13}


class GlobalHotkey:
    def __init__(self, key: str, callback: Callable[[], None]) -> None:
        self.key, self.callback = key, callback
        self.ok = False
        self.message = ""
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        self._tid = 0

    def start(self) -> "GlobalHotkey":
        if sys.platform.startswith("win"):
            target = self._run_windows
        elif sys.platform.startswith("linux"):
            target = self._run_x11
        else:
            self.message = "Глобальная клавиша не поддерживается в этой системе"
            return self
        self._thread = threading.Thread(target=target, name="hotkey", daemon=True)
        self._thread.start()
        self._ready.wait(2.0)
        return self

    def stop(self) -> None:
        self._stop.set()
        if sys.platform.startswith("win") and self._tid:
            ctypes.windll.user32.PostThreadMessageW(self._tid, 0x0012, 0, 0)  # WM_QUIT
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _fire(self) -> None:
        try:
            self.callback()
        except Exception:  # noqa: BLE001 — сбой обработчика не должен убивать поток клавиши
            pass

    def _run_windows(self) -> None:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        self._tid = ctypes.windll.kernel32.GetCurrentThreadId()
        MOD_NOREPEAT = 0x4000
        self.ok = bool(user32.RegisterHotKey(None, 1, MOD_NOREPEAT, VK[self.key]))
        self.message = "" if self.ok else f"Клавиша {self.key} занята другой программой"
        self._ready.set()
        if not self.ok:
            return
        msg = wintypes.MSG()
        try:
            while not self._stop.is_set() and user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == 0x0312:  # WM_HOTKEY
                    self._fire()
        finally:
            user32.UnregisterHotKey(None, 1)

    def _run_x11(self) -> None:
        try:
            x11 = ctypes.CDLL("libX11.so.6")
        except OSError:
            self.message = "Глобальная клавиша недоступна (нет libX11)"
            self._ready.set()
            return
        x11.XInitThreads()
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XDefaultRootWindow.restype = ctypes.c_ulong
        x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XKeysymToKeycode.restype = ctypes.c_ubyte
        x11.XGrabKey.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint, ctypes.c_ulong, ctypes.c_int,
                                 ctypes.c_int, ctypes.c_int]
        x11.XPending.argtypes = [ctypes.c_void_p]
        x11.XNextEvent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        d = x11.XOpenDisplay(None)
        if not d:
            self.message = "Глобальная клавиша недоступна (нет подключения к X11; в Wayland не поддерживается)"
            self._ready.set()
            return
        root = x11.XDefaultRootWindow(d)
        code = x11.XKeysymToKeycode(d, KEYSYM[self.key])
        AnyModifier, GrabModeAsync = 1 << 15, 1
        x11.XGrabKey(d, code, AnyModifier, root, 1, GrabModeAsync, GrabModeAsync)
        x11.XSync(d, 0)
        self.ok = bool(code)
        self._ready.set()
        ev = ctypes.create_string_buffer(192)
        try:
            while not self._stop.is_set():
                while x11.XPending(d):
                    x11.XNextEvent(d, ev)
                    etype = int.from_bytes(ev.raw[:4], sys.byteorder, signed=True)
                    if etype == 2:  # KeyPress
                        self._fire()
                time.sleep(0.03)
        finally:
            x11.XCloseDisplay(d)
