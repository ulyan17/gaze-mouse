"""Звуковая обратная связь: короткие тоны, сгенерированные программой (без файлов в репозитории)."""
from __future__ import annotations

import math
import struct
import tempfile
import wave
from pathlib import Path

TONES = {
    "click": [(880, 0.06)],
    "point": [(660, 0.05), (990, 0.07)],
    "success": [(660, 0.08), (880, 0.08), (1320, 0.12)],
    "warn": [(330, 0.18)],
    "tick": [(1000, 0.03)],
    "stop": [(440, 0.1), (330, 0.14)],
}


def _write_wav(path: Path, parts, rate: int = 22050, volume: float = 0.35) -> None:
    frames = bytearray()
    for freq, dur in parts:
        n = int(rate * dur)
        for i in range(n):
            env = min(1.0, i / (0.005 * rate), (n - i) / (0.01 * rate))
            frames += struct.pack("<h", int(32767 * volume * env * math.sin(2 * math.pi * freq * i / rate)))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))


class Sounds:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._effects = {}
        self._dir = Path(tempfile.mkdtemp(prefix="gazemouse_snd_"))
        try:
            from PySide6.QtCore import QUrl
            from PySide6.QtMultimedia import QSoundEffect

            for name, parts in TONES.items():
                p = self._dir / f"{name}.wav"
                _write_wav(p, parts)
                e = QSoundEffect()
                e.setSource(QUrl.fromLocalFile(str(p)))
                e.setVolume(0.6)
                self._effects[name] = e
        except Exception:  # noqa: BLE001 — без мультимедиа работаем молча или с системным сигналом
            self._effects = {}

    def play(self, name: str) -> None:
        if not self.enabled:
            return
        e = self._effects.get(name)
        if e is not None:
            e.play()
        else:
            try:
                from PySide6.QtWidgets import QApplication

                QApplication.beep()
            except Exception:  # noqa: BLE001
                pass
