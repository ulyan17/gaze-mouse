"""Пути к пользовательским данным, ресурсам и модели MediaPipe.

Пользовательские данные (настройки, профили, результаты исследований) хранятся
вне каталога программы, чтобы не попасть в Git и не потеряться при обновлении:

* Windows — ``%APPDATA%\\GazeMouse``;
* Linux — ``$XDG_DATA_HOME/gazemouse`` (по умолчанию ``~/.local/share/gazemouse``);
* переопределение — переменная окружения ``GAZEMOUSE_HOME``.

Ресурсы и модель ищутся относительно пакета, а в сборке PyInstaller —
относительно ``sys._MEIPASS``. Абсолютных путей разработчика нет.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

MODEL_FILENAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_MIN_BYTES = 1_000_000  # файл заметно меньше — недокачан или это страница ошибки


def package_dir() -> Path:
    return Path(__file__).resolve().parent


def project_dir() -> Path:
    """Корень проекта (при запуске из исходников) или каталог сборки."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return package_dir().parent


def resource_dir() -> Path:
    return package_dir() / "resources"


def user_data_dir() -> Path:
    env = os.environ.get("GAZEMOUSE_HOME")
    if env:
        base = Path(env)
    elif sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "GazeMouse"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / "GazeMouse"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "gazemouse"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _sub(name: str) -> Path:
    p = user_data_dir() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def settings_path() -> Path:
    return user_data_dir() / "settings.json"


def profiles_dir() -> Path:
    return _sub("profiles")


def research_dir() -> Path:
    return _sub("research")


def logs_dir() -> Path:
    return _sub("logs")


def exports_dir() -> Path:
    """Каталог для сохранённых текстов и рисунков пользователя."""
    docs = Path.home() / "Documents"
    base = docs / "GazeMouse" if docs.exists() else user_data_dir() / "exports"
    base.mkdir(parents=True, exist_ok=True)
    return base


def model_candidates() -> list[Path]:
    """Места поиска модели FaceLandmarker в порядке приоритета."""
    out: list[Path] = []
    env = os.environ.get("GAZEMOUSE_MODEL")
    if env:
        out.append(Path(env))
    out += [
        project_dir() / "models" / MODEL_FILENAME,
        package_dir() / "models" / MODEL_FILENAME,
        user_data_dir() / "models" / MODEL_FILENAME,
    ]
    return out


def find_model() -> Path | None:
    for p in model_candidates():
        try:
            if p.is_file() and p.stat().st_size >= MODEL_MIN_BYTES:
                return p
        except OSError:
            continue
    return None
