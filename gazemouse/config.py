"""Настройки системы GazeMouse.

Все параметры собраны в одном dataclass и сохраняются в JSON-файл
``config.json`` в папке пользователя (``~/.gazemouse``). Любой параметр можно
переопределить, отредактировав этот файл, — программа подхватит его при
следующем запуске.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP_DIR = Path(os.environ.get("GAZEMOUSE_HOME", Path.home() / ".gazemouse"))
CONFIG_PATH = APP_DIR / "config.json"
PROFILE_PATH = APP_DIR / "calibration.json"
MODEL_PATH = APP_DIR / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)


@dataclass
class Config:
    # --- камера ---
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30

    # --- режим трекинга ---
    # "gaze"   — взгляд (зрачки + поправка на положение головы)
    # "head"   — указка носом (для пользователей, которым трудно фиксировать взгляд)
    # "hybrid" — взгляд + повышенный вес положения головы
    tracking_mode: str = "gaze"

    # --- калибровка ---
    calib_points: int = 9            # 9 (3x3) или 16 (4x4)
    calib_settle_s: float = 0.7      # время на перевод взгляда к точке
    calib_collect_s: float = 1.0     # время сбора отсчётов в точке
    calib_margin: float = 0.08       # отступ точек от края экрана (доля)
    calib_ridge: float = 1e-3        # регуляризация регрессии
    validation_points: int = 5
    target_radius_px: int = 0        # 0 → авто: 1/12 ширины экрана (радиус зоны попадания)
    screen_width_cm: float = 0.0     # 0 → определить автоматически (Windows) или 34.5 см
    viewing_distance_cm: float = 60.0

    # --- фильтрация ---
    filter_type: str = "one_euro"    # "one_euro" | "kalman" | "ema" | "none"
    one_euro_min_cutoff: float = 0.5
    one_euro_beta: float = 0.002
    one_euro_d_cutoff: float = 1.0
    kalman_process_noise: float = 50.0
    kalman_measurement_noise: float = 2500.0
    ema_alpha: float = 0.25
    deadzone_px: float = 18.0        # стабилизация фиксации: мелкие сдвиги игнорируются

    # --- моргания / клики ---
    # "wink"  — левый глаз = ЛКМ, правый глаз = ПКМ, долгое моргание обоими = двойной клик
    # "blink" — только моргания обоими глазами (для тех, кто не может подмигнуть)
    click_scheme: str = "wink"
    ear_close_ratio: float = 0.68    # глаз «закрыт», если EAR < базовой * ratio
    ear_open_ratio: float = 0.80     # гистерезис открытия
    blendshape_close: float = 0.55   # порог блендшейпа eyeBlink (MediaPipe)
    natural_blink_max_s: float = 0.30  # всё короче — естественное моргание, игнорируется
    wink_min_s: float = 0.25
    wink_max_s: float = 1.2
    long_blink_min_s: float = 0.45   # «волевое» моргание обоими глазами
    long_blink_max_s: float = 1.2
    extra_long_blink_s: float = 1.2  # схема blink: 1.2–2.2 с → ПКМ
    pause_blink_s: float = 2.2       # ещё дольше → пауза/продолжить
    double_blink_window_s: float = 1.0
    click_cooldown_s: float = 0.4
    click_lookback_s: float = 0.15   # клик в точке, где был взгляд ДО закрытия глаз

    # --- клик задержкой взгляда (альтернатива морганию) ---
    dwell_click: bool = False
    dwell_time_s: float = 1.2
    dwell_radius_px: float = 45.0

    # --- интерфейс / запись ---
    show_hud: bool = True
    mirror_preview: bool = True
    language: str = "ru"
    sessions_dir: str = "sessions"
    record_screen_fps: int = 12

    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    @classmethod
    def load(cls, path: Path | str = CONFIG_PATH) -> "Config":
        path = Path(path)
        cfg = cls()
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                known = {f.name for f in fields(cls)}
                for k, v in data.items():
                    if k in known:
                        setattr(cfg, k, v)
            except (OSError, json.JSONDecodeError) as exc:  # повреждённый файл не должен ронять программу
                print(f"[config] не удалось прочитать {path}: {exc}; использую значения по умолчанию")
        return cfg

    def save(self, path: Path | str = CONFIG_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
