"""Настройки программы с проверкой типов и допустимых диапазонов.

Настройки разбиты на разделы (камера, фильтрация, моргание, удержание
взгляда, управление, интерфейс, калибровка). Каждое поле может иметь
метаданные ``min``/``max``/``choices``. При загрузке JSON некорректные значения
не роняют программу: они заменяются значениями по умолчанию, а список
замечаний возвращается вызывающему коду для показа пользователю.
"""
from __future__ import annotations

import copy
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any


def _f(default, *, min=None, max=None, choices=None, label: str = ""):  # noqa: A002
    meta = {"min": min, "max": max, "choices": choices, "label": label}
    if isinstance(default, (list, dict)):
        return field(default_factory=lambda: copy.deepcopy(default), metadata=meta)
    return field(default=default, metadata=meta)


@dataclass
class CameraSettings:
    index: int = _f(0, min=0, max=16, label="Номер камеры")
    backend: str = _f("auto", choices=["auto", "msmf", "dshow", "v4l2", "any"], label="Интерфейс захвата")
    width: int = _f(1280, choices=[640, 1280, 1920], label="Ширина кадра")
    height: int = _f(720, choices=[480, 720, 1080], label="Высота кадра")
    fps: int = _f(30, choices=[24, 30, 60], label="Частота кадров")
    mirror_preview: bool = _f(True, label="Зеркальный просмотр")
    detect_multiple_faces: bool = _f(True, label="Обнаруживать несколько лиц")


@dataclass
class TrackingSettings:
    feature_set: str = _f("C", choices=["A", "B", "C"], label="Набор признаков")
    model: str = _f("auto", choices=["auto", "linear", "ridge", "poly2", "rbf"], label="Модель калибровки")
    head_pose_method: str = _f("geometric", choices=["geometric", "solvepnp", "matrix"], label="Оценка позы головы")
    min_confidence: float = _f(0.5, min=0.0, max=1.0, label="Минимальная достоверность")
    pupil_refinement: bool = _f(False, label="Уточнение зрачка OpenCV (экспериментально)")


@dataclass
class FilterSettings:
    method: str = _f("one_euro", choices=["none", "ema", "adaptive_ema", "one_euro", "kalman"], label="Фильтр")
    ema_tau_ms: float = _f(120.0, min=10.0, max=1000.0)
    adaptive_tau_slow_ms: float = _f(250.0, min=20.0, max=2000.0)
    adaptive_tau_fast_ms: float = _f(30.0, min=5.0, max=500.0)
    adaptive_v_low: float = _f(300.0, min=10.0, max=5000.0)
    adaptive_v_high: float = _f(2500.0, min=100.0, max=20000.0)
    one_euro_min_cutoff: float = _f(0.6, min=0.01, max=10.0)
    one_euro_beta: float = _f(0.0015, min=0.0, max=1.0)
    one_euro_d_cutoff: float = _f(1.0, min=0.1, max=10.0)
    kalman_q: float = _f(4.0e5, min=1.0, max=1.0e9, label="Спектральная плотность ускорения, px²/с³")
    kalman_r_px: float = _f(45.0, min=1.0, max=500.0, label="СКО измерения, px")
    deadzone_px: float = _f(14.0, min=0.0, max=150.0, label="Зона нечувствительности, px")
    outlier_jump_px: float = _f(260.0, min=0.0, max=3000.0, label="Порог скачка для проверки выброса, px")
    outlier_confirm_px: float = _f(140.0, min=10.0, max=2000.0)
    max_age_ms: float = _f(250.0, min=30.0, max=2000.0, label="Максимальный возраст измерения, мс")
    reset_after_ms: float = _f(1000.0, min=100.0, max=10000.0)
    saccade_velocity_px_s: float = _f(3500.0, min=50.0, max=20000.0, label="Порог скорости саккады, px/с")


@dataclass
class BlinkSettings:
    # Схемы: blink — только моргания обоими глазами; wink — подмигивания;
    # panel — действие выбирается на панели, моргание подтверждает; dwell — без моргания.
    scheme: str = _f("blink", choices=["blink", "wink", "panel", "dwell"], label="Схема управления")
    close_fraction: float = _f(0.40, min=0.05, max=0.9, label="Порог закрытия (доля диапазона)")
    open_fraction: float = _f(0.60, min=0.1, max=0.95, label="Порог открытия (доля диапазона)")
    min_closed_ms: float = _f(40.0, min=0.0, max=300.0)
    min_open_ms: float = _f(60.0, min=0.0, max=400.0)
    natural_max_ms: float = _f(320.0, min=120.0, max=800.0, label="Естественное моргание короче, мс")
    short_max_ms: float = _f(550.0, min=200.0, max=1500.0, label="Короткое намеренное короче, мс")
    long_max_ms: float = _f(1500.0, min=400.0, max=4000.0, label="Длинное намеренное короче, мс")
    extra_long_max_ms: float = _f(3000.0, min=800.0, max=8000.0)
    wink_min_ms: float = _f(250.0, min=100.0, max=1500.0)
    wink_max_ms: float = _f(1500.0, min=300.0, max=4000.0)
    wink_fraction: float = _f(0.75, min=0.5, max=1.0)
    double_window_ms: float = _f(700.0, min=200.0, max=2000.0, label="Окно второго моргания, мс")
    cooldown_ms: float = _f(450.0, min=0.0, max=3000.0, label="Блокировка после клика, мс")
    recover_ms: float = _f(300.0, min=0.0, max=3000.0)
    max_gap_ms: float = _f(220.0, min=50.0, max=1000.0)
    right_click_gesture: str = _f("extra_long", choices=["extra_long", "wink_left", "wink_right", "none"])
    pause_on_very_long: bool = _f(True, label="Пауза при закрытии глаз дольше 3 с")
    lookback_ms: float = _f(150.0, min=0.0, max=1000.0)
    use_blendshapes: bool = _f(False, label="Учитывать блендшейпы MediaPipe")


@dataclass
class DwellSettings:
    enabled_in_control: bool = _f(False, label="Клик удержанием взгляда в режиме управления")
    time_ms: float = _f(1000.0, min=300.0, max=3000.0, label="Время удержания, мс")
    radius_px: float = _f(60.0, min=10.0, max=400.0, label="Радиус фиксации, px")
    tolerance_ms: float = _f(150.0, min=0.0, max=1000.0, label="Допуск на выход из области, мс")
    rearm_factor: float = _f(1.5, min=1.0, max=4.0)
    lockout_ms: float = _f(600.0, min=0.0, max=5000.0)
    action: str = _f("left", choices=["left", "right", "double"], label="Действие")


@dataclass
class ControlSettings:
    mode: str = _f("absolute", choices=["absolute", "relative"], label="Перемещение курсора")
    relative_gain: float = _f(3.0, min=0.2, max=20.0)
    relative_deadzone_px: float = _f(90.0, min=0.0, max=600.0)
    scroll_speed: float = _f(1.0, min=0.1, max=10.0, label="Скорость прокрутки")
    countdown_s: float = _f(3.0, min=0.0, max=10.0, label="Обратный отсчёт, с")
    max_clicks: int = _f(4, min=1, max=50, label="Защита от серии кликов: кликов")
    click_window_s: float = _f(3.0, min=0.5, max=60.0, label="… за секунд")
    auto_pause_physical_input: bool = _f(True, label="Пауза при использовании физической мыши")
    physical_move_px: float = _f(40.0, min=5.0, max=500.0)
    max_frame_age_ms: float = _f(250.0, min=30.0, max=2000.0)
    recovery_ms: float = _f(700.0, min=0.0, max=5000.0)
    hotkey: str = _f("F9", choices=["F9", "F8", "F7", "Pause"], label="Аварийная клавиша")


@dataclass
class UISettings:
    theme: str = _f("light", choices=["light", "dark", "contrast"], label="Тема")
    font_scale: float = _f(1.0, min=0.8, max=2.0, label="Масштаб текста")
    button_scale: float = _f(1.0, min=0.8, max=2.0, label="Масштаб кнопок")
    gaze_indicator_px: int = _f(36, min=8, max=160, label="Размер индикатора взгляда")
    animations: bool = _f(True, label="Анимации")
    sounds: bool = _f(True, label="Звуковое подтверждение")
    show_technical: bool = _f(False, label="Показывать техническую информацию")
    internal_dwell_ms: float = _f(1000.0, min=300.0, max=3000.0, label="Выбор кнопок взглядом, мс")


@dataclass
class CalibrationSettings:
    points: int = _f(9, choices=[5, 9, 16], label="Число точек")
    margin: float = _f(0.08, min=0.02, max=0.25)
    settle_ms: float = _f(450.0, min=100.0, max=3000.0, label="Ожидание перевода взгляда, мс")
    collect_ms: float = _f(800.0, min=200.0, max=5000.0, label="Сбор данных в точке, мс")
    max_point_ms: float = _f(5000.0, min=1000.0, max=20000.0)
    stability: float = _f(0.35, min=0.05, max=3.0, label="Порог устойчивости фиксации")
    min_samples: int = _f(10, min=3, max=200)
    head_motion_step: bool = _f(True, label="Этап движения головы")
    head_motion_ms: float = _f(9000.0, min=3000.0, max=30000.0)
    validation_points: int = _f(9, min=4, max=30)
    hit_radius_px: float = _f(60.0, min=10.0, max=400.0)
    sound: bool = _f(True)


@dataclass
class Settings:
    camera: CameraSettings = field(default_factory=CameraSettings)
    tracking: TrackingSettings = field(default_factory=TrackingSettings)
    filter: FilterSettings = field(default_factory=FilterSettings)
    blink: BlinkSettings = field(default_factory=BlinkSettings)
    dwell: DwellSettings = field(default_factory=DwellSettings)
    control: ControlSettings = field(default_factory=ControlSettings)
    ui: UISettings = field(default_factory=UISettings)
    calibration: CalibrationSettings = field(default_factory=CalibrationSettings)
    active_profile: str = ""
    version: int = 2

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> tuple["Settings", list[str]]:
        s = cls()
        issues = _apply(s, data or {}, "")
        return s, issues

    @classmethod
    def load(cls, path: Path | str | None = None) -> tuple["Settings", list[str]]:
        from .paths import settings_path

        path = Path(path) if path else settings_path()
        if not path.exists():
            return cls(), []
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("ожидался объект JSON")
        except (OSError, ValueError) as exc:
            return cls(), [f"Файл настроек повреждён ({exc.__class__.__name__}); используются значения по умолчанию"]
        return cls.from_dict(data)

    def save(self, path: Path | str | None = None) -> Path:
        from .paths import settings_path

        path = Path(path) if path else settings_path()
        atomic_write_json(path, self.to_dict())
        return path

    def copy(self) -> "Settings":
        return copy.deepcopy(self)


def _coerce(value: Any, default: Any):
    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        raise TypeError
    if isinstance(default, int):
        if isinstance(value, bool):
            raise TypeError
        if isinstance(value, (int, float)) and float(value).is_integer():
            return int(value)
        raise TypeError
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError
        v = float(value)
        if v != v or v in (float("inf"), float("-inf")):
            raise TypeError
        return v
    if isinstance(default, str):
        if not isinstance(value, str):
            raise TypeError
        return value
    return value


def _apply(obj, data: dict, prefix: str) -> list[str]:
    issues: list[str] = []
    for f in fields(obj):
        if f.name not in data:
            continue
        cur = getattr(obj, f.name)
        val = data[f.name]
        name = prefix + f.name
        if is_dataclass(cur):
            if isinstance(val, dict):
                issues += _apply(cur, val, name + ".")
            else:
                issues.append(f"{name}: ожидался раздел настроек")
            continue
        try:
            v = _coerce(val, cur)
        except TypeError:
            issues.append(f"{name}: неверный тип значения {val!r}, оставлено {cur!r}")
            continue
        meta = f.metadata or {}
        if meta.get("choices") is not None and v not in meta["choices"]:
            issues.append(f"{name}: недопустимое значение {v!r}, оставлено {cur!r}")
            continue
        if meta.get("min") is not None and isinstance(v, (int, float)) and v < meta["min"]:
            issues.append(f"{name}: {v} меньше минимума {meta['min']}")
            v = type(cur)(meta["min"])
        if meta.get("max") is not None and isinstance(v, (int, float)) and v > meta["max"]:
            issues.append(f"{name}: {v} больше максимума {meta['max']}")
            v = type(cur)(meta["max"])
        setattr(obj, f.name, v)
    return issues


def field_meta(section, name: str) -> dict:
    for f in fields(section):
        if f.name == name:
            return dict(f.metadata or {})
    return {}


def atomic_write_json(path: Path, data) -> None:
    """Запись через временный файл: при сбое старый файл остаётся целым."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
