"""Модуль безопасности: состояния приложения и правила, когда разрешено управлять мышью.

Управление системной мышью возможно **только** в состоянии ``ACTIVE``, в
которое программа попадает после явного действия пользователя и
предварительного отсчёта. По умолчанию — предварительный просмотр.

Правила:

* потеря достоверного отслеживания, несколько лиц, устаревший кадр →
  ``TRACKING_LOST``: движение и клики немедленно прекращаются, нажатые кнопки
  отпускаются, перетаскивание отменяется; после ``recovery_ms`` устойчивого
  отслеживания управление восстанавливается;
* ошибка камеры → ``DEVICE_ERROR`` (возобновление — только явным действием);
* аварийная остановка (кнопка, глобальная клавиша) → ``PREVIEW``;
* пауза → ``PAUSED``; продолжение — снова через отсчёт.

Все методы потокобезопасны: их можно вызывать из потока обработки видео,
потока интерфейса и потока глобальной клавиши.
"""
from __future__ import annotations

import threading
import time
from enum import Enum
from typing import Callable


class AppState(str, Enum):
    CAMERA_OFF = "camera_off"
    PREVIEW = "preview"
    CALIBRATION = "calibration"
    VALIDATION = "validation"
    DEMO = "demo"
    COUNTDOWN = "countdown"
    ACTIVE = "active"
    PAUSED = "paused"
    TRACKING_LOST = "tracking_lost"
    DEVICE_ERROR = "device_error"


STATE_RU = {
    AppState.CAMERA_OFF: "Камера отключена",
    AppState.PREVIEW: "Предварительный просмотр",
    AppState.CALIBRATION: "Калибровка",
    AppState.VALIDATION: "Проверка точности",
    AppState.DEMO: "Демонстрационный режим",
    AppState.COUNTDOWN: "Обратный отсчёт",
    AppState.ACTIVE: "Активное управление",
    AppState.PAUSED: "Пауза",
    AppState.TRACKING_LOST: "Потеря отслеживания",
    AppState.DEVICE_ERROR: "Ошибка устройства",
}

CONTROL_STATES = {AppState.COUNTDOWN, AppState.ACTIVE, AppState.PAUSED, AppState.TRACKING_LOST}


class SafetySupervisor:
    def __init__(self, cs, on_release: Callable[[], None] | None = None) -> None:
        self.cs = cs
        self.on_release = on_release or (lambda: None)
        self._lock = threading.RLock()
        self.state = AppState.PREVIEW
        self.reason = ""
        self.countdown_end = 0.0
        self._good_since: float | None = None
        self._bad_since: float | None = None
        self._listeners: list[Callable[[AppState, str], None]] = []

    def add_listener(self, fn: Callable[[AppState, str], None]) -> None:
        self._listeners.append(fn)

    def _set(self, st: AppState, reason: str = "") -> None:
        changed = st != self.state or reason != self.reason
        leaving_control = self.state in (AppState.ACTIVE, AppState.COUNTDOWN) and st not in (AppState.ACTIVE, AppState.COUNTDOWN)
        self.state, self.reason = st, reason
        if leaving_control or st in (AppState.TRACKING_LOST, AppState.PAUSED, AppState.DEVICE_ERROR, AppState.PREVIEW):
            try:
                self.on_release()   # отпустить кнопки, отменить перетаскивание
            except Exception:  # noqa: BLE001
                pass
        if changed:
            for fn in list(self._listeners):
                try:
                    fn(st, reason)
                except Exception:  # noqa: BLE001
                    pass

    # --- команды -----------------------------------------------------------------
    def set_mode(self, st: AppState, reason: str = "") -> None:
        """Режимы без управления мышью: просмотр, калибровка, проверка, демонстрация, камера выключена."""
        assert st not in CONTROL_STATES
        with self._lock:
            self._set(st, reason)

    def request_activation(self, t: float | None = None, calibrated: bool = True, countdown: float | None = None) -> tuple[bool, str]:
        t = time.perf_counter() if t is None else t
        with self._lock:
            if not calibrated:
                return False, "Сначала выполните калибровку"
            if self.state == AppState.DEVICE_ERROR:
                return False, "Камера недоступна"
            cd = self.cs.countdown_s if countdown is None else countdown
            self.countdown_end = t + cd
            self._bad_since = None
            self._set(AppState.COUNTDOWN, f"Управление начнётся через {cd:.0f} с")
            return True, ""

    def emergency_stop(self, reason: str = "Управление остановлено") -> None:
        with self._lock:
            self._set(AppState.PREVIEW, reason)

    def pause(self, reason: str = "Пауза") -> None:
        with self._lock:
            if self.state in CONTROL_STATES:
                self._set(AppState.PAUSED, reason)

    def resume(self, t: float | None = None) -> None:
        with self._lock:
            if self.state == AppState.PAUSED:
                self.request_activation(t, True, min(self.cs.countdown_s, 2.0))

    def toggle_pause(self, t: float | None = None) -> None:
        with self._lock:
            if self.state == AppState.PAUSED:
                self.resume(t)
            elif self.state in (AppState.ACTIVE, AppState.COUNTDOWN, AppState.TRACKING_LOST):
                self.pause("Пауза (долгое закрытие глаз)")

    # --- обновление по кадрам ------------------------------------------------------
    def on_camera(self, ok: bool, message: str = "") -> None:
        with self._lock:
            if not ok and self.state in CONTROL_STATES:
                self._set(AppState.DEVICE_ERROR, message or "Камера недоступна")
            elif ok and self.state in (AppState.DEVICE_ERROR, AppState.CAMERA_OFF):
                self._set(AppState.PREVIEW, "Камера снова доступна")

    def on_frame(self, t: float, tracking_ok: bool, n_faces: int, frame_age_ms: float) -> None:
        with self._lock:
            bad_reason = ""
            if n_faces > 1:
                bad_reason = "В кадре несколько лиц"
            elif frame_age_ms > self.cs.max_frame_age_ms:
                bad_reason = "Устаревший кадр"
            elif not tracking_ok:
                bad_reason = "Лицо или глаза не найдены"
            good = not bad_reason
            if good:
                self._bad_since = None
                self._good_since = self._good_since or t
            else:
                self._good_since = None
                self._bad_since = self._bad_since or t
            st = self.state
            if st == AppState.COUNTDOWN:
                if not good and t - (self._bad_since or t) > 0.5:
                    self._set(AppState.PREVIEW, f"Запуск отменён: {bad_reason.lower()}")
                elif t >= self.countdown_end:
                    self._set(AppState.ACTIVE, "")
            elif st == AppState.ACTIVE and not good:
                self._set(AppState.TRACKING_LOST, bad_reason)
            elif st == AppState.TRACKING_LOST:
                if good and t - (self._good_since or t) >= self.cs.recovery_ms / 1000:
                    self._set(AppState.ACTIVE, "")
                elif not good and bad_reason != self.reason:
                    self._set(AppState.TRACKING_LOST, bad_reason)

    # --- разрешения -----------------------------------------------------------------
    @property
    def controlling(self) -> bool:
        return self.state == AppState.ACTIVE

    def allows_motion(self, confidence: float, min_conf: float) -> bool:
        return self.state == AppState.ACTIVE and confidence >= min_conf

    def allows_clicks(self, confidence: float, min_conf: float) -> bool:
        return self.state == AppState.ACTIVE and confidence >= min_conf

    def countdown_left(self, t: float | None = None) -> float:
        t = time.perf_counter() if t is None else t
        return max(0.0, self.countdown_end - t) if self.state == AppState.COUNTDOWN else 0.0
