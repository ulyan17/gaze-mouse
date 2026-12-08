"""Детекция морганий и подмигиваний → события кликов.

Алгоритм
--------
1. Для каждого глаза считается EAR (Eye Aspect Ratio). Базовый уровень
   «открытого глаза» оценивается адаптивно (медленное EMA только по кадрам,
   где глаз открыт), поэтому порог подстраивается под человека, освещение и
   расстояние до камеры.
2. Глаз считается закрытым, если EAR < base·``ear_close_ratio``, и снова
   открытым, если EAR > base·``ear_open_ratio`` (гистерезис убирает дребезг).
   Если MediaPipe отдаёт блендшейпы eyeBlinkLeft/Right, они используются как
   второй «голос» (соответствие левый/правый проверяется автоматически по
   корреляции с EAR).
3. «Эпизод закрытия» длится от закрытия любого глаза до открытия обоих.
   По окончании эпизода он классифицируется по длительности и по тому, какой
   глаз был закрыт:

   ==================  ===========================  ==========================
   Эпизод              Схема ``wink``               Схема ``blink``
   ==================  ===========================  ==========================
   < 0.30 с            естественное — игнорируется  игнорируется
   левый глаз          ЛКМ                          —
   правый глаз         ПКМ                          —
   оба 0.45–1.2 с      двойной клик                 ЛКМ (два подряд — двойной)
   оба 1.2–2.2 с       —                            ПКМ
   оба ≥ 2.2 с         пауза / продолжить           пауза / продолжить
   ==================  ===========================  ==========================
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

LEFT_CLICK = "left_click"
RIGHT_CLICK = "right_click"
DOUBLE_CLICK = "double_click"
TOGGLE_PAUSE = "toggle_pause"
NATURAL_BLINK = "natural_blink"
REJECTED = "rejected"

EVENT_NAMES_RU = {
    LEFT_CLICK: "Левый клик",
    RIGHT_CLICK: "Правый клик",
    DOUBLE_CLICK: "Двойной клик",
    TOGGLE_PAUSE: "Пауза / продолжить",
    NATURAL_BLINK: "Естественное моргание",
    REJECTED: "Отклонено",
}


@dataclass
class BlinkEvent:
    kind: str
    t_start: float
    t_end: float
    eye: str  # "left" | "right" | "both"

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


class EyeState:
    """Состояние одного глаза с адаптивным порогом и гистерезисом."""

    def __init__(self, close_ratio: float, open_ratio: float, blend_thr: float) -> None:
        self.close_ratio, self.open_ratio, self.blend_thr = close_ratio, open_ratio, blend_thr
        self.base: float | None = None
        self._init: list[float] = []
        self.closed = False
        self.since = 0.0

    @property
    def ready(self) -> bool:
        return self.base is not None

    def thresholds(self) -> tuple[float, float]:
        b = self.base or 0.3
        return b * self.close_ratio, b * self.open_ratio

    def update(self, ear: float, t: float, blend: float | None = None) -> bool:
        if self.base is None:
            self._init.append(ear)
            if len(self._init) >= 15:  # ~0.5 с на старте
                self.base = float(np.percentile(self._init, 75))
            return False
        close_thr, open_thr = self.thresholds()
        blend_closed = blend is not None and blend > self.blend_thr and ear < self.base * 0.9
        if not self.closed and (ear < close_thr or blend_closed):
            self.closed, self.since = True, t
        elif self.closed and ear > open_thr and (blend is None or blend < self.blend_thr):
            self.closed, self.since = False, t
        if not self.closed and ear > open_thr:
            # медленная подстройка базового уровня открытого глаза
            self.base = 0.98 * self.base + 0.02 * ear
        return self.closed


class BlinkDetector:
    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self.right = EyeState(cfg.ear_close_ratio, cfg.ear_open_ratio, cfg.blendshape_close)
        self.left = EyeState(cfg.ear_close_ratio, cfg.ear_open_ratio, cfg.blendshape_close)
        self._episode: dict | None = None
        self._last_t: float | None = None
        self._last_event_t = -1e9
        self._pending: BlinkEvent | None = None   # схема blink: ждём возможного второго моргания
        self._corr = deque(maxlen=300)            # для автоопределения соответствия блендшейпов
        self._corr_n = 0
        self.swap_blend = False
        self.history: list[BlinkEvent] = []       # все эпизоды (включая естественные) — для логов

    # ------------------------------------------------------------------
    @property
    def any_closed(self) -> bool:
        return self.right.closed or self.left.closed

    @property
    def ready(self) -> bool:
        return self.right.ready and self.left.ready

    def _blend(self, scores: dict) -> tuple[float | None, float | None]:
        if not scores or "eyeBlinkLeft" not in scores:
            return None, None
        # ARKit-конвенция: eyeBlinkRight — правый глаз пользователя
        r, l = scores.get("eyeBlinkRight"), scores.get("eyeBlinkLeft")
        return (l, r) if self.swap_blend else (r, l)

    def _check_blend_mapping(self, ear_r: float, ear_l: float, scores: dict) -> None:
        if not scores or "eyeBlinkLeft" not in scores:
            return
        self._corr.append((ear_r, ear_l, scores["eyeBlinkRight"], scores["eyeBlinkLeft"]))
        self._corr_n += 1
        if len(self._corr) == self._corr.maxlen and self._corr_n % 50 == 0:
            a = np.array(self._corr)
            if np.std(a, axis=0).min() < 1e-6:
                return
            c = np.corrcoef(a.T)
            straight = c[0, 2] + c[1, 3]   # должно быть сильно отрицательным
            swapped = c[0, 3] + c[1, 2]
            self.swap_blend = swapped < straight - 0.3

    # ------------------------------------------------------------------
    def update(self, ear_right: float, ear_left: float, t: float,
               blend_scores: dict | None = None) -> list[BlinkEvent]:
        """Обработать новый кадр. Возвращает список сгенерированных событий."""
        self._check_blend_mapping(ear_right, ear_left, blend_scores or {})
        br, bl = self._blend(blend_scores or {})
        r = self.right.update(ear_right, t, br)
        l = self.left.update(ear_left, t, bl)
        dt = 0.0 if self._last_t is None else min(max(t - self._last_t, 0.0), 0.2)
        self._last_t = t
        events: list[BlinkEvent] = []

        if r or l:
            if self._episode is None:
                self._episode = {"start": t, "both": 0.0, "r_only": 0.0, "l_only": 0.0}
            ep = self._episode
            if r and l:
                ep["both"] += dt
            elif r:
                ep["r_only"] += dt
            else:
                ep["l_only"] += dt
        elif self._episode is not None:
            ev = self._classify(self._episode, t)
            self._episode = None
            if ev is not None:
                self.history.append(ev)
                events.extend(self._emit(ev, t))

        # истёк ли таймер ожидания второго моргания
        if self._pending is not None and t - self._pending.t_end > self.cfg.double_blink_window_s:
            events.append(self._pending)
            self._last_event_t = t
            self._pending = None
        return events

    def closed_duration(self, t: float) -> float:
        return 0.0 if self._episode is None else t - self._episode["start"]

    # ------------------------------------------------------------------
    def _classify(self, ep: dict, t_end: float) -> BlinkEvent | None:
        c = self.cfg
        dur = t_end - ep["start"]
        total = max(ep["both"] + ep["r_only"] + ep["l_only"], 1e-6)
        if dur < c.natural_blink_max_s:
            return BlinkEvent(NATURAL_BLINK, ep["start"], t_end, "both")

        one_eye = max(ep["r_only"], ep["l_only"]) / total
        if one_eye >= 0.7:  # подмигивание
            eye = "right" if ep["r_only"] > ep["l_only"] else "left"
            if c.click_scheme == "wink" and c.wink_min_s <= dur <= c.wink_max_s:
                return BlinkEvent(LEFT_CLICK if eye == "left" else RIGHT_CLICK, ep["start"], t_end, eye)
            return BlinkEvent(REJECTED, ep["start"], t_end, eye)

        if dur >= c.pause_blink_s:
            return BlinkEvent(TOGGLE_PAUSE, ep["start"], t_end, "both")
        if c.click_scheme == "wink":
            if c.long_blink_min_s <= dur <= c.long_blink_max_s:
                return BlinkEvent(DOUBLE_CLICK, ep["start"], t_end, "both")
        else:
            if c.long_blink_min_s <= dur <= c.long_blink_max_s:
                return BlinkEvent(LEFT_CLICK, ep["start"], t_end, "both")
            if c.extra_long_blink_s <= dur < c.pause_blink_s:
                return BlinkEvent(RIGHT_CLICK, ep["start"], t_end, "both")
        return BlinkEvent(REJECTED, ep["start"], t_end, "both")

    def _emit(self, ev: BlinkEvent, t: float) -> list[BlinkEvent]:
        if ev.kind in (NATURAL_BLINK, REJECTED):
            return []
        if t - self._last_event_t < self.cfg.click_cooldown_s and ev.kind != TOGGLE_PAUSE:
            return []
        if self.cfg.click_scheme == "blink" and ev.kind == LEFT_CLICK:
            if self._pending is not None:  # второе волевое моргание → двойной клик
                first = self._pending
                self._pending = None
                self._last_event_t = t
                return [BlinkEvent(DOUBLE_CLICK, first.t_start, ev.t_end, "both")]
            self._pending = ev
            return []
        self._last_event_t = t
        return [ev]
