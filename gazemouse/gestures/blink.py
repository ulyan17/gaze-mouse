"""Распознавание намеренного моргания.

Уровни
------
1. **Закрытие каждого глаза.** EAR переводится в «раскрытие» 0…1 между
   индивидуальными уровнями закрытого и открытого глаза:
   ``o = (EAR − EAR_closed) / (EAR_open − EAR_closed)``. Глаз закрыт при
   ``o < close_fraction``, снова открыт при ``o > open_fraction`` (гистерезис,
   раздельные пороги). Уровни задаются калибровкой моргания
   (:mod:`.blink_calibration`) или оцениваются адаптивно: уровень открытого
   глаза — 75-й перцентиль EAR за последние 10 с открытых глаз, уровень
   закрытого — 0.35 от открытого. Единого фиксированного порога EAR нет.
2. **Эпизод закрытия** — конечный автомат ``OPEN → CLOSING → CLOSED →
   OPENING → OPEN``. Подтверждение закрытия и открытия требует
   ``min_closed_ms``/``min_open_ms`` (подавление дребезга). Все длительности
   — по монотонным отметкам времени, а не по числу кадров.
3. **Классификация эпизода** по длительности и рисунку (оба глаза / один):
   естественное, короткое намеренное, длинное, очень длинное, сверхдлинное,
   подмигивание левым/правым.
4. **Схема управления** превращает жесты в действия. Первое короткое моргание
   двойного клика переводит автомат в ``GESTURE_CANDIDATE`` и **не** создаёт
   одиночного клика; если второе не последовало в окне — кандидат
   отбрасывается. После действия — ``COOLDOWN``.

Безопасность: потеря лица, низкое качество измерения или разрыв между кадрами
больше ``max_gap_ms`` **отменяют** незавершённый эпизод и кандидата
(``TRACKING_LOST``); новые жесты принимаются только после ``recover_ms``
открытых глаз. Это исправляет дефект D1 исходной версии.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

# состояния автомата
OPEN, CLOSING, CLOSED, OPENING = "OPEN", "CLOSING", "CLOSED", "OPENING"
GESTURE_CANDIDATE, CONFIRMED, COOLDOWN, TRACKING_LOST = "GESTURE_CANDIDATE", "CONFIRMED", "COOLDOWN", "TRACKING_LOST"
STATE_RU = {
    OPEN: "глаза открыты", CLOSING: "закрытие", CLOSED: "глаза закрыты", OPENING: "открытие",
    GESTURE_CANDIDATE: "ожидание второго моргания", CONFIRMED: "жест подтверждён", COOLDOWN: "пауза после клика",
    TRACKING_LOST: "нет данных",
}

# жесты
NATURAL, SHORT, LONG, EXTRA_LONG, VERY_LONG = "natural", "short", "long", "extra_long", "very_long"
WINK_LEFT, WINK_RIGHT, REJECTED = "wink_left", "wink_right", "rejected"
GESTURE_RU = {
    NATURAL: "естественное моргание", SHORT: "короткое намеренное", LONG: "длинное моргание",
    EXTRA_LONG: "очень длинное моргание", VERY_LONG: "закрытие глаз > 3 с",
    WINK_LEFT: "подмигивание левым", WINK_RIGHT: "подмигивание правым", REJECTED: "отклонено",
}

# действия
LEFT_CLICK, RIGHT_CLICK, DOUBLE_CLICK = "left_click", "right_click", "double_click"
CONFIRM, TOGGLE_PAUSE = "confirm", "toggle_pause"
ACTION_RU = {LEFT_CLICK: "Левый клик", RIGHT_CLICK: "Правый клик", DOUBLE_CLICK: "Двойной клик",
             CONFIRM: "Подтверждение", TOGGLE_PAUSE: "Пауза / продолжить"}


@dataclass
class EyeLevels:
    open: float
    closed: float

    def to_dict(self) -> dict:
        return {"open": self.open, "closed": self.closed}


@dataclass
class Episode:
    t_start: float
    t_end: float = 0.0
    both_ms: float = 0.0
    right_only_ms: float = 0.0
    left_only_ms: float = 0.0
    frames: int = 0
    kind: str = ""
    cancelled: str = ""

    @property
    def duration_ms(self) -> float:
        return (self.t_end - self.t_start) * 1000.0


@dataclass
class GestureEvent:
    action: str
    gesture: str
    t_start: float           # начало закрытия глаз (для выбора точки клика «до моргания»)
    t_end: float             # открытие глаз
    t_emit: float            # момент подтверждения действия
    duration_ms: float
    extra: dict = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        return (self.t_emit - self.t_end) * 1000.0


class EyeClosure:
    """Состояние одного глаза с гистерезисом и уровнями открытого/закрытого глаза."""

    def __init__(self, close_fraction: float, open_fraction: float, levels: EyeLevels | None = None) -> None:
        self.close_fraction, self.open_fraction = close_fraction, open_fraction
        self.calibrated = levels is not None
        self.levels = levels
        self.closed = False
        self.openness = 1.0
        self._hist: deque[tuple[float, float]] = deque()
        self._init: list[tuple[float, float]] = []
        self._next_update = 0.0

    @property
    def ready(self) -> bool:
        return self.levels is not None

    def thresholds(self) -> tuple[float, float] | None:
        if self.levels is None:
            return None
        lo, hi = self.levels.closed, self.levels.open
        return lo + self.close_fraction * (hi - lo), lo + self.open_fraction * (hi - lo)

    def _adapt(self, t: float, ear: float) -> None:
        if self.calibrated:
            return
        if self.levels is None:
            self._init.append((t, ear))
            if t - self._init[0][0] >= 0.7 and len(self._init) >= 8:
                o = float(np.percentile([e for _, e in self._init], 75))
                self.levels = EyeLevels(o, 0.35 * o)
            return
        if not self.closed and self.openness > 0.8:
            self._hist.append((t, ear))
        while self._hist and t - self._hist[0][0] > 10.0:
            self._hist.popleft()
        if t >= self._next_update and len(self._hist) >= 20:
            o = float(np.percentile([e for _, e in self._hist], 75))
            self.levels = EyeLevels(o, 0.35 * o)
            self._next_update = t + 0.5

    def update(self, t: float, ear: float, blend: float | None = None) -> bool:
        self._adapt(t, ear)
        if self.levels is None:
            return False
        lo, hi = self.levels.closed, self.levels.open
        o = float(np.clip((ear - lo) / max(hi - lo, 1e-6), 0.0, 1.5))
        if blend is not None:
            o = min(o, 1.0 - float(blend))
        self.openness = o
        if not self.closed and o < self.close_fraction:
            self.closed = True
        elif self.closed and o > self.open_fraction:
            self.closed = False
        return self.closed


class BlinkStateMachine:
    def __init__(self, settings, levels: tuple[EyeLevels, EyeLevels] | None = None) -> None:
        self.s = settings
        lr, ll = levels if levels else (None, None)
        self.right = EyeClosure(settings.close_fraction, settings.open_fraction, lr)
        self.left = EyeClosure(settings.close_fraction, settings.open_fraction, ll)
        self.phase = OPEN
        self.episode: Episode | None = None
        self.pending: tuple[Episode, float] | None = None   # кандидат двойного моргания и срок ожидания
        self.cooldown_until = 0.0
        self.lost = False
        self._recover_since: float | None = None
        self._phase_t = 0.0
        self._last_t: float | None = None
        self._confirmed_t = -1.0
        self.history: deque[Episode] = deque(maxlen=500)
        self.cancelled = 0

    # --- состояние для интерфейса ----------------------------------------
    @property
    def state(self) -> str:
        if self.lost:
            return TRACKING_LOST
        if self.phase != OPEN:
            return self.phase
        if self._last_t is not None and self._last_t - self._confirmed_t < 0.15:
            return CONFIRMED
        if self.pending is not None:
            return GESTURE_CANDIDATE
        if self._last_t is not None and self._last_t < self.cooldown_until:
            return COOLDOWN
        return OPEN

    @property
    def eyes_closed(self) -> bool:
        """Глаза закрываются/закрыты — точку взгляда нужно «заморозить»."""
        return self.phase in (CLOSING, CLOSED, OPENING) or self.right.closed or self.left.closed

    @property
    def ready(self) -> bool:
        return self.right.ready and self.left.ready

    def set_levels(self, right: EyeLevels, left: EyeLevels) -> None:
        self.right.levels, self.right.calibrated = right, True
        self.left.levels, self.left.calibrated = left, True

    # --- основной шаг --------------------------------------------------------
    def tracking_lost(self, t: float, reason: str = "lost") -> None:
        if self.episode is not None:
            self.episode.cancelled = reason
            self.history.append(self.episode)
            self.cancelled += 1
        self.episode = None
        self.pending = None
        self.phase = OPEN
        self.lost = True
        self._recover_since = None
        self._last_t = t

    def update(self, t: float, ear_r: float, ear_l: float, blend: dict | None = None) -> list[GestureEvent]:
        s = self.s
        events: list[GestureEvent] = []
        dt = 0.0 if self._last_t is None else t - self._last_t
        if self._last_t is not None and dt * 1000.0 > s.max_gap_ms and self.phase != OPEN:
            # разрыв в данных посреди эпизода — длительность неизвестна, жест отменяется
            self.tracking_lost(t, "gap")
        self._last_t = t
        br = bl = None
        if s.use_blendshapes and blend:
            br, bl = blend.get("eyeBlinkRight"), blend.get("eyeBlinkLeft")
        cr = self.right.update(t, ear_r, br)
        cl = self.left.update(t, ear_l, bl)
        if not self.ready:
            return events
        any_closed = cr or cl

        if self.lost:
            if any_closed:
                self._recover_since = None
            else:
                self._recover_since = self._recover_since or t
                if (t - self._recover_since) * 1000.0 >= s.recover_ms:
                    self.lost = False
            return events

        # истечение кандидата двойного моргания
        if self.pending is not None and t > self.pending[1] and self.phase == OPEN:
            ep = self.pending[0]
            ep.kind = SHORT + "_single"
            self.pending = None

        if self.phase == OPEN:
            if any_closed:
                self.phase, self._phase_t = CLOSING, t
                self.episode = Episode(t_start=t)
        elif self.phase == CLOSING:
            if any_closed:
                self._accumulate(dt, cr, cl)
                if (t - self._phase_t) * 1000.0 >= s.min_closed_ms:
                    self.phase = CLOSED
            else:
                self.phase, self.episode = OPEN, None   # дребезг — не эпизод
        elif self.phase == CLOSED:
            if any_closed:
                self._accumulate(dt, cr, cl)
            else:
                self.phase, self._phase_t = OPENING, t
        elif self.phase == OPENING:
            if any_closed:
                self.phase = CLOSED
                self._accumulate(dt, cr, cl)
            elif (t - self._phase_t) * 1000.0 >= s.min_open_ms:
                ep = self.episode
                ep.t_end = self._phase_t
                self.phase, self.episode = OPEN, None
                ep.kind = self.classify(ep)
                self.history.append(ep)
                events += self._map(ep, t)
        return events

    def _accumulate(self, dt: float, cr: bool, cl: bool) -> None:
        ep = self.episode
        ms = min(dt, self.s.max_gap_ms / 1000.0) * 1000.0
        ep.frames += 1
        if cr and cl:
            ep.both_ms += ms
        elif cr:
            ep.right_only_ms += ms
        elif cl:
            ep.left_only_ms += ms

    def classify(self, ep: Episode) -> str:
        s = self.s
        d = ep.duration_ms
        if ep.frames < 1:
            return NATURAL
        total = max(ep.both_ms + ep.right_only_ms + ep.left_only_ms, 1e-6)
        one = max(ep.right_only_ms, ep.left_only_ms) / total
        if one >= s.wink_fraction:
            if s.wink_min_ms <= d <= s.wink_max_ms:
                return WINK_RIGHT if ep.right_only_ms > ep.left_only_ms else WINK_LEFT
            return REJECTED if d >= s.wink_min_ms else NATURAL
        if d < s.natural_max_ms:
            return NATURAL
        if d < s.short_max_ms:
            return SHORT
        if d <= s.long_max_ms:
            return LONG
        if d <= s.extra_long_max_ms:
            return EXTRA_LONG
        return VERY_LONG

    def _emit(self, action: str, ep: Episode, t: float, gesture: str, first: Episode | None = None) -> list[GestureEvent]:
        if action != TOGGLE_PAUSE and t < self.cooldown_until:
            return []
        start = first.t_start if first is not None else ep.t_start
        self.cooldown_until = t + self.s.cooldown_ms / 1000.0
        self._confirmed_t = t
        return [GestureEvent(action, gesture, start, ep.t_end, t, (ep.t_end - start) * 1000.0)]

    def _map(self, ep: Episode, t: float) -> list[GestureEvent]:
        s, k = self.s, ep.kind
        if k == VERY_LONG:
            self.pending = None
            return self._emit(TOGGLE_PAUSE, ep, t, k) if s.pause_on_very_long else []
        scheme = s.scheme
        if scheme == "wink":
            mapping = {WINK_LEFT: LEFT_CLICK, WINK_RIGHT: RIGHT_CLICK, LONG: DOUBLE_CLICK}
            return self._emit(mapping[k], ep, t, k) if k in mapping else []
        if scheme == "panel":
            return self._emit(CONFIRM, ep, t, k) if k == LONG else []
        if scheme == "dwell":
            return []
        # схема «blink»: длинное — левый, два коротких — двойной, настраиваемый жест — правый
        right_g = {"extra_long": EXTRA_LONG, "wink_left": WINK_LEFT, "wink_right": WINK_RIGHT}.get(s.right_click_gesture)
        if k == LONG:
            self.pending = None
            return self._emit(LEFT_CLICK, ep, t, k)
        if right_g is not None and k == right_g:
            self.pending = None
            return self._emit(RIGHT_CLICK, ep, t, k)
        if k == SHORT:
            if self.pending is not None and ep.t_start <= self.pending[1] + 1e-9:
                first = self.pending[0]
                self.pending = None
                return self._emit(DOUBLE_CLICK, ep, t, "double_short", first)
            if t >= self.cooldown_until:
                self.pending = (ep, ep.t_end + s.double_window_ms / 1000.0)
            return []
        return []
