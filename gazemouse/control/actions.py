"""Действия мыши поверх бэкенда: режимы, одноразовые команды, защита от серии кликов.

Действия: абсолютное и относительное перемещение, левый/правый/двойной клик,
вертикальная и горизонтальная прокрутка, начало и конец перетаскивания,
отмена, пауза/продолжение (последние две — в модуле безопасности).

Одноразовая команда: пользователь выбирает на панели, например, «Правый
клик»; следующий подтверждённый жест (моргание, удержание взгляда) выполнит
правый клик, после чего контроллер вернётся к основному действию (левый клик).

Защита от неконтролируемой серии кликов: не больше ``max_clicks`` за
``click_window_s``; при превышении действие не выполняется и возвращается
признак ``flood`` — модуль безопасности ставит управление на паузу.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass

from .backends import MouseBackend
from .monitors import VirtualDesktop

LEFT, RIGHT, DOUBLE = "left_click", "right_click", "double_click"
DRAG, SCROLL, ZOOM = "drag", "scroll", "zoom"
ARMABLE = (LEFT, RIGHT, DOUBLE, DRAG, SCROLL, ZOOM)
ACTION_RU = {LEFT: "Левый клик", RIGHT: "Правый клик", DOUBLE: "Двойной клик", DRAG: "Перетаскивание",
             SCROLL: "Прокрутка", ZOOM: "Точное наведение"}


@dataclass
class ActionResult:
    done: bool
    text: str
    flood: bool = False
    request: str = ""        # запрос интерфейсу (например, открыть лупу точного наведения)


class MouseController:
    def __init__(self, backend: MouseBackend, desktop: VirtualDesktop, cs) -> None:
        self.backend, self.desktop, self.cs = backend, desktop, cs
        self.default_action = LEFT
        self.armed: str | None = None          # одноразовая команда
        self.mode = "normal"                   # normal | drag | scroll
        self.scroll_anchor: tuple[float, float] | None = None
        self._scroll_acc = [0.0, 0.0]
        self._clicks: deque[float] = deque()
        self.last_cmd: tuple[float, float] | None = None
        self.last_cmd_t = 0.0
        self._rel_last_t: float | None = None
        self.cursor: tuple[float, float] | None = None

    # --- перемещение ----------------------------------------------------------
    def move(self, x: float, y: float, t: float | None = None) -> tuple[float, float]:
        t = time.perf_counter() if t is None else t
        if self.mode == "scroll":
            return self.cursor or (x, y)
        if self.cs.mode == "relative" and self.cursor is not None:
            # относительный режим: скорость курсора пропорциональна отклонению взгляда от курсора
            dt = 0.0 if self._rel_last_t is None else min(t - self._rel_last_t, 0.1)
            cx, cy = self.cursor
            dx, dy = x - cx, y - cy
            dist = math.hypot(dx, dy)
            dz = self.cs.relative_deadzone_px
            if dist > dz:
                k = (dist - dz) / dist * self.cs.relative_gain * dt
                x, y = cx + dx * k, cy + dy * k
            else:
                x, y = cx, cy
        self._rel_last_t = t
        x, y = self.desktop.clamp(x, y)
        self.backend.move(x, y)
        self.cursor = (x, y)
        self.last_cmd, self.last_cmd_t = (x, y), t
        return x, y

    def physical_input(self, t: float | None = None) -> bool:
        """Курсор сдвинут не нами: позиция заметно отличается от последней заданной."""
        if self.last_cmd is None:
            return False
        t = time.perf_counter() if t is None else t
        if t - self.last_cmd_t < 0.05:
            return False
        pos = self.backend.position()
        if pos is None:
            return False
        return math.hypot(pos[0] - self.last_cmd[0], pos[1] - self.last_cmd[1]) > self.cs.physical_move_px

    # --- команды -----------------------------------------------------------------
    def arm(self, action: str | None) -> None:
        if action is not None and action not in ARMABLE:
            raise ValueError(action)
        self.armed = action

    def _flood(self, t: float) -> bool:
        while self._clicks and t - self._clicks[0] > self.cs.click_window_s:
            self._clicks.popleft()
        return len(self._clicks) >= self.cs.max_clicks

    def _click(self, button: str, count: int, x: float, y: float, t: float, label: str) -> ActionResult:
        if self._flood(t):
            return ActionResult(False, "Слишком много кликов подряд — управление приостановлено", flood=True)
        self.move(x, y, t)
        self.backend.click(button, count)
        self._clicks.append(t)
        return ActionResult(True, label)

    def perform(self, action: str, x: float, y: float, t: float | None = None) -> ActionResult:
        """Выполнить действие в точке (x, y). ``confirm`` — выполнить выбранное на панели действие."""
        t = time.perf_counter() if t is None else t
        if self.mode == "drag":
            return self.end_drag(x, y, t)
        if self.mode == "scroll":
            self.stop_scroll()
            return ActionResult(True, "Прокрутка завершена")
        if action == "confirm":
            action = self.armed or self.default_action
            self.armed = None
        elif self.armed is not None and action == LEFT:
            # одноразовая команда заменяет основное действие следующего жеста
            action, self.armed = self.armed, None
        if action == LEFT:
            return self._click("left", 1, x, y, t, "Левый клик")
        if action == RIGHT:
            return self._click("right", 1, x, y, t, "Правый клик")
        if action == DOUBLE:
            return self._click("left", 2, x, y, t, "Двойной клик")
        if action == DRAG:
            return self.begin_drag(x, y, t)
        if action == SCROLL:
            return self.start_scroll(x, y)
        if action == ZOOM:
            return ActionResult(True, "Точное наведение", request="zoom")
        return ActionResult(False, f"Неизвестное действие {action}")

    def begin_drag(self, x, y, t) -> ActionResult:
        if self._flood(t):
            return ActionResult(False, "Слишком много кликов подряд — управление приостановлено", flood=True)
        self.move(x, y, t)
        self.backend.button("left", True)
        self._clicks.append(t)
        self.mode = "drag"
        return ActionResult(True, "Перетаскивание: наведите взгляд на место назначения и подтвердите")

    def end_drag(self, x, y, t) -> ActionResult:
        self.move(x, y, t)
        self.backend.button("left", False)
        self.mode = "normal"
        return ActionResult(True, "Перетаскивание завершено")

    def start_scroll(self, x, y) -> ActionResult:
        self.mode = "scroll"
        self.scroll_anchor = (x, y)
        self._scroll_acc = [0.0, 0.0]
        return ActionResult(True, "Прокрутка: смотрите выше или ниже точки, подтвердите для выхода")

    def stop_scroll(self) -> None:
        self.mode = "normal"
        self.scroll_anchor = None

    def scroll_update(self, gx: float, gy: float, dt: float) -> int:
        """В режиме прокрутки: отклонение взгляда от якоря → шаги колеса. Возвращает число шагов."""
        if self.mode != "scroll" or self.scroll_anchor is None:
            return 0
        ax, ay = self.scroll_anchor
        dead = 80.0
        steps_total = 0
        for i, d in enumerate((ay - gy, gx - ax)):
            if abs(d) > dead:
                rate = (abs(d) - dead) / 200.0 * 6.0 * self.cs.scroll_speed   # шагов в секунду
                self._scroll_acc[i] += math.copysign(rate * dt, d)
            n = int(self._scroll_acc[i])
            if n:
                self._scroll_acc[i] -= n
                if i == 0:
                    self.backend.scroll(dy=n)
                elif self.backend.supports_hscroll:
                    self.backend.scroll(dx=n)
                steps_total += abs(n)
        return steps_total

    def cancel(self) -> str:
        """Отмена: отпустить кнопки, выйти из перетаскивания/прокрутки, снять одноразовую команду."""
        self.backend.release_all()
        self.mode = "normal"
        self.scroll_anchor = None
        self.armed = None
        return "Действие отменено"
