"""Индивидуальная калибровка моргания.

Этапы (конечный автомат, интерфейс опрашивает :meth:`BlinkCalibration.view`):

1. ``natural`` (12 с) — «смотрите спокойно, моргайте как обычно»: уровень
   открытого глаза каждого глаза (медиана EAR вне морганий) и длительности
   естественных морганий;
2. ``closed`` — три раза по сигналу закрыть оба глаза на ~1 с: уровень
   закрытого глаза (медиана EAR в середине закрытия) и длительность
   намеренного моргания;
3. ``wink_left``/``wink_right`` (необязательно) — по два подмигивания: проверка,
   может ли пользователь закрыть один глаз, не закрывая другой.

Результат: уровни EAR для каждого глаза, рекомендуемая граница
«естественное/намеренное» (95-й перцентиль естественных + 80 мс, в пределах
250–450 мс) и рекомендуемая схема (подмигивание не считается обязательным
навыком: схема ``wink`` предлагается только если оба подмигивания удались).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .blink import EyeLevels


@dataclass
class BlinkCalibrationResult:
    right: EyeLevels
    left: EyeLevels
    natural_durations_ms: list[float] = field(default_factory=list)
    intentional_durations_ms: list[float] = field(default_factory=list)
    natural_max_ms: float = 320.0
    wink_left_ok: bool = False
    wink_right_ok: bool = False
    recommended_scheme: str = "blink"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"right": self.right.to_dict(), "left": self.left.to_dict(),
                "natural_durations_ms": self.natural_durations_ms,
                "intentional_durations_ms": self.intentional_durations_ms,
                "natural_max_ms": self.natural_max_ms, "wink_left_ok": self.wink_left_ok,
                "wink_right_ok": self.wink_right_ok, "recommended_scheme": self.recommended_scheme,
                "warnings": self.warnings}

    @classmethod
    def from_dict(cls, d: dict) -> "BlinkCalibrationResult":
        return cls(EyeLevels(**d["right"]), EyeLevels(**d["left"]), d.get("natural_durations_ms", []),
                   d.get("intentional_durations_ms", []), d.get("natural_max_ms", 320.0),
                   d.get("wink_left_ok", False), d.get("wink_right_ok", False),
                   d.get("recommended_scheme", "blink"), d.get("warnings", []))


def _episodes(t: np.ndarray, closed: np.ndarray) -> list[tuple[float, float]]:
    out, start = [], None
    for ti, c in zip(t, closed):
        if c and start is None:
            start = ti
        elif not c and start is not None:
            out.append((start, ti))
            start = None
    return out


class BlinkCalibration:
    STEPS = ["natural", "closed", "wink_left", "wink_right", "done"]
    TEXT = {
        "natural": "Смотрите на экран спокойно и моргайте как обычно",
        "closed": "Когда точка станет красной — закройте оба глаза. Откройте, когда она станет зелёной",
        "wink_left": "По сигналу закройте только ЛЕВЫЙ глаз (если не получается — просто подождите)",
        "wink_right": "По сигналу закройте только ПРАВЫЙ глаз (если не получается — просто подождите)",
        "done": "Калибровка моргания завершена",
    }

    def __init__(self, natural_s: float = 12.0, n_closed: int = 3, winks: bool = True) -> None:
        self.natural_s, self.n_closed, self.winks = natural_s, n_closed, winks
        self.step = "natural"
        self.t0: float | None = None
        self._data: dict[str, list] = {k: [] for k in self.STEPS}
        self.result: BlinkCalibrationResult | None = None

    # расписание сигналов: (начало закрытия, конец закрытия) относительно начала этапа
    def cues(self, step: str) -> list[tuple[float, float]]:
        if step == "closed":
            return [(1.5 + 3.0 * i, 2.5 + 3.0 * i) for i in range(self.n_closed)]
        if step in ("wink_left", "wink_right"):
            return [(1.5 + 3.0 * i, 2.3 + 3.0 * i) for i in range(2)]
        return []

    def step_duration(self, step: str) -> float:
        if step == "natural":
            return self.natural_s
        c = self.cues(step)
        return c[-1][1] + 1.5 if c else 0.0

    def view(self, t: float) -> dict:
        el = 0.0 if self.t0 is None else t - self.t0
        cue = "wait"
        for a, b in self.cues(self.step):
            if a <= el < b:
                cue = "close"
            elif b <= el < b + 0.6:
                cue = "open"
        return {"step": self.step, "message": self.TEXT[self.step], "cue": cue,
                "progress": min(1.0, el / max(self.step_duration(self.step), 1e-6)) if self.step != "done" else 1.0}

    def update(self, t: float, ear_r: float | None, ear_l: float | None) -> str:
        if self.step == "done":
            return self.step
        if self.t0 is None:
            self.t0 = t
        el = t - self.t0
        if ear_r is not None and ear_l is not None:
            self._data[self.step].append((el, ear_r, ear_l))
        if el >= self.step_duration(self.step):
            i = self.STEPS.index(self.step) + 1
            nxt = self.STEPS[i]
            if nxt.startswith("wink") and not self.winks:
                nxt = "done"
            self.step, self.t0 = nxt, None
            if nxt == "done":
                self._compute()
        return self.step

    def _compute(self) -> None:
        warn = []
        nat = np.array(self._data["natural"]) if self._data["natural"] else np.zeros((0, 3))
        if len(nat) < 30:
            warn.append("Мало данных на этапе естественного моргания — лицо терялось")
        o_r = float(np.percentile(nat[:, 1], 75)) if len(nat) else 0.3
        o_l = float(np.percentile(nat[:, 2], 75)) if len(nat) else 0.3
        cl = np.array(self._data["closed"]) if self._data["closed"] else np.zeros((0, 3))
        closed_r, closed_l, intentional = [], [], []
        for a, b in self.cues("closed"):
            seg = cl[(cl[:, 0] >= a + 0.35) & (cl[:, 0] <= b + 0.1)] if len(cl) else cl
            if len(seg):
                closed_r += list(seg[:, 1])
                closed_l += list(seg[:, 2])
        c_r = float(np.median(closed_r)) if closed_r else 0.35 * o_r
        c_l = float(np.median(closed_l)) if closed_l else 0.35 * o_l
        if not closed_r:
            warn.append("Закрытие глаз по сигналу не зарегистрировано — использованы типовые уровни")
        if c_r > 0.8 * o_r or c_l > 0.8 * o_l:
            warn.append("Разница между открытым и закрытым глазом мала — моргание будет распознаваться ненадёжно")
            c_r, c_l = min(c_r, 0.5 * o_r), min(c_l, 0.5 * o_l)
        right, left = EyeLevels(o_r, c_r), EyeLevels(o_l, c_l)
        thr_r, thr_l = c_r + 0.5 * (o_r - c_r), c_l + 0.5 * (o_l - c_l)
        nat_d = []
        if len(nat):
            closed = (nat[:, 1] < thr_r) & (nat[:, 2] < thr_l)
            nat_d = [(b - a) * 1000.0 for a, b in _episodes(nat[:, 0], closed)]
        if len(cl):
            closed = (cl[:, 1] < thr_r) & (cl[:, 2] < thr_l)
            intentional = [(b - a) * 1000.0 for a, b in _episodes(cl[:, 0], closed) if b - a > 0.2]
        nmax = float(np.clip(np.percentile(nat_d, 95) + 80.0, 250.0, 450.0)) if len(nat_d) >= 3 else 320.0

        def wink_ok(step: str, eye: int) -> bool:
            d = np.array(self._data[step]) if self._data[step] else np.zeros((0, 3))
            ok = 0
            for a, b in self.cues(step):
                seg = d[(d[:, 0] >= a + 0.25) & (d[:, 0] <= b)] if len(d) else d
                if len(seg) < 3:
                    continue
                me = seg[:, eye]
                other = seg[:, 2 if eye == 1 else 1]
                lvl_me = (right if eye == 1 else left)
                lvl_ot = (left if eye == 1 else right)
                if np.median(me) < lvl_me.closed + 0.4 * (lvl_me.open - lvl_me.closed) and \
                        np.median(other) > lvl_ot.closed + 0.6 * (lvl_ot.open - lvl_ot.closed):
                    ok += 1
            return ok >= 2

        wl = wink_ok("wink_left", 2) if self.winks else False
        wr = wink_ok("wink_right", 1) if self.winks else False
        self.result = BlinkCalibrationResult(right, left, nat_d, intentional, nmax, wl, wr,
                                             "wink" if (wl and wr) else "blink", warn)
