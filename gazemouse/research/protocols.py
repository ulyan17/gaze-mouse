"""Формальные протоколы испытаний (логика без интерфейса).

Протокол точности позиционирования (раздел 24 ТЗ)
-------------------------------------------------
* ≥ 25 независимых контрольных положений по всей площади экрана
  (стратифицированная выборка по сетке 5×5), не ближе 6 % диагонали к
  калибровочным точкам; каждое положение предъявляется ``repetitions`` раз;
  порядок перемешан; зерно фиксируется в результатах.
* Единица наблюдения — независимая попытка фиксации. Параметры заданы
  заранее: ``transition_ms`` — ожидание перевода взгляда, ``window_ms`` — окно
  измерения, оценка точки = медиана отсчётов окна, попытка неудачна, если
  достоверных отсчётов меньше ``min_valid_frac`` от ожидаемых за
  ``max_trial_ms``. Неудачные попытки входят в долю попаданий как промахи;
  доля потери отслеживания публикуется отдельно.
* Отдельно считаются ошибки: прогноза модели (без фильтра), отфильтрованной
  точки, системного курсора (если управление активно). Метрики не смешиваются.
* Радиусы 25, 50, 60, 75, 100, 150 px; основной — 60 px (цель Ø120 px на
  1920×1080). Угловая ошибка — только при введённых измеренных размерах
  экрана и расстоянии до глаз.

Режимы ``selection`` (выбор цели удержанием) и ``click`` (подтверждение
морганием) измеряют успешность фактического выбора цели и клика.

Протокол проверки моргания и ложных кликов (раздел 25 ТЗ)
---------------------------------------------------------
Десять сценариев: естественное моргание, левый, правый, двойной клик,
частое моргание, длительное закрытие глаз, перекрытие лица, поворот головы,
потеря камеры, возвращение лица. Для положительных сценариев подаются
сигналы; жест в окне ответа после сигнала — TP, другой жест — ошибка
классификации, отсутствие — FN; любые действия вне окон и в отрицательных
сценариях — FP. TN — естественные моргания (эпизоды закрытия глаз) без действия.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from ..gaze.calibration import validation_layout
from . import metrics as M


# ======================================================================
@dataclass
class AccuracyConfig:
    screen: tuple[int, int] = (1920, 1080)
    n_positions: int = 25
    repetitions: int = 2
    seed: int = 2026
    transition_ms: float = 800.0
    window_ms: float = 1000.0
    max_trial_ms: float = 3000.0
    min_valid_frac: float = 0.5
    expected_fps: float = 30.0
    radii: tuple = M.DEFAULT_RADII
    main_radius: float = 60.0
    target_diameter: float = 120.0
    margin: float = 0.06
    calibration_points: list = field(default_factory=list)   # нормированные (0…1)
    mode: str = "pointing"            # pointing | selection | click
    selection_dwell_ms: float = 1000.0
    screen_width_mm: float | None = None
    screen_height_mm: float | None = None
    distance_mm: float | None = None


@dataclass
class Trial:
    id: int
    target: tuple[float, float]
    rep: int
    t_start: float = 0.0
    status: str = "pending"        # ok | failed
    raw: list = field(default_factory=list)
    filt: list = field(default_factory=list)
    cursor: list = field(default_factory=list)
    frames: int = 0
    lost_frames: int = 0
    selected_ms: float | None = None
    click_ok: bool | None = None


class AccuracyProtocol:
    def __init__(self, cfg: AccuracyConfig) -> None:
        self.cfg = cfg
        w, h = cfg.screen
        pos = validation_layout(cfg.n_positions, cfg.calibration_points, cfg.margin, cfg.seed, 0.06)
        trials = [(p, r) for r in range(cfg.repetitions) for p in pos]
        order = np.random.default_rng(cfg.seed + 1).permutation(len(trials))
        self.trials = [Trial(i, (trials[k][0][0] * w, trials[k][0][1] * h), trials[k][1]) for i, k in enumerate(order)]
        self.positions = [(x * w, y * h) for x, y in pos]
        self.i = 0
        self.phase = "intro"
        self._inside_since: float | None = None
        self.t_begin = time.time()

    @property
    def done(self) -> bool:
        return self.phase == "done"

    def current(self) -> Trial | None:
        return self.trials[self.i] if self.i < len(self.trials) else None

    def start(self, t: float) -> None:
        self.phase = "transition"
        self.trials[0].t_start = t

    def view(self, t: float) -> dict:
        tr = self.current()
        el = (t - tr.t_start) * 1000.0 if tr else 0.0
        return {"phase": self.phase, "target": tr.target if tr else None, "index": self.i, "total": len(self.trials),
                "measuring": self.phase == "measure", "elapsed_ms": el, "mode": self.cfg.mode}

    def _next(self, t: float) -> None:
        self.i += 1
        self._inside_since = None
        if self.i >= len(self.trials):
            self.phase = "done"
        else:
            self.trials[self.i].t_start = t
            self.phase = "transition"

    def gesture(self, t: float, point) -> None:
        """Режим click: намеренный жест — попытка клика по цели."""
        tr = self.current()
        if self.cfg.mode != "click" or tr is None or self.phase not in ("transition", "measure"):
            return
        ok = point is not None and math.hypot(point[0] - tr.target[0], point[1] - tr.target[1]) <= self.cfg.target_diameter / 2
        tr.click_ok = ok
        tr.selected_ms = (t - tr.t_start) * 1000.0
        tr.status = "ok"
        self._next(t)

    def update(self, t: float, raw, filt, cursor, tracking_ok: bool) -> None:
        tr = self.current()
        if tr is None or self.phase in ("intro", "done"):
            return
        c = self.cfg
        el = (t - tr.t_start) * 1000.0
        if c.mode == "selection":
            r = c.target_diameter / 2
            if filt is not None and tracking_ok and math.hypot(filt[0] - tr.target[0], filt[1] - tr.target[1]) <= r:
                self._inside_since = self._inside_since or t
                if (t - self._inside_since) * 1000.0 >= c.selection_dwell_ms:
                    tr.selected_ms = el
                    tr.status = "ok"
                    self._next(t)
                    return
            else:
                self._inside_since = None
            if el >= c.max_trial_ms + c.selection_dwell_ms:
                tr.status = "failed"
                self._next(t)
            return
        if c.mode == "click":
            if el >= c.max_trial_ms + 2000:
                tr.status, tr.click_ok = "failed", False
                self._next(t)
            return
        if el < c.transition_ms:
            self.phase = "transition"
            return
        self.phase = "measure"
        tr.frames += 1
        if tracking_ok and raw is not None:
            tr.raw.append(tuple(raw))
            if filt is not None:
                tr.filt.append(tuple(filt))
            if cursor is not None:
                tr.cursor.append(tuple(cursor))
        else:
            tr.lost_frames += 1
        expected = c.expected_fps * c.window_ms / 1000.0
        if el >= c.transition_ms + c.window_ms and len(tr.raw) >= c.min_valid_frac * expected:
            tr.status = "ok"
            self._next(t)
        elif el >= c.max_trial_ms:
            tr.status = "ok" if len(tr.raw) >= c.min_valid_frac * expected else "failed"
            self._next(t)

    # ------------------------------------------------------------------
    def _errors(self, attr: str) -> tuple[list[float], list[dict]]:
        errs, items = [], []
        for tr in self.trials:
            pts = getattr(tr, attr)
            if tr.status != "ok" or not pts:
                items.append({"id": tr.id, "target": tr.target, "estimate": None, "error": None})
                continue
            est = np.median(np.array(pts), axis=0)
            e = float(np.hypot(*(est - np.array(tr.target))))
            errs.append(e)
            items.append({"id": tr.id, "target": tr.target, "estimate": est.tolist(), "error": e,
                          "region": M.region_of(tr.target[0], tr.target[1], *self.cfg.screen),
                          "zone": M.center_or_periphery(tr.target[0], tr.target[1], *self.cfg.screen)})
        return errs, items

    def _summary(self, errs: list[float], items: list[dict]) -> dict:
        c = self.cfg
        failures = sum(1 for it in items if it["error"] is None)
        out = {"stats": M.error_stats(errs), "hit_rates": M.hit_rates(errs, c.radii, failures), "failures": failures,
               "n_trials": len(items), "median_ci95": M.bootstrap_ci(errs, np.median),
               "mean_ci95": M.bootstrap_ci(errs, np.mean)}
        main = M.hit_rate(errs, c.main_radius, failures)
        out["hit_rate_main"] = main
        by_zone, by_region = {}, {}
        for it in items:
            if it["error"] is None:
                continue
            by_zone.setdefault(it["zone"], []).append(it["error"])
            by_region.setdefault(it["region"], []).append(it["error"])
        out["by_zone"] = {k: M.error_stats(v) for k, v in by_zone.items()}
        out["by_region"] = {k: M.error_stats(v) for k, v in by_region.items()}
        if c.screen_width_mm and c.distance_mm:
            ppm = c.screen[0] / c.screen_width_mm
            out["angular_deg"] = M.error_stats([M.angular_error_deg(e, ppm, c.distance_mm) for e in errs])
        return out

    def results(self) -> dict:
        c = self.cfg
        res = {"protocol": "accuracy", "definition": asdict(c), "started": time.strftime("%Y-%m-%d %H:%M:%S",
                                                                                         time.localtime(self.t_begin))}
        frames = sum(t.frames for t in self.trials)
        lost = sum(t.lost_frames for t in self.trials)
        res["tracking_loss_fraction"] = lost / frames if frames else None
        if c.mode == "pointing":
            for attr, name in (("raw", "gaze_raw"), ("filt", "gaze_filtered"), ("cursor", "cursor")):
                errs, items = self._errors(attr)
                if attr == "cursor" and not errs:
                    res[name] = None
                    continue
                res[name] = self._summary(errs, items)
                res[name]["items"] = items
        elif c.mode == "selection":
            ok = [t for t in self.trials if t.status == "ok"]
            res["selection"] = {"success": len(ok), "n": len(self.trials),
                                "rate": len(ok) / len(self.trials) if self.trials else 0,
                                "ci95": M.wilson_ci(len(ok), len(self.trials)),
                                "time_ms": M.error_stats([t.selected_ms for t in ok])}
        else:
            ok = [t for t in self.trials if t.click_ok]
            res["click"] = {"success": len(ok), "n": len(self.trials),
                            "rate": len(ok) / len(self.trials) if self.trials else 0,
                            "ci95": M.wilson_ci(len(ok), len(self.trials)),
                            "time_ms": M.error_stats([t.selected_ms for t in ok])}
        res["trials"] = [{"id": t.id, "target": t.target, "rep": t.rep, "status": t.status, "n_raw": len(t.raw),
                          "frames": t.frames, "lost_frames": t.lost_frames, "selected_ms": t.selected_ms,
                          "click_ok": t.click_ok} for t in self.trials]
        return res


# ======================================================================
@dataclass
class Scenario:
    key: str
    title: str
    instruction: str
    duration_s: float
    cue_every_s: float = 0.0
    n_cues: int = 0
    expected: str | None = None      # ожидаемое действие на сигнал; None — отрицательный сценарий
    cue_text: str = ""


def default_scenarios(scheme: str = "blink", pause_enabled: bool = True, short: bool = False) -> list[Scenario]:
    """Сценарии с учётом выбранной схемы (жесты левого/правого/двойного клика зависят от схемы)."""
    k = 0.25 if short else 1.0
    if scheme == "wink":
        left, right, dbl = "подмигните ЛЕВЫМ глазом", "подмигните ПРАВЫМ глазом", "закройте оба глаза на 1 секунду"
    else:
        left, right, dbl = "закройте глаза на 1 секунду", "закройте глаза на 2 секунды", "моргните дважды (по 0.4 с)"
    sc = [
        Scenario("natural", "Естественное моргание", "Смотрите на экран и моргайте как обычно. Ничего не делайте.",
                 120 * k),
        Scenario("left", "Левый клик", f"По сигналу {left}.", 0, 6, max(3, int(10 * k)), "left_click", left),
        Scenario("right", "Правый клик", f"По сигналу {right}.", 0, 7, max(3, int(10 * k)), "right_click", right),
        Scenario("double", "Двойной клик", f"По сигналу {dbl}.", 0, 7, max(3, int(10 * k)), "double_click", dbl),
        Scenario("frequent", "Частое моргание", "Моргайте часто и быстро, как при сухости глаз.", 30 * k),
        Scenario("long_close", "Длительное закрытие глаз", "По сигналу закройте глаза примерно на 5 секунд.", 0, 10,
                 3, "toggle_pause" if pause_enabled else None, "закройте глаза на 5 секунд"),
        Scenario("occlusion", "Перекрытие лица", "По сигналу закройте лицо рукой на 2 секунды.", 0, 6, 3, None,
                 "закройте лицо рукой"),
        Scenario("head", "Поворот головы", "Медленно поворачивайте голову влево-вправо и вверх-вниз.", 30 * k),
        Scenario("camera_loss", "Потеря камеры", "По сигналу помощник закрывает объектив камеры на 3 секунды.",
                 0, 8, 2, None, "закройте объектив камеры"),
        Scenario("return", "Возвращение лица", "По сигналу отвернитесь от камеры или выйдите из кадра на 3 секунды, "
                                                 "затем вернитесь.", 0, 9, 2, None, "отвернитесь и вернитесь"),
    ]
    for s in sc:
        if s.n_cues:
            s.duration_s = s.cue_every_s * s.n_cues + 3.0
    return sc


ACTIONS = ["left_click", "right_click", "double_click", "toggle_pause", "confirm"]


class BlinkProtocol:
    RESPONSE_S = 3.5    # окно ответа после сигнала (плюс длительность жеста)

    def __init__(self, scenarios: list[Scenario], scheme: str) -> None:
        self.scenarios = scenarios
        self.scheme = scheme
        self.i = -1
        self.t0 = 0.0
        self.phase = "intro"
        self.log: list[dict] = []      # все события с привязкой к сценарию
        self.cues: list[dict] = []
        self.episodes: list[dict] = []
        self.t_begin = time.time()

    @property
    def done(self) -> bool:
        return self.phase == "done"

    def current(self) -> Scenario | None:
        return self.scenarios[self.i] if 0 <= self.i < len(self.scenarios) else None

    def next(self, t: float) -> None:
        self.i += 1
        if self.i >= len(self.scenarios):
            self.phase = "done"
            return
        self.t0 = t
        self.phase = "run"
        sc = self.scenarios[self.i]
        for k in range(sc.n_cues):
            self.cues.append({"scenario": sc.key, "t": t + 2.0 + k * sc.cue_every_s, "expected": sc.expected,
                              "detected": None, "latency_ms": None})

    def view(self, t: float) -> dict:
        sc = self.current()
        if sc is None:
            return {"phase": self.phase}
        el = t - self.t0
        cue_now = any(c["scenario"] == sc.key and 0 <= t - c["t"] < 1.0 for c in self.cues)
        return {"phase": self.phase, "title": sc.title, "instruction": sc.instruction, "cue": cue_now,
                "cue_text": sc.cue_text, "progress": min(1.0, el / sc.duration_s), "index": self.i,
                "total": len(self.scenarios), "left_s": max(0.0, sc.duration_s - el)}

    def update(self, t: float, events: list, episodes: list | None = None) -> None:
        sc = self.current()
        if sc is None or self.phase != "run":
            return
        for ev in events:
            if ev.kind != "gesture":
                continue
            a = ev.data.get("action")
            row = {"scenario": sc.key, "t": ev.t, "action": a, "gesture": ev.data.get("gesture"),
                   "latency_ms": ev.data.get("latency_ms"), "matched": False}
            for c in self.cues:
                if c["scenario"] == sc.key and c["detected"] is None and c["t"] <= ev.t <= c["t"] + self.RESPONSE_S + 3.0:
                    c["detected"] = a
                    c["latency_ms"] = ev.data.get("latency_ms")
                    c["from_cue_ms"] = (ev.t - c["t"]) * 1000.0
                    row["matched"] = True
                    break
            self.log.append(row)
        for e in episodes or []:
            self.episodes.append({"scenario": sc.key, **e})
        if t - self.t0 >= sc.duration_s:
            self.next(t)

    def results(self) -> dict:
        labels_exp = ["left_click", "right_click", "double_click", "toggle_pause", "none"]
        labels_det = ["left_click", "right_click", "double_click", "toggle_pause", "confirm", "none"]
        conf = {e: {d: 0 for d in labels_det} for e in labels_exp}
        tp = fn = fp = 0
        latencies = []
        for c in self.cues:
            exp = c["expected"] or "none"
            det = c["detected"] or "none"
            conf[exp][det] += 1
            if c["expected"] is not None:
                if det == c["expected"]:
                    tp += 1
                    if c.get("latency_ms") is not None:
                        latencies.append(c["latency_ms"])
                elif det == "none":
                    fn += 1
                else:
                    fp += 1
            elif det != "none":
                fp += 1
        unmatched = [r for r in self.log if not r["matched"]]
        for r in unmatched:
            conf["none"][r["action"] if r["action"] in labels_det else "confirm"] += 1
        fp += len(unmatched)
        neg_time_min = sum(s.duration_s for s in self.scenarios[: max(self.i, 0) + 1] if s.expected is None) / 60.0
        neg_fp = sum(1 for r in unmatched if self._sc(r["scenario"]).expected is None) + \
            sum(1 for c in self.cues if c["expected"] is None and c["detected"])
        nat = [e for e in self.episodes if e.get("kind") == "natural"]
        tn = sum(1 for e in nat if not e.get("action"))
        clicks_per_min = neg_fp / neg_time_min if neg_time_min > 0 else None
        res = {"protocol": "blink", "scheme": self.scheme, "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t_begin)),
               "scenarios": [asdict(s) for s in self.scenarios],
               "classification": M.classification(tp, fp, fn, tn),
               "false_clicks_negative": neg_fp, "negative_time_min": neg_time_min,
               "false_clicks_per_min": clicks_per_min,
               "false_clicks_per_min_ci95": M.poisson_rate_ci(neg_fp, neg_time_min) if neg_time_min > 0 else None,
               "false_clicks_per_10min": clicks_per_min * 10 if clicks_per_min is not None else None,
               "latency_ms": M.error_stats(latencies), "confusion": conf, "cues": self.cues, "events": self.log,
               "repeated_events": self._repeats(),
               "note": "Целевые показатели (≥95 % распознавания, ≤1 ложного клика за 10 минут) подтверждаются только "
                       "реальным испытанием с достаточной суммарной длительностью наблюдения."}
        return res

    def _sc(self, key: str) -> Scenario:
        return next(s for s in self.scenarios if s.key == key)

    def _repeats(self) -> int:
        """Повторные события: два действия с интервалом < 300 мс."""
        ts = sorted(r["t"] for r in self.log)
        return sum(1 for a, b in zip(ts, ts[1:]) if b - a < 0.3)
