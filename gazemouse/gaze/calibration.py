"""Персональная калибровка: сбор фиксаций, выбор модели, независимая проверка.

Порядок сеанса (конечный автомат :class:`CalibrationSession`):

1. ``points`` — для каждой цели: перелёт цели (``settle_ms``) → ожидание
   устойчивой фиксации → сбор согласованных наблюдений → автоматический
   переход к следующей цели. Кадры моргания и низкого качества исключаются.
   Нажимать клавиши не нужно.
2. ``head_motion`` (необязательно) — пользователь смотрит на центральную точку
   и медленно поворачивает голову. Взгляд на точке неизменен, поэтому
   изменения глазных признаков объясняются только движением головы — это
   даёт модели данные для компенсации (вариант C).
3. ``fitting`` — выбор модели по перекрёстной проверке с исключением точки.
4. ``validation`` — новые цели, не совпадающие с калибровочными; прогноз
   строится по медиане признаков фиксации **без фильтрации**.
5. ``results`` — метрики, карта ошибок, рекомендации.

Устойчивость фиксации: за последние 300 мс средние по блокам 100 мс глазных
признаков (в единицах характерного масштаба) различаются меньше порога
``stability``. Во время сбора отсчёт, отклонившийся от медианы собранных
более чем на 3·``stability``, считается уходом взгляда — сбор перезапускается.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from ..research import metrics as M
from . import features as F
from .models import Regressor, SelectionReport, select_model

MIN_POINTS = {5: 4, 9: 6, 16: 10}


# ----------------------------------------------------------------------
def calibration_layout(n: int, margin: float = 0.08) -> list[tuple[float, float]]:
    """Нормированные (0…1) положения калибровочных точек, порядок «змейкой»."""
    if n == 5:
        m = margin
        return [(0.5, 0.5), (m, m), (1 - m, m), (1 - m, 1 - m), (m, 1 - m)]
    k = 4 if n >= 16 else 3
    g = np.linspace(margin, 1 - margin, k)
    rows = [[(float(x), float(y)) for x in g] for y in g]
    out = []
    for i, r in enumerate(rows):
        out += r if i % 2 == 0 else r[::-1]
    return out


def validation_layout(n: int, exclude: list[tuple[float, float]], margin: float = 0.08, seed: int = 7,
                      min_dist: float = 0.06) -> list[tuple[float, float]]:
    """Независимые проверочные точки: стратифицированная случайная выборка по сетке,
    не ближе ``min_dist`` (доля диагонали) к калибровочным точкам; порядок перемешан."""
    rng = np.random.default_rng(seed)
    k = max(2, int(math.ceil(math.sqrt(n))))
    cells = [(i, j) for j in range(k) for i in range(k)]
    rng.shuffle(cells)
    span = 1 - 2 * margin
    out: list[tuple[float, float]] = []
    for i, j in cells:
        if len(out) >= n:
            break
        for _ in range(60):
            x = margin + (i + rng.uniform(0.15, 0.85)) * span / k
            y = margin + (j + rng.uniform(0.15, 0.85)) * span / k
            d = min((math.hypot(x - a, (y - b) * 9 / 16) for a, b in exclude), default=1.0)
            if d >= min_dist:
                out.append((float(x), float(y)))
                break
    while len(out) < n:  # маловероятно: дозаполняем случайными допустимыми
        x, y = rng.uniform(margin, 1 - margin, 2)
        if min((math.hypot(x - a, (y - b) * 9 / 16) for a, b in exclude), default=1.0) >= min_dist:
            out.append((float(x), float(y)))
    return out


def to_px(points, w: int, h: int) -> list[tuple[float, float]]:
    return [(x * w, y * h) for x, y in points]


# ----------------------------------------------------------------------
@dataclass
class FixationResult:
    target: tuple[float, float]
    samples: np.ndarray                       # (n, len(RAW_FIELDS))
    status: str                               # "ok" | "failed" | "skipped"
    duration_s: float = 0.0
    restarts: int = 0
    excluded_blink: int = 0
    excluded_quality: int = 0

    @property
    def n(self) -> int:
        return 0 if self.samples is None else len(self.samples)

    def median(self) -> np.ndarray:
        return np.median(self.samples, axis=0)


class FixationCollector:
    """Сбор устойчивой фиксации на одной цели."""

    def __init__(self, target, settle_ms: float, collect_ms: float, max_ms: float, stability: float,
                 min_samples: int) -> None:
        self.target = tuple(target)
        self.settle, self.collect, self.max = settle_ms / 1000, collect_ms / 1000, max_ms / 1000
        self.stability, self.min_samples = stability, min_samples
        self.phase = "moving"
        self.t0: float | None = None
        self._buf: list[tuple[float, np.ndarray]] = []
        self._samples: list[np.ndarray] = []
        self._collect_t0 = 0.0
        self.restarts = 0
        self.excluded_blink = 0
        self.excluded_quality = 0
        self.result: FixationResult | None = None

    @property
    def progress(self) -> float:
        if self.phase != "collecting" or not self._samples:
            return 0.0
        return min(1.0, (self._last_t - self._collect_t0) / self.collect)

    def _stable(self, t: float) -> bool:
        win = [(tt, v) for tt, v in self._buf if t - tt <= 0.3]
        if len(win) < 4 or t - win[0][0] < 0.2:
            return False
        blocks = [[] for _ in range(3)]
        for tt, v in win:
            blocks[min(2, int((t - tt) / 0.1))].append(v)
        means = [np.mean(b, axis=0) for b in blocks if b]
        if len(means) < 2:
            return False
        rng = np.max(means, axis=0) - np.min(means, axis=0)
        return bool(np.all(rng < self.stability))

    def update(self, t: float, raw: np.ndarray | None, eyes_closed: bool) -> str:
        if self.result is not None:
            return self.phase
        if self.t0 is None:
            self.t0 = t
        self._last_t = t
        el = t - self.t0
        if el > self.max:
            self._finish("failed" if len(self._samples) < self.min_samples else "ok", t)
            return self.phase
        if el < self.settle:
            self.phase = "moving"
            return self.phase
        if eyes_closed:
            self.excluded_blink += 1
            self._buf.clear()
            return self.phase
        if raw is None:
            self.excluded_quality += 1
            return self.phase
        sv = F.stability_vector_raw(raw)
        self._buf.append((t, sv))
        self._buf = [(tt, v) for tt, v in self._buf if t - tt <= 0.5]
        if self.phase in ("moving", "seeking"):
            self.phase = "seeking"
            if self._stable(t):
                self.phase = "collecting"
                self._collect_t0 = t
                self._samples = []
        if self.phase == "collecting":
            if len(self._samples) >= 4:
                med = np.median([F.stability_vector_raw(s) for s in self._samples], axis=0)
                if np.any(np.abs(sv - med) > 3.0 * self.stability + 0.3):
                    self.restarts += 1
                    self.phase = "seeking"
                    self._samples = []
                    return self.phase
            self._samples.append(raw)
            if t - self._collect_t0 >= self.collect and len(self._samples) >= self.min_samples:
                self._finish("ok", t)
        return self.phase

    def _finish(self, status: str, t: float) -> None:
        arr = np.array(self._samples) if self._samples else np.zeros((0, len(F.RAW_FIELDS)))
        if status == "ok" and len(arr) >= 5:
            arr = robust_filter(arr)
        self.result = FixationResult(self.target, arr, status, t - (self.t0 or t), self.restarts,
                                     self.excluded_blink, self.excluded_quality)
        self.phase = "done" if status == "ok" else "failed"


def robust_filter(S: np.ndarray, k: float = 3.0) -> np.ndarray:
    """Исключить отсчёты, отклоняющиеся по глазным признакам больше k·MAD от медианы."""
    cols = [F.RAW_INDEX["gx"], F.RAW_INDEX["gy"]]
    X = S[:, cols]
    med = np.median(X, axis=0)
    mad = np.median(np.abs(X - med), axis=0) * 1.4826 + 1e-9
    keep = np.all(np.abs(X - med) <= k * mad + 1e-6, axis=1)
    return S[keep] if keep.sum() >= 3 else S


# ----------------------------------------------------------------------
POSE_MARGIN = {"yaw": 5.0, "pitch": 5.0, "roll": 5.0, "tx": 0.04, "ty": 0.04, "scale": 0.10}


@dataclass
class GazeMapper:
    """Обученная персональная модель: сырые измерения кадра → точка на экране калибровки (px)."""
    feature_set: str
    regressor: Regressor
    mean: np.ndarray
    scales: np.ndarray
    screen: tuple[int, int]
    ref: dict
    pose_range: dict
    selection: dict = field(default_factory=dict)
    created: str = ""

    def _z(self, R: np.ndarray) -> np.ndarray:
        Z = F.features_from_raw(R, self.feature_set, self.ref)
        return (Z - self.mean) / self.scales

    def predict_raw(self, R: np.ndarray) -> np.ndarray:
        return self.regressor.predict(self._z(np.atleast_2d(R)))

    def predict(self, raw: np.ndarray) -> tuple[float, float]:
        p = self.predict_raw(raw)[0]
        return float(p[0]), float(p[1])

    def pose_confidence(self, raw: np.ndarray) -> tuple[float, list[str]]:
        """1 — поза внутри калиброванного диапазона; убывает до 0 за пределами (на 2 запаса)."""
        conf, out = 1.0, []
        for k, (lo, hi) in self.pose_range.items():
            v = float(raw[F.RAW_INDEX[k]])
            if k == "scale":
                v, lo, hi = math.log(max(v, 1e-6)), math.log(max(lo, 1e-6)), math.log(max(hi, 1e-6))
            m = POSE_MARGIN[k]
            excess = max(lo - m - v, v - hi - m, 0.0)
            if excess > 0:
                out.append(k)
                conf = min(conf, max(0.0, 1.0 - excess / (2 * m)))
        return conf, out

    def to_dict(self) -> dict:
        return {"feature_set": self.feature_set, "regressor": self.regressor.to_dict(),
                "mean": self.mean.tolist(), "scales": self.scales.tolist(), "screen": list(self.screen),
                "ref": self.ref, "pose_range": {k: list(v) for k, v in self.pose_range.items()},
                "selection": self.selection, "created": self.created}

    @classmethod
    def from_dict(cls, d: dict) -> "GazeMapper":
        return cls(d["feature_set"], Regressor.from_dict(d["regressor"]), np.asarray(d["mean"], float),
                   np.asarray(d["scales"], float), tuple(int(v) for v in d["screen"]), dict(d["ref"]),
                   {k: tuple(v) for k, v in d["pose_range"].items()}, d.get("selection", {}), d.get("created", ""))


def fit_mapper(points: list[FixationResult], screen: tuple[int, int], feature_set: str = "C",
               model_choice: str = "auto", head_chunks: list[np.ndarray] | None = None,
               head_target: tuple[float, float] | None = None) -> GazeMapper:
    good = [p for p in points if p.status == "ok" and p.n >= 3]
    allR = np.vstack([p.samples for p in good] + (head_chunks or []))
    ref = F.reference_pose(np.vstack([p.samples for p in good]))
    Zall = F.features_from_raw(allR, feature_set, ref)
    mean = Zall.mean(axis=0)
    scales = F.SCALES[feature_set]
    gZ = [(F.features_from_raw(p.samples, feature_set, ref) - mean) / scales for p in good]
    gY = [np.tile(np.asarray(p.target, float), (p.n, 1)) for p in good]
    eZ = eY = None
    if head_chunks and head_target is not None:
        H = np.vstack(head_chunks)
        eZ = (F.features_from_raw(H, feature_set, ref) - mean) / scales
        eY = np.tile(np.asarray(head_target, float), (len(H), 1))
    reg, rep = select_model(gZ, gY, model_choice, F.EYE_DIMS[feature_set], eZ, eY)
    lo = np.percentile(allR, 2, axis=0)
    hi = np.percentile(allR, 98, axis=0)
    prange = {k: (float(lo[F.RAW_INDEX[k]]), float(hi[F.RAW_INDEX[k]])) for k in F.POSE_FIELDS}
    return GazeMapper(feature_set, reg, mean, scales, tuple(screen), ref, prange,
                      {"chosen": rep.chosen, "cv": rep.cv}, time.strftime("%Y-%m-%d %H:%M:%S"))


def evaluate(mapper: GazeMapper, points: list[FixationResult], radius: float,
             screen: tuple[int, int]) -> dict:
    """Метрики проверки: ошибка медианного прогноза каждой фиксации (без фильтрации)."""
    items, errors = [], []
    failures = 0
    for p in points:
        if p.status != "ok" or p.n < 3:
            failures += 1
            items.append({"target": list(p.target), "pred": None, "error": None, "status": p.status})
            continue
        pred = np.median(mapper.predict_raw(p.samples), axis=0)
        e = float(np.hypot(*(pred - np.asarray(p.target))))
        errors.append(e)
        items.append({"target": list(p.target), "pred": pred.tolist(), "error": e, "status": "ok",
                      "region": M.center_or_periphery(p.target[0], p.target[1], *screen)})
    stats = M.error_stats(errors)
    rates = M.hit_rates(errors, sorted(set(M.DEFAULT_RADII) | {radius}), failures)
    main = next(r for r in rates if r["radius"] == float(radius))
    return {"stats": stats, "hit_rates": rates, "hit_rate": main["rate"], "hit_ci95": main["ci95"],
            "radius": float(radius), "failures": failures, "n_targets": len(points), "items": items}


def recommendations(result: dict, calib_points: list[FixationResult], head_motion_done: bool) -> list[str]:
    rec = []
    st = result.get("stats", {})
    if result.get("failures"):
        rec.append("На части проверочных точек не удалось собрать данные — улучшите освещение лица "
                   "и старайтесь не моргать, пока точка пульсирует.")
    restarts = sum(p.restarts for p in calib_points)
    if restarts > len(calib_points):
        rec.append("Взгляд часто уходил с точки — смотрите прямо в центр цели до её исчезновения.")
    items = [i for i in result.get("items", []) if i.get("error") is not None]
    per = [i for i in items if i.get("region") == "периферия"]
    cen = [i for i in items if i.get("region") == "центр"]
    if per and cen and np.median([i["error"] for i in per]) > 1.6 * np.median([i["error"] for i in cen]):
        rec.append("Ошибка у краёв экрана заметно больше, чем в центре — выберите расширенную калибровку "
                   "(16 точек) или уточните проблемные области.")
    if st.get("p95") and st.get("median") and st["p95"] > 3 * st["median"]:
        rec.append("Есть отдельные большие ошибки — повторите калибровку проблемных областей.")
    if not head_motion_done:
        rec.append("Этап движения головы пропущен — компенсация поворотов головы работает слабее.")
    if not rec:
        rec.append("Калибровка выполнена успешно.")
    return rec


# ----------------------------------------------------------------------
class CalibrationSession:
    """Конечный автомат калибровки. Не зависит от интерфейса: интерфейс опрашивает :meth:`view`."""

    PHASE_TEXT = {
        "points": "Следите глазами за точкой",
        "head_motion": "Смотрите на точку и медленно поворачивайте голову: влево-вправо, затем вверх-вниз",
        "validation": "Проверка точности: смотрите на новые точки",
        "results": "Калибровка завершена",
        "failed": "Калибровка не удалась",
    }

    def __init__(self, settings, screen: tuple[int, int], feature_set: str = "C", model_choice: str = "auto",
                 seed: int | None = None) -> None:
        self.s = settings
        self.screen = (int(screen[0]), int(screen[1]))
        self.feature_set, self.model_choice = feature_set, model_choice
        self.seed = int(seed if seed is not None else time.time()) % 100000
        self.layout = calibration_layout(settings.points, settings.margin)
        self.targets = to_px(self.layout, *self.screen)
        self.points: list[FixationResult] = []
        self.head_samples: list[tuple[float, np.ndarray]] = []
        self.head_done = False
        self.validation_points: list[FixationResult] = []
        self.vtargets: list[tuple[float, float]] = []
        self.mapper: GazeMapper | None = None
        self.result: dict | None = None
        self.message = ""
        self.phase = "points"
        self._queue = list(self.targets)
        self._collector: FixationCollector | None = None
        self._phase_t0: float | None = None
        self._retries: dict[tuple, int] = {}
        self.log: list[dict] = []

    # --- служебное ----------------------------------------------------------
    def _new_collector(self, target, settle=None) -> FixationCollector:
        s = self.s
        return FixationCollector(target, s.settle_ms if settle is None else settle, s.collect_ms, s.max_point_ms,
                                 s.stability, s.min_samples)

    def current_target(self) -> tuple[float, float] | None:
        if self.phase == "head_motion":
            return (self.screen[0] / 2, self.screen[1] / 2)
        if self._collector is not None:
            return self._collector.target
        return None

    def view(self) -> dict:
        total = len(self.targets) + (1 if self.s.head_motion_step else 0) + self.s.validation_points
        done = len(self.points) + (1 if self.head_done else 0) + len(self.validation_points)
        c = self._collector
        return {
            "phase": self.phase, "message": self.message or self.PHASE_TEXT.get(self.phase, ""),
            "target": self.current_target(), "target_phase": c.phase if c else None,
            "point_progress": c.progress if c else 0.0,
            "index": done, "total": total, "progress": min(1.0, done / max(total, 1)),
            "head_progress": self._head_progress(),
        }

    def _head_progress(self) -> float:
        if self.phase != "head_motion" or self._phase_t0 is None or not self.head_samples:
            return 0.0
        return min(1.0, (self.head_samples[-1][0] - self._phase_t0) / (self.s.head_motion_ms / 1000))

    # --- управление ---------------------------------------------------------
    def repeat_current(self) -> None:
        if self._collector is not None:
            self._collector = self._new_collector(self._collector.target)

    def skip_current(self) -> bool:
        """Пропустить текущую точку, если оставшихся точек достаточно для геометрии."""
        if self.phase != "points" or self._collector is None:
            return False
        ok_after = sum(p.status == "ok" for p in self.points) + len(self._queue)
        if ok_after < MIN_POINTS.get(self.s.points, 4):
            self.message = "Эту точку пропустить нельзя — иначе точек не хватит для калибровки"
            return False
        self.points.append(FixationResult(self._collector.target, np.zeros((0, len(F.RAW_FIELDS))), "skipped"))
        self._collector = None
        return True

    def skip_head_motion(self) -> None:
        if self.phase == "head_motion":
            self._fit_and_validate_start()

    def refine(self) -> None:
        """Уточнить проблемные области: добавить калибровочные точки там, где ошибка проверки велика,
        переобучить модель и провести проверку на **новых** точках."""
        if self.result is None:
            return
        bad = [tuple(i["target"]) for i in self.result["items"]
               if i["error"] is None or i["error"] > 1.5 * self.s.hit_radius_px]
        if not bad:
            bad = [tuple(i["target"]) for i in sorted(self.result["items"], key=lambda i: -(i["error"] or 1e9))[:3]]
        self.targets = self.targets + bad
        self._queue = list(bad)
        self.seed += 1
        self.validation_points = []
        self.result = None
        self.phase = "points"
        self.message = "Уточнение проблемных областей"

    # --- основной шаг ---------------------------------------------------------
    def update(self, t: float, raw: np.ndarray | None, eyes_closed: bool) -> str:
        if self.phase in ("results", "failed"):
            return self.phase
        if self.phase == "points":
            self._step_points(t, raw, eyes_closed)
        elif self.phase == "head_motion":
            self._step_head(t, raw, eyes_closed)
        elif self.phase == "validation":
            self._step_validation(t, raw, eyes_closed)
        return self.phase

    def _step_points(self, t, raw, closed) -> None:
        if self._collector is None:
            if not self._queue:
                self._after_points(t)
                return
            self._collector = self._new_collector(self._queue.pop(0))
        c = self._collector
        c.update(t, raw, closed)
        if c.result is None:
            return
        res = c.result
        key = tuple(res.target)
        if res.status == "failed" and self._retries.get(key, 0) < 2:
            self._retries[key] = self._retries.get(key, 0) + 1
            self._queue.append(res.target)  # повторим точку в конце
            self.message = "Точку повторим позже"
        else:
            self.points = [p for p in self.points if tuple(p.target) != key or p.status == "ok"] + [res]
            self.message = ""
        self.log.append({"phase": "points", "target": list(res.target), "status": res.status, "n": res.n,
                         "restarts": res.restarts})
        self._collector = None

    def _after_points(self, t) -> None:
        ok = [p for p in self.points if p.status == "ok"]
        if len(ok) < MIN_POINTS.get(self.s.points, 4):
            self.phase = "failed"
            self.message = ("Недостаточно данных: лицо терялось или глаза были закрыты. "
                            "Улучшите освещение и повторите калибровку.")
            return
        if self.s.head_motion_step and not self.head_done:
            self.phase = "head_motion"
            self._phase_t0 = None
            return
        self._fit_and_validate_start()

    def _step_head(self, t, raw, closed) -> None:
        if self._phase_t0 is None:
            self._phase_t0 = t + 0.8  # время на перевод взгляда в центр
        if t < self._phase_t0:
            return
        if raw is not None and not closed:
            self.head_samples.append((t, raw))
        if t - self._phase_t0 >= self.s.head_motion_ms / 1000:
            self.head_done = True
            self._fit_and_validate_start()

    def head_chunks(self) -> list[np.ndarray]:
        """Медианы фрагментов по 0.4 с этапа движения головы (каждый — отдельное наблюдение)."""
        if not self.head_samples:
            return []
        t0 = self.head_samples[0][0]
        bins: dict[int, list] = {}
        for t, r in self.head_samples:
            bins.setdefault(int((t - t0) / 0.4), []).append(r)
        return [np.median(np.array(v), axis=0)[None, :] for v in bins.values() if len(v) >= 3]

    def _fit_and_validate_start(self) -> None:
        self.phase = "fitting"
        try:
            self.mapper = fit_mapper(self.points, self.screen, self.feature_set, self.model_choice,
                                     self.head_chunks(), (self.screen[0] / 2, self.screen[1] / 2))
        except (np.linalg.LinAlgError, ValueError) as exc:
            self.phase = "failed"
            self.message = f"Не удалось построить модель ({exc.__class__.__name__}). Повторите калибровку."
            return
        exclude = [tuple(p) for p in self.layout] + [(x / self.screen[0], y / self.screen[1]) for x, y in self.targets]
        self.vtargets = to_px(validation_layout(self.s.validation_points, exclude, 0.1, self.seed), *self.screen)
        self._vqueue = list(self.vtargets)
        self.validation_points = []
        self._collector = None
        self.phase = "validation"

    def _step_validation(self, t, raw, closed) -> None:
        if self._collector is None:
            if not self._vqueue:
                self._finish()
                return
            self._collector = self._new_collector(self._vqueue.pop(0), settle=max(self.s.settle_ms, 600))
        c = self._collector
        c.update(t, raw, closed)
        if c.result is not None:
            self.validation_points.append(c.result)
            self._collector = None

    def _finish(self) -> None:
        self.result = evaluate(self.mapper, self.validation_points, self.s.hit_radius_px, self.screen)
        self.result["recommendations"] = recommendations(self.result, self.points, self.head_done)
        self.result["model"] = self.mapper.selection.get("chosen")
        self.result["feature_set"] = self.feature_set
        self.result["calibration_points"] = [{"target": list(p.target), "status": p.status, "n": p.n,
                                              "restarts": p.restarts} for p in self.points]
        self.result["seed"] = self.seed
        self.phase = "results"
