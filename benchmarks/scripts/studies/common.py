"""Общие средства вычислительных экспериментов на геометрическом симуляторе.

Все эксперименты используют **только код программы** (gazemouse) — калибровку,
признаки, регрессии, фильтры и автомат моргания — и симулятор
``gazemouse.simulation`` как источник ориентиров. Изображения не создаются,
MediaPipe не используется.

Разделение данных:

* ``EVAL_SEEDS`` — 30 «испытуемых» для окончательной оценки;
* ``TUNE_SEEDS`` — 10 других «испытуемых» только для подбора параметров;
* цели калибровки (раскладки 5/9/16) не используются как цели оценки: оценка
  ведётся на сетке ``eval_grid()``, точки которой удалены от любой калибровочной
  точки не менее чем на 6 % диагонали экрана.

У каждого «испытуемого» случайны анатомия (угол каппа, разрез глаз,
межзрачковое расстояние, поведение век), уровень шума ориентиров,
покачивание головы, расстояние до экрана, разрешение камеры, размер экрана
и частота естественных морганий (см. ``conditions``).
"""
from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gazemouse.config import CalibrationSettings, FilterSettings  # noqa: E402
from gazemouse.filtering import GazeStabilizer  # noqa: E402
from gazemouse.gaze import features as F  # noqa: E402
from gazemouse.gaze.calibration import (CalibrationSession, FixationCollector, FixationResult,  # noqa: E402
                                        calibration_layout, fit_mapper)
from gazemouse.simulation import (CameraModel, HeadState, ScreenGeometry, SimulatedUser,  # noqa: E402
                                  VirtualSubject, offline_frames)
from gazemouse.vision import landmarks as L  # noqa: E402
from gazemouse.vision.eye import measure_face  # noqa: E402

SCREEN = (1920, 1080)
CENTER = (SCREEN[0] / 2, SCREEN[1] / 2)
RESULTS = ROOT / "benchmarks" / "results" / "studies"
EVAL_SEEDS = list(range(100, 130))
TUNE_SEEDS = list(range(500, 510))
SYNTH_NOTE = "Вычислительный эксперимент. Синтетические данные"
SCREENS_MM = {15.6: (344.0, 193.5), 23.8: (527.0, 296.5)}


# ----------------------------------------------------------------------------------------------
@dataclass
class Conditions:
    """Условия наблюдения одного «испытуемого» (воспроизводимо по seed)."""
    seed: int
    noise: float          # множитель шума ориентиров (1.0 — 0.35–0.5 px)
    head_sway: float      # множитель естественного покачивания головы
    z_mm: float           # расстояние глаз — камера
    camera: str           # разрешение камеры
    screen_in: float      # диагональ экрана, дюймы (1920×1080 px)
    blink_rate: float     # естественных морганий в минуту

    @property
    def cam_wh(self) -> tuple[int, int]:
        w, h = self.camera.split("x")
        return int(w), int(h)


def conditions(seed: int, vary: bool = True) -> Conditions:
    if not vary:
        return Conditions(seed, 1.0, 1.0, 600.0, "1280x720", 15.6, 15.0)
    rng = np.random.default_rng(seed + 7919)
    return Conditions(seed, float(rng.uniform(0.7, 1.6)), float(rng.uniform(0.5, 1.5)),
                      float(rng.uniform(520, 680)), str(rng.choice(["640x480", "1280x720"])),
                      float(rng.choice([15.6, 23.8])), float(rng.uniform(10, 20)))


def base_head(c: Conditions, **kw) -> HeadState:
    h = HeadState(z=c.z_mm)
    for k, v in kw.items():
        setattr(h, k, getattr(h, k) + v if k in ("x", "y", "z") else v)
    return h


class StudyUser(SimulatedUser):
    """Симулятор с дополнительными искажениями для исследований устойчивости.

    * ``iris_bias_px(t)`` — систематическое смещение ориентиров радужки (px кадра);
    * ``outlier_prob`` — вероятность одиночного выброса ориентиров радужки в кадре;
    * ``noise_fn(t)`` — множитель шума во времени (временное ухудшение ориентиров);
    * ``depth`` — глубина закрытия глаз для отдельных жестов (неполное/асимметричное закрытие).
    """

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.iris_bias_px = None
        self.outlier_prob = 0.0
        self.outlier_px = (6.0, 14.0)
        self.noise_fn = None
        self.depth: dict[float, tuple[float, float]] = {}
        self._orng = np.random.default_rng(self.rng.integers(1 << 30))
        self._t_now = 0.0

    def openness(self, t: float):
        r, l = super().openness(t)
        for g in self.gestures:
            d = self.depth.get(round(g.t_start, 3))
            if d is None or not (g.t_start <= t < g.t_start + g.duration + 0.12):
                continue
            o = self._closure_profile(t, g.t_start, g.duration)
            # глубина закрытия: 0 — полностью, 0.5 — наполовину
            if g.eyes in ("both", "right"):
                r = max(r, d[0] + (1 - d[0]) * o)
            if g.eyes in ("both", "left"):
                l = max(l, d[1] + (1 - d[1]) * o)
        return r, l

    def state(self, t: float):
        self._t_now = t
        return super().state(t)

    def _face(self, head, gaze_px, op, rng_noise):
        k = self.noise_fn(self._t_now) if self.noise_fn is not None else 1.0
        pts = super()._face(head, gaze_px, op, rng_noise * k)
        w, h = self.camera.width, self.camera.height
        iris = list(L.RIGHT_IRIS) + list(L.LEFT_IRIS)
        if self.iris_bias_px is not None:
            bx, by = self.iris_bias_px(self._t_now)
            pts[iris, 0] += bx / w
            pts[iris, 1] += by / h
        if self.outlier_prob > 0 and self._orng.random() < self.outlier_prob:
            ang = self._orng.uniform(0, 2 * math.pi)
            mag = self._orng.uniform(*self.outlier_px)
            pts[iris, 0] += mag * math.cos(ang) / w
            pts[iris, 1] += mag * math.sin(ang) / h
        return pts


def make_user(c: Conditions, blink: bool = True, seed_offset: int = 0, **kw) -> StudyUser:
    w, h = c.cam_wh
    wm, hm = SCREENS_MM[c.screen_in]
    subj = VirtualSubject.random(np.random.default_rng(c.seed))
    u = StudyUser(ScreenGeometry(SCREEN[0], SCREEN[1], wm, hm), CameraModel(w, h), subj, seed=c.seed + seed_offset,
                  noise=c.noise * kw.pop("noise_mult", 1.0), natural_blinks_per_min=c.blink_rate if blink else 0.0,
                  head_sway=c.head_sway)
    head0 = base_head(c)
    u.head_fn = lambda t: head0
    return u


# ----------------------------------------------------------------------------------------------
def raw_of(fr):
    """Сырые измерения кадра (как в конвейере) и признак закрытых глаз (из симулятора)."""
    st = fr.meta["sim"]
    if not st.faces:
        return None, True
    f = measure_face(st.faces[0], fr.width, fr.height)
    return F.raw_row(f), min(st.openness) < 0.6


def head_motion_fn(c: Conditions, t_start_holder: list):
    """Движения головы на этапе калибровки «движение головы» (как в инструкции пользователю)."""
    def hf(tt):
        if t_start_holder[0] is None:
            t_start_holder[0] = tt
        s = tt - t_start_holder[0]
        return HeadState(yaw=10 * math.sin(s * 1.2), pitch=7 * math.sin(s * 0.75 + 0.5), x=15 * math.sin(s * 0.5),
                         z=c.z_mm + 40 * math.sin(s * 0.4))
    return hf


@dataclass
class Calib:
    session: CalibrationSession
    t_end: float
    points_s: float       # длительность этапа точек, с
    head_s: float         # длительность этапа головы, с


def calibrate(u: StudyUser, c: Conditions, npts: int = 9, head_step: bool = True, t0: float = 0.0,
              collect_ms: float | None = None, misfix: dict | None = None, feature_set: str = "C",
              model: str = "auto") -> Calib:
    """Калибровка тем же автоматом, что и в программе (без проверочного этапа).

    ``misfix`` — {индекс точки: (dx, dy)}: «испытуемый» смотрит мимо цели (ошибки калибровки).
    """
    s = CalibrationSettings(points=npts, head_motion_step=head_step, validation_points=4)
    if collect_ms is not None:
        s.collect_ms = collect_ms
    sess = CalibrationSession(s, SCREEN, feature_set, model, seed=c.seed)
    head0 = base_head(c)
    holder = [None]
    hm = head_motion_fn(c, holder)
    order = {tuple(p): i for i, p in enumerate(sess.targets)}

    def target(t):
        tg = sess.current_target()
        if tg is not None and misfix and sess.phase == "points":
            d = misfix.get(order.get(tuple(tg), -1))
            if d is not None:
                return (tg[0] + d[0], tg[1] + d[1])
        return tg
    u.target_fn = target
    u.head_fn = lambda t: hm(t) if sess.phase == "head_motion" else head0
    t_points_end = None
    last = t0
    for fr in offline_frames(u, 600, 30, t0=t0):
        raw, closed = raw_of(fr)
        last = fr.t
        ph = sess.update(fr.t, raw, closed)
        if ph == "head_motion" and t_points_end is None:
            t_points_end = fr.t
        if ph in ("validation", "results", "failed"):
            break
    if t_points_end is None:
        t_points_end = last
    u.head_fn = lambda t: head0
    return Calib(sess, last, t_points_end - t0, last - t_points_end)


def calibrate_retry(u: StudyUser, c: Conditions, npts: int = 9, head_step: bool = True, t0: float = 0.0,
                    attempts: int = 3, **kw) -> tuple[Calib | None, int, float]:
    """Калибровка с повтором, как сделал бы пользователь («Повторить калибровку»).

    Возвращает (калибровка или None, число попыток, время окончания). Неудачные попытки учитываются
    в результатах (``attempts`` > 1), а не скрываются."""
    t = t0
    for k in range(1, attempts + 1):
        cal = calibrate(u, c, npts, head_step, t0=t, **kw)
        t = cal.t_end + 1.0
        if cal.session.mapper is not None:
            return cal, k, t
    return None, attempts, t


def collect(u: StudyUser, targets, t0: float, heads=None, settle_ms: float = 600, collect_ms: float = 800,
            max_ms: float = 4000) -> tuple[list[FixationResult], float]:
    """Независимые фиксации на целях тем же сборщиком, что и в калибровке.

    ``heads`` — HeadState для каждой цели (или None — исходная поза)."""
    out = []
    t = t0
    gen = offline_frames(u, 100_000, 30, t0=t0)
    base = u.head_fn
    for i, tgt in enumerate(targets):
        hd = heads[i] if heads is not None else None
        u.head_fn = (lambda tt, h=hd: h) if hd is not None else base
        col = FixationCollector(tuple(tgt), settle_ms, collect_ms, max_ms, 0.35, 10)
        u.target_fn = lambda tt, g=tuple(tgt): g
        for fr in gen:
            raw, closed = raw_of(fr)
            t = fr.t
            col.update(fr.t, raw, closed)
            if col.result is not None:
                break
        out.append(col.result)
    u.head_fn = base
    return out, t


def predict_errors(mapper, fix: list[FixationResult]) -> np.ndarray:
    """Массив [tx, ty, px, py, err] на каждую фиксацию (NaN — неудачная фиксация = промах)."""
    rows = []
    for p in fix:
        if p is None or p.status != "ok" or p.n < 3:
            rows.append([*p.target, np.nan, np.nan, np.nan] if p is not None else [np.nan] * 5)
            continue
        pred = np.median(mapper.predict_raw(p.samples), axis=0)
        rows.append([p.target[0], p.target[1], pred[0], pred[1], float(np.hypot(*(pred - np.asarray(p.target))))])
    return np.array(rows, float)


def refit(cal: Calib, feature_set: str = "C", model: str = "auto", head: bool = True, points=None):
    sess = cal.session
    return fit_mapper(points if points is not None else sess.points, SCREEN, feature_set, model,
                      sess.head_chunks() if head else None, CENTER if head else None)


# ----------------------------------------------------------------------------------------------
def eval_grid(min_dist: float = 0.06) -> list[tuple[float, float]]:
    """Сетка оценочных целей 8×6 без точек, близких к калибровочным раскладкам 5/9/16 (px)."""
    excl = calibration_layout(5) + calibration_layout(9) + calibration_layout(16)
    out = []
    for y in np.linspace(0.06, 0.94, 6):
        for x in np.linspace(0.05, 0.95, 8):
            d = min(math.hypot(x - a, (y - b) * 9 / 16) for a, b in excl)
            if d >= min_dist:
                out.append((float(x * SCREEN[0]), float(y * SCREEN[1])))
    return out


def subset_grid(n: int, seed: int = 0) -> list[tuple[float, float]]:
    g = eval_grid()
    idx = np.random.default_rng(seed).choice(len(g), size=min(n, len(g)), replace=False)
    return [g[i] for i in sorted(idx)]


def jump_targets(seed: int, n: int) -> list[tuple[float, float]]:
    """Последовательность целей со скачками > 300 px (для переходных характеристик)."""
    rng = np.random.default_rng(seed)
    g = eval_grid()
    out = [g[int(rng.integers(len(g)))]]
    while len(out) < n:
        p = g[int(rng.integers(len(g)))]
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 300:
            out.append(p)
    return out


# ----------------------------------------------------------------------------------------------
@dataclass
class Stream:
    t: np.ndarray          # время кадра, с
    raw: np.ndarray        # N×2 прогноз модели (NaN — нет измерения/глаза закрыты)
    gaze: np.ndarray       # N×2 истинная точка взгляда симулятора (NaN — лицо потеряно)
    tgt: np.ndarray        # N×2 текущая цель
    seg: np.ndarray        # номер цели
    seg_t0: np.ndarray     # время начала каждой цели
    cost_us: float         # среднее время признаков + регрессии на кадр, мкс


def gaze_stream(u: StudyUser, mapper, targets, t0: float, dwell_s: float = 1.6, fps: float = 30.0,
                jitter_ms: float = 0.0, drop_prob: float = 0.0, head_fn=None) -> Stream:
    n = len(targets)
    starts = t0 + np.arange(n) * dwell_s
    u.target_fn = lambda tt: targets[min(int(max(tt - t0, 0) / dwell_s), n - 1)]
    if head_fn is not None:
        u.head_fn = head_fn
    T, R, G, TG, S = [], [], [], [], []
    cost = 0.0
    for fr in offline_frames(u, n * dwell_s, fps, t0=t0, jitter_ms=jitter_ms, drop_prob=drop_prob):
        k = min(int(max(fr.t - t0, 0) / dwell_s), n - 1)
        a = time.perf_counter()
        raw, closed = raw_of(fr)
        p = (np.nan, np.nan) if (raw is None or closed) else mapper.predict(raw)
        cost += time.perf_counter() - a
        st = fr.meta["sim"]
        T.append(fr.t)
        R.append(p)
        G.append(st.true_gaze_px if st.true_gaze_px is not None else (np.nan, np.nan))
        TG.append(targets[k])
        S.append(k)
    return Stream(np.array(T), np.array(R, float), np.array(G, float), np.array(TG, float), np.array(S),
                  starts, cost / max(len(T), 1) * 1e6)


def run_filter(stream: Stream, fs: FilterSettings) -> tuple[np.ndarray, float]:
    """Прогон стабилизатора программы по потоку. Возвращает N×2 выход и стоимость, мкс/кадр."""
    stab = GazeStabilizer(fs, (0, 0) + SCREEN)
    out = np.full_like(stream.raw, np.nan)
    a = time.perf_counter()
    for i, (t, p) in enumerate(zip(stream.t, stream.raw)):
        o = stab(p[0], p[1], t) if np.isfinite(p[0]) else stab.hold()
        if o is not None:
            out[i] = (o.x, o.y)
    return out, (time.perf_counter() - a) / max(len(stream.t), 1) * 1e6


def no_filter(stream: Stream) -> np.ndarray:
    return stream.raw.copy()


def stream_metrics(stream: Stream, out: np.ndarray, window_from: float = 0.6, radii=(25, 60, 100),
                   jump_min: float = 300.0) -> dict:
    """Метрики потока по целям.

    * статическая ошибка — расстояние от медианы выхода в окне [t0+window_from, конец цели] до цели;
    * дрожание — СКО расстояния выхода от его среднего в том же окне (px), медиана по целям;
    * доля времени в цели R — доля кадров окна, в которых выход ближе R к цели;
    * lag50/lag90 — время от смены цели до прохождения 50/90 % пути по направлению скачка
      (от медианы последних 10 отсчётов предыдущей цели); только для скачков > ``jump_min``;
    * перерегулирование — максимум (проекция/длина − 1), %; установление — время, после которого выход
      остаётся в пределах 30 px от итогового положения.
    """
    errs, jit, lag50, lag90, over, settle = [], [], [], [], [], []
    inside = {r: [] for r in radii}
    prev_end = None
    for k, t0 in enumerate(stream.seg_t0):
        m = stream.seg == k
        if not m.any():
            continue
        t = stream.t[m] - t0
        o = out[m]
        tgt = stream.tgt[m][0]
        ok = np.isfinite(o[:, 0])
        late = o[(t >= window_from) & ok]
        if len(late) >= 5:
            est = np.median(late, axis=0)
            errs.append(float(np.hypot(*(est - tgt))))
            c = late - late.mean(axis=0)
            jit.append(float(np.sqrt(np.mean((c ** 2).sum(axis=1)))))
            d = np.hypot(*(late - tgt).T)
            for r in radii:
                inside[r].append(float(np.mean(d <= r)))
        else:
            errs.append(np.nan)
            for r in radii:
                inside[r].append(0.0)
        if prev_end is not None and ok.sum() > 10:
            d0v = tgt - prev_end
            d0 = float(np.hypot(*d0v))
            if d0 > jump_min:
                prog = ((o[ok] - prev_end) @ d0v) / (d0 * d0)
                tt = t[ok]
                i50 = np.argmax(prog >= 0.5) if (prog >= 0.5).any() else None
                i90 = np.argmax(prog >= 0.9) if (prog >= 0.9).any() else None
                if i50 is not None:
                    lag50.append(float(tt[i50] * 1000))
                if i90 is not None:
                    lag90.append(float(tt[i90] * 1000))
                over.append(max(0.0, float(prog.max()) - 1.0) * 100)
                if len(late):
                    fin = np.median(late, axis=0)
                    far = np.hypot(*(o[ok] - fin).T) >= 30
                    if far.any():
                        last_far = np.where(far)[0][-1]
                        if last_far + 1 < len(tt):
                            settle.append(float(tt[last_far + 1] * 1000))
                    else:
                        settle.append(0.0)
        valid = o[ok]
        if len(valid) >= 10:
            prev_end = np.median(valid[-10:], axis=0)
    e = np.array(errs, float)
    fin = e[np.isfinite(e)]
    res = {
        "n_targets": int(len(e)), "failures": int(np.sum(~np.isfinite(e))),
        "err_mean": float(np.mean(fin)) if len(fin) else np.nan,
        "err_median": float(np.median(fin)) if len(fin) else np.nan,
        "err_rmse": float(np.sqrt(np.mean(fin ** 2))) if len(fin) else np.nan,
        "err_p95": float(np.percentile(fin, 95)) if len(fin) else np.nan,
        "jitter_px": float(np.median(jit)) if jit else np.nan,
        "lag50_ms": float(np.median(lag50)) if lag50 else np.nan,
        "lag90_ms": float(np.median(lag90)) if lag90 else np.nan,
        "overshoot_pct": float(np.median(over)) if over else np.nan,
        "settle_ms": float(np.median(settle)) if settle else np.nan,
    }
    for r in radii:
        res[f"time_in_R{r}"] = float(np.mean(inside[r])) if inside[r] else np.nan
        res[f"hit_R{r}"] = float(np.mean(np.where(np.isfinite(e), e <= r, False)))
    return res


# ----------------------------------------------------------------------------------------------
def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def environment() -> dict:
    import cv2
    import scipy

    import gazemouse

    info = {"python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
            "numpy": np.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__,
            "gazemouse": gazemouse.__version__, "commit": git_commit()}
    try:
        cpu = next((ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo", encoding="utf-8")
                    if ln.startswith("model name")), platform.processor())
        mem = next((int(ln.split()[1]) // 1024 for ln in open("/proc/meminfo", encoding="utf-8")
                    if ln.startswith("MemTotal")), None)
        import os
        info.update(cpu=cpu, cores=os.cpu_count(), ram_mb=mem)
    except OSError:
        pass
    return info


def out_dir(study: str) -> Path:
    d = RESULTS / study
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in keys})


def _fmt(v):
    if isinstance(v, float):
        return "" if not math.isfinite(v) else round(v, 6)
    return v


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v) if v not in ("", None) else float("nan")
                if r[k].is_integer() and k in ("seed", "subject", "npts", "points", "k", "rep"):
                    r[k] = int(r[k])
            except (TypeError, ValueError):
                pass
    return rows


def write_meta(study: str, meta: dict) -> None:
    meta = {"study": study, "note": SYNTH_NOTE, "environment": environment(), **meta}
    (out_dir(study) / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=_json_default),
                                              encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "__dataclass_fields__"):
        return asdict(o)
    return str(o)


def pool_map(fn, items, workers: int = 2):
    """Параллельный прогон по «испытуемым» (каждый — независимая задача с собственным seed)."""
    if workers <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp

    with mp.get_context("fork").Pool(workers) as p:
        return p.map(fn, items, chunksize=1)
