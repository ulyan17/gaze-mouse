"""Вычислительные эксперименты на геометрическом симуляторе.

Назначение — сравнение алгоритмов в контролируемых, воспроизводимых условиях
и проверка инструментов анализа. **Это не испытания с людьми**: модель
глаза, шум ориентиров и поведение «виртуальных испытуемых» заданы
программой, поэтому абсолютные значения ошибок не переносятся на реальную
веб-камеру. Сравнительные выводы (какой вариант лучше при прочих равных)
требуют подтверждения на записанных данных реальных участников тем же кодом.

Эксперименты:

* ``models`` — линейная, ridge, полиномиальная, RBF и автоматический выбор ×
  5/9/16 калибровочных точек × несколько испытуемых; ошибка на 25 независимых
  целях;
* ``head`` — варианты признаков A/B/C (и C без этапа движения головы) при
  повороте, наклоне, изменении расстояния, смещении и возвращении;
* ``filters`` — дрожание, задержка (до 50 % и 90 % скачка), перерегулирование,
  время стабилизации, точность и вычислительная стоимость фильтров;
* ``blink_thresholds`` — фиксированный порог EAR, адаптивный и индивидуальный
  (после калибровки) × граница естественного моргания: ложные клики на
  естественных морганиях и доля распознанных намеренных жестов.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ..config import BlinkSettings, CalibrationSettings, FilterSettings
from ..filtering import GazeStabilizer
from ..gaze import features as F
from ..gaze.calibration import (CalibrationSession, FixationCollector, calibration_layout, fit_mapper, to_px,
                                validation_layout)
from ..gestures import blink as B
from ..gestures.blink_calibration import BlinkCalibration
from ..simulation import HeadState, SimulatedUser, VirtualSubject, offline_frames
from ..vision.eye import measure_face
from . import metrics as M

SCREEN = (1920, 1080)


def _raw(fr):
    st = fr.meta["sim"]
    if not st.faces:
        return None, True
    f = measure_face(st.faces[0], fr.width, fr.height)
    return F.raw_row(f), min(st.openness) < 0.6


def calibrate_subject(seed: int, npts: int, head_step: bool = True, t0: float = 0.0):
    u = SimulatedUser(subject=VirtualSubject.random(np.random.default_rng(seed)), seed=seed)
    s = CalibrationSettings(points=npts, head_motion_step=head_step, validation_points=4)
    sess = CalibrationSession(s, SCREEN, "C", "auto", seed=seed)
    u.target_fn = lambda t: sess.current_target()
    h0 = [None]

    def hf(t):
        if sess.phase == "head_motion":
            h0[0] = h0[0] or t
            tt = t - h0[0]
            return HeadState(yaw=10 * math.sin(tt * 1.2), pitch=7 * math.sin(tt * 0.75 + 0.5), x=15 * math.sin(tt * 0.5),
                             z=600 + 40 * math.sin(tt * 0.4))
        return HeadState()
    u.head_fn = hf
    last = t0
    for fr in offline_frames(u, 300, 30, t0=t0):
        raw, closed = _raw(fr)
        last = fr.t
        if sess.update(fr.t, raw, closed) in ("validation", "results", "failed"):
            break
    return u, sess, last


def collect_fixations(u: SimulatedUser, targets, t0: float, head: HeadState | None = None) -> tuple[list, float]:
    """Независимые фиксации на целях (тот же сборщик, что и в калибровке)."""
    out = []
    u.head_fn = lambda t: head or HeadState()
    t = t0
    gen = offline_frames(u, 10_000, 30, t0=t0)
    for tgt in targets:
        c = FixationCollector(tgt, 600, 800, 4000, 0.35, 10)
        u.target_fn = lambda tt, g=tgt: g
        for fr in gen:
            raw, closed = _raw(fr)
            t = fr.t
            c.update(fr.t, raw, closed)
            if c.result is not None:
                break
        out.append(c.result)
    return out, t


def _errors(mapper, fixations) -> list[float]:
    errs = []
    for p in fixations:
        if p is None or p.status != "ok" or p.n < 3:
            errs.append(float("nan"))
            continue
        pred = np.median(mapper.predict_raw(p.samples), axis=0)
        errs.append(float(np.hypot(*(pred - np.asarray(p.target)))))
    return errs


# ----------------------------------------------------------------------
def exp_models(subjects=(1, 2, 3, 4, 5, 6), points=(5, 9, 16), log=print) -> list[dict]:
    rows = []
    vt_norm = None
    for seed in subjects:
        for npts in points:
            u, sess, t = calibrate_subject(seed, npts, head_step=True)
            if vt_norm is None or True:
                vt_norm = validation_layout(25, calibration_layout(16) + calibration_layout(9) + calibration_layout(5),
                                            0.08, seed=100 + seed)
            fix, t = collect_fixations(u, to_px(vt_norm, *SCREEN), t + 1)
            chunks = sess.head_chunks()
            for kind in ("linear", "ridge", "poly2", "rbf", "auto"):
                m = fit_mapper(sess.points, SCREEN, "C", kind, chunks, (SCREEN[0] / 2, SCREEN[1] / 2))
                e = _errors(m, fix)
                st = M.error_stats(e)
                hr = M.hit_rate([x for x in e if x == x], 60, sum(1 for x in e if x != x))
                rows.append({"subject": seed, "points": npts, "model": kind, "chosen": m.selection.get("chosen"),
                             "median_px": st["median"], "mean_px": st["mean"], "p95_px": st["p95"],
                             "hit60": hr["rate"]})
            log(f"  models: испытуемый {seed}, {npts} точек — готово")
    return rows


HEAD_CONDITIONS = [
    ("нейтрально", HeadState()), ("поворот вправо 10°", HeadState(yaw=-10)), ("поворот влево 10°", HeadState(yaw=10)),
    ("наклон вниз 8°", HeadState(pitch=8)), ("наклон вверх 8°", HeadState(pitch=-8)), ("боковой наклон 8°", HeadState(roll=8)),
    ("ближе (50 см)", HeadState(z=500)), ("дальше (70 см)", HeadState(z=700)), ("смещение 4 см", HeadState(x=40)),
    ("возврат в исходную позу", HeadState()),
]


def exp_head(subjects=(1, 2, 3, 4), log=print) -> list[dict]:
    rows = []
    for seed in subjects:
        u, sess, t = calibrate_subject(seed, 9, head_step=True)
        u2, sess2, _ = calibrate_subject(seed, 9, head_step=False)
        chunks = sess.head_chunks()
        center = (SCREEN[0] / 2, SCREEN[1] / 2)
        variants = {
            "A (абсолютные координаты)": fit_mapper(sess2.points, SCREEN, "A", "auto"),
            "B (нормализация глаза)": fit_mapper(sess2.points, SCREEN, "B", "auto"),
            "C без этапа головы": fit_mapper(sess2.points, SCREEN, "C", "auto"),
            "C с этапом головы": fit_mapper(sess.points, SCREEN, "C", "auto", chunks, center),
        }
        targets = to_px(validation_layout(9, calibration_layout(9), 0.1, seed=200 + seed), *SCREEN)
        for name, hs in HEAD_CONDITIONS:
            fix, t = collect_fixations(u, targets, t + 1, hs)
            for vname, m in variants.items():
                st = M.error_stats(_errors(m, fix))
                rows.append({"subject": seed, "condition": name, "variant": vname, "median_px": st["median"],
                             "mean_px": st["mean"]})
        log(f"  head: испытуемый {seed} — готово")
    return rows


def _gaze_stream(seed: int = 3, duration: float = 60.0):
    """Сырой поток прогноза модели при последовательности фиксаций и саккад + истинные цели."""
    u, sess, t = calibrate_subject(seed, 9, head_step=True)
    m = fit_mapper(sess.points, SCREEN, "C", "auto", sess.head_chunks(), (960, 540))
    rng = np.random.default_rng(seed)
    tg = [(float(x), float(y)) for x, y in rng.uniform([150, 150], [1770, 930], (int(duration / 1.5) + 2, 2))]
    t_start = t + 1
    u.target_fn = lambda tt: tg[int((tt - t_start) / 1.5) % len(tg)]
    u.head_fn = lambda tt: HeadState()
    stream = []
    for fr in offline_frames(u, duration, 30, t0=t_start):
        raw, closed = _raw(fr)
        tgt = u.target_fn(fr.t)
        stream.append((fr.t, None if (raw is None or closed) else m.predict(raw), tgt, int((fr.t - t_start) / 1.5)))
    return stream


def exp_filters(seed: int = 3, log=print) -> list[dict]:
    stream = _gaze_stream(seed)
    rows = []
    for method in ("none", "ema", "adaptive_ema", "one_euro", "kalman"):
        for dz in (0.0, 14.0):
            fs = FilterSettings(method=method, deadzone_px=dz, outlier_jump_px=260.0 if dz else 0.0)
            stab = GazeStabilizer(fs, (0, 0) + SCREEN)
            outs = []
            t_cpu = time.perf_counter()
            n = 0
            for t, p, tgt, k in stream:
                o = stab(p[0], p[1], t) if p is not None else stab.hold()
                n += 1
                outs.append((t, None if o is None else (o.x, o.y), tgt, k))
            cpu_us = (time.perf_counter() - t_cpu) / max(n, 1) * 1e6
            jit, lag50, lag90, over, settle, acc = [], [], [], [], [], []
            segs: dict[int, list] = {}
            for t, o, tgt, k in outs:
                segs.setdefault(k, []).append((t, o, tgt))
            prev_end = None
            for k, seg in sorted(segs.items()):
                tgt = np.array(seg[0][2])
                pts = [(t, np.array(o)) for t, o, _ in seg if o is not None]
                if len(pts) < 20:
                    continue
                late = np.array([o for t, o in pts if t - seg[0][0] >= 0.9])
                if len(late) > 5:
                    jit.append(float(np.mean(np.std(late, axis=0))))
                    acc.append(float(np.hypot(*(np.median(late, axis=0) - tgt))))
                if prev_end is not None:
                    start = prev_end
                    d0 = np.hypot(*(tgt - start))
                    if d0 > 300:
                        t0 = seg[0][0]
                        prog = [(t - t0, float(np.dot(o - start, tgt - start) / (d0 * d0))) for t, o in pts]
                        l50 = next((dt for dt, f in prog if f >= 0.5), None)
                        l90 = next((dt for dt, f in prog if f >= 0.9), None)
                        if l50 is not None:
                            lag50.append(l50 * 1000)
                        if l90 is not None:
                            lag90.append(l90 * 1000)
                        over.append(max(0.0, max(f for _, f in prog) - 1.0) * 100)
                        final = np.median(late, axis=0) if len(late) else tgt
                        st = next((dt for dt, (_, o) in zip([p[0] for p in prog], pts)
                                   if all(np.hypot(*(oo - final)) < 30 for tt, oo in pts if tt - t0 >= dt)), None)
                        if st is not None:
                            settle.append(st * 1000)
                prev_end = np.median(np.array([o for _, o in pts[-10:]]), axis=0)
            name = {"none": "без фильтра", "ema": "EMA", "adaptive_ema": "адаптивное EMA", "one_euro": "One Euro",
                    "kalman": "Калман"}[method] + (" + стабилизатор" if dz else "")
            rows.append({"filter": name, "method": method, "stabilizer": bool(dz), "jitter_px": float(np.median(jit)),
                         "lag50_ms": float(np.median(lag50)) if lag50 else None,
                         "lag90_ms": float(np.median(lag90)) if lag90 else None,
                         "overshoot_pct": float(np.median(over)) if over else None,
                         "settle_ms": float(np.median(settle)) if settle else None,
                         "accuracy_px": float(np.median(acc)), "cpu_us_per_sample": cpu_us})
        log(f"  filters: {method} — готово")
    return rows


def _ear_stream(u: SimulatedUser, duration: float, t0: float = 0.0):
    for fr in offline_frames(u, duration, 30, t0=t0):
        st = fr.meta["sim"]
        f = measure_face(st.faces[0], fr.width, fr.height) if st.faces else None
        yield fr.t, (f.right.ear, f.left.ear) if f is not None else None


def exp_blink_thresholds(subjects=(1, 2, 3, 4, 5, 6), natural_minutes: float = 5.0,
                         natural_max=(250, 320, 400), log=print) -> list[dict]:
    rows = []
    for seed in subjects:
        rng = np.random.default_rng(seed)
        subj = VirtualSubject.random(rng)
        subj.upper_lid_mm = float(rng.uniform(-6.5, -3.6))      # разный разрез глаз → разный EAR открытого глаза
        # калибровка моргания этого испытуемого
        u = SimulatedUser(subject=subj, seed=seed, natural_blinks_per_min=15)
        bc = BlinkCalibration(natural_s=12.0)
        t = 0.0
        for tt, ears in _ear_stream(u, 40, 0.0):
            v = bc.view(tt)
            if v["cue"] == "close" and v["step"] == "closed" and not any(abs(g.t_start - tt) < 0.6 for g in u.gestures):
                u.gesture(tt + 0.25, 0.9, "both")
            if v["cue"] == "close" and v["step"].startswith("wink") and not any(abs(g.t_start - tt) < 0.6 for g in u.gestures):
                u.gesture(tt + 0.25, 0.6, "left" if v["step"] == "wink_left" else "right")
            bc.update(tt, *(ears if ears else (None, None)))
            t = tt
            if bc.step == "done":
                break
        cal = bc.result
        # поток: естественные моргания (отрицательный) + 20 намеренных длинных морганий (положительный)
        u2 = SimulatedUser(subject=subj, seed=seed + 50, natural_blinks_per_min=18)
        dur_neg = natural_minutes * 60
        gest_t = [dur_neg + 5 + 4 * k for k in range(20)]
        for g in gest_t:
            u2.gesture(g, 0.85, "both")
        ears = list(_ear_stream(u2, dur_neg + 5 + 4 * 20 + 3))
        for nmax in natural_max:
            for mode in ("фиксированный порог", "адаптивный", "индивидуальный"):
                s = BlinkSettings(natural_max_ms=nmax, short_max_ms=max(550.0, nmax + 150))
                if mode == "фиксированный порог":
                    lv = (B.EyeLevels(0.30, 0.10), B.EyeLevels(0.30, 0.10))
                elif mode == "индивидуальный":
                    lv = (cal.right, cal.left)
                else:
                    lv = None
                m = B.BlinkStateMachine(s, lv)
                fp, tp = 0, 0
                for tt, e in ears:
                    if e is None:
                        m.tracking_lost(tt)
                        continue
                    for ev in m.update(tt, e[0], e[1]):
                        if ev.action == B.TOGGLE_PAUSE:
                            continue
                        if tt <= dur_neg + 2:
                            fp += 1
                        elif any(g <= ev.t_start + 0.3 and ev.t_start - 0.3 <= g + 0.85 for g in gest_t) and ev.action == B.LEFT_CLICK:
                            tp += 1
                        else:
                            fp += 1
                rows.append({"subject": seed, "mode": mode, "natural_max_ms": nmax, "ear_open": cal.right.open,
                             "false_clicks": fp, "minutes": dur_neg / 60, "false_per_10min": fp / (dur_neg / 60) * 10,
                             "recall": tp / len(gest_t), "natural_blinks": len(u2.natural_blinks)})
        log(f"  blink: испытуемый {seed} (EAR открытого ≈ {cal.right.open:.3f}) — готово")
    return rows


def aggregate(rows: list[dict], keys: list[str], value: str) -> list[dict]:
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r[value])
    out = []
    for k, v in groups.items():
        v = [x for x in v if x is not None and x == x]
        out.append({**dict(zip(keys, k)), "median": float(np.median(v)) if v else None,
                    "mean": float(np.mean(v)) if v else None, "n": len(v)})
    return out
