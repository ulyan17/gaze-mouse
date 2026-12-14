"""Устойчивость (дополнительные рисунки R1–R7).

Для каждого «испытуемого» (тот же seed — та же анатомия) по очереди:

1. шум ориентиров ×0.5…×4 (калибровка и оценка при одном уровне шума);
2. одиночные выбросы ориентиров радужки (вероятность 0–10 % кадров) — со стабилизатором и без проверки выбросов;
3. потеря кадров 0–50 %;
4. отсутствие лица 0.5–10 с — время восстановления после возвращения;
5. ошибки калибровки — «испытуемый» смотрит мимо 0–3 из 9 калибровочных точек на 100 px;
6. медленный дрейф позы в течение 10 мин после калибровки (наклон и смещение головы — «оседание» в кресле).

Симулятор моделирует только координаты ориентиров: выводы не распространяются на освещение, цвет глаз,
очки и свойства камеры — для них нужен отдельный эксперимент с изображениями или реальным оборудованием.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .common import (EVAL_SEEDS, FilterSettings, base_head, calibrate_retry, collect, conditions, gaze_stream,
                     jump_targets, make_user, out_dir, pool_map, predict_errors, raw_of, refit, run_filter,
                     stream_metrics, subset_grid, write_csv, write_meta)
from gazemouse.filtering import GazeStabilizer
from gazemouse.simulation import offline_frames

NOISE = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
OUTLIER = [0.0, 0.01, 0.03, 0.05, 0.10]
DROP = [0.0, 0.1, 0.2, 0.3, 0.5]
ABSENCE = [0.5, 1.0, 2.0, 5.0, 10.0]
MISFIX = [0, 1, 2, 3]


def _static(m, fix) -> dict:
    e = predict_errors(m, fix)[:, 4]
    fin = e[np.isfinite(e)]
    return {"err_median": float(np.median(fin)) if len(fin) else np.nan,
            "hit60": float(np.mean(np.where(np.isfinite(e), e <= 60, False))), "failures": int(np.sum(~np.isfinite(e)))}


def false_jumps(stream, out, thr: float = 100.0, settle: float = 0.6) -> float:
    """Число скачков выхода > thr px между соседними кадрами внутри фиксации (цель не менялась) в минуту."""
    n = 0
    for k, t0 in enumerate(stream.seg_t0):
        m = (stream.seg == k) & (stream.t - t0 >= settle)
        o = out[m]
        o = o[np.isfinite(o[:, 0])]
        if len(o) > 1:
            n += int(np.sum(np.hypot(*np.diff(o, axis=0).T) > thr))
    dur = (stream.t[-1] - stream.t[0]) / 60.0
    return n / dur if dur > 0 else np.nan


def absence_recovery(u, m, c, t0: float, d: float, seed: int) -> dict:
    """Фиксация на A (2 с) → лицо пропадает на d с (взгляд переходит на B) → лицо возвращается (4 с наблюдения).

    * время восстановления ``recovery_ms`` — от возвращения лица до момента, когда выход прошёл 90 % пути
      от старой точки A к своему установившемуся положению (медиана последней секунды), — аналог lag90;
    * ``stay50_ms`` — момент, после которого выход больше не отходит от установившегося положения дальше
      50 px (строгий критерий, чувствителен к остаточному дрожанию);
    * «залипание» — число кадров в первые 0.2 с после возвращения, когда выход остаётся у старой цели A."""
    g = subset_grid(12, seed)
    A, Bp = g[0], g[-1]
    u.lose_face(t0 + 2.0, t0 + 2.0 + d)
    u.target_fn = lambda tt: A if tt < t0 + 2.0 + d / 2 else Bp
    stab = GazeStabilizer(FilterSettings(), (0, 0, 1920, 1080))
    back = t0 + 2.0 + d
    T, O = [], []
    stale = 0
    for fr in offline_frames(u, 2.0 + d + 4.0, 30, t0=t0):
        raw, closed = raw_of(fr)
        o = stab(*m.predict(raw), fr.t) if (raw is not None and not closed) else stab.hold()
        if fr.t < back or o is None:
            continue
        if fr.t - back < 0.2 and math.hypot(o.x - A[0], o.y - A[1]) < 60:
            stale += 1
        T.append(fr.t - back)
        O.append((o.x, o.y))
    u.lost = []
    T, O = np.array(T), np.array(O)
    rec = stay = np.nan
    if len(T) > 40:
        fin = np.median(O[T >= T[-1] - 1.0], axis=0)
        far = np.hypot(*(O - fin).T) > 50
        stay = float(T[np.where(far)[0][-1] + 1] * 1000) if far.any() and np.where(far)[0][-1] + 1 < len(T) else (
            0.0 if not far.any() else np.nan)
        v = fin - np.asarray(A, float)
        L2 = float(v @ v)
        if L2 > 1e-6:
            prog = ((O - np.asarray(A, float)) @ v) / L2
            hit = np.where(prog >= 0.9)[0]
            rec = float(T[hit[0]] * 1000) if len(hit) else np.nan
        err_final = float(np.hypot(*(fin - np.asarray(Bp))))
    else:
        err_final = np.nan
    return {"absence_s": d, "recovery_ms": rec, "stay50_ms": stay, "stale_frames": stale, "err_after_px": err_final}


def job(seed: int) -> dict:
    c = conditions(seed)
    out = {"noise": [], "outliers": [], "drops": [], "absence": [], "misfix": [], "drift": []}
    targets = subset_grid(12, seed)
    # 1) шум ориентиров
    for k in NOISE:
        u = make_user(c, noise_mult=k)
        cal, att, t = calibrate_retry(u, c, 9, True)
        row = {"seed": seed, "noise_mult": k, "noise_abs": c.noise * k, "attempts": att, "calibrated": cal is not None}
        if cal is not None:
            fix, t = collect(u, targets, t + 0.3)
            s = gaze_stream(u, cal.session.mapper, jump_targets(seed, 12), t + 0.5)
            o, _ = run_filter(s, FilterSettings())
            sm = stream_metrics(s, o)
            row.update(**_static(cal.session.mapper, fix), jitter_px=sm["jitter_px"], lag90_ms=sm["lag90_ms"],
                       raw_jitter_px=stream_metrics(s, s.raw)["jitter_px"])
        out["noise"].append(row)
    # базовая калибровка для остальных исследований
    u = make_user(c)
    cal, att, t = calibrate_retry(u, c, 9, True)
    if cal is None:
        return out
    m = cal.session.mapper
    # 2) одиночные выбросы
    for p in OUTLIER:
        u.outlier_prob = p
        s = gaze_stream(u, m, jump_targets(seed + 1, 14), t + 0.5)
        t = s.t[-1] + 0.5
        for name, fs in (("стабилизатор", FilterSettings()), ("без проверки выбросов", FilterSettings(outlier_jump_px=0.0))):
            o, _ = run_filter(s, fs)
            sm = stream_metrics(s, o)
            out["outliers"].append({"seed": seed, "outlier_prob": p, "variant": name, "err_median": sm["err_median"],
                                    "jitter_px": sm["jitter_px"], "false_jumps_per_min": false_jumps(s, o),
                                    "lag90_ms": sm["lag90_ms"]})
    u.outlier_prob = 0.0
    # 3) потеря кадров
    for p in DROP:
        s = gaze_stream(u, m, jump_targets(seed + 2, 14), t + 0.5, drop_prob=p)
        t = s.t[-1] + 0.5
        o, _ = run_filter(s, FilterSettings())
        sm = stream_metrics(s, o)
        out["drops"].append({"seed": seed, "drop_prob": p, **{k: sm[k] for k in ("err_median", "jitter_px", "lag90_ms",
                                                                                  "time_in_R60", "failures")}})
    # 4) отсутствие лица
    for d in ABSENCE:
        r = absence_recovery(u, m, c, t + 0.5, d, seed)
        t += 0.5 + 2.0 + d + 4.0
        out["absence"].append({"seed": seed, **r})
    # 5) ошибки калибровки
    rng = np.random.default_rng(seed + 5)
    eval_fix, t = collect(u, subset_grid(16, seed + 1), t + 0.5)
    for k in MISFIX:
        idx = rng.choice(9, size=k, replace=False) if k else []
        mis = {int(i): (100 * math.cos(a), 100 * math.sin(a)) for i, a in zip(idx, rng.uniform(0, 2 * math.pi, k))}
        calk, attk, t = calibrate_retry(u, c, 9, True, t0=t + 0.5, misfix=mis)
        fix, t = collect(u, subset_grid(16, seed + 1), t + 0.3)
        row = {"seed": seed, "misfixated_points": k, "attempts": attk, "calibrated": calk is not None}
        if calk is not None:
            row.update(**_static(calk.session.mapper, fix))
        out["misfix"].append(row)
    # 6) медленный дрейф позы после калибровки (10 мин)
    mB = refit(cal, "B", "auto", True)
    mC0 = refit(cal, "C", "auto", False)
    tg6 = subset_grid(6, seed + 2)
    t_start = t + 0.5
    for minute in range(0, 11):
        h = base_head(c, pitch=0.5 * minute, y=2.0 * minute, z=4.0 * minute)
        fix, t = collect(u, tg6, t_start + minute * 60.0, [h] * len(tg6))
        for name, mm in (("C + этап головы", m), ("C без этапа головы", mC0), ("B", mB)):
            out["drift"].append({"seed": seed, "minute": minute, "variant": name, **_static(mm, fix)})
    return out


def run(quick: bool = False, workers: int = 2, log=print) -> None:
    seeds = EVAL_SEEDS[:4] if quick else EVAL_SEEDS
    t0 = time.time()
    res = pool_map(job, seeds, workers)
    d = out_dir("robustness")
    for key in ("noise", "outliers", "drops", "absence", "misfix", "drift"):
        write_csv(d / f"{key}.csv", [r for x in res for r in x[key]])
    write_meta("robustness", {"seeds": seeds, "quick": quick, "duration_s": time.time() - t0, "noise_mult": NOISE,
                              "outlier_prob": OUTLIER, "drop_prob": DROP, "absence_s": ABSENCE, "misfix": MISFIX,
                              "outlier_px": "6–14 px в кадре камеры, случайное направление",
                              "drift": "pitch +0.5°/мин, y +2 мм/мин, z +4 мм/мин в течение 10 мин"})
    log(f"robustness: {len(seeds)} испытуемых, {time.time() - t0:.0f} с")
