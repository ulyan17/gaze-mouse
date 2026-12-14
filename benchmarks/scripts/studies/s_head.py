"""Компенсация движений головы (рисунки 21–28).

Для каждого «испытуемого»: калибровка 9 точек с этапом движения головы; затем фиксации на 9 оценочных
целях при заданных позах головы. Сравниваются четыре варианта модели, обученные на **одних и тех же**
калибровочных данных:

* A — координаты центра радужки в кадре (без нормализации);
* B — признаки глаза в собственной системе координат (без позы головы);
* C без этапа головы — B + отклонения позы, но без данных этапа движения головы;
* C + этап головы — вариант программы по умолчанию.

Диапазоны: yaw ±20°, pitch ±15°, roll ±15°, сетка yaw×pitch, расстояние 450–800 мм, смещение ±80/±60 мм.
Симулятор моделирует только геометрию ориентиров: выводы не распространяются на освещение, очки и камеру.
"""
from __future__ import annotations

import time

import numpy as np

from .common import (EVAL_SEEDS, HeadState, calibrate_retry, collect, conditions, make_user, out_dir, pool_map,
                     predict_errors, refit, subset_grid, write_csv, write_meta)

VARIANTS = [("A", "A", True), ("B", "B", True), ("C без этапа головы", "C", False), ("C + этап головы", "C", True)]


def condition_list(c) -> list[tuple[str, dict, HeadState]]:
    z = c.z_mm
    out = []
    for v in np.arange(-20, 21, 4):
        out.append(("yaw", {"yaw": float(v)}, HeadState(yaw=float(v), z=z)))
    for v in np.arange(-15, 16, 3):
        out.append(("pitch", {"pitch": float(v)}, HeadState(pitch=float(v), z=z)))
    for v in np.arange(-15, 16, 3):
        out.append(("roll", {"roll": float(v)}, HeadState(roll=float(v), z=z)))
    for yv in np.arange(-18, 19, 6):
        for pv in np.arange(-12, 13, 4):
            out.append(("yaw_pitch", {"yaw": float(yv), "pitch": float(pv)}, HeadState(yaw=float(yv), pitch=float(pv), z=z)))
    for zv in np.arange(450, 801, 50):
        out.append(("distance", {"z": float(zv)}, HeadState(z=float(zv))))
    for xv in np.arange(-80, 81, 40):
        for yv in np.arange(-60, 61, 30):
            out.append(("shift", {"x": float(xv), "y": float(yv)}, HeadState(x=float(xv), y=70.0 + float(yv), z=z)))
    return out


def job(seed: int) -> list[dict]:
    c = conditions(seed)
    u = make_user(c)
    cal, _k, _t = calibrate_retry(u, c, 9, True)
    if cal is None:
        return []
    maps = {name: (cal.session.mapper if (fs == "C" and head) else refit(cal, fs, "auto", head))
            for name, fs, head in VARIANTS}
    targets = subset_grid(9, seed)
    rows = []
    t = cal.t_end + 1.0
    for kind, params, head in condition_list(c):
        fix, t = collect(u, targets, t + 0.3, [head] * len(targets))
        for name, m in maps.items():
            e = predict_errors(m, fix)[:, 4]
            fin = e[np.isfinite(e)]
            rows.append({"seed": seed, "kind": kind, "yaw": params.get("yaw", 0.0), "pitch": params.get("pitch", 0.0),
                         "roll": params.get("roll", 0.0), "z": params.get("z", c.z_mm), "x": params.get("x", 0.0),
                         "y": params.get("y", 0.0), "base_z": c.z_mm, "variant": name,
                         "err_median": float(np.median(fin)) if len(fin) else np.nan,
                         "hit60": float(np.mean(np.where(np.isfinite(e), e <= 60, False))),
                         "failures": int(np.sum(~np.isfinite(e)))})
    return rows


def run(quick: bool = False, workers: int = 2, log=print) -> None:
    seeds = EVAL_SEEDS[:4] if quick else EVAL_SEEDS
    t0 = time.time()
    res = pool_map(job, seeds, workers)
    write_csv(out_dir("head") / "conditions.csv", [r for x in res for r in x])
    write_meta("head", {"seeds": seeds, "quick": quick, "targets_per_condition": 9, "variants": [v[0] for v in VARIANTS],
                        "duration_s": time.time() - t0,
                        "ranges": "yaw −20…20° шаг 4; pitch −15…15° шаг 3; roll −15…15° шаг 3; yaw×pitch 7×7; "
                                  "z 450…800 мм шаг 50; смещение x ±80 мм × y ±60 мм (5×5)"})
    log(f"head: {len(seeds)} испытуемых, {time.time() - t0:.0f} с")
