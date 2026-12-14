"""Фильтрация и стабилизация курсора (рисунки 29–38).

Для каждого «испытуемого» после калибровки (9 точек, этап головы) строятся потоки прогноза модели:

* основной — 40 целей со скачками > 300 px, 1.6 с на цель, 30 кадр/с;
* длинные фиксации — 6 целей по 6 с (спектры дрожания);
* частота кадров 10–60 кадр/с и переменный интервал между кадрами (СКО 0–16 мс) при 30 кадр/с.

По одним и тем же потокам прогоняются стабилизатор программы (``GazeStabilizer``) с разными фильтрами и
параметрами. Время реакции измеряется от смены цели и включает латентность саккады «испытуемого» —
поэтому отдельно измеряется то же время для истинного взгляда симулятора и для прогноза без фильтра.

Подбор параметров One Euro выполняется только на TUNE_SEEDS; итоговое сравнение — на EVAL_SEEDS.
"""
from __future__ import annotations

import time

import numpy as np

from .common import (EVAL_SEEDS, TUNE_SEEDS, FilterSettings, Stream, calibrate_retry, conditions, gaze_stream,
                     jump_targets, make_user, out_dir, pool_map, run_filter, stream_metrics, subset_grid,
                     write_csv, write_meta)

METHODS = ["none", "ema", "adaptive_ema", "one_euro", "kalman"]
FPS = [10, 15, 20, 25, 30, 45, 60]
JITTER_MS = [0, 4, 8, 12, 16]
OE_MIN = [0.2, 0.4, 0.6, 1.0, 1.5, 2.5, 4.0]
OE_BETA = [0.0, 0.0005, 0.0015, 0.004, 0.01, 0.03]
EMA_TAU = [30, 60, 90, 120, 180, 250, 350]
AEMA = [(s, f) for s in (120, 250, 400) for f in (15, 30, 60)]
KAL = [(q, r) for q in (1e4, 1e5, 4e5, 1e6, 4e6) for r in (15, 30, 45, 80)]
DZ = [0, 7, 14, 21, 28]
STEP_T = np.arange(0, 1.501, 1 / 60)


def fs_of(method="one_euro", stab=True, **kw) -> FilterSettings:
    f = FilterSettings(method=method)
    if not stab:
        f.deadzone_px, f.outlier_jump_px = 0.0, 0.0
    for k, v in kw.items():
        setattr(f, k, v)
    return f


def configs() -> list[tuple[str, str, dict, FilterSettings]]:
    """(группа, имя, параметры, настройки)."""
    out = []
    for m in METHODS:
        for stab in (True, False):
            out.append(("default", f"{m}{'+stab' if stab else ''}", {"method": m, "stab": stab}, fs_of(m, stab)))
    out.append(("parts", "outlier_only", {}, fs_of("none", True, deadzone_px=0.0)))
    out.append(("parts", "deadzone_only", {}, fs_of("none", True, outlier_jump_px=0.0)))
    for a in OE_MIN:
        for b in OE_BETA:
            out.append(("one_euro", f"oe_{a}_{b}", {"min_cutoff": a, "beta": b},
                        fs_of("one_euro", True, one_euro_min_cutoff=a, one_euro_beta=b)))
    for tau in EMA_TAU:
        out.append(("ema", f"ema_{tau}", {"tau_ms": tau}, fs_of("ema", True, ema_tau_ms=float(tau))))
    for s_, f_ in AEMA:
        out.append(("adaptive_ema", f"aema_{s_}_{f_}", {"tau_slow": s_, "tau_fast": f_},
                    fs_of("adaptive_ema", True, adaptive_tau_slow_ms=float(s_), adaptive_tau_fast_ms=float(f_))))
    for q, r in KAL:
        out.append(("kalman", f"kal_{q:g}_{r}", {"q": q, "r": r}, fs_of("kalman", True, kalman_q=q, kalman_r_px=float(r))))
    for dz in DZ:
        out.append(("deadzone", f"dz_{dz}", {"deadzone": dz}, fs_of("one_euro", True, deadzone_px=float(dz))))
    return out


def step_curve(stream: Stream, out: np.ndarray, jump_min: float = 300.0) -> np.ndarray:
    """Медианная нормированная переходная характеристика по всем скачкам потока (на сетке STEP_T)."""
    curves = []
    prev_end = None
    for k, t0 in enumerate(stream.seg_t0):
        m = stream.seg == k
        o, t = out[m], stream.t[m] - t0
        ok = np.isfinite(o[:, 0])
        tgt = stream.tgt[m][0]
        if prev_end is not None and ok.sum() > 10:
            d = tgt - prev_end
            L2 = float(d @ d)
            if L2 > jump_min ** 2:
                prog = ((o[ok] - prev_end) @ d) / L2
                curves.append(np.interp(STEP_T, t[ok], prog, left=0.0, right=prog[-1]))
        if ok.sum() >= 10:
            prev_end = np.median(o[ok][-10:], axis=0)
    return np.median(np.array(curves), axis=0) if curves else np.full(len(STEP_T), np.nan)


def psd(stream: Stream, out: np.ndarray, fps: float = 30.0, settle: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Средняя спектральная плотность мощности отклонений на фиксациях (Уэлч), px²/Гц, X+Y."""
    from scipy.signal import welch

    acc, f_ = [], None
    for k, t0 in enumerate(stream.seg_t0):
        m = (stream.seg == k) & (stream.t - t0 >= settle)
        o = out[m]
        o = o[np.isfinite(o[:, 0])]
        if len(o) < 64:
            continue
        x = o - o.mean(axis=0)
        f_, px = welch(x[:, 0], fs=fps, nperseg=64)
        _, py = welch(x[:, 1], fs=fps, nperseg=64)
        acc.append(px + py)
    if not acc:
        return np.array([]), np.array([])
    return f_, np.mean(acc, axis=0)


def job(arg) -> dict:
    seed, role = arg
    c = conditions(seed)
    u = make_user(c)
    res = {"metrics": [], "steps": [], "psd": [], "fps": [], "example": []}
    cal, _k, t = calibrate_retry(u, c, 9, True)
    if cal is None:
        return res
    m = cal.session.mapper
    main = gaze_stream(u, m, jump_targets(seed, 40), t)
    t = main.t[-1] + 1.0
    # истинный взгляд и прогноз без фильтра — для разложения времени реакции
    for name, arr in (("true_gaze", main.gaze), ("raw", main.raw)):
        res["metrics"].append({"seed": seed, "role": role, "group": "reference", "name": name,
                               **stream_metrics(main, arr), "cost_us": 0.0})
        res["steps"] += [{"seed": seed, "role": role, "name": name, "t_ms": tt * 1000, "progress": p}
                         for tt, p in zip(STEP_T, step_curve(main, arr))]
    for group, name, params, fs in configs():
        o, cost = run_filter(main, fs)
        res["metrics"].append({"seed": seed, "role": role, "group": group, "name": name, **params,
                               **stream_metrics(main, o), "cost_us": cost})
        if group in ("default", "parts"):
            res["steps"] += [{"seed": seed, "role": role, "name": name, "t_ms": tt * 1000, "progress": p}
                             for tt, p in zip(STEP_T, step_curve(main, o))]
        if seed == EVAL_SEEDS[0] and name in ("one_euro+stab", "ema+stab", "kalman+stab", "adaptive_ema+stab"):
            sel = main.t - main.t[0] <= 20.0
            for i in np.where(sel)[0]:
                res["example"].append({"name": name, "t": main.t[i] - main.t[0], "x": o[i, 0], "y": o[i, 1]})
    if seed == EVAL_SEEDS[0]:
        sel = main.t - main.t[0] <= 20.0
        for i in np.where(sel)[0]:
            res["example"].append({"name": "raw", "t": main.t[i] - main.t[0], "x": main.raw[i, 0], "y": main.raw[i, 1]})
            res["example"].append({"name": "target", "t": main.t[i] - main.t[0], "x": main.tgt[i, 0], "y": main.tgt[i, 1]})
            res["example"].append({"name": "true_gaze", "t": main.t[i] - main.t[0], "x": main.gaze[i, 0], "y": main.gaze[i, 1]})
    if role == "eval":
        # длинные фиксации — спектры
        lf = gaze_stream(u, m, subset_grid(6, seed), t, dwell_s=6.0)
        t = lf.t[-1] + 1.0
        f_, p = psd(lf, lf.raw)
        res["psd"] += [{"seed": seed, "name": "raw", "f": fv, "psd": pv} for fv, pv in zip(f_, p)]
        for meth in METHODS[1:]:
            o, _ = run_filter(lf, fs_of(meth, True))
            f_, p = psd(lf, o)
            res["psd"] += [{"seed": seed, "name": meth, "f": fv, "psd": pv} for fv, pv in zip(f_, p)]
        # частота кадров и переменный интервал
        for fps in FPS:
            s = gaze_stream(u, m, jump_targets(seed + fps, 20), t, fps=fps)
            t = s.t[-1] + 1.0
            for meth in METHODS:
                o, _ = run_filter(s, fs_of(meth, meth != "none"))
                res["fps"].append({"seed": seed, "fps": fps, "jitter_ms": 0, "method": meth, **stream_metrics(s, o)})
        for jm in JITTER_MS:
            s = gaze_stream(u, m, jump_targets(seed + 100 + jm, 20), t, jitter_ms=jm)
            t = s.t[-1] + 1.0
            for meth in METHODS:
                o, _ = run_filter(s, fs_of(meth, meth != "none"))
                res["fps"].append({"seed": seed, "fps": 30, "jitter_ms": jm, "method": meth, **stream_metrics(s, o)})
    return res


def tune(rows: list[dict]) -> dict:
    """Подбор параметров One Euro на TUNE_SEEDS: минимум времени реакции (lag90) при дрожании и ошибке
    не более чем на 10 % выше значений по умолчанию (по медианам «испытуемых» настройки)."""
    tune_rows = [r for r in rows if r["role"] == "tune"]

    def med(name, key):
        v = [r[key] for r in tune_rows if r["name"] == name and np.isfinite(r[key])]
        return float(np.median(v)) if v else np.nan
    d_j, d_e, d_l = med("one_euro+stab", "jitter_px"), med("one_euro+stab", "err_median"), med("one_euro+stab", "lag90_ms")
    best = None
    for a in OE_MIN:
        for b in OE_BETA:
            n = f"oe_{a}_{b}"
            j, e, lg = med(n, "jitter_px"), med(n, "err_median"), med(n, "lag90_ms")
            if j <= d_j * 1.10 and e <= d_e * 1.10 and (best is None or lg < best["lag90_ms"]):
                best = {"name": n, "min_cutoff": a, "beta": b, "jitter_px": j, "err_median": e, "lag90_ms": lg}
    return {"default": {"min_cutoff": 0.6, "beta": 0.0015, "jitter_px": d_j, "err_median": d_e, "lag90_ms": d_l},
            "best": best, "rule": "минимум lag90 при jitter ≤ 1.1·default и ошибке ≤ 1.1·default (TUNE_SEEDS)"}


def run(quick: bool = False, workers: int = 2, log=print) -> None:
    import json

    ev = EVAL_SEEDS[:4] if quick else EVAL_SEEDS
    tu = TUNE_SEEDS[:3] if quick else TUNE_SEEDS
    t0 = time.time()
    res = pool_map(job, [(s, "tune") for s in tu] + [(s, "eval") for s in ev], workers)
    d = out_dir("filters")
    for key in ("metrics", "steps", "psd", "fps", "example"):
        write_csv(d / f"{key}.csv", [r for x in res for r in x[key]])
    rows = [r for x in res for r in x["metrics"]]
    tuned = tune(rows)
    (d / "tuning.json").write_text(json.dumps(tuned, ensure_ascii=False, indent=2), encoding="utf-8")
    write_meta("filters", {"eval_seeds": ev, "tune_seeds": tu, "quick": quick, "duration_s": time.time() - t0,
                           "main_stream": "40 целей, скачки > 300 px, 1.6 с на цель, 30 кадр/с",
                           "fps": FPS, "jitter_ms": JITTER_MS, "tuning": tuned})
    log(f"filters: {len(ev)} + {len(tu)} испытуемых, {time.time() - t0:.0f} с; подбор: {tuned['best']}")
