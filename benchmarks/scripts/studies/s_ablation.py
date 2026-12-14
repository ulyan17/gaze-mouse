"""Абляционное исследование (рисунки A1–A3).

Последовательное добавление компонентов (A → G) и исключение по одному компоненту из полной системы.
Все конфигурации оцениваются на **одном и том же** потоке каждого «испытуемого» (парное сравнение):
32 цели по 1.6 с при непрерывных естественных движениях головы (yaw ±8°, pitch ±5°, roll ±3°, x ±20 мм,
z ±40 мм), калибровка 9 точек с этапом движения головы.

| Конфигурация | Признаки | Модель | Данные этапа головы | Фильтр | Стабилизатор |
|---|---|---|---|---|---|
| A | радужка в кадре | линейная | нет | нет | нет |
| B | глаз в своей системе координат | линейная | нет | нет | нет |
| C | B + поза головы | линейная | да | нет | нет |
| D | C | ridge (α по перекрёстной проверке) | да | нет | нет |
| E | D | ridge | да | One Euro | нет |
| F | E | ridge | да | One Euro | да |
| G (программа) | C | автоматический выбор | да | One Euro | да |
"""
from __future__ import annotations

import math
import time

import numpy as np

from .common import (EVAL_SEEDS, FilterSettings, Stream, calibrate_retry, conditions, jump_targets, make_user,
                     out_dir, pool_map, raw_of, refit, run_filter, stream_metrics, write_csv, write_meta)
from gazemouse.gaze.models import Regressor
from gazemouse.simulation import HeadState, offline_frames
from .s_core import fit_fixed


def _fs(method="one_euro", stab=True) -> FilterSettings:
    f = FilterSettings(method=method)
    if not stab:
        f.deadzone_px, f.outlier_jump_px = 0.0, 0.0
    return f


def configurations(cal):
    """Имя → (модель, настройки фильтра или None, группа)."""
    lin = Regressor("linear", 0.0)
    m_A = fit_fixed(cal, lin, "A", head=False)
    m_B = fit_fixed(cal, lin, "B", head=False)
    m_C = fit_fixed(cal, lin, "C", head=True)
    m_D = refit(cal, "C", "ridge", True)
    m_G = cal.session.mapper
    seq = {
        "A: радужка в кадре, линейная": (m_A, None, "seq"),
        "B: + нормализация глаза": (m_B, None, "seq"),
        "C: + компенсация головы": (m_C, None, "seq"),
        "D: + регуляризация (ridge)": (m_D, None, "seq"),
        "E: + адаптивный фильтр One Euro": (m_D, _fs("one_euro", False), "seq"),
        "F: + стабилизация фиксаций": (m_D, _fs("one_euro", True), "seq"),
        "G: полная система (программа)": (m_G, _fs("one_euro", True), "seq"),
    }
    loo = {
        "G без нормализации глаза (признаки A)": (refit(cal, "A", "auto", True), _fs(), "loo"),
        "G без признаков позы головы (B)": (refit(cal, "B", "auto", True), _fs(), "loo"),
        "G без этапа движения головы": (refit(cal, "C", "auto", False), _fs(), "loo"),
        "G без регуляризации (линейная)": (fit_fixed(cal, lin, "C", head=True), _fs(), "loo"),
        "G без автоматического выбора (ridge)": (m_D, _fs(), "loo"),
        "G с EMA вместо One Euro": (m_G, _fs("ema", True), "loo"),
        "G без стабилизатора": (m_G, _fs("one_euro", False), "loo"),
        "G без фильтрации": (m_G, None, "loo"),
    }
    return {**seq, **loo}


def capture(u, c, targets, t0: float, dwell: float = 1.6):
    """Сырые измерения потока (без модели) — чтобы применить все конфигурации к одним данным."""
    n = len(targets)
    u.target_fn = lambda tt: targets[min(int(max(tt - t0, 0) / dwell), n - 1)]
    z0 = c.z_mm
    u.head_fn = lambda tt: HeadState(yaw=8 * math.sin(0.21 * tt), pitch=5 * math.sin(0.13 * tt + 1.0),
                                     roll=3 * math.sin(0.17 * tt + 2.0), x=20 * math.sin(0.09 * tt),
                                     z=z0 + 40 * math.sin(0.07 * tt + 0.5))
    T, R, G, TG, S = [], [], [], [], []
    for fr in offline_frames(u, n * dwell, 30, t0=t0):
        k = min(int(max(fr.t - t0, 0) / dwell), n - 1)
        raw, closed = raw_of(fr)
        T.append(fr.t)
        R.append(None if (raw is None or closed) else raw)
        st = fr.meta["sim"]
        G.append(st.true_gaze_px if st.true_gaze_px is not None else (np.nan, np.nan))
        TG.append(targets[k])
        S.append(k)
    return np.array(T), R, np.array(G, float), np.array(TG, float), np.array(S), t0 + np.arange(n) * dwell


def job(seed: int) -> list[dict]:
    c = conditions(seed)
    u = make_user(c)
    cal, att, t = calibrate_retry(u, c, 9, True)
    if cal is None:
        return []
    T, R, G, TG, S, starts = capture(u, c, jump_targets(seed + 7, 32), t + 0.5)
    ok = np.array([r is not None for r in R])
    Rm = np.vstack([r for r in R if r is not None])
    rows = []
    for name, (mapper, fs, group) in configurations(cal).items():
        P = np.full((len(T), 2), np.nan)
        P[ok] = mapper.predict_raw(Rm)
        # стоимость как в программе: признаки + регрессия для одного кадра
        a = time.perf_counter()
        for r in Rm[:300]:
            mapper.predict(r)
        cost_map = (time.perf_counter() - a) / min(len(Rm), 300) * 1e6
        s = Stream(T, P, G, TG, S, starts, cost_map)
        if fs is None:
            o, cost_f = P, 0.0
        else:
            o, cost_f = run_filter(s, fs)
        sm = stream_metrics(s, o)
        rows.append({"seed": seed, "config": name, "group": group, **sm, "cost_us": cost_map + cost_f,
                     "model": mapper.selection.get("chosen", mapper.regressor.label) if mapper.selection else mapper.regressor.label})
    return rows


def run(quick: bool = False, workers: int = 2, log=print) -> None:
    seeds = EVAL_SEEDS[:4] if quick else EVAL_SEEDS
    t0 = time.time()
    res = pool_map(job, seeds, workers)
    write_csv(out_dir("ablation") / "configs.csv", [r for x in res for r in x])
    write_meta("ablation", {"seeds": seeds, "quick": quick, "duration_s": time.time() - t0, "targets": 32,
                            "head_motion": "yaw 8·sin(0.21t)°, pitch 5·sin(0.13t+1)°, roll 3·sin(0.17t+2)°, "
                                           "x 20·sin(0.09t) мм, z ±40 мм",
                            "metrics": "статическая ошибка — медиана выхода в окне 0.6–1.6 с после смены цели; "
                                       "доля времени в цели — доля кадров окна внутри радиуса"})
    log(f"ablation: {len(seeds)} испытуемых, {time.time() - t0:.0f} с")
