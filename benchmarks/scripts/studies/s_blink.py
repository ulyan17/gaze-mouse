"""Распознавание намеренного моргания (рисунки 39–46).

Для каждого «испытуемого»: калибровка моргания (как в мастере программы), затем сеанс:

* 180 с только естественных морганий (отрицательный участок);
* блоки жестов с интервалом 4.5 с: длинное (0.9 с), очень длинное (2.0 с), двойное короткое
  (2 × 0.42 с), закрытие > 3 с, подмигивания левым/правым (0.5 с), неполное закрытие (глубина 35 % и 55 %),
  асимметричное закрытие (один глаз полностью, второй наполовину), длинное с потерей лица посередине,
  длинное при временно ухудшенных ориентирах (шум ×3); естественные моргания продолжаются всё время.

Ряд EAR записывается один раз; по нему прогоняются автоматы с разными схемами и параметрами, в том числе
с пропуском кадров (удаление отсчётов). Схема «удержание взгляда» оценивается отдельно на потоке взгляда.

Сопоставление событий: детекция относится к жесту, если момент подтверждения лежит в окне
[начало жеста; конец жеста + 1.2 с] и жест ещё не сопоставлен (жесты разнесены на ≥ 4.5 с).
Несопоставленные детекции — ложные срабатывания; несопоставленные жесты — пропуски. Отдельные кадры
не считаются испытаниями: единица — событие.
"""
from __future__ import annotations

import time

import numpy as np

from .common import (EVAL_SEEDS, FilterSettings, GazeStabilizer, calibrate_retry, conditions, eval_grid, make_user,
                     out_dir, pool_map, write_csv, write_meta)
from gazemouse.config import BlinkSettings
from gazemouse.gestures import blink as B
from gazemouse.gestures.blink_calibration import BlinkCalibration
from gazemouse.gestures.dwell import DwellDetector
from gazemouse.simulation import offline_frames
from gazemouse.vision.eye import measure_face

NATURAL_S = 180.0
GAP = 4.5
# класс жеста: (число повторов, длительность, глаза, глубина (r, l), ожидаемое действие по схемам)
GESTURES = {
    "long": (6, 0.9, "both", None, {"blink": "left_click", "wink": "double_click", "panel": "confirm"}),
    "extra_long": (6, 2.0, "both", None, {"blink": "right_click"}),
    "double": (6, 0.42, "both", None, {"blink": "double_click"}),
    "very_long": (3, 3.6, "both", None, {"blink": "toggle_pause", "wink": "toggle_pause", "panel": "toggle_pause"}),
    "wink_left": (6, 0.5, "left", None, {"wink": "left_click"}),
    "wink_right": (6, 0.5, "right", None, {"wink": "right_click"}),
    "partial_35": (6, 0.9, "both", (0.35, 0.35), {"blink": "left_click", "wink": "double_click", "panel": "confirm"}),
    "partial_55": (6, 0.9, "both", (0.55, 0.55), {"blink": "left_click", "wink": "double_click", "panel": "confirm"}),
    "asymmetric": (6, 0.9, "both", (0.0, 0.5), {"blink": "left_click", "wink": "double_click", "panel": "confirm"}),
    "face_lost": (6, 0.9, "both", None, {}),              # ожидается отмена жеста (без действия)
    "degraded": (6, 0.9, "both", None, {"blink": "left_click", "wink": "double_click", "panel": "confirm"}),
}
NAT_MAX = [200, 225, 250, 275, 300, 320, 350, 375, 400, 450]
CLOSE_FR = [0.2, 0.3, 0.4, 0.5, 0.6]
DROPS = [0.0, 0.05, 0.1, 0.2]


def blink_levels(u, t0: float = 0.0):
    """Калибровка моргания: тот же мастер, что и в программе (виртуальный пользователь следует сигналам)."""
    bc = BlinkCalibration(natural_s=12.0)
    t = t0
    for fr in offline_frames(u, 60, 30, t0=t0):
        st = fr.meta["sim"]
        f = measure_face(st.faces[0], fr.width, fr.height) if st.faces else None
        tt = fr.t
        v = bc.view(tt)
        if v["cue"] == "close" and v["step"] == "closed" and not any(abs(g.t_start - tt) < 0.6 for g in u.gestures):
            u.gesture(tt + 0.25, 0.9, "both")
        if v["cue"] == "close" and v["step"].startswith("wink") and not any(abs(g.t_start - tt) < 0.6 for g in u.gestures):
            u.gesture(tt + 0.25, 0.6, "left" if v["step"] == "wink_left" else "right")
        bc.update(tt, *((f.right.ear, f.left.ear) if f is not None else (None, None)))
        t = tt
        if bc.step == "done":
            break
    return bc.result, t


def schedule(u, t0: float, rng) -> list[dict]:
    """Расписание жестов (перемешанный порядок) — истинная разметка."""
    seq = [k for k, (n, *_r) in GESTURES.items() for _ in range(n)]
    rng.shuffle(seq)
    gt = []
    t = t0
    for kind in seq:
        n, dur, eyes, depth, exp = GESTURES[kind]
        if kind == "double":
            u.gesture(t, dur, eyes)
            u.gesture(t + dur + 0.3, dur, eyes)
            end = t + 2 * dur + 0.3
        else:
            u.gesture(t, dur, eyes)
            end = t + dur
        if depth is not None:
            u.depth[round(t, 3)] = depth
        if kind == "face_lost":
            u.lose_face(t + 0.3, t + 0.6)
        gt.append({"kind": kind, "t0": t, "t_end": end, "expected": exp})
        t += GAP + (dur if dur > 1.5 else 0.0)
    return gt


def run_fsm(series, settings: BlinkSettings, levels, record: bool = False):
    m = B.BlinkStateMachine(settings, levels)
    events, states = [], []
    for t, e in series:
        if e is None:
            if not m.lost:
                m.tracking_lost(t, "face")
        else:
            events += m.update(t, e[0], e[1])
        if record:
            states.append((t, m.state))
    return events, states, m


def match(events, gt: list[dict], scheme: str, nat_end: float) -> dict:
    used = [False] * len(gt)
    conf: dict[tuple, int] = {}
    fp_nat = fp_other = tp = 0
    for ev in sorted(events, key=lambda e: e.t_emit):
        j = next((i for i, g in enumerate(gt) if not used[i] and g["t0"] <= ev.t_emit <= g["t_end"] + 1.2), None)
        if j is None:
            if ev.t_emit <= nat_end:
                fp_nat += 1
            else:
                fp_other += 1
            conf[("естественное/нет", ev.action)] = conf.get(("естественное/нет", ev.action), 0) + 1
            continue
        used[j] = True
        g = gt[j]
        expd = g["expected"].get(scheme)
        conf[(g["kind"], ev.action)] = conf.get((g["kind"], ev.action), 0) + 1
        if expd is not None and ev.action == expd:
            tp += 1
        else:
            fp_other += 1
    for i, g in enumerate(gt):
        if not used[i]:
            conf[(g["kind"], "none")] = conf.get((g["kind"], "none"), 0) + 1
    pos = sum(1 for g in gt if g["expected"].get(scheme) is not None)
    det = len(events)
    prec = tp / det if det else np.nan
    rec = tp / pos if pos else np.nan
    f1 = 2 * prec * rec / (prec + rec) if det and pos and (prec + rec) > 0 else np.nan
    return {"tp": tp, "fp_natural": fp_nat, "fp_other": fp_other, "positives": pos, "detections": det,
            "precision": prec, "recall": rec, "f1": f1, "fp_per_min_natural": fp_nat / (nat_end / 60.0),
            "confusion": conf}


def dwell_eval(u, c, t0: float, seed: int) -> tuple[dict, float]:
    """Схема «удержание взгляда»: просмотр (смены цели через 0.25–0.8 с) — отрицательный участок;
    20 намеренных фиксаций по 2.0 с — положительный. Детектор и стабилизатор программы."""
    cal, _k, _t = calibrate_retry(u, c, 9, True, t0=t0)
    if cal is None:
        return {"recall": np.nan, "fp_per_min_natural": np.nan, "detections": 0}, t0
    m = cal.session.mapper
    rng = np.random.default_rng(seed + 3)
    grid = eval_grid()
    plan, t = [], cal.t_end + 1.0
    p = np.array(grid[0])
    while t < cal.t_end + 1.0 + 120.0:
        d = float(rng.uniform(0.25, 0.8))
        step = rng.normal(0, 1, 2)
        p = np.clip(p + step / np.linalg.norm(step) * rng.uniform(50, 300), [60, 60], [1860, 1020])
        plan.append((t, t + d, tuple(p), False))
        t += d
    neg_end = t
    for k in range(20):
        g = grid[int(rng.integers(len(grid)))]
        plan.append((t, t + 2.0, g, True))
        t += 2.6
    u.target_fn = lambda tt: next((q[2] for q in plan if q[0] <= tt < q[1]), plan[-1][2])
    stab = GazeStabilizer(FilterSettings(), (0, 0, 1920, 1080))
    dw = DwellDetector()
    fired = []
    for fr in offline_frames(u, t - plan[0][0], 30, t0=plan[0][0]):
        st = fr.meta["sim"]
        raw = None
        if st.faces and min(st.openness) >= 0.6:
            from gazemouse.gaze import features as F
            raw = F.raw_row(measure_face(st.faces[0], fr.width, fr.height))
        o = stab(*m.predict(raw), fr.t) if raw is not None else stab.hold()
        ev = dw.update((o.x, o.y) if o is not None else None, fr.t)
        if ev is not None:
            fired.append(fr.t)
    pos = [q for q in plan if q[3]]
    hit = sum(1 for q in pos if any(q[0] <= f <= q[1] + 0.3 for f in fired))
    fp_neg = sum(1 for f in fired if f <= neg_end)
    return {"recall": hit / len(pos), "fp_per_min_natural": fp_neg / ((neg_end - plan[0][0]) / 60.0),
            "detections": len(fired)}, t


def job(seed: int) -> dict:
    c = conditions(seed)
    u = make_user(c)
    rng = np.random.default_rng(seed + 21)
    levels, t = blink_levels(u)
    u.gestures = []
    t0 = t + 2.0
    nat_end = t0 + NATURAL_S
    gt = schedule(u, nat_end + 2.0, rng)
    degr = [(g["t0"] - 0.5, g["t_end"] + 0.5) for g in gt if g["kind"] == "degraded"]
    u.noise_fn = lambda tt: 3.0 if any(a <= tt <= b for a, b in degr) else 1.0
    end = gt[-1]["t_end"] + 3.0
    series, gtrue = [], []
    for fr in offline_frames(u, end - t0, 30, t0=t0):
        st = fr.meta["sim"]
        f = measure_face(st.faces[0], fr.width, fr.height) if st.faces else None
        series.append((fr.t, (f.right.ear, f.left.ear) if f is not None else None))
        gtrue.append((fr.t, st.openness))
    u.noise_fn = None
    gt_rel = [{**g, "t0": g["t0"] - t0, "t_end": g["t_end"] - t0} for g in gt]
    series_rel = [(tt - t0, e) for tt, e in series]
    nat_rel = nat_end - t0
    lv = (levels.right, levels.left)
    out = {"schemes": [], "sweep": [], "confusion": [], "durations": [], "levels": [], "trace": [], "drops": []}
    out["levels"].append({"seed": seed, "open_r": levels.right.open, "closed_r": levels.right.closed,
                          "open_l": levels.left.open, "closed_l": levels.left.closed,
                          "natural_max_ms": getattr(levels, "natural_max_ms", np.nan)})
    nat_blinks = [b for b in u.natural_blinks if t0 <= b[0] <= nat_end]
    # 1) схемы и режимы уровней
    for scheme in ("blink", "wink", "panel"):
        for mode in ("individual", "adaptive", "fixed"):
            if scheme != "blink" and mode != "individual":
                continue
            lev = lv if mode == "individual" else (None if mode == "adaptive" else
                                                   (B.EyeLevels(0.30, 0.10), B.EyeLevels(0.30, 0.10)))
            s = BlinkSettings(scheme=scheme)
            ev, st, m = run_fsm(series_rel, s, lev, record=(seed == EVAL_SEEDS[0] and scheme == "blink" and mode == "individual"))
            r = match(ev, gt_rel, scheme, nat_rel)
            conf = r.pop("confusion")
            out["schemes"].append({"seed": seed, "scheme": scheme, "levels": mode, **r,
                                   "natural_blinks": len(nat_blinks), "natural_min": nat_rel / 60})
            if mode == "individual":
                for (gk, act), n in conf.items():
                    out["confusion"].append({"seed": seed, "scheme": scheme, "gesture": gk, "detected": act, "n": n})
            if scheme == "blink" and mode == "individual":
                for ep in m.history:
                    tt = ep.t_start
                    g = next((g for g in gt_rel if g["t0"] - 0.3 <= tt <= g["t_end"] + 0.3), None)
                    out["durations"].append({"seed": seed, "class": g["kind"] if g else "natural", "kind": ep.kind,
                                             "duration_ms": ep.duration_ms, "cancelled": bool(ep.cancelled)})
                if st:
                    a, b = gt_rel[0]["t0"] - 3.0, gt_rel[0]["t0"] + 30.0
                    ser = dict(series_rel)
                    gtd = {tt - t0: o for tt, o in gtrue}
                    for tt, state in st:
                        if a <= tt <= b:
                            e = ser.get(tt)
                            o = gtd.get(tt, (np.nan, np.nan))
                            out["trace"].append({"t": tt, "ear_r": e[0] if e else np.nan, "ear_l": e[1] if e else np.nan,
                                                 "open_true_r": o[0], "open_true_l": o[1], "state": state})
                    out["trace_gt"] = [g for g in gt_rel if a <= g["t0"] <= b]
    # 2) чувствительность: граница естественного моргания и порог закрытия
    for nm in NAT_MAX:
        s = BlinkSettings(natural_max_ms=float(nm), short_max_ms=max(550.0, nm + 150.0))
        r = match(run_fsm(series_rel, s, lv)[0], gt_rel, "blink", nat_rel)
        r.pop("confusion")
        out["sweep"].append({"seed": seed, "param": "natural_max_ms", "value": nm, **r})
    for cf in CLOSE_FR:
        s = BlinkSettings(close_fraction=cf, open_fraction=min(0.9, cf + 0.2))
        r = match(run_fsm(series_rel, s, lv)[0], gt_rel, "blink", nat_rel)
        r.pop("confusion")
        out["sweep"].append({"seed": seed, "param": "close_fraction", "value": cf, **r})
    # 3) пропуск кадров (удаление отсчётов из того же ряда)
    drng = np.random.default_rng(seed + 99)
    for p in DROPS:
        keep = drng.random(len(series_rel)) >= p
        ser = [x for x, k in zip(series_rel, keep) if k]
        r = match(run_fsm(ser, BlinkSettings(), lv)[0], gt_rel, "blink", nat_rel)
        r.pop("confusion")
        out["drops"].append({"seed": seed, "drop_prob": p, **r})
    # 4) схема «удержание взгляда»
    u.gestures, u.depth, u.lost = [], {}, []
    dres, _ = dwell_eval(u, c, end + 2.0, seed)
    out["schemes"].append({"seed": seed, "scheme": "dwell", "levels": "—", **dres})
    return out


def run(quick: bool = False, workers: int = 2, log=print) -> None:
    import json

    seeds = EVAL_SEEDS[:4] if quick else EVAL_SEEDS
    t0 = time.time()
    res = pool_map(job, seeds, workers)
    d = out_dir("blink")
    for key in ("schemes", "sweep", "confusion", "durations", "levels", "trace", "drops"):
        write_csv(d / f"{key}.csv", [r for x in res for r in x[key]])
    tg = next((x.get("trace_gt") for x in res if x.get("trace_gt")), [])
    (d / "trace_gt.json").write_text(json.dumps(tg, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    write_meta("blink", {"seeds": seeds, "quick": quick, "duration_s": time.time() - t0, "natural_s": NATURAL_S,
                         "gestures": {k: {"n": v[0], "duration_s": v[1], "eyes": v[2], "depth": v[3], "expected": v[4]}
                                      for k, v in GESTURES.items()},
                         "matching": "детекция ↔ жест, если момент подтверждения ∈ [начало; конец + 1.2 с]; "
                                     "один к одному, по времени; остальное — ложные срабатывания / пропуски"})
    log(f"blink: {len(seeds)} испытуемых, {time.time() - t0:.0f} с")
