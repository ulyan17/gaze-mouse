"""Исследования точности позиционирования и калибровки (рисунки 01–20).

Для каждого «испытуемого» из EVAL_SEEDS:

1. калибровки 5, 9 и 16 точек с этапом движения головы (автомат программы);
2. независимые фиксации на оценочной сетке (цели не совпадают с калибровочными) в исходной позе;
3. независимые фиксации на 16 целях при умеренных случайных позах головы;
4. повторное обучение моделей на тех же калибровочных данных с разными параметрами (без новой
   симуляции): семейства моделей, коэффициент регуляризации, параметры RBF, число отсчётов на точку,
   наборы признаков, наличие этапа движения головы.

Гипотезы и метрики описаны в docs/experimental_results.md.
"""
from __future__ import annotations

import time

import numpy as np

from .common import (CENTER, EVAL_SEEDS, SCREEN, base_head, calibrate_retry, collect, conditions, eval_grid,
                     make_user, out_dir, pool_map, predict_errors, refit, subset_grid, write_csv, write_meta)
from gazemouse.gaze import features as F
from gazemouse.gaze.calibration import FixationResult, GazeMapper
from gazemouse.gaze.models import Regressor
from gazemouse.research import metrics as M

FAMILIES = ["linear", "ridge", "poly2", "rbf", "auto"]
ALPHAS = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
RBF_ALPHA = [1e-3, 1e-2, 1e-1, 1.0]
RBF_GAMMA = [0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
SAMPLES_K = [3, 5, 8, 12, 16, 0]          # 0 — все отсчёты фиксации


def fit_fixed(cal, reg: Regressor, feature_set: str = "C", head: bool = True, points=None) -> GazeMapper:
    """Та же подготовка данных, что в gaze.calibration.fit_mapper, но с заданной моделью (без выбора)."""
    sess = cal.session
    good = [p for p in (points or sess.points) if p.status == "ok" and p.n >= 3]
    chunks = sess.head_chunks() if head else []
    allR = np.vstack([p.samples for p in good] + chunks)
    ref = F.reference_pose(np.vstack([p.samples for p in good]))
    mean = F.features_from_raw(allR, feature_set, ref).mean(axis=0)
    sc = F.SCALES[feature_set]
    Z = [(F.features_from_raw(p.samples, feature_set, ref) - mean) / sc for p in good]
    Y = [np.tile(np.asarray(p.target, float), (p.n, 1)) for p in good]
    if chunks:
        H = np.vstack(chunks)
        Z.append((F.features_from_raw(H, feature_set, ref) - mean) / sc)
        Y.append(np.tile(np.asarray(CENTER, float), (len(H), 1)))
    r = Regressor(reg.kind, reg.alpha, reg.gamma, F.EYE_DIMS[feature_set]).fit(np.vstack(Z), np.vstack(Y))
    return GazeMapper(feature_set, r, mean, sc, SCREEN, ref, {})


def _train_err(mapper, cal) -> float:
    e = predict_errors(mapper, cal.session.points)[:, 4]
    return float(np.nanmedian(e))


def _summ(e: np.ndarray) -> dict:
    fin = e[np.isfinite(e)]
    return {"err_median": float(np.median(fin)) if len(fin) else np.nan,
            "err_mean": float(np.mean(fin)) if len(fin) else np.nan,
            "err_p95": float(np.percentile(fin, 95)) if len(fin) else np.nan,
            "hit60": float(np.mean(np.where(np.isfinite(e), e <= 60, False))), "n": int(len(e)),
            "failures": int(np.sum(~np.isfinite(e)))}


def _kind(label: str) -> str:
    if label.startswith("линейн"):
        return "linear"
    if label.startswith("ridge"):
        return "ridge"
    if label.startswith("полином"):
        return "poly2"
    if label.startswith("RBF"):
        return "rbf"
    return label


def job(seed: int) -> dict:
    c = conditions(seed)
    u = make_user(c)
    out = {k: [] for k in ("targets", "families", "alpha", "rbf", "samples", "duration", "features", "selection",
                           "subjects", "attempts")}
    t = 0.0
    cals = {}
    for n in (5, 9, 16):
        cal, k, t = calibrate_retry(u, c, n, True, t0=t)
        out["attempts"].append({"seed": seed, "npts": n, "attempts": k, "success": cal is not None,
                                "first_attempt_ok": cal is not None and k == 1, "noise": c.noise, "camera": c.camera})
        if cal is not None:
            cals[n] = cal
    grid = eval_grid()
    fix, t = collect(u, grid, t + 0.5)
    rng = np.random.default_rng(seed + 11)
    tg2 = subset_grid(16, seed)
    heads = [base_head(c, yaw=float(rng.uniform(-10, 10)), pitch=float(rng.uniform(-7, 7)),
                       roll=float(rng.uniform(-5, 5)), x=float(rng.uniform(-25, 25)), z=float(rng.uniform(-60, 60)))
             for _ in tg2]
    fix_h, t = collect(u, tg2, t + 0.5, heads)
    out["subjects"].append({"seed": seed, **{k: v for k, v in c.__dict__.items() if k != "seed"},
                            "kappa_h": u.subject.kappa_deg[0], "kappa_v": u.subject.kappa_deg[1],
                            "eye_half_width_mm": u.subject.eye_half_width_mm, "ipd_mm": u.subject.ipd_mm})

    for n, cal in cals.items():
        sel = cal.session.mapper.selection
        out["selection"].append({"seed": seed, "npts": n, "chosen": _kind(sel.get("chosen", "")),
                                 "label": sel.get("chosen", "")})
        # 1) точность автоматически выбранной модели по сетке
        E = predict_errors(cal.session.mapper, fix)
        for (tx, ty, px, py, e) in E:
            out["targets"].append({"seed": seed, "npts": n, "tx": tx, "ty": ty, "px": px, "py": py,
                                   "dx": px - tx, "dy": py - ty, "err": e,
                                   "region": M.region_of(tx, ty, *SCREEN), "zone": M.center_or_periphery(tx, ty, *SCREEN)})
        # 2) семейства моделей (гиперпараметры выбираются перекрёстной проверкой, как в программе)
        for fam in FAMILIES:
            m = refit(cal, "C", fam, True) if fam != "auto" else cal.session.mapper
            out["families"].append({"seed": seed, "npts": n, "model": fam, **_summ(predict_errors(m, fix)[:, 4]),
                                    "train_median": _train_err(m, cal),
                                    "moved_median": _summ(predict_errors(m, fix_h)[:, 4])["err_median"]})
        # 3) ridge: коэффициент регуляризации
        for a in ALPHAS:
            m = fit_fixed(cal, Regressor("ridge", a))
            out["alpha"].append({"seed": seed, "npts": n, "alpha": a, **_summ(predict_errors(m, fix)[:, 4]),
                                 "train_median": _train_err(m, cal)})
        # 4) длительность калибровки: с этапом головы и без
        for head in (True, False):
            m = cal.session.mapper if head else refit(cal, "C", "auto", False)
            dur = cal.points_s + (cal.head_s if head else 0.0)
            out["duration"].append({"seed": seed, "npts": n, "head_step": head, "duration_s": dur,
                                    **_summ(predict_errors(m, fix)[:, 4]),
                                    "moved_median": _summ(predict_errors(m, fix_h)[:, 4])["err_median"]})
    cal9 = cals.get(9)
    if cal9 is None:
        return out
    # 5) RBF: сетка параметров
    for a in RBF_ALPHA:
        for g in RBF_GAMMA:
            m = fit_fixed(cal9, Regressor("rbf", a, g))
            out["rbf"].append({"seed": seed, "alpha": a, "gamma": g, **_summ(predict_errors(m, fix)[:, 4]),
                               "train_median": _train_err(m, cal9)})
    # 6) число отсчётов на калибровочную точку (первые k отсчётов фиксации)
    for k in SAMPLES_K:
        pts = [FixationResult(p.target, p.samples[:k] if k else p.samples, p.status) if p.status == "ok" else p
               for p in cal9.session.points]
        m = refit(cal9, "C", "auto", True, points=pts)
        out["samples"].append({"seed": seed, "k": k or int(np.median([p.n for p in cal9.session.points])),
                               "all": k == 0, **_summ(predict_errors(m, fix)[:, 4])})
    # 7) наборы признаков A/B/C (9 точек, с этапом головы) в исходной позе и при движениях головы
    for fs_, head in (("A", True), ("B", True), ("C", False), ("C", True)):
        m = refit(cal9, fs_, "auto", head)
        name = fs_ + ("" if fs_ != "C" else (" + этап головы" if head else " без этапа головы"))
        out["features"].append({"seed": seed, "variant": name, "feature_set": fs_, "head_step": head,
                                "neutral_median": _summ(predict_errors(m, fix)[:, 4])["err_median"],
                                "moved_median": _summ(predict_errors(m, fix_h)[:, 4])["err_median"],
                                "moved_hit60": _summ(predict_errors(m, fix_h)[:, 4])["hit60"]})
    return out


def run(quick: bool = False, workers: int = 2, log=print) -> None:
    seeds = EVAL_SEEDS[:6] if quick else EVAL_SEEDS
    t0 = time.time()
    res = pool_map(job, seeds, workers)
    d = out_dir("core")
    for key in ("targets", "families", "alpha", "rbf", "samples", "duration", "features", "selection", "subjects",
                "attempts"):
        write_csv(d / f"{key}.csv", [r for x in res for r in x[key]])
    write_meta("core", {"seeds": seeds, "quick": quick, "grid_targets": len(eval_grid()), "moved_targets": 16,
                        "families": FAMILIES, "alphas": ALPHAS, "rbf_alpha": RBF_ALPHA, "rbf_gamma": RBF_GAMMA,
                        "samples_k": SAMPLES_K, "duration_s": time.time() - t0,
                        "design": "калибровка 5/9/16 точек с этапом головы; оценка на сетке без калибровочных точек; "
                                  "16 целей при случайных позах головы yaw±10°, pitch±7°, roll±5°, x±25 мм, z±60 мм"})
    log(f"core: {len(seeds)} испытуемых, {time.time() - t0:.0f} с")
