"""Производительность (рисунки 47–55). Реальные измерения времени на этой машине; детектор — симулятор.

* распределение времени обработки кадра по этапам (1280×720, 1800 кадров, с построением снимка интерфейса);
* до и после оптимизации построения уменьшенного изображения для интерфейса (INTER_AREA → INTER_LINEAR);
* реальное время: загрузка процессора, частота, память — 5 мин при 30 кадр/с (синтетический источник
  с отрисовкой кадра);
* зависимость внутренней задержки (возраст кадра + обработка) от частоты поступления кадров 10–60 кадр/с.

MediaPipe не выполнялся (модель недоступна в среде измерений) — этап «mediapipe» исключён из всех
измерений; получение кадра с камеры не измерялось. Сквозная задержка «глаз → курсор» не измерялась.
Запускайте это исследование отдельно от остальных, иначе конкуренция за процессор исказит результаты.
"""
from __future__ import annotations

import os
import time

import numpy as np

from .common import out_dir, write_csv, write_meta
from gazemouse.config import Settings
from gazemouse.control.backends import RecordingBackend
from gazemouse.control.monitors import Monitor, VirtualDesktop
from gazemouse.engine import GazeEngine
from gazemouse.gaze.calibration import CalibrationSession
from gazemouse.simulation import (CameraModel, SimulatedDetector, SimulatedUser, SyntheticSource, offline_frames,
                                  render_face)
from gazemouse.vision.camera import Frame

MON = Monitor("b", "b", 0, 0, 1920, 1080, 1.0, True)


def _engine(width=1280, height=720, fps=30.0, render=True):
    s = Settings()
    s.camera.fps = int(fps)
    user = SimulatedUser(camera=CameraModel(width, height), seed=4)
    eng = GazeEngine(s, SyntheticSource(user, fps=fps, render=render), SimulatedDetector(), RecordingBackend(),
                     VirtualDesktop([MON]), MON)
    sess = CalibrationSession(s.calibration, (1920, 1080), "C", "auto", seed=1)
    user.target_fn = lambda t: sess.current_target() or (960, 540)
    eng.start_calibration(sess)
    for fr in offline_frames(user, 200, 30):
        eng.process(fr)
        if sess.phase in ("results", "failed"):
            break
    eng.mapper = sess.mapper
    user.target_fn = lambda t: (960 + 500 * np.sin(t), 540 + 300 * np.cos(t * 0.7))
    return eng, user


def per_frame(width=1280, height=720, n=1800, patch_area=False) -> list[dict]:
    import cv2

    orig = cv2.resize
    if patch_area:  # воспроизведение версии до оптимизации (только для этого замера)
        def resize(img, dsize, *a, interpolation=None, **kw):
            if dsize and dsize[0] == 360:
                interpolation = cv2.INTER_AREA
            return orig(img, dsize, *a, interpolation=interpolation if interpolation is not None else cv2.INTER_LINEAR, **kw)
        cv2.resize = resize
    try:
        eng, user = _engine(width, height)
        rows = []
        for i in range(n):
            st = user.state(1000.0 + i / 30)
            img = render_face(st, width, height)
            snap = eng.process(Frame(img, time.perf_counter(), i + 1, width, height, {"sim": st}))
            rows.append({"i": i, **{k: float(v) for k, v in snap.timings.items()}})
        return rows
    finally:
        cv2.resize = orig


def realtime(seconds: float, fps: float, every: float = 2.0) -> list[dict]:
    eng, _ = _engine(1280, 720, fps)
    eng.start()
    rows = []
    t0 = time.perf_counter()
    c0 = sum(os.times()[:2])
    last_t, last_c = t0, c0
    try:
        while time.perf_counter() - t0 < seconds:
            time.sleep(every)
            now, cpu = time.perf_counter(), sum(os.times()[:2])
            sn = eng.snapshot()
            rss = 0.0
            try:
                with open("/proc/self/statm") as fh:
                    rss = int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
            except OSError:
                pass
            rows.append({"t_s": now - t0, "fps_target": fps, "fps": sn.fps, "cpu_pct": (cpu - last_c) / (now - last_t) * 100,
                         "proc_median_ms": sn.latency_ms, "proc_p95_ms": sn.latency_p95_ms,
                         "frame_age_ms": sn.frame_age_ms, "rss_mb": rss})
            last_t, last_c = now, cpu
    finally:
        eng.stop()
    return rows


def run(quick: bool = False, workers: int = 1, log=print) -> None:
    t0 = time.time()
    d = out_dir("performance")
    n = 300 if quick else 1800
    pf = per_frame(n=n)
    write_csv(d / "per_frame_after.csv", pf)
    pb = per_frame(n=n, patch_area=True)
    write_csv(d / "per_frame_before.csv", pb)
    res = {}
    for w, h in ((640, 480), (1280, 720), (1920, 1080)):
        for tag, patch in (("after", False), ("before", True)):
            rows = per_frame(w, h, 300 if quick else 600, patch_area=patch)
            keys = dict.fromkeys(k for r in rows for k in r if k != "i")  # этапы без данных в кадре пропускаются
            res[f"{w}x{h}_{tag}"] = {k: float(np.median([r[k] for r in rows if k in r])) for k in keys}
            res[f"{w}x{h}_{tag}"]["total_p95"] = float(np.percentile([r["total"] for r in rows], 95))
    import json

    (d / "resolution_before_after.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log("performance: покадровые замеры готовы")
    rt = realtime(60.0 if quick else 300.0, 30.0)
    write_csv(d / "realtime_cpu.csv", rt)
    log("performance: реальное время готово")
    lat = []
    for fps in (10, 15, 20, 25, 30, 45, 60):
        rows = realtime(6.0 if quick else 16.0, float(fps), every=2.0)
        for r in rows[1:]:
            lat.append({**r, "fps_target": fps})
    write_csv(d / "latency_vs_fps.csv", lat)
    write_meta("performance", {"quick": quick, "duration_s": time.time() - t0, "frames_per_frame_test": n,
                               "detector": "симулятор (MediaPipe не измерялся)", "camera_read": "не измерялось",
                               "realtime_s": 60.0 if quick else 300.0})
    log(f"performance: {time.time() - t0:.0f} с")
