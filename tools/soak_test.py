"""Длительный тест работы конвейера (по умолчанию 2 часа).

Источник данных: синтетический «виртуальный пользователь» в реальном времени
(или видеофайл, ``--video``), полный конвейер в отдельном потоке, состояние
«активное управление» с тестовым бэкендом мыши (курсор не двигается).
Пользователь переводит взгляд на случайные цели и периодически выполняет
жесты; иногда «пропадает» из кадра.

Каждые ``--every`` секунд записываются: частота обработки, медиана и P95
времени обработки кадра, возраст кадра, объём памяти процесса (RSS),
число потоков, размер очереди событий, число действий. По итогам —
наклон роста памяти и задержки (МБ/час, мс/час).

    python tools/soak_test.py --hours 2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gazemouse.config import Settings  # noqa: E402
from gazemouse.control.backends import MouseBackend  # noqa: E402
from gazemouse.control.monitors import Monitor, VirtualDesktop  # noqa: E402
from gazemouse.engine import GazeEngine  # noqa: E402
from gazemouse.research.logger import hardware_info  # noqa: E402
from gazemouse.simulation import HeadState, SimulatedDetector, SimulatedUser, SyntheticSource  # noqa: E402


class CountingBackend(MouseBackend):
    """Не хранит события (иначе память росла бы из-за самого теста)."""
    name = "counting"

    def __init__(self):
        super().__init__()
        self.moves = self.buttons = self.scrolls = 0
        self.pos = (0, 0)

    def _move(self, x, y):
        self.moves += 1
        self.pos = (x, y)

    def _button(self, b, d):
        self.buttons += 1

    def _scroll(self, dy, dx):
        self.scrolls += 1

    def position(self):
        return self.pos


def rss_mb() -> float:
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/self/statm") as fh:
                return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
        if sys.platform.startswith("win"):
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in ("Peak", "WS", "QPPeak", "QP", "QNPPeak", "QNP", "PF", "PPF")]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return pmc.WS / 1e6
    except Exception:  # noqa: BLE001
        pass
    return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--every", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results"))
    a = ap.parse_args()

    out = Path(a.out) / time.strftime("soak_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    s = Settings()
    s.control.countdown_s = 1.0
    s.control.auto_pause_physical_input = False
    mon = Monitor("soak", "Экран", 0, 0, 1920, 1080, 1.0, True)
    from gazemouse.simulation import CameraModel

    user = SimulatedUser(seed=7, camera=CameraModel(a.width, a.width * 9 // 16))
    rng = np.random.default_rng(1)
    targets = [(float(x), float(y)) for x, y in rng.uniform([100, 100], [1820, 980], (500, 2))]
    user.target_fn = lambda t: targets[int(t / 2.5) % len(targets)]
    user.head_fn = lambda t: HeadState(yaw=3 * math.sin(t * 0.05), pitch=2 * math.sin(t * 0.03))
    backend = CountingBackend()
    src = SyntheticSource(user, fps=a.fps, render=True)
    eng = GazeEngine(s, src, SimulatedDetector(), backend, VirtualDesktop([mon]), mon)

    # калибровка «пользователя» тем же конвейером
    from gazemouse.gaze.calibration import CalibrationSession

    sess = CalibrationSession(s.calibration, (1920, 1080), "C", "auto", seed=1)
    user.target_fn = lambda t: sess.current_target() or (960, 540)
    eng.start_calibration(sess)
    eng.start()
    t0 = time.time()
    while sess.phase not in ("results", "failed"):
        time.sleep(0.5)
        if time.time() - t0 > 180:
            break
    print("калибровка:", sess.phase, sess.result and sess.result["stats"]["median"])
    eng.mapper = sess.mapper
    user.target_fn = lambda t: targets[int(t / 2.5) % len(targets)]
    eng.request_activation()

    # сценарий: жесты каждые ~20 с, кратковременные пропадания лица каждые ~5 мин
    def scenario():
        k = 0
        while not stop.is_set():
            st = eng.snapshot()
            tsim = time.perf_counter() - src._t0
            if k % 15 == 14:
                user.lose_face(tsim + 1, tsim + 3)
            else:
                user.gesture(tsim + 1.0, float(rng.choice([0.8, 2.0, 0.15])))
            k += 1
            stop.wait(20)

    stop = threading.Event()
    threading.Thread(target=scenario, daemon=True).start()

    rows = []
    f = open(out / "soak.csv", "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(["elapsed_min", "fps", "proc_median_ms", "proc_p95_ms", "frame_age_ms", "rss_mb", "threads",
                "events_queue", "frames", "moves", "buttons", "state", "camera_fps", "dropped"])
    end = time.time() + a.hours * 3600
    try:
        while time.time() < end:
            time.sleep(a.every)
            sn = eng.snapshot()
            n_ev = len(eng._events)
            eng.drain_events()
            r = [round((time.time() - t0) / 60, 2), round(sn.fps, 2), round(sn.latency_ms, 3),
                 round(sn.latency_p95_ms, 3), round(sn.frame_age_ms, 2), round(rss_mb(), 1),
                 threading.active_count(), n_ev, eng.frames, backend.moves, backend.buttons, sn.app_state,
                 round(sn.camera_fps, 2), sn.dropped]
            rows.append(r)
            w.writerow(r)
            f.flush()
            if eng.supervisor.state.value in ("preview", "paused"):
                eng.request_activation()
    finally:
        stop.set()
        eng.stop()
        f.close()
    arr = np.array([[r[0], r[1], r[2], r[3], r[4], r[5]] for r in rows], float)
    summary = {"hours": a.hours, "source": f"синтетический пользователь {a.width}px @ {a.fps} кадр/с, с отрисовкой кадра",
               "detector": "SimulatedDetector (MediaPipe не использовался — нет модели в среде испытания)",
               "hardware": hardware_info(), "platform": platform.platform(), "samples": len(rows),
               "calibration": sess.phase}
    if len(arr) >= 3:
        hrs = arr[:, 0] / 60
        summary.update({
            "fps_median": float(np.median(arr[:, 1])), "fps_min": float(arr[:, 1].min()),
            "proc_median_ms": float(np.median(arr[:, 2])), "proc_p95_ms_max": float(arr[:, 3].max()),
            "frame_age_ms_median": float(np.median(arr[:, 4])),
            "rss_start_mb": float(arr[0, 5]), "rss_end_mb": float(arr[-1, 5]),
            "rss_slope_mb_per_hour": float(np.polyfit(hrs, arr[:, 5], 1)[0]),
            "proc_slope_ms_per_hour": float(np.polyfit(hrs, arr[:, 2], 1)[0]),
            "frames": int(eng.frames), "mouse_moves": backend.moves, "button_events": backend.buttons,
        })
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
