"""Профилирование конвейера по этапам и зависимость времени обработки от разрешения.

Этапы: ожидание/возраст кадра, преобразование изображения, MediaPipe, признаки,
оценка качества, регрессия, фильтрация, жесты, событие мыши, всего.

* ``--mediapipe`` — использовать MediaPipe (нужна модель и видео/камера с лицом;
  ``--video файл``). Без этого ключа детектор — симулятор, и время MediaPipe
  не измеряется (это прямо указывается в результатах).
* Сквозная задержка «движение глаза → курсор на экране» этим инструментом не
  измеряется: для неё нужна внешняя высокоскоростная съёмка экрана и глаза.

    python tools/benchmark_pipeline.py --seconds 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gazemouse.config import Settings  # noqa: E402
from gazemouse.control.backends import RecordingBackend  # noqa: E402
from gazemouse.control.monitors import Monitor, VirtualDesktop  # noqa: E402
from gazemouse.engine import GazeEngine  # noqa: E402
from gazemouse.research.logger import hardware_info  # noqa: E402
from gazemouse.simulation import CameraModel, SimulatedDetector, SimulatedUser, SyntheticSource, render_face  # noqa: E402
from gazemouse.vision.camera import Frame  # noqa: E402


def run(width: int, height: int, seconds: float, detector, video=None) -> dict:
    s = Settings()
    mon = Monitor("b", "b", 0, 0, 1920, 1080, 1.0, True)
    user = SimulatedUser(camera=CameraModel(width, height), seed=4)
    eng = GazeEngine(s, SyntheticSource(user), detector, RecordingBackend(), VirtualDesktop([mon]), mon)
    # модель взгляда не нужна для замера времени, но регрессию и фильтр тоже хотим измерить — быстрая калибровка
    from gazemouse.gaze.calibration import CalibrationSession
    from gazemouse.simulation import offline_frames

    sess = CalibrationSession(s.calibration, (1920, 1080), "C", "ridge", seed=1)
    user.target_fn = lambda t: sess.current_target() or (960, 540)
    eng.start_calibration(sess)
    for fr in offline_frames(user, 200, 30):
        eng.process(fr)
        if sess.phase in ("results", "failed"):
            break
    eng.mapper = sess.mapper
    user.target_fn = lambda t: (960 + 500 * np.sin(t), 540 + 300 * np.cos(t * 0.7))
    stages: dict[str, list] = {}
    n = int(seconds * 30)
    t0 = 1000.0
    for i in range(n):
        st = user.state(t0 + i / 30)
        img = render_face(st, width, height)
        fr = Frame(img, time.perf_counter(), i + 1, width, height, {"sim": st})
        snap = eng.process(fr)
        for k, v in snap.timings.items():
            stages.setdefault(k, []).append(v)
    out = {"resolution": f"{width}×{height}", "frames": n}
    for k, v in stages.items():
        a = np.array(v)
        out[k] = {"median_ms": float(np.median(a)), "p95_ms": float(np.percentile(a, 95)), "max_ms": float(a.max())}
    out["median_ms"] = out["total"]["median_ms"]
    out["p95_ms"] = out["total"]["p95_ms"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--mediapipe", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results"))
    a = ap.parse_args()
    det_name = "симулятор (MediaPipe не измерялся)"
    detector = SimulatedDetector()
    if a.mediapipe:
        from gazemouse.vision.detector import MediaPipeDetector

        detector = MediaPipeDetector()
        det_name = "MediaPipe Face Landmarker"
    rows = [run(w, h, a.seconds, detector) for w, h in ((640, 480), (1280, 720), (1920, 1080))]
    res = {"benchmark": "pipeline", "detector": det_name, "hardware": hardware_info(), "resolutions": rows,
           "note": "Время программной обработки кадра внутри конвейера. Сквозная задержка от движения глаза до "
                   "перемещения курсора не измерялась (требуется внешняя высокоскоростная съёмка)."}
    out = Path(a.out) / time.strftime("pipeline_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pipeline.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    from gazemouse.research.plots import latency_vs_resolution

    latency_vs_resolution(res, out / "10_latency_resolution.png")
    for r in rows:
        stages = ", ".join(f"{k} {v['median_ms']:.2f}" for k, v in r.items() if isinstance(v, dict))
        print(f"{r['resolution']}: всего медиана {r['median_ms']:.2f} мс, P95 {r['p95_ms']:.2f} мс; {stages}")
    print("Сохранено:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
