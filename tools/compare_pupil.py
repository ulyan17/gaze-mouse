"""Сравнение центра радужки MediaPipe и экспериментального уточнения зрачка OpenCV.

Режимы:
* по умолчанию — синтетические изображения глаза (известная истина): ошибка
  центра для обоих методов при разном шуме и бликах;
* ``--video файл`` (записанное с согласия видео) — без истины; сравнивается
  устойчивость оценки при фиксации (СКО координаты), требуется модель MediaPipe.

Вывод о включении метода в основной режим делается только по реальным данным.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402

from gazemouse.vision.pupil import refine_pupil  # noqa: E402


def synthetic(n: int = 300, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        img = np.full((80, 120), 200, np.uint8)
        cx, cy = rng.uniform(45, 75), rng.uniform(32, 48)
        r = rng.uniform(11, 15)
        cv2.circle(img, (int(cx * 16), int(cy * 16)), int(r * 16), 95, -1, cv2.LINE_AA, 4)
        pr = r * rng.uniform(0.3, 0.5)
        px, py = cx + rng.normal(0, 1.2), cy + rng.normal(0, 1.2)     # зрачок не обязательно в центре радужки
        cv2.circle(img, (int(px * 16), int(py * 16)), int(pr * 16), 25, -1, cv2.LINE_AA, 4)
        if rng.random() < 0.6:
            cv2.circle(img, (int((cx + r * 0.4) * 16), int((cy - r * 0.4) * 16)), int(2.5 * 16), 255, -1, cv2.LINE_AA, 4)
        noise = rng.uniform(2, 14)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
        # «оценка MediaPipe» центра радужки: истинный центр радужки + шум ~0.6 px
        iris_est = (cx + rng.normal(0, 0.6), cy + rng.normal(0, 0.6))
        est = refine_pupil(img, iris_est, r)
        rows.append({"noise": noise, "err_iris_vs_pupil": float(np.hypot(iris_est[0] - px, iris_est[1] - py)),
                     "err_refined": float(np.hypot(est.center[0] - px, est.center[1] - py)) if est else None})
    ok = [x for x in rows if x["err_refined"] is not None]
    return {"mode": "synthetic", "n": n, "found": len(ok),
            "median_err_iris_center_px": float(np.median([x["err_iris_vs_pupil"] for x in rows])),
            "median_err_refined_px": float(np.median([x["err_refined"] for x in ok])) if ok else None,
            "note": "Синтетические изображения с тёмным контрастным зрачком — благоприятный случай для метода; "
                    "на реальной веб-камере (тёмная радужка, низкое разрешение) результат может быть хуже. "
                    "Метод остаётся выключенным по умолчанию до проверки на записях реальных участников."}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    a = ap.parse_args()
    if a.video:
        print("Режим видео требует модели MediaPipe; см. docs/experiments_ru.md")
        return 2
    res = synthetic()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    out = ROOT / "benchmarks" / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "pupil_synthetic.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
