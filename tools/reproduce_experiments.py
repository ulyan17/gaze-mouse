"""Воспроизведение вычислительных экспериментов Gaze Mouse (симулятор, без камеры).

    python tools/reproduce_experiments.py --quick            # проверка: 4–6 «испытуемых», ≈5 мин
    python tools/reproduce_experiments.py --full             # 30 «испытуемых» на исследование, ≈1–1.5 ч на 2 ядрах
    python tools/reproduce_experiments.py --full --only head blink
    python tools/generate_figures.py --all                   # графики строятся отдельно из сохранённых таблиц

Результаты: benchmarks/results/studies/<исследование>/*.csv + meta.json (seed, параметры, окружение).
Все результаты — вычислительный эксперимент на синтетических данных, а не испытания с людьми.
Длительные эксперименты запускаются только этой командой и никогда — при обычном запуске программы.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
sys.path.insert(0, str(ROOT))

STUDIES = ["core", "head", "filters", "blink", "robustness", "ablation", "performance"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", help="сокращённый прогон для проверки")
    g.add_argument("--full", action="store_true", help="полный прогон (по умолчанию)")
    ap.add_argument("--only", nargs="*", choices=STUDIES, default=STUDIES)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    quick = bool(a.quick)
    from studies import s_ablation, s_blink, s_core, s_filters, s_head, s_performance, s_robustness

    mods = {"core": s_core, "head": s_head, "filters": s_filters, "blink": s_blink, "robustness": s_robustness,
            "ablation": s_ablation, "performance": s_performance}
    t0 = time.time()
    for name in a.only:
        print(f"== {name} ({'quick' if quick else 'full'})", flush=True)
        mods[name].run(quick=quick, workers=a.workers, log=lambda s: print("  " + s, flush=True))
    print(f"готово за {(time.time() - t0) / 60:.1f} мин; далее: python tools/generate_figures.py --all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
