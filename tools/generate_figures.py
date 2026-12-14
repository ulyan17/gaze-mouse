"""Построение всех рисунков из сохранённых результатов (без повторного запуска экспериментов).

    python tools/generate_figures.py --all
    python tools/generate_figures.py --only accuracy filters

Рисунки для README: docs/assets/figures/<группа>/figNN_*.png (150 dpi).
Версии для публикации: benchmarks/figures/{svg,pdf,png300}/ (хранятся в Git; метаданные без даты, поэтому повторное
построение даёт те же файлы).
Реестр рисунков: docs/assets/figures/registry.json; числа для README: benchmarks/statistics/readme_numbers.json.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
sys.path.insert(0, str(ROOT))

GROUPS = ["accuracy", "calibration", "head_pose", "filtering", "blink", "performance", "robustness", "ablation"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*", choices=GROUPS)
    a = ap.parse_args()
    groups = GROUPS if a.all or not a.only else a.only
    from figs import f_core, f_filters, f_head, f_meta, f_other
    from figs.style import FIG_PUB, FIG_README, REG, setup

    setup()
    if a.all:
        for d in (FIG_README, FIG_PUB):
            for g in GROUPS:
                shutil.rmtree(d / g, ignore_errors=True)
    fn = {"accuracy": f_core.accuracy, "calibration": f_core.calibration, "head_pose": f_head.head_pose,
          "filtering": f_filters.filtering, "blink": f_other.blink, "performance": f_other.performance,
          "robustness": f_other.robustness, "ablation": f_other.ablation}
    for g in groups:
        print("рисунки:", g, flush=True)
        fn[g]()
    if a.all:
        f_meta.summary()
        REG.save()
        print(f"готово: {len(REG.items)} рисунков, {len(REG.numbers)} чисел для README")
    return 0


if __name__ == "__main__":
    sys.exit(main())
