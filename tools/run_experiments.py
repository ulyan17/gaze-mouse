"""Вычислительные эксперименты на симуляторе: модели, компенсация головы, фильтры, пороги моргания.

Результаты (исходные строки, агрегаты, параметры, графики, сводка) сохраняются в
``benchmarks/results/synthetic_<дата>/``. Это сравнение алгоритмов на синтетических
данных, а не испытания с людьми.

    python tools/run_experiments.py --quick
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gazemouse.research import experiments as X  # noqa: E402
from gazemouse.research import plots as P  # noqa: E402
from gazemouse.research.logger import hardware_info  # noqa: E402


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="меньше испытуемых (для проверки)")
    ap.add_argument("--only", nargs="*", default=["models", "head", "filters", "blink"])
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results"))
    a = ap.parse_args()
    out = Path(a.out) / time.strftime("synthetic_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    subj = (1, 2, 3) if a.quick else (1, 2, 3, 4, 5, 6)
    res = {"synthetic": True, "note": "Синтетические данные геометрического симулятора — сравнение алгоритмов, "
                                      "не испытания с людьми.",
           "hardware": hardware_info(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "config": {"subjects": subj, "screen": X.SCREEN}}
    t0 = time.time()
    if "models" in a.only:
        print("Эксперимент: модели × число точек")
        res["models"] = X.exp_models(subj)
        res["models_summary"] = X.aggregate(res["models"], ["model", "points"], "median_px")
    if "head" in a.only:
        print("Эксперимент: компенсация движения головы")
        res["head"] = X.exp_head(subj[:4])
        res["head_summary"] = X.aggregate(res["head"], ["variant", "condition"], "median_px")
    if "filters" in a.only:
        print("Эксперимент: фильтрация")
        res["filters"] = X.exp_filters()
    if "blink" in a.only:
        print("Эксперимент: пороги моргания")
        raw = X.exp_blink_thresholds(subj, natural_minutes=3.0 if a.quick else 5.0)
        res["blink_raw"] = raw
        agg = {}
        for r in raw:
            k = (r["mode"], r["natural_max_ms"])
            agg.setdefault(k, []).append(r)
        res["blink_thresholds"] = [{"mode": k[0], "natural_max_ms": k[1],
                                    "false_clicks": sum(x["false_clicks"] for x in v),
                                    "minutes": sum(x["minutes"] for x in v),
                                    "false_per_10min": sum(x["false_clicks"] for x in v) / sum(x["minutes"] for x in v) * 10,
                                    "recall": sum(x["recall"] for x in v) / len(v)} for k, v in agg.items()]
    res["duration_s"] = time.time() - t0
    (out / "experiments.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    for k in ("models", "head", "filters", "blink_raw", "blink_thresholds", "models_summary", "head_summary"):
        if k in res:
            write_csv(out / f"{k}.csv", res[k])
    made = [P.filter_comparison(res, out / "plots" / "08_filters.png"), P.accuracy_vs_points(res, out / "plots" / "09_points.png"),
            P.false_clicks_vs_settings(res, out / "plots" / "12_false_clicks.png"),
            P.head_comparison(res, out / "plots" / "head_compensation.png")]
    print("Графики:", [str(m) for m in made if m])
    print("Готово:", out, f"({res['duration_s']:.0f} с)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
