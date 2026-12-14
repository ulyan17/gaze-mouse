"""Сводные объёмы вычислительных экспериментов (числа для README: «испытуемые», условия, прогоны, время)."""
from __future__ import annotations

import numpy as np

from .data import col, meta, rows
from .style import REG

# таблица исследования → строки = «испытуемый × условие» (одна строка — один независимый прогон условия)
MAIN = {
    "core": ["targets", "families", "alpha", "rbf", "samples", "duration", "features", "selection"],
    "head": ["conditions"],
    "filters": ["metrics", "fps"],
    "blink": ["schemes", "sweep", "drops"],
    "robustness": ["noise", "outliers", "drops", "absence", "misfix", "drift"],
    "ablation": ["configs"],
}


def summary() -> None:
    total = 0
    for study, tables in MAIN.items():
        n = sum(len(rows(study, t)) for t in tables)
        total += n
        REG.num(f"runs_{study}", n, 0)
        m = meta(study)
        seeds = m.get("seeds") or m.get("eval_seeds") or []
        REG.num(f"subjects_{study}", len(seeds), 0)
        REG.num(f"time_{study}_min", m.get("duration_s", np.nan) / 60.0, 1)
    REG.num("runs_total", total, 0)
    att = rows("core", "attempts")
    REG.num("core_calibrations", float(np.nansum(col(att, "attempts"))), 0)
    REG.num("core_fixations", len(rows("core", "targets")), 0)
    REG.num("head_predictions", 9 * len(rows("head", "conditions")), 0)
    REG.num("head_conditions", len({(r["kind"], r["yaw"], r["pitch"], r["roll"], r["z"], r["x"], r["y"])
                                    for r in rows("head", "conditions")}), 0)
    REG.num("filter_configs", len({r["name"] for r in rows("filters", "metrics") if r["role"] == "eval"}), 0)
    sch = rows("blink", "schemes")
    bl = [r for r in sch if r["scheme"] == "blink" and r["levels"] == "individual"]
    REG.num("blink_gestures", float(np.nansum(col(bl, "positives"))), 0)
    REG.num("blink_natural_min", float(np.nansum(col(bl, "natural_min"))), 0)
    REG.num("blink_natural_n", float(np.nansum(col(bl, "natural_blinks"))), 0)
    pm = meta("performance")
    REG.num("time_performance_min", pm.get("duration_s", np.nan) / 60.0, 1)
    REG.num("time_total_min", sum(meta(s).get("duration_s", 0.0) for s in list(MAIN) + ["performance"]) / 60.0, 0)
