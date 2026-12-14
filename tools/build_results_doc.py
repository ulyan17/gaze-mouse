"""Формирование docs/experimental_results.md из реестра рисунков (все рисунки, их данные и ограничения).

    python tools/build_results_doc.py

Реестр docs/assets/figures/registry.json создаёт tools/generate_figures.py --all.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG = ROOT / "docs" / "assets" / "figures" / "registry.json"
NUMS = ROOT / "benchmarks" / "statistics" / "readme_numbers.json"
OUT = ROOT / "docs" / "experimental_results.md"

SECTIONS = [
    ("accuracy", "1. Точность оценки взгляда",
     "36 контрольных целей сетки 8×6 у каждого «испытуемого»; калибровка 9 точек, если не указано иное. Ошибка цели — "
     "расстояние от медианы нефильтрованных прогнозов фиксации до цели."),
    ("calibration", "2. Калибровка и регрессионные модели",
     "Режимы 5/9/16 точек, пять семейств моделей с гиперпараметрами, выбранными перекрёстной проверкой с исключением "
     "калибровочной точки, объём и длительность калибровки, наборы признаков."),
    ("head_pose", "3. Поза и положение головы",
     "Модель обучена в исходной позе; затем поза меняется, ошибка измеряется на 9 целях. Варианты: A — радужка в кадре, "
     "B — признаки глаза, C без этапа головы, C + этап головы (программа)."),
    ("filtering", "4. Фильтрация и время реакции",
     "40 скачков взгляда на «испытуемого», 30 кадр/с; все фильтры прогоняются на одном и том же потоке. Параметры "
     "подбирались только на отдельных «испытуемых» (зёрна 500–509)."),
    ("blink", "5. Моргание и жесты",
     "3 мин естественного поведения и 11 классов намеренных жестов по 6 повторов (с перемешиванием), включая трудные "
     "случаи: неполное и асимметричное закрытие, потеря лица, ухудшение ориентиров."),
    ("performance", "6. Производительность",
     "Измерения времени на 2-ядерном Intel Xeon 2.1 ГГц. MediaPipe и получение кадра с камеры не измерялись (модель "
     "недоступна в среде измерений); входные кадры синтетические."),
    ("robustness", "7. Устойчивость",
     "Шум и выбросы ориентиров, потеря кадров, отсутствие лица, ошибки фиксации при калибровке, медленный дрейф позы."),
    ("ablation", "8. Абляция",
     "Последовательное добавление компонентов A → G и исключение по одному из полной системы; 32 цели при непрерывных "
     "движениях головы."),
]


def _order(item: dict):
    m = re.match(r"([A-Z]?)(\d+)([a-z]?)", item["num"])
    return (m.group(1), int(m.group(2)), m.group(3)) if m else ("", 0, item["num"])


def label(item: dict) -> str:
    if item.get("dtype", "").startswith("измерение"):
        return "Измерение на этой машине; входные кадры синтетические (без MediaPipe и камеры)."
    return "Вычислительный эксперимент. Синтетические данные."


def main() -> int:
    if not REG.exists():
        print("нет реестра — запустите tools/generate_figures.py --all")
        return 1
    reg = json.loads(REG.read_text(encoding="utf-8"))
    out = [
        "# Результаты вычислительных экспериментов Gaze Mouse 2.0", "",
        "> **Все результаты этого документа получены на геометрическом симуляторе пользователя** (виртуальные «испытуемые», "
        "синтетические ориентиры лица) или являются замерами времени на синтетических кадрах. Это не испытания с людьми и не "
        "оценка точности реальной системы с веб-камерой. Методика — [README, раздел 8](../README.md#8-методика-вычислительных-экспериментов), "
        "ограничения — [limitations.md](limitations.md).", "",
        f"Документ сформирован `tools/build_results_doc.py` из реестра рисунков ([registry.json](assets/figures/registry.json), "
        f"{len(reg)} рисунков). Рисунки для публикаций (SVG, PDF, PNG 300 dpi) формируются командой "
        "`python tools/generate_figures.py --all` в `benchmarks/figures/`. Интерактивная версия основных графиков — "
        "[interactive_report.html](interactive_report.html).", "",
        "Обозначения в описаниях: **наблюдения** — сколько значений легло в рисунок; **повторения** — число независимых "
        "«испытуемых» (единица анализа); интервалы — 95 % бутстреп по «испытуемым»; p-значения парных сравнений — критерий "
        "Уилкоксона с поправкой Холма.", "",
        "## Содержание", "",
    ]
    for g, title, _ in SECTIONS:
        anchor = title.lower().replace(" ", "-").replace(".", "")
        out.append(f"* [{title}](#{anchor})")
    out.append("")
    for g, title, intro in SECTIONS:
        items = sorted((r for r in reg if r["group"] == g), key=_order)
        if not items:
            continue
        out += [f"## {title}", "", intro, ""]
        for r in items:
            img = "../" + r["image"] if not r["image"].startswith("../") else r["image"]
            img = img.replace("../docs/", "")
            out += [
                f"### Рис. {r['num']}. {r['title']}", "",
                f'<p align="center"><img src="{img}" width="760" alt="{r["title"]}"></p>', "",
                f"*{label(r)}*", "",
                "| | |", "|---|---|",
                f"| Назначение | {r['purpose']} |",
                f"| Основной результат | {r['result'] or '—'} |",
                f"| Наблюдений / повторений | {r['n_obs']} / {r['n_rep']} |",
                f"| Данные | {', '.join('`' + d + '`' for d in r['data'])} |",
                f"| Скрипт | `{r['script']}`; векторная версия `{r['svg']}` |",
                f"| Ограничения | {r['limits'] or '—'} |", "",
            ]
    OUT.write_text("\n".join(out), encoding="utf-8")
    print(f"{OUT}: {len(reg)} рисунков, {len(out)} строк")
    return 0


if __name__ == "__main__":
    sys.exit(main())
