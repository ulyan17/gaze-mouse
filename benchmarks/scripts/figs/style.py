"""Единый стиль научных графиков Gaze Mouse.

* белый фон, тонкая сетка, подписи осей с единицами;
* согласованные цвета алгоритмов на всех рисунках (палитра различима при нарушениях цветовосприятия);
* непрерывные величины — перцептивно равномерные карты cividis/viridis;
* на каждом рисунке с синтетическими данными — подпись «Вычислительный эксперимент. Синтетические данные»;
* сохранение: PNG 150 dpi (README), а также SVG, PDF и PNG 300 dpi (публикация, вне Git).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
FIG_README = ROOT / "docs" / "assets" / "figures"
FIG_PUB = ROOT / "benchmarks" / "figures"
SYNTH = "Вычислительный эксперимент. Синтетические данные"
MEASURED = "Измерение на этой машине (без MediaPipe и камеры)"

NAVY, BLUE, TEAL, ORANGE, BURGUNDY, GRAPHITE = "#1B2A49", "#2166AC", "#1B9E9A", "#E08214", "#8C1C3A", "#4D4D4D"
LIGHTBLUE, SAND, VIOLET = "#92C5DE", "#C7A76C", "#6A51A3"
PALETTE = [NAVY, BLUE, TEAL, ORANGE, BURGUNDY, GRAPHITE, LIGHTBLUE, VIOLET]
COLORS = {
    # модели
    "linear": GRAPHITE, "ridge": BLUE, "poly2": TEAL, "rbf": ORANGE, "auto": NAVY,
    # фильтры
    "none": GRAPHITE, "ema": BLUE, "adaptive_ema": TEAL, "one_euro": ORANGE, "kalman": BURGUNDY,
    "true_gaze": VIOLET, "raw": GRAPHITE,
    # варианты признаков
    "A": GRAPHITE, "B": BLUE, "C без этапа головы": ORANGE, "C + этап головы": NAVY,
    # число точек
    5: ORANGE, 9: BLUE, 16: NAVY,
    # схемы моргания
    "blink": NAVY, "wink": TEAL, "panel": BLUE, "dwell": ORANGE,
}
NAMES = {"linear": "линейная", "ridge": "ridge", "poly2": "полином 2-й ст.", "rbf": "RBF", "auto": "автовыбор",
         "none": "без фильтра", "ema": "EMA", "adaptive_ema": "адаптивное EMA", "one_euro": "One Euro",
         "kalman": "Калман", "true_gaze": "истинный взгляд", "raw": "прогноз без фильтра",
         "blink": "моргание", "wink": "подмигивание", "panel": "панель", "dwell": "удержание взгляда"}


def setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": "#808080", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": "#E3E3E3",
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 9,
        "xtick.color": "#404040", "ytick.color": "#404040", "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none", "svg.hashsalt": "gaze-mouse",
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
    })


class Registry:
    """Реестр рисунков: номер, название, файлы, данные, наблюдения, ключевой результат, ограничения."""

    def __init__(self) -> None:
        self.items: list[dict] = []
        self.numbers: dict[str, float | str] = {}

    def add(self, **kw) -> None:
        self.items.append(kw)

    def num(self, key: str, value, nd: int = 1):
        v = float(value) if value is not None and np.isfinite(value) else None
        self.numbers[key] = round(v, nd) if v is not None else None
        return self.numbers[key]

    def save(self) -> None:
        FIG_README.mkdir(parents=True, exist_ok=True)
        (FIG_README / "registry.json").write_text(json.dumps(self.items, ensure_ascii=False, indent=2), encoding="utf-8")
        st = ROOT / "benchmarks" / "statistics"
        st.mkdir(parents=True, exist_ok=True)
        (st / "readme_numbers.json").write_text(json.dumps(self.numbers, ensure_ascii=False, indent=2, sort_keys=True),
                                                encoding="utf-8")


REG = Registry()


def save(fig, group: str, name: str, *, num: str, title: str, purpose: str, data: list[str], n_obs: str,
         n_rep: str, dtype: str = "синтетические", result: str = "", limits: str = "", note: str | None = SYNTH,
         script: str = "tools/generate_figures.py") -> str:
    """Сохранить рисунок во всех форматах и записать в реестр. Возвращает путь PNG для README."""
    if note:
        # подпись ставится под самым нижним элементом рисунка (легенды под осями её не перекрывают)
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        y = min(-0.015, bb.y0 / fig.get_figheight() - 0.01)
        x = max(0.995, bb.x1 / fig.get_figwidth())
        fig.text(x, y, note, ha="right", va="top", fontsize=7.5, color=BURGUNDY, style="italic")
    fname = f"fig{num}_{name}"
    d = FIG_README / group
    d.mkdir(parents=True, exist_ok=True)
    fig.savefig(d / f"{fname}.png", dpi=150, bbox_inches="tight", pad_inches=0.12)
    # без даты создания в метаданных: повторное построение даёт те же файлы (рисунки хранятся в Git)
    meta = {"svg": {"Date": None}, "pdf": {"CreationDate": None}, "png": None}
    for ext, sub, dpi in (("svg", "svg", None), ("pdf", "pdf", None), ("png", "png300", 300)):
        p = FIG_PUB / sub / group
        p.mkdir(parents=True, exist_ok=True)
        fig.savefig(p / f"{fname}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.12, metadata=meta[ext])
    plt.close(fig)
    rel = f"docs/assets/figures/{group}/{fname}.png"
    REG.add(num=num, title=title, group=group, purpose=purpose, image=rel, svg=f"benchmarks/figures/svg/{group}/{fname}.svg",
            data=data, script=script, n_obs=n_obs, n_rep=n_rep, dtype=dtype, result=result, limits=limits)
    return rel


def med_ci(values, n: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Медиана и 95 % бутстреп-интервал (единица — «испытуемый»)."""
    a = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    if len(a) == 0:
        return (np.nan, np.nan, np.nan)
    if len(a) == 1:
        return (float(a[0]), np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = np.median(a[rng.integers(0, len(a), (n, len(a)))], axis=1)
    return float(np.median(a)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def errbar(ax, x, values_list, color, label=None, width=0.7, offset=0.0):
    """Столбцы медиан по «испытуемым» с 95 % ДИ."""
    m, lo, hi = zip(*[med_ci(v) for v in values_list])
    m, lo, hi = np.array(m), np.array(lo), np.array(hi)
    xs = np.asarray(x, float) + offset
    ax.bar(xs, m, width, color=color, label=label, alpha=0.9, edgecolor="white", linewidth=0.5)
    ax.errorbar(xs, m, yerr=[m - lo, hi - m], fmt="none", ecolor="#202020", elinewidth=0.9, capsize=2.5)
    return m
