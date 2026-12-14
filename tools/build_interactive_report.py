"""Интерактивный отчёт по вычислительным экспериментам (Plotly, один HTML-файл).

    python tools/build_interactive_report.py                 # docs/interactive_report.html (Plotly с CDN)
    python tools/build_interactive_report.py --embed --out X  # автономный файл со встроенной библиотекой

Источник данных — таблицы benchmarks/results/studies/*/ (их порождает tools/reproduce_experiments.py).
Все данные синтетические: геометрический симулятор пользователя, а не измерения на людях.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "benchmarks" / "results" / "studies"
NOTE = "Вычислительный эксперимент. Синтетические данные."
PALETTE = ["#1B2A49", "#2166AC", "#1B9E9A", "#E08214", "#8C1C3A", "#4D4D4D", "#67A9CF", "#B2182B"]
MODEL_RU = {"linear": "линейная", "ridge": "гребневая", "poly2": "полином 2-й ст.", "rbf": "RBF", "auto": "автовыбор"}
VARIANT_RU = {"A": "A: радужка в кадре", "B": "B: радужка в системе глаза", "C0": "C без этапа головы",
              "C": "C + этап головы"}


def rows(study: str, name: str) -> list[dict]:
    p = RES / study / f"{name}.csv"
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def med(vals) -> float:
    a = np.array([fnum(v) for v in vals], float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else float("nan")


def layout(fig, title: str, xt: str = "", yt: str = "", h: int = 460):
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(size=16)), template="plotly_white", height=h,
                      margin=dict(l=60, r=20, t=60, b=80), font=dict(family="Arial, sans-serif", size=13),
                      legend=dict(orientation="h", y=-0.22), colorway=PALETTE,
                      annotations=[dict(text=NOTE, xref="paper", yref="paper", x=1, y=-0.30, showarrow=False,
                                        font=dict(size=11, color="#8C1C3A"), xanchor="right")])
    fig.update_xaxes(title_text=xt, showline=True, linecolor="#999", gridcolor="#eee")
    fig.update_yaxes(title_text=yt, showline=True, linecolor="#999", gridcolor="#eee")
    return fig


def sec_accuracy(go):
    out = []
    t = rows("core", "targets")
    if not t:
        return out
    t9 = [r for r in t if r["npts"] == "9" and np.isfinite(fnum(r["err"]))]
    fig = go.Figure(go.Scatter(
        x=[fnum(r["px"]) for r in t9], y=[fnum(r["py"]) for r in t9], mode="markers",
        marker=dict(size=4, color=[min(fnum(r["err"]), 200) for r in t9], colorscale="Viridis", showscale=True,
                    colorbar=dict(title="ошибка, px")),
        text=[f"испытуемый {r['seed']}<br>цель ({float(r['tx']):.0f}, {float(r['ty']):.0f})<br>ошибка {float(r['err']):.1f} px"
              for r in t9], hoverinfo="text", name="оценка"))
    tg = sorted({(fnum(r["tx"]), fnum(r["ty"])) for r in t9})
    fig.add_trace(go.Scatter(x=[a for a, _ in tg], y=[b for _, b in tg], mode="markers", name="цели",
                             marker=dict(symbol="x", size=9, color="#8C1C3A")))
    fig.update_yaxes(autorange="reversed", scaleanchor="x")
    out.append(("Оценки положения взгляда для 36 контрольных целей (калибровка 9 точек, 30 испытуемых)",
                layout(fig, "Оценки взгляда и контрольные цели", "x, px", "y, px", 560)))
    fig = go.Figure()
    for i, n in enumerate(("5", "9", "16")):
        e = np.sort([fnum(r["err"]) for r in t if r["npts"] == n and np.isfinite(fnum(r["err"]))])
        if len(e):
            fig.add_trace(go.Scatter(x=e, y=np.arange(1, len(e) + 1) / len(e), mode="lines", name=f"{n} точек",
                                     line=dict(width=2.5, color=PALETTE[i + 1])))
    fig.add_vline(x=60, line_dash="dot", line_color="#4D4D4D", annotation_text="R = 60 px")
    out.append(("Эмпирическая функция распределения ошибки (неудачные фиксации исключены)",
                layout(fig, "Распределение ошибки по числу точек калибровки", "ошибка, px", "доля целей")))
    return out


def sec_calibration(go):
    out = []
    fam = rows("core", "families")
    if not fam:
        return out
    fig = go.Figure()
    sel = [r for r in fam if r["npts"] == "9" and r["model"] in MODEL_RU]
    for j, (col, lab) in enumerate((("err_median", "голова в исходном положении"), ("moved_median", "голова смещена"))):
        fig.add_trace(go.Box(x=[MODEL_RU[r["model"]] for r in sel], y=[fnum(r[col]) for r in sel], name=lab,
                             boxpoints="all", jitter=0.4, pointpos=0, marker=dict(size=4, color=PALETTE[1 + 2 * j]),
                             line=dict(color=PALETTE[1 + 2 * j]),
                             text=[f"испытуемый {r['seed']}" for r in sel]))
    fig.update_layout(boxmode="group")
    fig.update_xaxes(categoryorder="array", categoryarray=list(MODEL_RU.values()))
    out.append(("Медианная ошибка по испытуемым для семейств моделей (9 точек). Каждая точка — испытуемый",
                layout(fig, "Семейства регрессионных моделей", "", "медианная ошибка, px")))
    feat = rows("core", "features")
    if feat:
        fig = go.Figure()
        names = list(dict.fromkeys(r["variant"] for r in feat))
        for j, (col, lab) in enumerate((("neutral_median", "голова в исходном положении"),
                                        ("moved_median", "голова смещена"))):
            fig.add_trace(go.Bar(x=[VARIANT_RU.get(n, n) for n in names],
                                 y=[med(r[col] for r in feat if r["variant"] == n) for n in names], name=lab,
                                 marker_color=PALETTE[1 + 2 * j]))
        fig.update_yaxes(type="log")
        out.append(("Наборы признаков: медиана по испытуемым (логарифмическая шкала)",
                    layout(fig, "Наборы признаков", "", "медианная ошибка, px")))
    return out


def sec_head(go):
    out = []
    h = rows("head", "conditions")
    if not h:
        return out
    fig = go.Figure()
    kinds = [("yaw", "yaw", "поворот (yaw), °"), ("pitch", "pitch", "наклон (pitch), °"), ("roll", "roll", "крен (roll), °"),
             ("distance", "z", "расстояние до камеры, мм")]
    buttons = []
    n_var = len(VARIANT_RU)
    for ki, (kind, col, label) in enumerate(kinds):
        sub = [r for r in h if r["kind"] == kind]
        for vi, (v, vname) in enumerate(VARIANT_RU.items()):
            by = defaultdict(list)
            for r in sub:
                if r["variant"] == v:
                    by[round(fnum(r[col]), 1)].append(r["err_median"])
            xs = sorted(by)
            fig.add_trace(go.Scatter(x=xs, y=[med(by[x]) for x in xs], mode="lines+markers", name=vname,
                                     visible=(ki == 0), line=dict(color=PALETTE[vi + 1], width=2.5)))
        vis = [False] * (len(kinds) * n_var)
        vis[ki * n_var:(ki + 1) * n_var] = [True] * n_var
        buttons.append(dict(label=label.split(",")[0], method="update",
                            args=[{"visible": vis}, {"xaxis": {"title": {"text": label}}}]))
    fig.update_layout(updatemenus=[dict(buttons=buttons, x=0.0, y=1.13, xanchor="left", direction="right",
                                        type="buttons")])
    fig.update_yaxes(type="log")
    out.append(("Медианная по 30 испытуемым ошибка при изменении позы головы относительно калибровки. "
                "Переключатель выбирает изменяемую величину",
                layout(fig, "Поза головы и способ компенсации", "поворот (yaw), °", "медианная ошибка, px", 520)))
    return out


def sec_filters(go):
    out = []
    m = [r for r in rows("filters", "metrics") if r["role"] == "eval"]
    if not m:
        return out
    by = defaultdict(list)
    for r in m:
        by[(r["group"], r["name"])].append(r)
    fig = go.Figure()
    groups = sorted({g for g, _ in by})
    for gi, g in enumerate(groups):
        keys = [k for k in by if k[0] == g]
        fig.add_trace(go.Scatter(
            x=[med(r["jitter_px"] for r in by[k]) for k in keys], y=[med(r["lag90_ms"] for r in by[k]) for k in keys],
            mode="markers", name=g, marker=dict(size=10, color=PALETTE[gi % len(PALETTE)],
                                                line=dict(width=1, color="white")),
            text=[f"{k[1]}<br>ошибка {med(r['err_median'] for r in by[k]):.1f} px<br>"
                  f"время в цели R60 {med(r['time_in_R60'] for r in by[k]):.2f}" for k in keys], hoverinfo="text+x+y"))
    out.append(("Компромисс «дрожание — запаздывание» для всех исследованных настроек фильтров "
                "(медиана по испытуемым; наведите курсор для параметров)",
                layout(fig, "Фильтры: дрожание и запаздывание", "дрожание (СКО в фиксации), px",
                       "lag90 после скачка цели, мс", 560)))
    ex = rows("filters", "example")
    if ex:
        fig = go.Figure()
        for i, name in enumerate(("target", "true_gaze", "raw", "one_euro+stab")):
            sel = [r for r in ex if r["name"] == name]
            if sel:
                fig.add_trace(go.Scatter(x=[fnum(r["t"]) for r in sel], y=[fnum(r["x"]) for r in sel], name=name,
                                         mode="lines", line=dict(width=1.2 if name == "raw" else 2.2,
                                                                 color=PALETTE[[5, 2, 6, 3][i]],
                                                                 shape="hv" if name == "target" else "linear")))
        out.append(("Фрагмент временного ряда координаты x: цель, истинный взгляд симулятора, сырая оценка и "
                     "выход фильтра программы (испытуемый 100)",
                     layout(fig, "Пример потока координат", "время, с", "x, px")))
    return out


def sec_blink(go):
    out = []
    s = rows("blink", "schemes")
    if not s:
        return out
    keys = list(dict.fromkeys((r["scheme"], r["levels"]) for r in s))
    fig = go.Figure()
    for j, (col, label) in enumerate((("precision", "точность"), ("recall", "полнота"), ("f1", "F1"))):
        fig.add_trace(go.Bar(x=[f"{a} / {b}" for a, b in keys],
                             y=[med(r.get(col) for r in s if (r["scheme"], r["levels"]) == k) for k in keys],
                             name=label, marker_color=PALETTE[1 + j]))
    out.append(("Распознавание жестов по схемам и способам задания порогов (медиана по испытуемым)",
                layout(fig, "Схемы жестов", "схема / пороги", "значение")))
    sw = [r for r in rows("blink", "sweep") if r["param"] == "natural_max_ms"]
    if sw:
        vals = sorted({fnum(r["value"]) for r in sw})
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=vals, y=[med(r["recall"] for r in sw if fnum(r["value"]) == v) for v in vals],
                                 name="полнота", mode="lines+markers", line=dict(color=PALETTE[2], width=2.5)))
        fig.add_trace(go.Scatter(x=vals, y=[np.mean([fnum(r["fp_per_min_natural"]) for r in sw if fnum(r["value"]) == v])
                                            for v in vals], name="ложные срабатывания в минуту (среднее)",
                                 mode="lines+markers", yaxis="y2", line=dict(color=PALETTE[4], width=2.5)))
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="в минуту"))
        out.append(("Чувствительность к границе «естественного» моргания",
                    layout(fig, "Граница естественного моргания", "natural_max, мс", "полнота")))
    return out


def sec_robustness(go):
    out = []
    n = rows("robustness", "noise")
    if not n:
        return out
    col = "noise_mult" if "noise_mult" in n[0] else list(n[0].keys())[1]
    vals = sorted({fnum(r[col]) for r in n})
    fig = go.Figure()
    for i, c in enumerate([k for k in ("err_median", "jitter_px", "raw_jitter_px") if k in n[0]]):
        fig.add_trace(go.Scatter(x=vals, y=[med(r[c] for r in n if fnum(r[col]) == v) for v in vals], name=c,
                                 mode="lines+markers", line=dict(width=2.5, color=PALETTE[i + 1])))
    out.append(("Ошибка и дрожание при росте шума ориентиров (медиана по испытуемым)",
                layout(fig, "Устойчивость к шуму", "множитель шума", "px")))
    return out


def sec_ablation(go):
    out = []
    a = rows("ablation", "configs")
    if not a:
        return out
    names = list(dict.fromkeys(r["config"] for r in a))
    fig = go.Figure()
    for j, (c, lab) in enumerate((("err_median", "ошибка, px"), ("jitter_px", "дрожание, px"))):
        fig.add_trace(go.Bar(x=names, y=[med(r[c] for r in a if r["config"] == nm) for nm in names], name=lab,
                             marker_color=PALETTE[1 + 2 * j]))
    out.append(("Абляция: последовательное добавление компонентов и исключение по одному",
                layout(fig, "Вклад компонентов", "конфигурация", "медиана по испытуемым, px")))
    return out


def sec_performance(go):
    out = []
    pf = rows("performance", "per_frame_after")
    if not pf:
        return out
    stages = [k for k in pf[0].keys() if k != "i"]
    fig = go.Figure()
    for i, s in enumerate(stages):
        fig.add_trace(go.Box(y=[fnum(r[s]) for r in pf], name=s, marker_color=PALETTE[i % len(PALETTE)],
                             boxpoints=False))
    out.append(("Время этапов обработки кадра 1280×720 на 2-ядерном Intel Xeon 2.1 ГГц "
                "(синтетические кадры через MediaPipe)",
                layout(fig, "Производительность по этапам", "", "мс")))
    return out


def build(embed: bool) -> str:
    import plotly
    import plotly.graph_objects as go
    import plotly.io as pio

    sections = [("Точность", sec_accuracy), ("Калибровка", sec_calibration), ("Поза головы", sec_head),
                ("Фильтрация", sec_filters), ("Моргание", sec_blink), ("Устойчивость", sec_robustness),
                ("Абляция", sec_ablation), ("Производительность", sec_performance)]
    body, toc, first = [], [], True
    for i, (title, fn) in enumerate(sections, 1):
        items = fn(go)
        if not items:
            continue
        toc.append(f'<li><a href="#s{i}">{html.escape(title)}</a></li>')
        body.append(f'<section id="s{i}"><h2>{i}. {html.escape(title)}</h2>')
        for cap, fig in items:
            inc = (True if embed else "cdn") if first else False
            first = False
            body.append(pio.to_html(fig, include_plotlyjs=inc, full_html=False, config={"displaylogo": False,
                        "toImageButtonOptions": {"format": "svg"}}))
            body.append(f'<p class="cap">{html.escape(cap)}. <em>{NOTE}</em></p>')
        body.append("</section>")
    meta = {}
    mp = RES / "core" / "meta.json"
    if mp.exists():
        meta = json.loads(mp.read_text(encoding="utf-8")).get("environment", {})
    env = ", ".join(f"{k}: {v}" for k, v in meta.items() if k in ("python", "numpy", "commit", "cpu", "cores"))
    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>Gaze Mouse 2.0 — интерактивный отчёт по вычислительным экспериментам</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body{{font-family:Arial,sans-serif;max-width:1180px;margin:0 auto;padding:24px;color:#1B2A49;line-height:1.5}}
h1{{font-size:26px;margin-bottom:4px}} h2{{border-bottom:2px solid #2166AC;padding-bottom:4px;margin-top:40px}}
.warn{{background:#FBEFF2;border-left:5px solid #8C1C3A;padding:12px 16px;margin:16px 0}}
.cap{{color:#4D4D4D;font-size:14px;margin:4px 0 28px}} nav ul{{columns:2}} code{{background:#f2f2f2;padding:1px 4px}}
</style></head><body>
<h1>Gaze Mouse 2.0 — интерактивный отчёт по вычислительным экспериментам</h1>
<p>Автор проекта: Белкин Ульян Вячеславович. Инициатор: Лаборатория когнитивных исследований Инженерной школы ГУАП.</p>
<div class="warn"><b>Все данные отчёта синтетические.</b> Они получены на геометрическом симуляторе пользователя
(виртуальные «испытуемые» с разными параметрами глаз, шума и позы) и сравнивают алгоритмы между собой.
Это не измерения на людях и не оценка точности реальной системы с веб-камерой; испытания с участием людей не проводились.</div>
<p>Таблицы: <code>benchmarks/results/studies</code>. Воспроизведение: <code>python tools/reproduce_experiments.py --full</code>,
затем <code>python tools/build_interactive_report.py</code>. Среда расчёта: {html.escape(env)}.</p>
<nav><ul>{''.join(toc)}</ul></nav>
{''.join(body)}
<p class="cap">Plotly {plotly.__version__}. Отчёт сформирован tools/build_interactive_report.py.</p>
</body></html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true", help="встроить библиотеку Plotly (работает без интернета)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "interactive_report.html"))
    a = ap.parse_args()
    try:
        page = build(a.embed)
    except ImportError:
        print("Нужен plotly: pip install -r requirements-dev.txt")
        return 1
    Path(a.out).write_text(page, encoding="utf-8")
    print(f"{a.out}: {Path(a.out).stat().st_size / 1024:.0f} КБ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
