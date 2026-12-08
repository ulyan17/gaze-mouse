"""Построение графиков и отчёта по записанной сессии.

Запуск:  ``python -m gazemouse plots sessions/20261208_120000``
Результат: ``<сессия>/plots/*.png`` и ``<сессия>/report.md``.
Все графики строятся только по реально записанным данным сессии.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

# палитра (validated categorical, светлая тема)
C_FILT = "#257de0"   # после фильтра
C_RAW = "#f47230"    # сырой сигнал
C_3 = "#00b894"
C_4 = "#f2a600"
C_5 = "#ee7fac"
TXT = "#191919"
TXT2 = "#666666"
GRID = "#e6e6e6"
GOOD, BAD = "#008a17", "#ec4647"

EVENT_COLORS = {"left_click": C_FILT, "right_click": C_RAW, "double_click": C_3,
                "toggle_pause": C_4, "natural_blink": "#bbbbbb", "rejected": C_5}
EVENT_RU = {"left_click": "левый клик", "right_click": "правый клик", "double_click": "двойной клик",
            "toggle_pause": "пауза", "natural_blink": "естеств. моргание", "rejected": "отклонено",
            "dwell_click": "клик задержкой"}


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10, "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT, "axes.titlecolor": TXT, "axes.titleweight": "bold",
        "axes.titlesize": 12, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": TXT2, "ytick.color": TXT2,
        "legend.frameon": False, "lines.linewidth": 2,
    })
    return plt


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def load_frames(sdir: Path) -> dict[str, np.ndarray]:
    path = sdir / "frames.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    out = {}
    for k in rows[0].keys():
        if k == "stage":
            out[k] = np.array([r[k] for r in rows])
        else:
            out[k] = np.array([_f(r[k]) for r in rows])
    return out


def load_events(sdir: Path) -> list[dict]:
    path = sdir / "events.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _json(sdir: Path, name: str):
    p = sdir / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ----------------------------------------------------------------------
def plot_trajectory(plt, F, acc, out: Path):
    m = F["stage"] == "accuracy"
    if m.sum() < 30:
        m = np.isfinite(F["raw_x"])
    t = F["t"][m]
    if len(t) < 30:
        return None
    t = t - t[0]
    sel = t <= min(t[-1], 20.0)  # первые 20 с теста
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    for ax, k, lab in ((axes[0], "x", "X, px"), (axes[1], "y", "Y, px")):
        ax.plot(t[sel], F[f"raw_{k}"][m][sel], color=C_RAW, lw=1.2, label="сырая оценка")
        ax.plot(t[sel], F[f"filt_{k}"][m][sel], color=C_FILT, lw=2, label="после фильтра One Euro + мёртвая зона")
        if np.isfinite(F[f"target_{k}"][m]).any():
            ax.step(t[sel], F[f"target_{k}"][m][sel], where="post", color=TXT2, lw=1.2, ls="--", label="цель")
        ax.set_ylabel(lab)
        ax.invert_yaxis() if k == "y" else None
    axes[0].set_title("Траектория взгляда во время теста точности", pad=28)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9)
    axes[1].set_xlabel("время, с")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_jitter(plt, acc, out: Path):
    if not acc:
        return None
    items = [it for it in acc["items"] if it.get("jitter_filtered_px") is not None and it.get("jitter_raw_px") is not None]
    if not items:
        return None
    raw = np.array([it["jitter_raw_px"] for it in items])
    flt = np.array([it["jitter_filtered_px"] for it in items])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(2)
    ax.bar(x, [raw.mean(), flt.mean()], width=0.55, color=[C_RAW, C_FILT], zorder=2)
    rng = np.random.default_rng(0)
    for i, arr in enumerate((raw, flt)):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(arr)), arr, s=18, color=TXT, alpha=0.55, zorder=3)
        ax.text(i, arr.mean(), f"{arr.mean():.1f} px", ha="center", va="bottom", color=TXT, fontsize=11,
                fontweight="bold", zorder=4)
    red = (1 - flt.mean() / raw.mean()) * 100 if raw.mean() > 0 else 0
    ax.set_xticks(x, ["без фильтра", "с фильтром"])
    ax.set_ylabel("СКО положения при фиксации, px")
    ax.set_title(f"Дрожание курсора: снижение на {red:.0f} %")
    ax.text(0.99, 0.98, "точки — отдельные цели теста", transform=ax.transAxes, ha="right", va="top",
            color=TXT2, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ear(plt, F, events, out: Path):
    t, er, el = F.get("t"), F.get("ear_r"), F.get("ear_l")
    if t is None or np.isfinite(er).sum() < 30:
        return None
    eps = [e for e in events if e["kind"].startswith("episode_")]
    # окно 40 с с наибольшим числом событий
    win = 40.0
    centers = [_f(e["t"]) for e in eps] or [t[0]]
    best, best_n = t[0], -1
    for c in centers:
        n = sum(1 for e in eps if c - 5 <= _f(e["t"]) <= c - 5 + win)
        if n > best_n:
            best, best_n = c - 5, n
    t0 = max(t[0], best)
    m = (t >= t0) & (t <= t0 + win)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(t[m] - t0, er[m], color=C_FILT, lw=1.4, label="EAR правого глаза")
    ax.plot(t[m] - t0, el[m], color=C_RAW, lw=1.4, label="EAR левого глаза")
    shown = set()
    for e in eps:
        te, d = _f(e["t"]), _f(e["duration_s"])
        if t0 <= te <= t0 + win:
            kind = e["kind"].replace("episode_", "")
            col = EVENT_COLORS.get(kind, "#999999")
            lab = EVENT_RU.get(kind, kind) if kind not in shown else None
            shown.add(kind)
            ax.axvspan(te - d - t0, te - t0, color=col, alpha=0.25, lw=0, label=lab)
    ax.set_xlabel("время, с")
    ax.set_ylabel("EAR")
    ax.set_title("Раскрытие глаз (EAR) и распознанные эпизоды закрытия")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_latency(plt, F, out: Path):
    lt, li = F.get("lat_total_ms"), F.get("lat_inference_ms")
    if lt is None or np.isfinite(lt).sum() < 30:
        return None
    lt, li = lt[np.isfinite(lt)], li[np.isfinite(li)]
    t = F["t"]
    dt = np.diff(t) * 1000
    dt = dt[(dt > 0) & (dt < 500)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    hi = np.percentile(lt, 99.5)
    bins = np.linspace(0, max(hi, 1), 50)
    axes[0].hist(lt, bins=bins, color=C_FILT, alpha=0.9, label="весь конвейер (кадр → курсор)", zorder=2)
    axes[0].hist(li, bins=bins, color=C_RAW, alpha=0.7, label="до конца инференса MediaPipe", zorder=3)
    for j, (v, lab) in enumerate(((np.median(lt), "медиана"), (np.percentile(lt, 95), "95-й перцентиль"))):
        axes[0].axvline(v, color=TXT, lw=1, ls="--")
        axes[0].text(v, axes[0].get_ylim()[1] * (0.95 - 0.1 * j), f" {lab} {v:.0f} мс", color=TXT, fontsize=9)
    axes[0].set_xlabel("задержка обработки, мс")
    axes[0].set_ylabel("кадров")
    axes[0].set_title("Задержка программной обработки")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9)
    if len(dt):
        fps = 1000 / np.median(dt)
        axes[1].hist(dt, bins=50, color=C_3, zorder=2)
        axes[1].set_xlabel("интервал между кадрами, мс")
        axes[1].set_title(f"Частота обработки: медиана {fps:.1f} кадр/с")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def _screen_axes(ax, sw, sh):
    ax.set_xlim(0, sw)
    ax.set_ylim(sh, 0)
    ax.set_aspect("equal")
    ax.add_patch(__import__("matplotlib").patches.Rectangle((0, 0), sw, sh, fill=False, ec="#999999", lw=1))
    ax.set_xlabel("X, px")
    ax.set_ylabel("Y, px")


def plot_calibration(plt, cal, out: Path):
    if not cal:
        return None
    from matplotlib.patches import Circle

    sw, sh = cal["screen"]
    R = cal["radius_px"]
    fig, ax = plt.subplots(figsize=(10, 10 * sh / sw + 0.8))
    _screen_axes(ax, sw, sh)
    for i, p in enumerate(cal["calibration_points"]):
        tx, ty = p["target"]
        px, py = p["pred_mean"]
        ax.plot([tx, px], [ty, py], color=TXT2, lw=1)
        ax.scatter([tx], [ty], marker="+", s=120, color=TXT, zorder=3, label="точка калибровки" if i == 0 else None)
        ax.scatter([px], [py], s=22, color=C_RAW, zorder=4, label="оценка (обучение)" if i == 0 else None)
    for i, p in enumerate(cal["validation_points"]):
        tx, ty = p["target"]
        px, py = p["pred"]
        hit = math.hypot(px - tx, py - ty) <= R
        ax.add_patch(Circle((tx, ty), R, fill=False, ec=GOOD if hit else BAD, lw=1.5))
        s = np.array(p["samples"])
        if len(s):
            ax.scatter(s[:, 0], s[:, 1], s=4, color=C_FILT, alpha=0.35, zorder=2)
        ax.scatter([tx], [ty], marker="x", s=90, color=TXT, zorder=3, label="точка проверки" if i == 0 else None)
        ax.scatter([px], [py], s=40, color=C_FILT, zorder=4, label="оценка (проверка, медиана)" if i == 0 else None)
    v = cal["validation"]
    ax.set_title(f"Калибровка ({len(cal['calibration_points'])} точек) и проверка: "
                 f"попадание {v.get('hit_rate', 0) * 100:.0f} %, ошибка {v.get('mean_error_px', float('nan')):.0f} px")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_accuracy(plt, acc, out: Path):
    if not acc:
        return None
    from matplotlib.patches import Circle

    sw, sh = acc["screen"]
    R = acc["radius_px"]
    rep = acc["report"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    _screen_axes(ax, sw, sh)
    errs = []
    for i, it in enumerate(acc["items"]):
        tx, ty = it["target"]
        if it["pred"] is None:
            ax.scatter([tx], [ty], marker="x", s=90, color=BAD)
            continue
        px, py = it["pred"]
        e = math.hypot(px - tx, py - ty)
        errs.append(e)
        ax.add_patch(Circle((tx, ty), R, fill=False, ec=GOOD if e <= R else BAD, lw=1.3))
        s = np.array(it["samples"])
        ax.scatter(s[:, 0], s[:, 1], s=3, color=C_FILT, alpha=0.3)
        ax.plot([tx, px], [ty, py], color=TXT, lw=1)
        ax.scatter([tx], [ty], marker="+", s=80, color=TXT, zorder=3)
    ax.set_title(f"Тест точности: {rep.get('hit_rate_all', 0) * 100:.0f} % целей в радиусе {R:.0f} px")
    ax2 = axes[1]
    if errs:
        e = np.sort(np.array(errs))
        ax2.plot(e, np.arange(1, len(e) + 1) / len(e) * 100, color=C_FILT, drawstyle="steps-post")
        ax2.axvline(R, color=TXT2, ls="--", lw=1)
        ax2.text(R, 5, f" порог {R:.0f} px", color=TXT2, fontsize=9)
        ax2.axhline(85, color=TXT2, ls=":", lw=1)
        ax2.text(0, 86.5, "требование 85 %", color=TXT2, fontsize=9)
        ax2.set_xlabel("ошибка, px")
        ax2.set_ylabel("доля целей, %")
        ax2.set_ylim(0, 102)
        ax2.set_xlim(0, max(R * 1.25, e.max() * 1.1))
        ax2.set_title("Кумулятивное распределение ошибки")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_game(plt, game, out: Path):
    if not game:
        return None
    hits = [t for t in game["trials"] if t["hit"] and t["distance_px"] > 0]
    if len(hits) < 4:
        return None
    ID = np.array([math.log2(t["distance_px"] / (2 * t["radius_px"]) + 1) for t in hits])
    MT = np.array([t["time_s"] for t in hits])
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.scatter(ID, MT, s=30, color=C_FILT, zorder=3)
    a, b = np.polyfit(ID, MT, 1)
    xs = np.linspace(ID.min(), ID.max(), 10)
    ax.plot(xs, a * xs + b, color=C_RAW, lw=2)
    ax.text(xs[-1], a * xs[-1] + b, f"  T = {b:.2f} + {a:.2f}·ID", color=TXT, va="center", fontsize=9)
    ax.set_xlabel("индекс сложности ID = log₂(D/W + 1), бит")
    ax.set_ylabel("время наведения, с")
    ax.set_title(f"Игра: {game['score']} целей поймано, промахов {game['misses']}")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_blink_stats(plt, events, out: Path):
    eps = [e["kind"].replace("episode_", "") for e in events if e["kind"].startswith("episode_")]
    if not eps:
        return None
    kinds = [k for k in ("natural_blink", "left_click", "right_click", "double_click", "toggle_pause", "rejected") if k in eps]
    counts = [eps.count(k) for k in kinds]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh([EVENT_RU[k] for k in kinds][::-1], counts[::-1], color=[EVENT_COLORS[k] for k in kinds][::-1], zorder=2)
    for i, c in enumerate(counts[::-1]):
        ax.text(c, i, f" {c}", va="center", color=TXT)
    ax.set_xlabel("число эпизодов закрытия глаз")
    ax.set_title("Классификация морганий: естественные моргания не вызывают кликов")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
def build_report(session_dir: str | Path) -> Path:
    sdir = Path(session_dir)
    plt = _plt()
    pdir = sdir / "plots"
    pdir.mkdir(exist_ok=True)
    F = load_frames(sdir)
    ev = load_events(sdir)
    cal, acc = _json(sdir, "calibration.json"), _json(sdir, "accuracy.json")
    game, typing, desk = _json(sdir, "game.json"), _json(sdir, "typing.json"), _json(sdir, "desktop.json")

    made = {}
    if F:
        made["trajectory"] = plot_trajectory(plt, F, acc, pdir / "trajectory.png")
        made["ear"] = plot_ear(plt, F, ev, pdir / "ear_blinks.png")
        made["latency"] = plot_latency(plt, F, pdir / "latency.png")
    made["jitter"] = plot_jitter(plt, acc, pdir / "jitter.png")
    made["calibration"] = plot_calibration(plt, cal, pdir / "calibration.png")
    made["accuracy"] = plot_accuracy(plt, acc, pdir / "accuracy.png")
    made["game"] = plot_game(plt, game, pdir / "game_fitts.png")
    made["blinks"] = plot_blink_stats(plt, ev, pdir / "blink_stats.png")

    L = [f"# Отчёт о сессии {sdir.name}", ""]
    L += ["## Сводка", "", "| Показатель | Значение |", "|---|---|"]
    if F:
        n = len(F["t"])
        face = np.nanmean(F["face"]) * 100
        lt = F["lat_total_ms"][np.isfinite(F["lat_total_ms"])]
        dt = np.diff(F["t"])
        dt = dt[(dt > 0) & (dt < 0.5)]
        L.append(f"| Кадров обработано | {n} ({(F['t'][-1] - F['t'][0]) / 60:.1f} мин) |")
        L.append(f"| Лицо найдено | {face:.1f} % кадров |")
        if len(dt):
            L.append(f"| Частота обработки (медиана) | {1 / np.median(dt):.1f} кадр/с |")
        if len(lt):
            L.append(f"| Задержка обработки: медиана / 95 % | {np.median(lt):.0f} / {np.percentile(lt, 95):.0f} мс |")
    if cal:
        v = cal["validation"]
        L.append(f"| Калибровка: точек / проверочных | {len(cal['calibration_points'])} / {v.get('n', 0)} |")
        L.append(f"| Проверка после калибровки: попадание | {v.get('hit_rate', 0) * 100:.0f} % (R = {cal['radius_px']:.0f} px) |")
        if v.get("n"):
            L.append(f"| Проверка: средняя ошибка | {v['mean_error_px']:.0f} px ≈ {v['mean_error_deg']:.1f}° |")
    if acc:
        r = acc["report"]
        L.append(f"| **Тест точности: попадание** | **{r.get('hit_rate_all', 0) * 100:.0f} %** ({r.get('n', 0)} из {r.get('n_targets', 0)} целей оценено) |")
        if r.get("n"):
            L.append(f"| Тест точности: ошибка средняя / медиана | {r['mean_error_px']:.0f} / {r['median_error_px']:.0f} px ({r['mean_error_deg']:.1f}°) |")
        if r.get("jitter_raw_px") and r.get("jitter_filtered_px"):
            L.append(f"| Дрожание без фильтра → с фильтром | {r['jitter_raw_px']:.1f} → {r['jitter_filtered_px']:.1f} px |")
    eps = [e["kind"].replace("episode_", "") for e in ev if e["kind"].startswith("episode_")]
    if eps:
        L.append(f"| Эпизодов закрытия глаз / естественных морганий | {len(eps)} / {eps.count('natural_blink')} |")
        clicks = sum(eps.count(k) for k in ("left_click", "right_click", "double_click"))
        L.append(f"| Распознано команд-кликов | {clicks} |")
    if game:
        mt = f"{game['mean_time_s']:.2f} с" if game.get("mean_time_s") else "—"
        L.append(f"| Игра: поймано / промахов / среднее время | {game['score']} / {game['misses']} / {mt} |")
    if typing:
        cpm = f"{typing['chars_per_min']:.1f}" if typing.get("chars_per_min") else "—"
        L.append(f"| Печать: символов / скорость | {typing['chars']} / {cpm} симв/мин |")
        if typing.get("phrase_time_s"):
            L.append(f"| Печать: фраза «{typing['phrase']}» набрана за | {typing['phrase_time_s']:.1f} с |")
    if desk:
        L.append(f"| Управление курсором: клики Л / П / двойные | {desk.get('left_click', 0)} / {desk.get('right_click', 0)} / {desk.get('double_click', 0)} |")
    L.append("")
    titles = {"calibration": "Калибровка и проверка", "accuracy": "Тест точности", "trajectory": "Траектория взгляда",
              "jitter": "Подавление дрожания", "ear": "Моргания (EAR)", "blinks": "Классификация морганий",
              "latency": "Задержка и частота кадров", "game": "Игра — время наведения"}
    L += ["## Графики", ""]
    for k, title in titles.items():
        if made.get(k):
            L += [f"### {title}", "", f"![{title}](plots/{made[k].name})", ""]
    vids = sorted(p.name for p in sdir.glob("video_*.mp4"))
    shots = sorted(p.name for p in (sdir / "screenshots").glob("*.png")) if (sdir / "screenshots").exists() else []
    if vids:
        L += ["## Видео", ""] + [f"- [{v}]({v})" for v in vids] + [""]
    if shots:
        L += ["## Скриншоты", ""] + [f"![{s}](screenshots/{s})" for s in shots] + [""]
    out = sdir / "report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"[report] готово: {out}")
    return out
