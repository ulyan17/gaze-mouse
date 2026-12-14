"""Графики исследовательского модуля (строятся только по фактически записанным данным).

Источники: ``frames.csv`` и ``events.csv`` сеанса, JSON-результаты протоколов
и JSON-результаты вычислительных экспериментов/замеров (``benchmarks``).
Если данных для графика нет, он не строится (функция возвращает ``None``).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

RADII = (25, 50, 60, 75, 100, 150)


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    return plt


def load_csv(path: Path) -> dict[str, np.ndarray]:
    if not Path(path).exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[k]) if r[k] != "" else np.nan)
            except (ValueError, TypeError):
                vals.append(r[k])
        out[k] = np.array(vals, dtype=object if any(isinstance(v, str) for v in vals) else float)
    return out


def _json_files(d: Path, protocol: str) -> list[dict]:
    out = []
    for f in sorted(Path(d).glob("*.json")):
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(r, dict) and r.get("protocol") == protocol:
            out.append(r)
    return out


def _save(fig, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return out


def _note(ax, source: str) -> None:
    if source == "synthetic":
        ax.text(0.99, 0.01, "синтетические данные — проверка программы", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=8, color="#A33")


# 1
def trajectory(F: dict, out: Path, screen=(1920, 1080), source="") -> Path | None:
    if "filt_x" not in F or np.all(np.isnan(F["filt_x"].astype(float))):
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(F["raw_x"].astype(float), F["raw_y"].astype(float), ".", ms=1.5, alpha=0.3, label="прогноз модели")
    ax.plot(F["filt_x"].astype(float), F["filt_y"].astype(float), "-", lw=0.8, label="после фильтрации")
    if "target_x" in F:
        ax.plot(F["target_x"].astype(float), F["target_y"].astype(float), "k+", ms=10, label="цели")
    ax.set_xlim(0, screen[0])
    ax.set_ylim(screen[1], 0)
    ax.set_aspect("equal")
    ax.set_xlabel("x, px")
    ax.set_ylabel("y, px")
    ax.set_title("Траектория взгляда на экране")
    ax.legend(loc="upper right", fontsize=8)
    _note(ax, source)
    return _save(fig, out)


def _acc_items(acc: dict, key="gaze_raw"):
    s = acc.get(key) or {}
    return [i for i in s.get("items", []) if i.get("error") is not None]


# 2
def error_map(acc: dict, out: Path) -> Path | None:
    items = _acc_items(acc)
    if not items:
        return None
    plt = _plt()
    sw, sh = acc["definition"]["screen"]
    R = acc["definition"]["main_radius"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    t = np.array([i["target"] for i in items])
    e = np.array([i["estimate"] for i in items])
    err = np.array([i["error"] for i in items])
    for (tx, ty), (ex, ey), er in zip(t, e, err):
        ax.plot([tx, ex], [ty, ey], "-", color="0.4", lw=0.8)
        ax.add_patch(plt.Circle((tx, ty), R, fill=False, color="#1B6B30" if er <= R else "#B3261E", lw=1))
    sc = ax.scatter(e[:, 0], e[:, 1], c=err, cmap="viridis", s=18, zorder=3)
    ax.plot(t[:, 0], t[:, 1], "k+", ms=8)
    fig.colorbar(sc, ax=ax, label="ошибка, px")
    ax.set_xlim(0, sw)
    ax.set_ylim(sh, 0)
    ax.set_aspect("equal")
    ax.set_title(f"Карта пространственной ошибки (круги — R = {R:.0f} px)")
    _note(ax, acc.get("source", ""))
    return _save(fig, out)


# 3
def error_distribution(acc: dict, out: Path) -> Path | None:
    items = _acc_items(acc)
    if not items:
        return None
    plt = _plt()
    err = np.sort([i["error"] for i in items])
    fails = (acc.get("gaze_raw") or {}).get("failures", 0)
    n = len(err) + fails
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.hist(err, bins=min(20, max(5, len(err) // 3)), color="#1F5FD1", alpha=0.8)
    a1.set_xlabel("ошибка, px")
    a1.set_ylabel("попыток")
    a1.set_title("Распределение ошибки позиционирования")
    a2.step(err, np.arange(1, len(err) + 1) / n, where="post")
    for r in RADII:
        a2.axvline(r, color="0.6", lw=0.7, ls="--")
        a2.text(r, 0.02, str(r), fontsize=7, rotation=90)
    a2.set_xlabel("радиус R, px")
    a2.set_ylabel("HitRate(R) (неудачи — промахи)")
    a2.set_ylim(0, 1)
    a2.set_title("Доля попаданий в зависимости от радиуса")
    _note(a2, acc.get("source", ""))
    return _save(fig, out)


# 4
def raw_vs_filtered(F: dict, out: Path, source="") -> Path | None:
    if "raw_x" not in F or np.all(np.isnan(F["raw_x"].astype(float))):
        return None
    plt = _plt()
    t = F["t"].astype(float)
    fig, ax = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    for a, c in zip(ax, ("x", "y")):
        a.plot(t, F[f"raw_{c}"].astype(float), lw=0.6, alpha=0.6, label="прогноз модели")
        a.plot(t, F[f"filt_{c}"].astype(float), lw=1.2, label="после фильтрации")
        if f"target_{c}" in F:
            a.plot(t, F[f"target_{c}"].astype(float), "k--", lw=0.8, label="цель")
        a.set_ylabel(f"{c}, px")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[1].set_xlabel("время, с")
    ax[0].set_title("Исходный и отфильтрованный сигнал")
    _note(ax[1], source)
    return _save(fig, out)


# 5
def ear_over_time(F: dict, E: dict, out: Path, source="") -> Path | None:
    if "ear_r" not in F or np.all(np.isnan(F["ear_r"].astype(float))):
        return None
    plt = _plt()
    t = F["t"].astype(float)
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(t, F["ear_r"].astype(float), lw=0.8, label="EAR правого глаза")
    ax.plot(t, F["ear_l"].astype(float), lw=0.8, label="EAR левого глаза")
    if E and "kind" in E:
        for tt, k, a in zip(E["t"].astype(float), E["kind"], E.get("action", [""] * len(E["t"]))):
            if k == "gesture" and a:
                ax.axvline(tt, color="#B3261E", lw=0.8, alpha=0.7)
    ax.set_xlabel("время, с")
    ax.set_ylabel("EAR")
    ax.set_title("Изменение EAR во времени (вертикальные линии — распознанные действия)")
    ax.legend(fontsize=8)
    _note(ax, source)
    return _save(fig, out)


# 6
def blink_durations(E: dict, blink_runs: list[dict], out: Path) -> Path | None:
    d_act = []
    if E and "duration_ms" in E:
        d_act = [float(x) for x, k in zip(E["duration_ms"], E["kind"]) if k == "gesture" and x == x]
    d_ep = []
    for r in blink_runs:
        d_ep += [float(e["duration_ms"]) for e in r.get("episodes", []) if e.get("duration_ms")]
    if not d_act and not d_ep:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    if d_ep:
        ax.hist(d_ep, bins=30, alpha=0.6, label="все эпизоды закрытия глаз")
    if d_act:
        ax.hist(d_act, bins=30, alpha=0.6, label="жесты, вызвавшие действие")
    ax.set_xlabel("длительность, мс")
    ax.set_ylabel("число")
    ax.set_title("Распределение длительности морганий")
    ax.legend(fontsize=8)
    return _save(fig, out)


# 7
def error_vs_head(F: dict, out: Path, source="") -> Path | None:
    if "error_px" not in F:
        return None
    err = F["error_px"].astype(float)
    ok = ~np.isnan(err)
    if ok.sum() < 20:
        return None
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for a, k, name in zip(ax, ("yaw", "pitch"), ("поворот (yaw), °", "наклон (pitch), °")):
        a.plot(F[k].astype(float)[ok], err[ok], ".", ms=2, alpha=0.4)
        a.set_xlabel(name)
    ax[0].set_ylabel("ошибка прогноза, px")
    fig.suptitle("Зависимость ошибки от положения головы")
    _note(ax[1], source)
    return _save(fig, out)


# 8
def filter_comparison(exp: dict, out: Path) -> Path | None:
    rows = exp.get("filters")
    if not rows:
        return None
    plt = _plt()
    names = [r["filter"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    ax[0].bar(names, [r["jitter_px"] for r in rows])
    ax[0].set_title("Остаточное дрожание, px (СКО)")
    ax[1].bar(names, [r["lag90_ms"] for r in rows], color="#E07B00")
    ax[1].set_title("Время до 90 % скачка, мс")
    ax[2].bar(names, [r["accuracy_px"] for r in rows], color="#1B6B30")
    ax[2].set_title("Медианная ошибка, px")
    for a in ax:
        a.tick_params(axis="x", rotation=30)
    fig.suptitle("Сравнение алгоритмов фильтрации" + (" (синтетические данные)" if exp.get("synthetic") else ""))
    return _save(fig, out)


# 9
def accuracy_vs_points(exp: dict, out: Path) -> Path | None:
    rows = exp.get("models")
    if not rows:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4))
    for model in sorted({r["model"] for r in rows}):
        pts = sorted({r["points"] for r in rows if r["model"] == model})
        med = [np.median([r["median_px"] for r in rows if r["model"] == model and r["points"] == p]) for p in pts]
        ax.plot(pts, med, "o-", label=model)
    ax.set_xlabel("число калибровочных точек")
    ax.set_ylabel("медианная ошибка проверки, px")
    ax.set_xticks([5, 9, 16])
    ax.set_title("Точность в зависимости от числа калибровочных точек" + (" (синтетические данные)" if exp.get("synthetic") else ""))
    ax.legend(fontsize=8)
    return _save(fig, out)


# 10
def latency_vs_resolution(bench: dict, out: Path) -> Path | None:
    rows = bench.get("resolutions")
    if not rows:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels = [r["resolution"] for r in rows]
    ax.bar(labels, [r["median_ms"] for r in rows], yerr=[[0] * len(rows), [r["p95_ms"] - r["median_ms"] for r in rows]],
           capsize=4)
    ax.set_ylabel("время обработки кадра, мс (медиана, P95)")
    ax.set_title("Зависимость задержки обработки от разрешения камеры\n" + bench.get("detector", ""))
    return _save(fig, out)


# 11
def center_vs_periphery(acc: dict, out: Path) -> Path | None:
    s = (acc.get("gaze_raw") or {}).get("by_zone")
    if not s:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6, 3.8))
    zones = [z for z in ("центр", "периферия") if z in s]
    ax.bar(zones, [s[z]["median"] for z in zones], yerr=[s[z]["sd"] or 0 for z in zones], capsize=4)
    for i, z in enumerate(zones):
        ax.text(i, s[z]["median"], f"n={s[z]['n']}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("медианная ошибка, px")
    ax.set_title("Точность в центральной и периферийной частях экрана")
    _note(ax, acc.get("source", ""))
    return _save(fig, out)


# 12
def false_clicks_vs_settings(exp: dict, out: Path) -> Path | None:
    rows = exp.get("blink_thresholds")
    if not rows:
        return None
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4))
    for mode in sorted({r["mode"] for r in rows}):
        rr = sorted([r for r in rows if r["mode"] == mode], key=lambda r: r["natural_max_ms"])
        ax.plot([r["natural_max_ms"] for r in rr], [r["false_per_10min"] for r in rr], "o-", label=f"{mode}: ложные/10 мин")
        ax.plot([r["natural_max_ms"] for r in rr], [r["recall"] * 10 for r in rr], "s--", alpha=0.6,
                label=f"{mode}: распознавание ×10")
    ax.set_xlabel("граница естественного моргания, мс")
    ax.set_title("Ложные клики в зависимости от настроек распознавания" + (" (синтетические данные)" if exp.get("synthetic") else ""))
    ax.legend(fontsize=8)
    return _save(fig, out)


def build_all(session_dir: Path | str, experiments: Path | str | None = None) -> list[Path]:
    d = Path(session_dir)
    pdir = d / "plots"
    F = load_csv(d / "frames.csv")
    E = load_csv(d / "events.csv")
    meta = {}
    if (d / "meta.json").exists():
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except ValueError:
            pass
    src = meta.get("source", "")
    mon = meta.get("monitor", {})
    screen = (mon.get("width", 1920), mon.get("height", 1080))
    made = []
    if F:
        made += [trajectory(F, pdir / "01_trajectory.png", screen, src), raw_vs_filtered(F, pdir / "04_raw_vs_filtered.png", src),
                 ear_over_time(F, E, pdir / "05_ear.png", src), error_vs_head(F, pdir / "07_error_vs_head.png", src)]
    accs = _json_files(d, "accuracy")
    for k, acc in enumerate(accs):
        if acc.get("definition", {}).get("mode") == "pointing":
            made += [error_map(acc, pdir / f"02_error_map_{k}.png"), error_distribution(acc, pdir / f"03_error_dist_{k}.png"),
                     center_vs_periphery(acc, pdir / f"11_center_periphery_{k}.png")]
    made.append(blink_durations(E, _json_files(d, "blink"), pdir / "06_blink_durations.png"))
    for src_dir in [d] + ([Path(experiments)] if experiments else []):
        for f in sorted(Path(src_dir).glob("*.json")):
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(r, dict):
                continue
            made += [filter_comparison(r, pdir / "08_filters.png"), accuracy_vs_points(r, pdir / "09_points.png"),
                     latency_vs_resolution(r, pdir / "10_latency_resolution.png"),
                     false_clicks_vs_settings(r, pdir / "12_false_clicks.png")]
    return [m for m in made if m is not None]


def head_comparison(exp: dict, out: Path) -> Path | None:
    """Дополнительно: ошибка вариантов признаков A/B/C в разных положениях головы."""
    rows = exp.get("head")
    if not rows:
        return None
    plt = _plt()
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    fig, ax = plt.subplots(figsize=(12, 4.6))
    w = 0.8 / len(variants)
    for i, v in enumerate(variants):
        med = [np.median([r["median_px"] for r in rows if r["condition"] == c and r["variant"] == v and r["median_px"] is not None] or [np.nan]) for c in conds]
        ax.bar(np.arange(len(conds)) + i * w, med, w, label=v)
    ax.set_xticks(np.arange(len(conds)) + w * (len(variants) - 1) / 2)
    ax.set_xticklabels(conds, rotation=25, ha="right")
    ax.set_ylabel("медианная ошибка, px")
    ax.set_yscale("log")
    ax.set_title("Компенсация движения головы: варианты A/B/C" + (" (синтетические данные)" if exp.get("synthetic") else ""))
    ax.legend(fontsize=8)
    return _save(fig, out)
