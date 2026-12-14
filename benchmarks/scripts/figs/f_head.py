"""Рисунки 21–28: компенсация движений головы."""
from __future__ import annotations

import numpy as np

from .data import path, rows, sel, subj_values
from .style import BURGUNDY, COLORS, REG, errbar, med_ci, plt, save

GROUP = "head_pose"
VARIANTS = ["A", "B", "C без этапа головы", "C + этап головы"]
LIM = (10, 3000)


def _sweep(ax, H, kind, key, label, variants=VARIANTS, log=True):
    for v in variants:
        rs = sel(H, kind=kind, variant=v)
        xs = sorted({r[key] for r in rs})
        stats = [med_ci(subj_values([r for r in rs if r[key] == x], "err_median")) for x in xs]
        m, lo, hi = map(np.array, zip(*stats))
        ax.plot(xs, m, "-o", ms=3.5, color=COLORS[v], label=v)
        ax.fill_between(xs, lo, hi, color=COLORS[v], alpha=0.15)
    if log:
        ax.set_yscale("log")
        ax.set_ylim(*LIM)
    ax.axhline(60, color=BURGUNDY, ls=":", lw=1)
    ax.set_xlabel(label)
    ax.set_ylabel("медианная ошибка, px (лог. шкала)")


def _val(H, kind, v, **kw):
    rs = [r for r in sel(H, kind=kind, variant=v) if all(r[k] == x for k, x in kw.items())]
    return float(np.nanmedian(subj_values(rs, "err_median")))


def head_pose() -> None:
    H = rows("head", "conditions")
    if not H:
        return
    src = [path("head", "conditions.csv")]
    nsub = len({r["seed"] for r in H})
    common = dict(data=src, n_rep=f"{nsub} «испытуемых»",
                  limits="9 оценочных целей на условие; модель обучена в исходной позе; симулятор моделирует только "
                         "геометрию ориентиров")
    for num, kind, key, lab, name in (("21", "yaw", "yaw", "поворот головы yaw, °", "yaw"),
                                      ("22", "pitch", "pitch", "наклон головы pitch, ° (+ — вниз)", "pitch"),
                                      ("23", "roll", "roll", "боковой наклон roll, °", "roll")):
        fig, ax = plt.subplots(figsize=(7.8, 4.4))
        _sweep(ax, H, kind, key, lab)
        ax.legend(fontsize=8, ncol=2)
        ax.set_title(f"Ошибка и {lab.split(',')[0]} (медиана, 95 % ДИ)")
        ext = max(abs(r[key]) for r in sel(H, kind=kind))
        a0, b0 = _val(H, kind, "C + этап головы", **{key: 0.0}), _val(H, kind, "C + этап головы", **{key: ext})
        bb = _val(H, kind, "B", **{key: ext})
        REG.num(f"head_{name}_C_max", b0)
        REG.num(f"head_{name}_B_max", bb)
        save(fig, GROUP, f"{name}_sweep", num=num, title=f"Зависимость ошибки от {lab.split(',')[0]}",
             purpose="Диапазон поз, в котором компенсация эффективна", n_obs=f"{len(sel(H, kind=kind))} строк",
             result=f"C + этап головы: {a0:.0f} px при 0° и {b0:.0f} px при {ext:.0f}°; B при {ext:.0f}°: {bb:.0f} px",
             **common)

    # 24 — тепловая карта yaw × pitch (C + этап головы и B)
    YP = sel(H, kind="yaw_pitch")
    ys, ps = sorted({r["yaw"] for r in YP}), sorted({r["pitch"] for r in YP})
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.4))
    vmax = 400
    for ax, v in zip(axs, ("C + этап головы", "B")):
        M = np.array([[_val(H, "yaw_pitch", v, yaw=y, pitch=p) for y in ys] for p in ps])
        im = ax.imshow(M, origin="lower", cmap="cividis", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(ps)):
            for j in range(len(ys)):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] < vmax * 0.55 else "black")
        ax.set_xticks(range(len(ys)))
        ax.set_xticklabels([f"{y:.0f}" for y in ys])
        ax.set_yticks(range(len(ps)))
        ax.set_yticklabels([f"{p:.0f}" for p in ps])
        ax.set_xlabel("yaw, °")
        ax.set_ylabel("pitch, °")
        ax.grid(False)
        ax.set_title(v)
        if v == "C + этап головы":
            REG.num("yp_C_within60_share", 100 * np.mean(M <= 60))
    fig.colorbar(im, ax=axs, label="медианная ошибка, px (обрезано на 400)", shrink=0.85)
    fig.suptitle("Ошибка в пространстве yaw × pitch", fontweight="bold")
    save(fig, GROUP, "yaw_pitch_heatmap", num="24", title="Тепловая карта ошибки в пространстве yaw–pitch",
         purpose="Совместное влияние поворота и наклона", n_obs=f"{len(ys)}×{len(ps)} поз × {nsub}",
         result=f"C + этап головы: ≤ 60 px в {REG.numbers.get('yp_C_within60_share')} % ячеек сетки", **common)

    # 25 — поверхность yaw × pitch (только измеренные узлы сетки, без экстраполяции)
    fig = plt.figure(figsize=(8.4, 5.6))
    ax = fig.add_subplot(projection="3d")
    Y, P = np.meshgrid(ys, ps)
    M = np.array([[_val(H, "yaw_pitch", "C + этап головы", yaw=y, pitch=p) for y in ys] for p in ps])
    ax.plot_surface(Y, P, M, cmap="cividis", alpha=0.8, linewidth=0.3, edgecolor="white")
    ax.scatter(Y.ravel(), P.ravel(), M.ravel(), c=BURGUNDY, s=12, depthshade=False, label="измеренные узлы")
    ax.set_xlabel("yaw, °")
    ax.set_ylabel("pitch, °")
    ax.set_zlabel("медианная ошибка, px")
    ax.view_init(elev=25, azim=-55)
    ax.set_title("C + этап головы: поверхность ошибки (узлы сетки 7×7)")
    ax.legend(loc="upper left")
    save(fig, GROUP, "yaw_pitch_surface", num="25", title="Трёхмерная поверхность ошибки от yaw и pitch",
         purpose="Наглядная форма зависимости", n_obs=f"{M.size} узлов × {nsub}",
         result=f"минимум {np.nanmin(M):.0f} px, максимум {np.nanmax(M):.0f} px на краю диапазона", **common)

    # 26 — сравнение вариантов по всем позам с движением головы
    moved = [r for r in H if r["kind"] in ("yaw", "pitch", "roll", "yaw_pitch") and
             (r["yaw"] != 0 or r["pitch"] != 0 or r["roll"] != 0)]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    vals = [subj_values(sel(moved, variant=v), "err_median") for v in VARIANTS]
    for i, v in enumerate(VARIANTS):
        errbar(ax, [i], [vals[i]], COLORS[v])
        REG.num(f"head_all_{v[:1]}{'0' if 'без' in v else ''}", np.nanmedian(vals[i]))
    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels(VARIANTS)
    ax.set_ylabel("медианная ошибка по всем повёрнутым позам, px")
    ax.set_title("С компенсацией движений головы и без неё")
    from studies.stats import holm, paired

    from .data import per_subject
    comps = []
    pc = per_subject(sel(moved, variant="C + этап головы"), "err_median")
    for v in VARIANTS[:3]:
        pv = per_subject(sel(moved, variant=v), "err_median")
        s_ = [s for s in pc if s in pv]
        comps.append(paired([pv[s] for s in s_], [pc[s] for s in s_]))
    adj = holm([c["p"] for c in comps])
    txt = "; ".join(f"{v} → C+этап: медиана разности {c['median_diff']:.0f} px, p_Холм = {a:.2g}, r = {c['r_rb']:.2f}"
                    for v, c, a in zip(VARIANTS[:3], comps, adj))
    save(fig, GROUP, "compensation_compare", num="26", title="Сравнение алгоритмов с компенсацией движения головы и без неё",
         purpose="Главный эффект этапа движения головы", n_obs=f"{len(moved)} строк",
         result=txt, **common)

    # 27 — расстояние до камеры
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    _sweep(ax, H, "distance", "z", "расстояние глаз — камера, мм")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Ошибка и изменение расстояния до камеры (калибровка — 520–680 мм)")
    zs = sorted({r["z"] for r in sel(H, kind="distance")})
    REG.num("head_z450_C", _val(H, "distance", "C + этап головы", z=zs[0]))
    REG.num("head_z800_C", _val(H, "distance", "C + этап головы", z=zs[-1]))
    REG.num("head_z450_B", _val(H, "distance", "B", z=zs[0]))
    REG.num("head_z800_B", _val(H, "distance", "B", z=zs[-1]))
    save(fig, GROUP, "distance", num="27", title="Зависимость ошибки от изменения расстояния до камеры",
         purpose="Устойчивость к посадке ближе/дальше", n_obs=f"{len(sel(H, kind='distance'))} строк",
         result=f"C + этап головы: {REG.numbers['head_z450_C']} px при 450 мм и {REG.numbers['head_z800_C']} px при 800 мм; "
                f"B: {REG.numbers['head_z450_B']} и {REG.numbers['head_z800_B']} px", **common)

    # 28 — смещение x × y
    SH = sel(H, kind="shift")
    xs, yv = sorted({r["x"] for r in SH}), sorted({r["y"] for r in SH})
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.2))
    for ax, v in zip(axs, ("C + этап головы", "B")):
        M = np.array([[_val(H, "shift", v, x=x, y=y) for x in xs] for y in yv])
        im = ax.imshow(M, origin="lower", cmap="cividis", vmin=0, vmax=400, aspect="auto")
        for i in range(len(yv)):
            for j in range(len(xs)):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] < 220 else "black")
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([f"{x:.0f}" for x in xs])
        ax.set_yticks(range(len(yv)))
        ax.set_yticklabels([f"{y:.0f}" for y in yv])
        ax.set_xlabel("смещение головы по горизонтали x, мм")
        ax.set_ylabel("по вертикали y, мм (+ — вниз)")
        ax.grid(False)
        ax.set_title(v)
    fig.colorbar(im, ax=axs, label="медианная ошибка, px (обрезано на 400)", shrink=0.85)
    fig.suptitle("Ошибка при смещении головы без поворота", fontweight="bold")
    Mc = np.array([[_val(H, "shift", "C + этап головы", x=x, y=y) for x in xs] for y in yv])
    REG.num("shift_C_max", np.nanmax(Mc))
    save(fig, GROUP, "shift_heatmap", num="28", title="Зависимость ошибки от горизонтального и вертикального смещения головы",
         purpose="Устойчивость к смещению без поворота", n_obs=f"{len(xs)}×{len(yv)} × {nsub}",
         result=f"C + этап головы: от {np.nanmin(Mc):.0f} до {np.nanmax(Mc):.0f} px", **common)
