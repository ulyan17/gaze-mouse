"""Рисунки 01–20: точность позиционирования, калибровка и регрессионные модели."""
from __future__ import annotations

import numpy as np

from .data import col, hits_by_subject, path, per_subject, rows, sel, subj_values
from .style import (BLUE, BURGUNDY, COLORS, GRAPHITE, NAMES, NAVY, ORANGE, REG, TEAL, errbar, med_ci, plt, save)

SCREEN = (1920, 1080)
RADII = [10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150]
GROUP = "accuracy"


def _grid_stats(T: list[dict]):
    """Медиана ошибки и средний вектор ошибки по каждой позиции сетки (по всем «испытуемым»)."""
    pos = sorted({(round(r["tx"], 1), round(r["ty"], 1)) for r in T})
    out = []
    for p in pos:
        rs = [r for r in T if (round(r["tx"], 1), round(r["ty"], 1)) == p]
        e = col(rs, "err")
        dx, dy = col(rs, "dx"), col(rs, "dy")
        out.append((p[0], p[1], float(np.nanmedian(e)), float(np.nanmean(dx)), float(np.nanmean(dy)),
                    int(np.isfinite(e).sum()), int(np.sum(~np.isfinite(e)))))
    return np.array(out)


def _screen_axes(ax, title=None):
    ax.set_xlim(0, SCREEN[0])
    ax.set_ylim(SCREEN[1], 0)
    ax.set_aspect("equal")
    ax.set_xlabel("x экрана, px")
    ax.set_ylabel("y экрана, px")
    if title:
        ax.set_title(title)
    from gazemouse.gaze.calibration import calibration_layout

    cp = np.array(calibration_layout(9)) * SCREEN
    ax.scatter(cp[:, 0], cp[:, 1], marker="+", s=60, c=BURGUNDY, lw=1.2, label="калибровочные точки (9)", zorder=5)


def accuracy() -> None:
    T_all = rows("core", "targets")
    T = sel(T_all, npts=9.0)
    if not T:
        return
    nsub = len({r["seed"] for r in T})
    src = [path("core", "targets.csv")]
    G = _grid_stats(T)
    e = col(T, "err")
    fin = e[np.isfinite(e)]
    fails = int(np.sum(~np.isfinite(e)))
    REG.num("acc9_median", np.median(fin))
    REG.num("acc9_mean", np.mean(fin))
    REG.num("acc9_p95", np.percentile(fin, 95))
    REG.num("acc9_targets", len(e), 0)
    REG.num("acc9_failures", fails, 0)
    REG.num("acc_subjects", nsub, 0)
    hit60, lo60, hi60 = _cluster(hits_by_subject(T, 60))
    REG.num("acc9_hit60", hit60 * 100)
    REG.num("acc9_hit60_lo", lo60 * 100)
    REG.num("acc9_hit60_hi", hi60 * 100)

    # 01 — карта медианной ошибки по экрану
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    sc = ax.scatter(G[:, 0], G[:, 1], c=G[:, 2], s=520, marker="s", cmap="cividis", vmin=0,
                    vmax=np.nanpercentile(G[:, 2], 98), edgecolors="white", linewidths=1.5)
    for x, y, med, *_ in G:
        ax.text(x, y, f"{med:.0f}", ha="center", va="center", fontsize=7.5,
                color="white" if med < np.nanpercentile(G[:, 2], 60) else "black")
    _screen_axes(ax, "Медианная ошибка по площади экрана (калибровка 9 точек)")
    fig.colorbar(sc, ax=ax, label="медианная ошибка, px", shrink=0.8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    save(fig, GROUP, "error_map", num="01", title="Карта ошибки позиционирования по площади экрана",
         purpose="Пространственная неоднородность точности", data=src,
         n_obs=f"{len(e)} фиксаций ({len(G)} позиций × {nsub})", n_rep=f"{nsub} «испытуемых»",
         result=f"медиана по всем целям {np.median(fin):.1f} px; наибольшие ошибки — {_worst(G)}",
         limits="значения в ячейках — медианы по «испытуемым» в каждой позиции; неудачные фиксации исключены")

    # 02 — векторное поле ошибок
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    k = 3.0
    ax.quiver(G[:, 0], G[:, 1], G[:, 3] * k, G[:, 4] * k, angles="xy", scale_units="xy", scale=1, color=NAVY,
              width=0.0035, headwidth=4)
    ax.scatter(G[:, 0], G[:, 1], s=12, c=GRAPHITE, zorder=4, label="оценочная цель")
    _screen_axes(ax, f"Средний вектор ошибки «цель → прогноз» (стрелки ×{k:.0f})")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    save(fig, GROUP, "error_vectors", num="02", title="Векторное поле систематических ошибок",
         purpose="Направление и величина систематического смещения прогноза", data=src,
         n_obs=f"{len(e)} фиксаций", n_rep=f"{nsub} «испытуемых»",
         result=f"средняя длина систематического вектора {np.nanmean(np.hypot(G[:, 3], G[:, 4])):.1f} px",
         limits="среднее по «испытуемым»; индивидуальные смещения разных знаков частично компенсируются")
    REG.num("acc9_bias_mean", np.nanmean(np.hypot(G[:, 3], G[:, 4])))

    # 03 — трёхмерная поверхность (линейная интерполяция только внутри выпуклой оболочки)
    from scipy.interpolate import griddata

    fig = plt.figure(figsize=(8.6, 5.6))
    ax = fig.add_subplot(projection="3d")
    xi, yi = np.meshgrid(np.linspace(G[:, 0].min(), G[:, 0].max(), 60), np.linspace(G[:, 1].min(), G[:, 1].max(), 40))
    zi = griddata(G[:, :2], G[:, 2], (xi, yi), method="linear")
    ax.plot_surface(xi, yi, zi, cmap="cividis", alpha=0.75, linewidth=0, antialiased=True)
    ax.scatter(G[:, 0], G[:, 1], G[:, 2], c=BURGUNDY, s=18, depthshade=False, label="измеренные медианы")
    ax.set_xlabel("x экрана, px")
    ax.set_ylabel("y экрана, px")
    ax.set_zlabel("медианная ошибка, px")
    ax.set_ylim(SCREEN[1], 0)
    ax.view_init(elev=28, azim=-60)
    ax.set_title("Поверхность медианной ошибки (интерполяция между измеренными точками)")
    ax.legend(loc="upper left")
    save(fig, GROUP, "error_surface", num="03", title="Трёхмерная поверхность пространственного распределения ошибки",
         purpose="Наглядное распределение ошибки по экрану", data=src, n_obs=f"{len(G)} позиций",
         n_rep=f"{nsub} «испытуемых»", result="поверхность — линейная интерполяция внутри выпуклой оболочки точек",
         limits="вне измеренных точек значения интерполированы; экстраполяция не выполнялась")

    # 04 — распределение евклидовой ошибки
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.hist(fin, bins=np.arange(0, np.percentile(fin, 99.5) + 10, 8), color=BLUE, alpha=0.85, edgecolor="white")
    for v, lab, c in ((np.median(fin), "медиана", NAVY), (np.percentile(fin, 95), "P95", BURGUNDY)):
        ax.axvline(v, color=c, lw=1.5, ls="--")
        ax.text(v, ax.get_ylim()[1] * 0.93, f" {lab} {v:.0f} px", color=c, fontsize=9)
    ax.set_xlabel("евклидова ошибка медианного прогноза фиксации, px")
    ax.set_ylabel("число фиксаций")
    ax.set_title(f"Распределение ошибки (9 точек; неудачных фиксаций: {fails} из {len(e)} — не показаны)")
    save(fig, GROUP, "error_hist", num="04", title="Распределение евклидовой ошибки позиционирования",
         purpose="Форма распределения ошибки и хвосты", data=src, n_obs=f"{len(fin)} успешных фиксаций",
         n_rep=f"{nsub} «испытуемых»", result=f"медиана {np.median(fin):.1f} px, P95 {np.percentile(fin, 95):.1f} px",
         limits="неудачные фиксации учтены как промахи в долях попаданий, но не в распределении")

    # 05 — ECDF для 5/9/16 точек
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for n in (5, 9, 16):
        en = col(sel(T_all, npts=float(n)), "err")
        tot = len(en)
        x = np.sort(en[np.isfinite(en)])
        ax.step(x, np.arange(1, len(x) + 1) / tot, where="post", color=COLORS[n], lw=1.8, label=f"{n} точек")
    ax.axvline(60, color=GRAPHITE, ls=":", lw=1)
    ax.text(62, 0.03, "R = 60 px", fontsize=8, color=GRAPHITE)
    ax.set_xlim(0, 250)
    ax.set_ylim(0, 1)
    ax.set_xlabel("ошибка, px")
    ax.set_ylabel("доля фиксаций с ошибкой ≤ x")
    ax.set_title("Эмпирическая функция распределения ошибки (неудачи — справа за пределами)")
    ax.legend()
    save(fig, GROUP, "error_ecdf", num="05", title="Эмпирическая функция распределения ошибки (ECDF)",
         purpose="Сравнение распределений при разном числе калибровочных точек", data=src,
         n_obs="по 1044–1080 фиксаций на кривую", n_rep=f"{nsub} «испытуемых»",
         result="кривые 9 и 16 точек близки; 5 точек — заметно хуже", limits="неудачные фиксации — в знаменателе")

    # 06 — вероятность попадания от радиуса
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for n in (5, 9, 16):
        Tn = sel(T_all, npts=float(n))
        est = [_cluster(hits_by_subject(Tn, r)) for r in RADII]
        m_, lo, hi = map(np.array, zip(*est))
        ax.plot(RADII, m_ * 100, "-o", color=COLORS[n], ms=4, label=f"{n} точек")
        ax.fill_between(RADII, lo * 100, hi * 100, color=COLORS[n], alpha=0.15)
        if n == 9:
            for r, v in zip(RADII, m_):
                REG.num(f"hit9_R{r}", v * 100)
    ax.axhline(85, color=BURGUNDY, ls="--", lw=1)
    ax.text(152, 85, " цель ТЗ 85 %\n (для людей)", color=BURGUNDY, fontsize=8, va="center")
    ax.axvline(60, color=GRAPHITE, ls=":", lw=1)
    ax.set_xlabel("радиус целевой области R, px")
    ax.set_ylabel("доля попаданий, %")
    ax.set_ylim(0, 100)
    ax.set_xticks([10, 20, 30, 40, 50, 60, 75, 100, 125, 150])
    ax.set_title("Доля попаданий от радиуса цели (95 % ДИ — бутстреп по «испытуемым»)")
    ax.legend(loc="lower right")
    save(fig, GROUP, "hit_vs_radius", num="06", title="Вероятность попадания в зависимости от радиуса цели",
         purpose="Связь требования ТЗ (R = 60 px) с распределением ошибки", data=src,
         n_obs="1044–1080 фиксаций на кривую", n_rep=f"{nsub} «испытуемых»",
         result=f"9 точек, R = 60 px: {hit60 * 100:.1f} % (95 % ДИ {lo60 * 100:.1f}–{hi60 * 100:.1f} %) — ниже 85 % даже на симуляторе",
         limits="неудачные фиксации считаются промахами; ДИ — кластерный бутстреп по «испытуемым»")

    # 07 — центр и периферия
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    data = [subj_values(sel(T, zone=z), "err") for z in ("центр", "периферия")]
    bp = ax.boxplot(data, tick_labels=["центр", "периферия"], widths=0.5, patch_artist=True, showfliers=True)
    for p_, c in zip(bp["boxes"], (TEAL, ORANGE)):
        p_.set_facecolor(c)
        p_.set_alpha(0.6)
    for i, d in enumerate(data, 1):
        ax.scatter(np.full(len(d), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(d)), d, s=10, c=GRAPHITE, zorder=3)
    ax.set_ylabel("медианная ошибка «испытуемого», px")
    ax.set_title("Центральная и периферийная области экрана")
    from scipy.stats import wilcoxon
    pc = per_subject(sel(T, zone="центр"), "err")
    pp = per_subject(sel(T, zone="периферия"), "err")
    common = [s for s in pc if s in pp and np.isfinite(pc[s]) and np.isfinite(pp[s])]
    pval = wilcoxon([pc[s] for s in common], [pp[s] for s in common]).pvalue
    REG.num("acc_center", np.median(data[0]))
    REG.num("acc_periphery", np.median(data[1]))
    save(fig, GROUP, "center_periphery", num="07", title="Точность в центральной и периферийной областях",
         purpose="Проверка гипотезы о большей ошибке у краёв экрана", data=src, n_obs=f"{nsub} пар значений",
         n_rep=f"{nsub} «испытуемых»",
         result=f"медианы {np.median(data[0]):.1f} и {np.median(data[1]):.1f} px; критерий Уилкоксона p = {pval:.3g}",
         limits="«центр» — центральная треть по обеим осям")

    # 08 — горизонтальная и вертикальная составляющие
    dx, dy = col(T, "dx"), col(T, "dy")
    dx, dy = dx[np.isfinite(dx)], dy[np.isfinite(dy)]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    bins = np.arange(-200, 201, 8)
    ax.hist(dx, bins=bins, alpha=0.6, color=BLUE, label=f"Δx: среднее {dx.mean():+.1f}, СКО {dx.std():.1f} px")
    ax.hist(dy, bins=bins, alpha=0.6, color=ORANGE, label=f"Δy: среднее {dy.mean():+.1f}, СКО {dy.std():.1f} px")
    ax.set_xlabel("составляющая ошибки (прогноз − цель), px")
    ax.set_ylabel("число фиксаций")
    ax.set_title("Горизонтальная и вертикальная составляющие ошибки")
    ax.legend()
    REG.num("acc_dx_sd", dx.std())
    REG.num("acc_dy_sd", dy.std())
    save(fig, GROUP, "error_components", num="08", title="Распределение горизонтальной и вертикальной составляющих",
         purpose="Анизотропия ошибки", data=src, n_obs=f"{len(dx)} фиксаций", n_rep=f"{nsub} «испытуемых»",
         result=f"СКО Δx {dx.std():.1f} px, Δy {dy.std():.1f} px", limits="значения за пределами ±200 px не показаны")

    # 09 — девять областей
    regs = ["верх-лево", "верх-центр", "верх-право", "центр-лево", "центр", "центр-право", "низ-лево", "низ-центр", "низ-право"]
    present = [r for r in regs if sel(T, region=r)]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    vals = [subj_values(sel(T, region=r), "err") for r in present]
    errbar(ax, np.arange(len(present)), vals, BLUE)
    ax.set_xticks(np.arange(len(present)))
    ax.set_xticklabels(present, rotation=20)
    ax.set_ylabel("медианная ошибка, px (95 % ДИ)")
    ax.set_title("Ошибка в девяти областях экрана")
    save(fig, GROUP, "regions9", num="09", title="Сравнение ошибок в девяти областях экрана",
         purpose="Локализация областей с пониженной точностью", data=src, n_obs=f"{len(e)} фиксаций",
         n_rep=f"{nsub} «испытуемых»", result=_regions_text(present, vals), limits="ДИ — бутстреп по «испытуемым»")

    # 10 — плотность отклонений относительно центра цели
    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    h = ax.hexbin(np.clip(col(T, "dx"), -250, 250), np.clip(col(T, "dy"), -250, 250), gridsize=36,
                  extent=(-250, 250, -250, 250), cmap="cividis", mincnt=1)
    for r, ls in ((25, ":"), (60, "--"), (100, "-")):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, color=BURGUNDY, ls=ls, lw=1.2))
        ax.text(r * 0.72, -r * 0.72, f"R={r}", color=BURGUNDY, fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlabel("Δx, px")
    ax.set_ylabel("Δy, px (вниз — положительное)")
    ax.invert_yaxis()
    ax.set_title("Плотность отклонений прогноза от центра цели")
    fig.colorbar(h, ax=ax, label="число фиксаций", shrink=0.8)
    save(fig, GROUP, "deviation_density", num="10", title="Плотность распределения отклонений относительно центра цели",
         purpose="Форма облака отклонений и доля внутри радиусов 25/60/100 px", data=src, n_obs=f"{len(fin)} фиксаций",
         n_rep=f"{nsub} «испытуемых»", result="облако вытянуто по вертикали" if dy.std() > dx.std() else "облако вытянуто по горизонтали",
         limits="значения за пределами ±250 px прижаты к краю")


def _cluster(hs):
    from studies.stats import cluster_bootstrap_rate

    return cluster_bootstrap_rate(hs, n=3000)


def _worst(G) -> str:
    i = np.argsort(G[:, 2])[-3:]
    return ", ".join(f"({G[k, 0]:.0f}, {G[k, 1]:.0f}) — {G[k, 2]:.0f} px" for k in i[::-1])


def _regions_text(names, vals) -> str:
    med = [np.nanmedian(v) for v in vals]
    i, j = int(np.argmin(med)), int(np.argmax(med))
    return f"лучшая область «{names[i]}» {med[i]:.0f} px, худшая «{names[j]}» {med[j]:.0f} px"


# ----------------------------------------------------------------------------------------------
def calibration() -> None:
    G2 = "calibration"
    T_all = rows("core", "targets")
    if not T_all:
        return
    fam = rows("core", "families")
    nsub = len({r["seed"] for r in fam})
    src = [path("core", "families.csv")]

    # 11 — точность от числа точек (автовыбор)
    fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.0))
    xs = [5, 9, 16]
    vals = [subj_values(sel(T_all, npts=float(n)), "err") for n in xs]
    errbar(axs[0], np.arange(3), vals, NAVY)
    axs[0].set_xticks(range(3))
    axs[0].set_xticklabels([f"{n} точек" for n in xs])
    axs[0].set_ylabel("медианная ошибка «испытуемого», px")
    axs[0].set_title("Медианная ошибка (95 % ДИ)")
    hit = [_cluster(hits_by_subject(sel(T_all, npts=float(n)), 60)) for n in xs]
    m_, lo, hi = map(np.array, zip(*hit))
    axs[1].bar(range(3), m_ * 100, color=BLUE, alpha=0.9)
    axs[1].errorbar(range(3), m_ * 100, yerr=[(m_ - lo) * 100, (hi - m_) * 100], fmt="none", ecolor="k", capsize=3)
    axs[1].axhline(85, color=BURGUNDY, ls="--", lw=1)
    axs[1].set_xticks(range(3))
    axs[1].set_xticklabels([f"{n} точек" for n in xs])
    axs[1].set_ylabel("доля попаданий R = 60 px, %")
    axs[1].set_ylim(0, 100)
    axs[1].set_title("Доля попаданий (неудачи = промахи)")
    fig.suptitle("Точность и число калибровочных точек (автоматический выбор модели)", fontweight="bold")
    for n, v, h in zip(xs, vals, m_):
        REG.num(f"pts{n}_median", np.nanmedian(v))
        REG.num(f"pts{n}_hit60", h * 100)
    save(fig, G2, "points", num="11", title="Зависимость точности от количества калибровочных точек",
         purpose="Выбор режима калибровки", data=[path("core", "targets.csv")], n_obs="1044–1080 фиксаций на режим",
         n_rep=f"{nsub} «испытуемых»",
         result=f"медианы {np.nanmedian(vals[0]):.1f} / {np.nanmedian(vals[1]):.1f} / {np.nanmedian(vals[2]):.1f} px",
         limits="калибровки 5/9/16 точек выполнены у одного и того же «испытуемого» последовательно")

    # 12 — семейства моделей × число точек
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    fams = ["linear", "ridge", "poly2", "rbf", "auto"]
    w = 0.16
    for i, f in enumerate(fams):
        vals = [subj_values(sel(fam, npts=float(n), model=f), "err_median") for n in xs]
        m_ = errbar(ax, np.arange(3), vals, COLORS[f], label=NAMES[f], width=w, offset=(i - 2) * w)
        for n, v in zip(xs, m_):
            REG.num(f"fam_{f}_{n}", v)
            REG.num(f"fam_{f}_{n}_moved", np.nanmedian(subj_values(sel(fam, npts=float(n), model=f), "moved_median")))
            REG.num(f"fam_{f}_{n}_train", np.nanmedian(subj_values(sel(fam, npts=float(n), model=f), "train_median")))
            REG.num(f"fam_{f}_{n}_hit60", np.nanmedian(subj_values(sel(fam, npts=float(n), model=f), "hit60")) * 100)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{n} точек" for n in xs])
    ax.set_ylabel("медианная ошибка, px (95 % ДИ)")
    ax.set_title("Семейства регрессионных моделей (гиперпараметры — перекрёстная проверка по точкам)")
    ax.legend(ncol=5, loc="upper right")
    save(fig, G2, "families", num="12", title="Сравнение алгоритмов регрессии при 5, 9 и 16 точках",
         purpose="Выбор модели по умолчанию", data=src, n_obs=f"{nsub} × 3 × 5 оценок", n_rep=f"{nsub} «испытуемых»",
         result="см. таблицу в README", limits="оценка в исходной позе головы; при движениях головы — рис. 19, 26")

    # 13 — распределения ошибок моделей (9 точек)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    data = [col(sel(fam, npts=9.0, model=f), "err_median") for f in fams]
    parts = ax.violinplot([d[np.isfinite(d)] for d in data], showmedians=True, widths=0.8)
    for b, f in zip(parts["bodies"], fams):
        b.set_facecolor(COLORS[f])
        b.set_alpha(0.55)
    for k in ("cmedians", "cbars", "cmins", "cmaxes"):
        parts[k].set_color(GRAPHITE)
    ax.set_xticks(range(1, 6))
    ax.set_xticklabels([NAMES[f] for f in fams])
    ax.set_ylabel("медианная ошибка «испытуемого», px")
    ax.set_title("Распределение ошибок моделей по «испытуемым» (9 точек)")
    save(fig, G2, "families_violin", num="13", title="Распределения ошибок сравниваемых моделей (violin)",
         purpose="Разброс между «испытуемыми» и хвосты", data=src, n_obs=f"{nsub} значений на модель",
         n_rep=f"{nsub} «испытуемых»", result=_iqr_text(fams, data), limits="9 точек калибровки")

    # 14 — ridge: ошибка от α
    A = rows("core", "alpha")
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    alphas = sorted({r["alpha"] for r in A})
    for n in xs:
        med = [med_ci(subj_values(sel(A, npts=float(n), alpha=a), "err_median")) for a in alphas]
        m_, lo, hi = map(np.array, zip(*med))
        tr = [np.nanmedian(subj_values(sel(A, npts=float(n), alpha=a), "train_median")) for a in alphas]
        ax.plot(alphas, m_, "-o", color=COLORS[n], ms=4, label=f"проверка, {n} точек")
        ax.fill_between(alphas, lo, hi, color=COLORS[n], alpha=0.15)
        ax.plot(alphas, tr, ":", color=COLORS[n], lw=1.2, label=f"обучение, {n} точек")
        REG.num(f"ridge_best_alpha_{n}", alphas[int(np.nanargmin(m_))], 5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("коэффициент регуляризации α")
    ax.set_ylabel("медианная ошибка, px (лог. шкала)")
    ax.set_title("Ridge: ошибка обучения и независимой проверки от α")
    ax.legend(ncol=2, fontsize=8)
    save(fig, G2, "ridge_alpha", num="14", title="Зависимость ошибки ridge от коэффициента регуляризации",
         purpose="Чувствительность к α и переобучение", data=[path("core", "alpha.csv")],
         n_obs=f"{len(alphas)} значений α × 3 режима", n_rep=f"{nsub} «испытуемых»",
         result="лучшее α по проверке: " + ", ".join(f"{n} т. — {REG.numbers.get(f'ridge_best_alpha_{n}')}" for n in xs),
         limits="полоса — 95 % ДИ медианы")

    # 15 — RBF: тепловая карта
    Rb = rows("core", "rbf")
    ga, al = sorted({r["gamma"] for r in Rb}), sorted({r["alpha"] for r in Rb})
    M = np.array([[np.nanmedian(subj_values(sel(Rb, alpha=a, gamma=g), "err_median")) for g in ga] for a in al])
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    im = ax.imshow(M, cmap="cividis", aspect="auto")
    for i in range(len(al)):
        for j in range(len(ga)):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] < np.nanmedian(M) else "black")
    ax.set_xticks(range(len(ga)))
    ax.set_xticklabels([f"{g:g}" for g in ga])
    ax.set_yticks(range(len(al)))
    ax.set_yticklabels([f"{a:g}" for a in al])
    ax.set_xlabel("γ (ширина гауссова ядра в нормированных признаках)")
    ax.set_ylabel("α")
    ax.grid(False)
    ax.set_title("RBF (9 точек): медианная ошибка проверки, px")
    fig.colorbar(im, ax=ax, label="px")
    i, j = np.unravel_index(np.nanargmin(M), M.shape)
    REG.num("rbf_best", M[i, j])
    save(fig, G2, "rbf_grid", num="15", title="Тепловая карта параметров RBF-регрессии",
         purpose="Область устойчивых параметров RBF", data=[path("core", "rbf.csv")],
         n_obs=f"{len(al)}×{len(ga)} сочетаний", n_rep=f"{nsub} «испытуемых»",
         result=f"лучшее сочетание α={al[i]:g}, γ={ga[j]:g}: {M[i, j]:.0f} px", limits="9 точек калибровки")

    # 16 — обучение и проверка
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    w = 0.38
    for i, n in enumerate(xs):
        for k, f in enumerate(fams[:4]):
            rs = sel(fam, npts=float(n), model=f)
            tr = np.nanmedian(subj_values(rs, "train_median"))
            va = np.nanmedian(subj_values(rs, "err_median"))
            x0 = i * 5 + k
            ax.bar(x0 - w / 2, tr, w, color=COLORS[f], alpha=0.4, hatch="//", edgecolor="white")
            ax.bar(x0 + w / 2, va, w, color=COLORS[f], alpha=0.95, label=NAMES[f] if i == 0 else None)
    ax.set_xticks([i * 5 + 1.5 for i in range(3)])
    ax.set_xticklabels([f"{n} точек" for n in xs])
    ax.set_ylabel("медианная ошибка, px")
    ax.set_title("Ошибка обучения (светлые, штриховка) и независимой проверки (тёмные)")
    ax.legend(ncol=4, loc="upper right")
    save(fig, G2, "train_vs_test", num="16", title="Сравнение ошибки обучения и ошибки независимой проверки",
         purpose="Риск переобучения при малом числе точек", data=src, n_obs=f"{nsub} × 12", n_rep=f"{nsub} «испытуемых»",
         result=_gap_text(fam, xs, fams[:4]), limits="ошибка обучения — по калибровочным фиксациям")
    tr5 = np.nanmedian(subj_values(sel(fam, npts=5.0, model="rbf"), "train_median"))
    va5 = np.nanmedian(subj_values(sel(fam, npts=5.0, model="rbf"), "err_median"))
    REG.num("rbf5_train", tr5)
    REG.num("rbf5_test", va5)

    # 17 — число отсчётов на точку
    S = rows("core", "samples")
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ks = sorted({r["k"] for r in S if not r["all"]})
    vals = [subj_values(sel(S, k=k, all=False), "err_median") for k in ks] + [subj_values(sel(S, all=True), "err_median")]
    labels = [f"{int(k)}" for k in ks] + ["все"]
    m_, lo, hi = map(np.array, zip(*[med_ci(v) for v in vals]))
    ax.errorbar(range(len(vals)), m_, yerr=[m_ - lo, hi - m_], fmt="-o", color=NAVY, capsize=3)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("отсчётов (кадров) на калибровочную точку")
    ax.set_ylabel("медианная ошибка, px (95 % ДИ)")
    ax.set_title("Влияние числа отсчётов в калибровочной точке (9 точек)")
    REG.num("samples_k3", m_[0])
    REG.num("samples_all", m_[-1])
    save(fig, G2, "samples_per_point", num="17", title="Влияние количества отсчётов в одной калибровочной точке",
         purpose="Допустимое сокращение времени сбора точки", data=[path("core", "samples.csv")],
         n_obs=f"{len(vals)} уровней", n_rep=f"{nsub} «испытуемых»",
         result=f"3 отсчёта — {m_[0]:.0f} px, все (≈24) — {m_[-1]:.0f} px", limits="первые k отсчётов фиксации")

    # 18 — длительность калибровки
    D = rows("core", "duration")
    fig, ax = plt.subplots(figsize=(7.8, 4.4))
    for n in xs:
        for head, mk in ((False, "s"), (True, "o")):
            rs = sel(D, npts=float(n), head_step=head)
            dur, err = col(rs, "duration_s"), col(rs, "moved_median")
            ax.scatter(dur, err, s=10, color=COLORS[n], marker=mk, alpha=0.35)
            ax.scatter(np.nanmedian(dur), np.nanmedian(err), s=90, color=COLORS[n], marker=mk, edgecolor="k",
                       label=f"{n} точек, {'с этапом головы' if head else 'без этапа'}")
            REG.num(f"dur_{n}_{'h' if head else 'n'}", np.nanmedian(dur))
    ax.set_yscale("log")
    ax.set_xlabel("длительность калибровки, с")
    ax.set_ylabel("медианная ошибка при движениях головы, px")
    ax.set_title("Ошибка и продолжительность калибровки")
    ax.legend(fontsize=7.5, ncol=2)
    save(fig, G2, "duration", num="18", title="Зависимость ошибки от продолжительности калибровки",
         purpose="Компромисс «время калибровки — точность»", data=[path("core", "duration.csv")],
         n_obs=f"{nsub} × 6 сочетаний", n_rep=f"{nsub} «испытуемых»",
         result=_dur_text(D, xs),
         limits="оценка — 16 целей при случайных позах головы")

    # 19 — наборы признаков
    Fz = rows("core", "features")
    variants = ["A", "B", "C без этапа головы", "C + этап головы"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    w = 0.38
    for i, v in enumerate(variants):
        a = subj_values(sel(Fz, variant=v), "neutral_median")
        b = subj_values(sel(Fz, variant=v), "moved_median")
        errbar(ax, [i], [a], COLORS[v], width=w, offset=-w / 2, label="исходная поза" if i == 0 else None)
        errbar(ax, [i], [b], COLORS[v], width=w, offset=w / 2, label="движения головы" if i == 0 else None)
        ax.patches[-1].set_hatch("//")
        REG.num(f"feat_{v[0]}{'0' if 'без' in v else ''}_neutral", np.nanmedian(a))
        REG.num(f"feat_{v[0]}{'0' if 'без' in v else ''}_moved", np.nanmedian(b))
    ax.set_yscale("log")
    ax.set_xticks(range(4))
    ax.set_xticklabels(variants)
    ax.set_ylabel("медианная ошибка, px (лог. шкала)")
    ax.set_title("Наборы признаков: исходная поза (слева) и случайные позы головы (справа, штриховка)")
    save(fig, G2, "feature_sets", num="19", title="Сравнение наборов признаков A, B и C",
         purpose="Вклад нормализации глаза и компенсации головы", data=[path("core", "features.csv")],
         n_obs=f"{nsub} × 4 × 2", n_rep=f"{nsub} «испытуемых»",
         result="; ".join(f"{v}: {np.nanmedian(subj_values(sel(Fz, variant=v), 'neutral_median')):.0f} / "
                          f"{np.nanmedian(subj_values(sel(Fz, variant=v), 'moved_median')):.0f} px" for v in variants),
         limits="позы: yaw ±10°, pitch ±7°, roll ±5°, x ±25 мм, z ±60 мм")

    # 20 — частота выбора моделей
    Sl = rows("core", "selection")
    kinds = ["linear", "ridge", "poly2", "rbf"]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    bottom = np.zeros(3)
    for k in kinds:
        cnt = np.array([sum(1 for r in sel(Sl, npts=float(n)) if r["chosen"] == k) for n in xs], float)
        tot = np.array([len(sel(Sl, npts=float(n))) for n in xs], float)
        ax.bar(range(3), cnt / tot * 100, bottom=bottom, color=COLORS[k], label=NAMES[k])
        bottom += cnt / tot * 100
        REG.num(f"sel_{k}", cnt.sum() / tot.sum() * 100)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"{n} точек" for n in xs])
    ax.set_ylabel("доля калибровок, %")
    ax.set_title("Какую модель выбирает автоматический выбор")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(fig, G2, "selection", num="20", title="Частота выбора регрессионных моделей механизмом автоматического выбора",
         purpose="Поведение автовыбора", data=[path("core", "selection.csv")], n_obs=f"{len(Sl)} калибровок",
         n_rep=f"{nsub} «испытуемых»", result=_sel_text(Sl, kinds),
         limits="выбор — по перекрёстной проверке на калибровочных точках (без данных о движениях головы)")

    # успешность калибровки
    At = rows("core", "attempts")
    REG.num("calib_first_ok", 100 * np.mean([r["first_attempt_ok"] for r in At]))
    REG.num("calib_failed_all", sum(1 for r in At if not r["success"]), 0)
    REG.num("calib_total", len(At), 0)


def _iqr_text(fams, data) -> str:
    iqr = [np.subtract(*np.nanpercentile(d, [75, 25])) for d in data]
    i = int(np.nanargmax(iqr))
    return f"наибольший межквартильный размах — {NAMES[fams[i]]} ({iqr[i]:.0f} px)"


def _gap_text(fam, xs, fams) -> str:
    best = None
    for n in xs:
        for f in fams:
            rs = sel(fam, npts=float(n), model=f)
            g = np.nanmedian(subj_values(rs, "err_median")) - np.nanmedian(subj_values(rs, "train_median"))
            if best is None or g > best[0]:
                best = (g, f, n)
    return f"наибольший разрыв «проверка − обучение» — {NAMES[best[1]]} при {best[2]} точках ({best[0]:.0f} px)"


def _dur_text(D, xs) -> str:
    parts = []
    for n in xs:
        a = np.nanmedian(col(sel(D, npts=float(n), head_step=False), "moved_median"))
        b = np.nanmedian(col(sel(D, npts=float(n), head_step=True), "moved_median"))
        parts.append(f"{n} т.: {a:.0f} → {b:.0f} px")
    return "ошибка при движениях головы без этапа → с этапом: " + "; ".join(parts)


def _sel_text(Sl, kinds) -> str:
    tot = len(Sl)
    cnt = {k: sum(1 for r in Sl if r["chosen"] == k) for k in kinds}
    return ", ".join(f"{NAMES[k]} {cnt[k] / tot * 100:.0f} %" for k in kinds)
