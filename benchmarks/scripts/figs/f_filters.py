"""Рисунки 29–38 (+ разложение времени реакции и проверка подобранных параметров): фильтрация."""
from __future__ import annotations

import json

import numpy as np

from .data import STUDIES, col, path, per_subject, rows, sel, subj_values
from .style import (BLUE, BURGUNDY, COLORS, GRAPHITE, NAMES, NAVY, ORANGE, REG, TEAL, VIOLET, errbar, plt, save)

GROUP = "filtering"
METHODS = ["none", "ema", "adaptive_ema", "one_euro", "kalman"]


def filtering() -> None:
    M = rows("filters", "metrics")
    if not M:
        return
    ev = sel(M, role="eval")
    nsub = len({r["seed"] for r in ev})
    ntune = len({r["seed"] for r in sel(M, role="tune")})
    src = [path("filters", "metrics.csv")]
    common = dict(n_rep=f"{nsub} «испытуемых» (оценка) + {ntune} (подбор)")
    EX = rows("filters", "example")

    # 29 — траектории
    if EX:
        fig, ax = plt.subplots(figsize=(8.2, 5.0))
        for name, c, lw, lab in (("raw", GRAPHITE, 0.6, "прогноз без фильтра"), ("one_euro+stab", ORANGE, 1.6,
                                                                               "One Euro + стабилизатор (по умолчанию)"),
                                 ("kalman+stab", BURGUNDY, 1.0, "Калман + стабилизатор")):
            rs = [r for r in EX if r["name"] == name and r["t"] <= 12]
            ax.plot(col(rs, "x"), col(rs, "y"), color=c, lw=lw, label=lab, alpha=0.9 if name != "raw" else 0.6)
        tg = [r for r in EX if r["name"] == "target" and r["t"] <= 12]
        ax.scatter(col(tg, "x"), col(tg, "y"), marker="s", s=60, facecolors="none", edgecolors=NAVY, label="цели")
        ax.set_xlim(0, 1920)
        ax.set_ylim(1080, 0)
        ax.set_aspect("equal")
        ax.set_xlabel("x экрана, px")
        ax.set_ylabel("y экрана, px")
        ax.set_title("Траектория взгляда на экране: 12 с, исходная и отфильтрованная")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2)
        save(fig, GROUP, "trajectory", num="29", title="Исходная и отфильтрованная траектории взгляда на экране",
             purpose="Наглядное сравнение дрожания", data=[path("filters", "example.csv")], n_obs="360 кадров",
             n_rep="1 «испытуемый» (пример)", result="фильтр подавляет дрожание на фиксациях; саккады сохраняются",
             limits="пример одного «испытуемого»")

        # 30 — X(t), Y(t)
        fig, axs = plt.subplots(2, 1, figsize=(9.4, 5.2), sharex=True)
        for ax, k in zip(axs, ("x", "y")):
            for name, c, lw, lab in (("target", NAVY, 1.2, "цель"), ("true_gaze", VIOLET, 1.0, "истинный взгляд"),
                                     ("raw", GRAPHITE, 0.6, "прогноз"), ("one_euro+stab", ORANGE, 1.6, "One Euro + стаб.")):
                rs = [r for r in EX if r["name"] == name and r["t"] <= 12]
                ax.plot(col(rs, "t"), col(rs, k), color=c, lw=lw, label=lab, drawstyle="steps-post" if name == "target" else None)
            ax.set_ylabel(f"{k}, px")
        axs[1].set_xlabel("время, с")
        axs[0].legend(ncol=4, fontsize=8, loc="upper right")
        axs[0].set_title("Координаты во времени: цель, истинный взгляд «испытуемого», прогноз и фильтр")
        save(fig, GROUP, "xy_time", num="30", title="Изменение координат X и Y во времени",
             purpose="Видна латентность саккады и задержка фильтра", data=[path("filters", "example.csv")],
             n_obs="360 кадров", n_rep="1 «испытуемый» (пример)",
             result="задержка складывается из латентности саккады «испытуемого» и фильтра", limits="пример")

    # 31 — сравнение фильтров (с стабилизатором)
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 4.0))
    names = [f"{m}+stab" for m in METHODS]
    for ax, key, lab in zip(axs, ("jitter_px", "lag90_ms", "overshoot_pct"),
                            ("остаточное дрожание, px", "время до 90 % скачка, мс", "перерегулирование, %")):
        vals = [subj_values(sel(ev, name=n), key) for n in names]
        for i, m in enumerate(METHODS):
            errbar(ax, [i], [vals[i]], COLORS[m])
        ax.set_xticks(range(5))
        ax.set_xticklabels([NAMES[m] for m in METHODS], rotation=25, ha="right")
        ax.set_ylabel(lab)
        for m, v in zip(METHODS, vals):
            REG.num(f"flt_{m}_{key.split('_')[0]}", np.nanmedian(v))
    fig.suptitle("Сравнение фильтров (все со стабилизатором фиксаций; медиана, 95 % ДИ)", fontweight="bold")
    save(fig, GROUP, "filters_compare", num="31", title="Сравнение EMA, адаптивного EMA, One Euro и фильтра Калмана",
         purpose="Компромисс подавления дрожания и запаздывания", data=src, n_obs=f"{nsub} × 5",
         result="; ".join(f"{NAMES[m]}: {REG.numbers[f'flt_{m}_jitter']} px / {REG.numbers[f'flt_{m}_lag90']} мс" for m in METHODS),
         limits="время реакции включает латентность саккады «испытуемого»", **common)

    # 32 — переходные характеристики + разложение
    ST = rows("filters", "steps")
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for name, c, lab in (("true_gaze", VIOLET, "истинный взгляд «испытуемого»"), ("raw", GRAPHITE, "прогноз без фильтра"),
                         ("ema+stab", COLORS["ema"], "EMA"), ("adaptive_ema+stab", COLORS["adaptive_ema"], "адаптивное EMA"),
                         ("one_euro+stab", COLORS["one_euro"], "One Euro (по умолчанию)"), ("kalman+stab", COLORS["kalman"], "Калман")):
        rs = [r for r in ST if r["name"] == name and r["role"] == "eval"]
        ts = sorted({r["t_ms"] for r in rs})
        med = [np.nanmedian([r["progress"] for r in rs if r["t_ms"] == t]) for t in ts]
        ax.plot(ts, med, color=c, lw=2 if "one_euro" in name else 1.3, label=lab)
    ax.axhline(0.9, color=GRAPHITE, ls=":", lw=1)
    ax.axhline(1.0, color=GRAPHITE, lw=0.6)
    ax.set_xlim(0, 1200)
    ax.set_xlabel("время после смены цели, мс")
    ax.set_ylabel("доля пройденного пути")
    ax.set_title("Переходная характеристика при скачке взгляда > 300 px (медиана)")
    ax.legend(fontsize=8)
    save(fig, GROUP, "step_response", num="32", title="Переходная характеристика фильтров при ступенчатом перемещении взгляда",
         purpose="Где возникает задержка ≈ 400 мс", data=[path("filters", "steps.csv")], n_obs=f"≈39 скачков × {nsub}",
         result="истинный взгляд проходит 90 % пути через ≈ латентность саккады; остальное — фильтр и стабилизатор",
         limits="медиана по скачкам каждого «испытуемого», затем по «испытуемым»", **common)

    # 38b — разложение lag90
    parts = [("true_gaze", "истинный взгляд"), ("raw", "прогноз без фильтра"), ("outlier_only", "+ проверка выбросов"),
             ("deadzone_only", "+ зона нечувствительности"), ("one_euro", "One Euro без стабилизатора"),
             ("one_euro+stab", "One Euro + стабилизатор (по умолчанию)")]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    vals = [subj_values(sel(ev, name=n), "lag90_ms") for n, _ in parts]
    errbar(ax, range(len(parts)), vals, BLUE)
    ax.set_xticks(range(len(parts)))
    ax.set_xticklabels([l for _, l in parts], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("время до 90 % скачка, мс")
    ax.set_title("Разложение времени реакции на составляющие")
    for (n, _), v in zip(parts, vals):
        REG.num(f"lag_{n}", np.nanmedian(v))
    save(fig, GROUP, "lag_decomposition", num="38b", title="Разложение времени реакции ≈ 400 мс на составляющие",
         purpose="Причина задержки ≈ 400 мс", data=src, n_obs=f"{nsub} × 6",
         result=f"истинный взгляд {REG.numbers['lag_true_gaze']} мс, прогноз {REG.numbers['lag_raw']} мс, "
                f"по умолчанию {REG.numbers['lag_one_euro+stab']} мс", limits="время включает дискретность 33 мс", **common)

    # 33 — амплитудный спектр, 34 — СПМ
    P = rows("filters", "psd")
    if P:
        fig, ax = plt.subplots(figsize=(7.8, 4.2))
        for name in ("raw", "one_euro"):
            rs = sel(P, name=name)
            fs = sorted({r["f"] for r in rs})
            amp = [np.sqrt(np.nanmedian([r["psd"] for r in rs if r["f"] == f])) for f in fs]
            ax.plot(fs, amp, color=COLORS["raw"] if name == "raw" else COLORS["one_euro"], lw=1.8,
                    label="без фильтра" if name == "raw" else "One Euro + стабилизатор")
        ax.set_xlabel("частота, Гц")
        ax.set_ylabel("амплитудная спектральная плотность, px/√Гц")
        ax.set_title("Спектр дрожания на фиксациях до и после фильтрации")
        ax.legend()
        save(fig, GROUP, "jitter_spectrum", num="33", title="Частотный спектр дрожания до и после фильтрации",
             purpose="Какие частоты подавляет фильтр", data=[path("filters", "psd.csv")], n_obs=f"6 фиксаций по 6 с × {nsub}",
             result="подавляется в основном составляющая выше ≈ 1 Гц", limits="частота кадров 30 Гц — спектр до 15 Гц", **common)
        fig, ax = plt.subplots(figsize=(7.8, 4.2))
        hf = {}
        for name in ["raw"] + METHODS[1:]:
            rs = sel(P, name=name)
            fs = sorted({r["f"] for r in rs})
            ps = [np.nanmedian([r["psd"] for r in rs if r["f"] == f]) for f in fs]
            ax.semilogy(fs, ps, color=COLORS[name], lw=1.6, label=NAMES[name])
            # мощность выше 2 Гц относительно сырого сигнала
            hf[name] = float(np.sum([p_ for f_, p_ in zip(fs, ps) if f_ >= 2.0]))
        for name in METHODS[1:]:
            if hf.get("raw"):
                REG.num(f"psd_hf_{name}", 100 * hf[name] / hf["raw"])
        ax.set_xlabel("частота, Гц")
        ax.set_ylabel("СПМ, px²/Гц (X + Y)")
        ax.set_title("Спектральная плотность мощности (метод Уэлча, медиана по «испытуемым»)")
        ax.legend(fontsize=8)
        save(fig, GROUP, "psd", num="34", title="Спектральная плотность мощности сигнала",
             purpose="Сравнение фильтров в частотной области", data=[path("filters", "psd.csv")],
             n_obs=f"6 фиксаций × {nsub}",
             result="мощность дрожания выше 2 Гц относительно сырого прогноза: " + ", ".join(
                 f"{NAMES[n]} {REG.numbers.get(f'psd_hf_{n}')} %" for n in METHODS[1:]),
             limits="окно Уэлча 64 отсчёта", **common)

    # 35, 36 — One Euro: дрожание и время установления от параметров
    oe = sel(ev, group="one_euro")
    mins, betas = sorted({r["min_cutoff"] for r in oe}), sorted({r["beta"] for r in oe})
    for num, key, lab, name in (("35", "jitter_px", "остаточное дрожание, px", "oe_jitter"),
                                ("36", "settle_ms", "время установления, мс", "oe_settle")):
        Mx = np.array([[np.nanmedian(subj_values([r for r in oe if r["min_cutoff"] == a and r["beta"] == b], key))
                        for b in betas] for a in mins])
        fig, ax = plt.subplots(figsize=(7.4, 4.4))
        im = ax.imshow(Mx, cmap="cividis", aspect="auto", origin="lower")
        for i in range(len(mins)):
            for j in range(len(betas)):
                ax.text(j, i, f"{Mx[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if Mx[i, j] < np.nanmedian(Mx) else "black")
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([f"{b:g}" for b in betas])
        ax.set_yticks(range(len(mins)))
        ax.set_yticklabels([f"{a:g}" for a in mins])
        ax.set_xlabel("β (скорость адаптации)")
        ax.set_ylabel("минимальная частота среза, Гц")
        ax.grid(False)
        ax.set_title(f"One Euro + стабилизатор: {lab} (медиана)")
        fig.colorbar(im, ax=ax, label=lab)
        save(fig, GROUP, name, num=num, title=f"Зависимость {'остаточного дрожания' if num == '35' else 'времени установления'} от параметров фильтра",
             purpose="Чувствительность к параметрам One Euro", data=src, n_obs=f"{len(mins)}×{len(betas)} × {nsub}",
             result=f"диапазон {np.nanmin(Mx):.0f}–{np.nanmax(Mx):.0f}", limits="значение по умолчанию: 0.6 Гц, β = 0.0015",
             **common)

    # 37 — Парето «дрожание — время реакции»
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    pts = []
    for g, c in (("one_euro", COLORS["one_euro"]), ("ema", COLORS["ema"]), ("adaptive_ema", COLORS["adaptive_ema"]),
                 ("kalman", COLORS["kalman"])):
        names_g = sorted({r["name"] for r in sel(ev, group=g)})
        xy = [(np.nanmedian(subj_values(sel(ev, name=n), "lag90_ms")), np.nanmedian(subj_values(sel(ev, name=n), "jitter_px")), n)
              for n in names_g]
        ax.scatter([p[0] for p in xy], [p[1] for p in xy], s=22, color=c, alpha=0.8, label=NAMES[g])
        pts += xy
    pts = sorted(pts)
    front, best = [], np.inf
    for lag, jit, n in pts:
        if jit < best:
            front.append((lag, jit))
            best = jit
    ax.plot(*zip(*front), color=NAVY, lw=1.2, ls="--", label="фронт Парето")
    d = (np.nanmedian(subj_values(sel(ev, name="one_euro+stab"), "lag90_ms")),
         np.nanmedian(subj_values(sel(ev, name="one_euro+stab"), "jitter_px")))
    ax.scatter(*d, s=160, marker="*", color=BURGUNDY, zorder=5, label="по умолчанию")
    tune = json.loads((STUDIES / "filters" / "tuning.json").read_text(encoding="utf-8"))
    if tune.get("best"):
        bn = tune["best"]["name"]
        bpt = (np.nanmedian(subj_values(sel(ev, name=bn), "lag90_ms")), np.nanmedian(subj_values(sel(ev, name=bn), "jitter_px")))
        ax.scatter(*bpt, s=140, marker="D", color=TEAL, edgecolor="k", zorder=5, label="подобрано на отдельных данных")
    ax.set_xlabel("время до 90 % скачка, мс")
    ax.set_ylabel("остаточное дрожание, px")
    ax.set_title("Компромисс «дрожание — время реакции» (каждая точка — набор параметров)")
    ax.legend(fontsize=8, ncol=2)
    save(fig, GROUP, "pareto", num="37", title="Диаграмма Парето: дрожание и время реакции",
         purpose="Выбор параметров фильтра", data=src, n_obs=f"{len(pts)} конфигураций × {nsub}",
         result="параметры по умолчанию лежат близко к фронту" if _near_front(d, front) else "параметры по умолчанию не на фронте",
         limits="медианы по «испытуемым» оценки", **common)

    # 38 — частота кадров и переменный интервал
    Fp = rows("filters", "fps")
    if Fp:
        fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.0))
        fpsv = sorted({r["fps"] for r in sel(Fp, jitter_ms=0.0)})
        for m in METHODS:
            for ax, key in zip(axs[:2], ("jitter_px", "lag90_ms")):
                med = [np.nanmedian(subj_values(sel(Fp, method=m, fps=f, jitter_ms=0.0), key)) for f in fpsv]
                ax.plot(fpsv, med, "-o", ms=3.5, color=COLORS[m], label=NAMES[m])
            jm = sorted({r["jitter_ms"] for r in sel(Fp, fps=30.0)})
            med = [np.nanmedian(subj_values(sel(Fp, method=m, fps=30.0, jitter_ms=j), "lag90_ms")) for j in jm]
            axs[2].plot(jm, med, "-o", ms=3.5, color=COLORS[m], label=NAMES[m])
        axs[0].set_xlabel("частота кадров, кадр/с")
        axs[0].set_ylabel("остаточное дрожание, px")
        axs[1].set_xlabel("частота кадров, кадр/с")
        axs[1].set_ylabel("время до 90 % скачка, мс")
        axs[2].set_xlabel("СКО интервала между кадрами, мс (30 кадр/с)")
        axs[2].set_ylabel("время до 90 % скачка, мс")
        axs[0].legend(fontsize=8)
        fig.suptitle("Поведение фильтров при разной и переменной частоте кадров", fontweight="bold")
        for f in (10, 30, 60):
            REG.num(f"fps{f}_oe_lag", np.nanmedian(subj_values(sel(Fp, method="one_euro", fps=float(f), jitter_ms=0.0), "lag90_ms")))
            REG.num(f"fps{f}_oe_jit", np.nanmedian(subj_values(sel(Fp, method="one_euro", fps=float(f), jitter_ms=0.0), "jitter_px")))
        save(fig, GROUP, "fps", num="38", title="Сравнение фильтров при различной частоте кадров",
             purpose="Корректность учёта реального Δt", data=[path("filters", "fps.csv")], n_obs=f"7 частот + 5 уровней × {nsub}",
             result=f"One Euro: 10 кадр/с — {REG.numbers['fps10_oe_lag']} мс, 60 кадр/с — {REG.numbers['fps60_oe_lag']} мс",
             limits="20 скачков на условие", **common)

    # 38c — проверка подобранных параметров на независимых «испытуемых»
    if tune.get("best"):
        from studies.stats import paired

        bn = tune["best"]["name"]
        a = per_subject(sel(ev, name="one_euro+stab"), "lag90_ms")
        b = per_subject(sel(ev, name=bn), "lag90_ms")
        aj = per_subject(sel(ev, name="one_euro+stab"), "jitter_px")
        bj = per_subject(sel(ev, name=bn), "jitter_px")
        ss = [s for s in a if s in b]
        pl = paired([a[s] for s in ss], [b[s] for s in ss])
        pj = paired([aj[s] for s in ss], [bj[s] for s in ss])
        fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.0))
        for ax, (x0, x1), lab in ((axs[0], ([a[s] for s in ss], [b[s] for s in ss]), "время до 90 % скачка, мс"),
                                  (axs[1], ([aj[s] for s in ss], [bj[s] for s in ss]), "остаточное дрожание, px")):
            for u, v in zip(x0, x1):
                ax.plot([0, 1], [u, v], color=GRAPHITE, alpha=0.35, lw=0.8)
            ax.scatter(np.zeros(len(x0)), x0, color=ORANGE, s=14)
            ax.scatter(np.ones(len(x1)), x1, color=TEAL, s=14)
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["по умолчанию", f"подобрано\n({tune['best']['min_cutoff']} Гц, β={tune['best']['beta']})"])
            ax.set_ylabel(lab)
        fig.suptitle(f"Параметры, подобранные на 10 других «испытуемых», на {len(ss)} оценочных (парно)",
                     fontweight="bold")
        REG.num("tune_lag_default", pl["median_a"])
        REG.num("tune_lag_tuned", pl["median_b"])
        REG.num("tune_jit_default", pj["median_a"])
        REG.num("tune_jit_tuned", pj["median_b"])
        save(fig, GROUP, "tuning_check", num="38c", title="Проверка параметров One Euro, подобранных на выделенных данных",
             purpose="Можно ли уменьшить время реакции без роста дрожания", data=src + [path("filters", "tuning.json")],
             n_obs=f"{len(ss)} пар", result=f"lag90 {pl['median_a']:.0f} → {pl['median_b']:.0f} мс (p = {pl['p']:.2g}); "
                                           f"дрожание {pj['median_a']:.1f} → {pj['median_b']:.1f} px (p = {pj['p']:.2g})",
             limits="подбор на TUNE_SEEDS, проверка на EVAL_SEEDS; параметры программы по умолчанию не изменялись", **common)


def _near_front(d, front) -> bool:
    lag, jit = d
    return any(abs(l - lag) <= 34 and j <= jit <= j * 1.15 for l, j in front)
