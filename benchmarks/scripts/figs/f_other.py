"""Рисунки 39–55 и дополнительные: моргание, производительность, устойчивость, абляция."""
from __future__ import annotations

import json

import numpy as np

from .data import ROOT, STUDIES, col, path, per_subject, rows, sel, subj_values
from .style import (BLUE, BURGUNDY, COLORS, GRAPHITE, LIGHTBLUE, MEASURED, NAVY, ORANGE, REG, TEAL, errbar, med_ci,
                    plt, save)


# ============================================================================== моргание
def blink() -> None:
    G = "blink"
    S = rows("blink", "schemes")
    if not S:
        return
    nsub = len({r["seed"] for r in S})
    common = dict(n_rep=f"{nsub} «испытуемых»")
    # суммарные ложные срабатывания на естественных морганиях и точный 95 % интервал Пуассона
    from gazemouse.research.metrics import poisson_rate_ci

    for s_, lv_, tag in (("blink", "individual", "blink"), ("blink", "adaptive", "blinkA"), ("blink", "fixed", "blinkF"),
                         ("wink", "individual", "wink"), ("panel", "individual", "panel")):
        sub = sel(S, scheme=s_, levels=lv_)
        n_fp = int(np.nansum(col(sub, "fp_natural")))
        mins = float(np.nansum(col(sub, "natural_min")))
        lo_, hi_ = poisson_rate_ci(n_fp, mins)
        REG.num(f"fpnat_{tag}_n", n_fp, 0)
        REG.num(f"fpnat_{tag}_min", mins, 0)
        REG.num(f"fpnat_{tag}_hi", hi_, 3)
        REG.num(f"fpnat_{tag}_nblinks", np.nansum(col(sub, "natural_blinks")), 0)

    # 39 — EAR во времени, 46 — состояния автомата
    T = rows("blink", "trace")
    gt = json.loads((STUDIES / "blink" / "trace_gt.json").read_text(encoding="utf-8"))
    lv = rows("blink", "levels")
    if T:
        t = col(T, "t")
        fig, ax = plt.subplots(figsize=(10.4, 3.8))
        ax.plot(t, col(T, "ear_r"), color=BLUE, lw=1.0, label="EAR правого глаза")
        ax.plot(t, col(T, "ear_l"), color=ORANGE, lw=1.0, label="EAR левого глаза")
        for g in gt:
            ax.axvspan(g["t0"], g["t_end"], color=LIGHTBLUE, alpha=0.35)
            ax.text((g["t0"] + g["t_end"]) / 2, ax.get_ylim()[1] if False else np.nanmax(col(T, "ear_r")) * 1.02,
                    g["kind"], ha="center", fontsize=7, color=NAVY, rotation=0)
        l0 = lv[0]
        for v, c, lab in ((l0["open_r"], GRAPHITE, "уровень «открыт» (калибровка)"), (l0["closed_r"], BURGUNDY, "уровень «закрыт»")):
            ax.axhline(v, color=c, ls=":", lw=1, label=lab)
        ax.set_xlabel("время, с")
        ax.set_ylabel("EAR")
        ax.set_title("EAR во времени; голубые полосы — намеренные жесты по сценарию")
        ax.legend(fontsize=8, ncol=4, loc="lower left")
        save(fig, G, "ear_time", num="39", title="Изменение EAR левого и правого глаза во времени",
             purpose="Вид сигнала и намеренных жестов", data=[path("blink", "trace.csv")], n_obs=f"{len(T)} кадров",
             n_rep="1 «испытуемый» (пример)", result="естественные моргания короче и не достигают длительности жестов",
             limits="EAR вычислен по ориентирам симулятора")
        states = ["OPEN", "CLOSING", "CLOSED", "OPENING", "GESTURE_CANDIDATE", "CONFIRMED", "COOLDOWN", "TRACKING_LOST"]
        st = [r["state"] for r in T]
        idx = [states.index(s) if s in states else -1 for s in st]
        fig, ax = plt.subplots(figsize=(10.4, 3.6))
        ax.step(t, idx, where="post", color=NAVY, lw=1.2)
        for g in gt:
            ax.axvspan(g["t0"], g["t_end"], color=LIGHTBLUE, alpha=0.35)
        ax.set_yticks(range(len(states)))
        ax.set_yticklabels(states, fontsize=8)
        ax.set_xlabel("время, с")
        ax.set_title("Переходы конечного автомата распознавания моргания")
        save(fig, G, "fsm_timeline", num="46", title="Временная диаграмма переходов конечного автомата",
             purpose="Проверка логики состояний", data=[path("blink", "trace.csv")], n_obs=f"{len(T)} кадров",
             n_rep="1 «испытуемый» (пример)", result="каждый жест: CLOSING → CLOSED → OPENING → CONFIRMED/COOLDOWN",
             limits="пример")

    # 40 — индивидуальные уровни и пороги
    if lv:
        fig, ax = plt.subplots(figsize=(9.4, 4.0))
        order = np.argsort(col(lv, "open_r"))
        x = np.arange(len(lv))
        o, c_ = col(lv, "open_r")[order], col(lv, "closed_r")[order]
        ax.vlines(x, c_, o, color=GRAPHITE, lw=1)
        ax.scatter(x, o, color=BLUE, s=16, label="EAR открытого глаза")
        ax.scatter(x, c_, color=BURGUNDY, s=16, label="EAR закрытого глаза")
        ax.scatter(x, c_ + 0.4 * (o - c_), marker="_", s=90, color=ORANGE, label="порог закрытия (40 %)")
        ax.scatter(x, c_ + 0.6 * (o - c_), marker="_", s=90, color=TEAL, label="порог открытия (60 %)")
        ax.set_xlabel("«испытуемые» (по возрастанию EAR открытого глаза)")
        ax.set_ylabel("EAR (правый глаз)")
        ax.set_title("Индивидуальные уровни EAR и пороги после калибровки моргания")
        ax.legend(fontsize=8, ncol=2)
        REG.num("ear_open_min", float(np.nanmin(o)), 3)
        REG.num("ear_open_max", float(np.nanmax(o)), 3)
        save(fig, G, "thresholds", num="40", title="Индивидуальные пороги открытия и закрытия глаз",
             purpose="Почему единый порог EAR непригоден", data=[path("blink", "levels.csv")], n_obs=f"{len(lv)}",
             result=f"EAR открытого глаза от {np.nanmin(o):.3f} до {np.nanmax(o):.3f}", **common,
             limits="разрез глаз варьируется параметрами симулятора")

    # 41 — длительности эпизодов
    D = rows("blink", "durations")
    if D:
        classes = ["natural", "double", "long", "partial_35", "asymmetric", "extra_long", "very_long"]
        lab = {"natural": "естественные", "double": "двойное (каждое)", "long": "длинное 0.9 с", "partial_35": "неполное 35 %",
               "asymmetric": "асимметричное", "extra_long": "очень длинное 2 с", "very_long": "> 3 с"}
        fig, ax = plt.subplots(figsize=(9.6, 4.2))
        data = [col(sel(D, **{"class": k}), "duration_ms") for k in classes]
        data = [d[np.isfinite(d)] for d in data]
        keep = [i for i, d in enumerate(data) if len(d)]
        parts = ax.violinplot([data[i] for i in keep], positions=range(len(keep)), showmedians=True, widths=0.8)
        for b in parts["bodies"]:
            b.set_facecolor(BLUE)
            b.set_alpha(0.5)
        ax.set_yscale("log")
        ax.axhline(320, color=BURGUNDY, ls="--", lw=1)
        ax.text(len(keep) - 0.5, 330, "граница естественного 320 мс", color=BURGUNDY, fontsize=8, ha="right")
        ax.set_xticks(range(len(keep)))
        ax.set_xticklabels([lab[classes[i]] for i in keep], rotation=15)
        ax.set_ylabel("измеренная длительность эпизода, мс")
        ax.set_title("Длительность эпизодов закрытия глаз по классам (измерено автоматом)")
        nat = data[0]
        REG.num("natural_p95_ms", np.percentile(nat, 95) if len(nat) else np.nan, 0)
        save(fig, G, "durations", num="41", title="Распределение продолжительности естественных и намеренных морганий",
             purpose="Разделимость естественных и намеренных морганий", data=[path("blink", "durations.csv")],
             n_obs=f"{len(D)} эпизодов", result=f"P95 естественных — {REG.numbers.get('natural_p95_ms')} мс", **common,
             limits="распределение естественных морганий задано симулятором (логнормальное, медиана 150 мс)")

    # 42 — матрица ошибок
    C = sel(rows("blink", "confusion"), scheme="blink")
    if C:
        gk = ["long", "extra_long", "double", "very_long", "wink_left", "wink_right", "partial_35", "partial_55",
              "asymmetric", "face_lost", "degraded", "естественное/нет"]
        acts = ["left_click", "right_click", "double_click", "toggle_pause", "none"]
        M = np.array([[sum(r["n"] for r in C if r["gesture"] == g and r["detected"] == a) for a in acts] for g in gk], float)
        tot = M.sum(axis=1, keepdims=True)
        frac = np.divide(M, tot, out=np.zeros_like(M), where=tot > 0)
        fig, ax = plt.subplots(figsize=(8.2, 6.4))
        im = ax.imshow(frac, cmap="cividis", vmin=0, vmax=1, aspect="auto")
        for i in range(len(gk)):
            for j in range(len(acts)):
                if M[i, j]:
                    ax.text(j, i, f"{int(M[i, j])}", ha="center", va="center", fontsize=8,
                            color="white" if frac[i, j] < 0.6 else "black")
        ax.set_xticks(range(len(acts)))
        ax.set_xticklabels(["левый", "правый", "двойной", "пауза", "нет действия"])
        ax.set_yticks(range(len(gk)))
        ax.set_yticklabels(gk, fontsize=8.5)
        ax.set_xlabel("распознанное действие")
        ax.set_ylabel("жест по сценарию")
        ax.grid(False)
        ax.set_title("Матрица ошибок, схема «моргание» (числа — события)")
        fig.colorbar(im, ax=ax, label="доля строки")
        save(fig, G, "confusion", num="42", title="Матрица ошибок классификации жестов",
             purpose="Какие жесты с чем путаются", data=[path("blink", "confusion.csv")], n_obs=f"{int(M.sum())} событий",
             result=_conf_text(gk, acts, M), **common, limits="«естественное/нет» — срабатывания вне окон жестов")

    # 43 — ложные срабатывания от границы длительности
    W = rows("blink", "sweep")
    nat = sel(W, param="natural_max_ms")
    if nat:
        vs = sorted({r["value"] for r in nat})
        fig, ax = plt.subplots(figsize=(7.8, 4.2))
        mfp = np.array([np.nanmean(col([r for r in nat if r["value"] == v], "fp_per_min_natural")) for v in vs])
        rec = np.array([np.nanmean(col([r for r in nat if r["value"] == v], "recall")) for v in vs])
        ax.plot(vs, mfp * 10, "-o", color=BURGUNDY, ms=4, label="ложные срабатывания за 10 мин (среднее)")
        ax.set_xlabel("граница естественного моргания, мс")
        ax.set_ylabel("ложных срабатываний за 10 мин", color=BURGUNDY)
        ax2 = ax.twinx()
        ax2.plot(vs, rec * 100, "-s", color=NAVY, ms=4, label="полнота намеренных жестов")
        ax2.set_ylabel("полнота, %", color=NAVY)
        ax2.set_ylim(0, 100)
        ax2.spines["right"].set_visible(True)
        ax.axvline(320, color=GRAPHITE, ls=":", lw=1)
        ax.set_title("Ложные срабатывания на естественных морганиях и граница длительности")
        i320 = vs.index(320.0) if 320.0 in vs else None
        if i320 is not None:
            REG.num("fp10_at320", mfp[i320] * 10, 2)
            REG.num("recall_at320", rec[i320] * 100)
        REG.num("fp10_at200", mfp[0] * 10, 2)
        save(fig, G, "fp_vs_threshold", num="43", title="Зависимость числа ложных срабатываний от порога длительности моргания",
             purpose="Выбор границы естественного моргания", data=[path("blink", "sweep.csv")],
             n_obs=f"{len(vs)} значений × {nsub} × 3 мин", result=f"200 мс: {mfp[0] * 10:.2f}, 320 мс: "
                                                                  f"{(mfp[i320] * 10 if i320 is not None else np.nan):.2f} в 10 мин",
             **common, limits="полнота — по всем жестам схемы «моргание», включая трудные (неполное закрытие и т. п.)")

    # 44 — четыре схемы (для «моргания» — два способа задания порогов)
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.2))
    variants = [("blink", "individual", "blink", "моргание,\nкалибр.\nпороги"),
                ("blink", "adaptive", "blinkA", "моргание,\nадаптив.\nпороги"),
                ("wink", "individual", "wink", "подмиги-\nвание"), ("panel", "individual", "panel", "панель"),
                ("dwell", "—", "dwell", "удержание\nвзгляда")]
    for k, (key, lab) in enumerate((("recall", "полнота намеренных действий, %"), ("fp_per_min_natural", "ложных срабатываний в минуту"))):
        for i, (s_, lv, tag, _l) in enumerate(variants):
            v = [x * (100 if key == "recall" else 1) for x in subj_values(sel(S, scheme=s_, levels=lv), key)]
            errbar(axs[k], [i], [v], COLORS[s_] if tag != "blinkA" else GRAPHITE)
            REG.num(f"scheme_{tag}_{key[:3]}", np.nanmedian(v), 2)
        axs[k].set_xticks(range(len(variants)))
        axs[k].set_xticklabels([v[3] for v in variants], fontsize=8.5)
        axs[k].set_ylabel(lab)
    fig.suptitle("Схемы управления (медиана, 95 % ДИ)", fontweight="bold")
    save(fig, G, "schemes", num="44", title="Сравнение четырёх схем управления морганием",
         purpose="Выбор схемы", data=[path("blink", "schemes.csv")], n_obs=f"{nsub} × 5",
         result=", ".join(f"{v[3].replace(chr(10), ' ')}: {REG.numbers[f'scheme_{v[2]}_rec']} % / "
                          f"{REG.numbers[f'scheme_{v[2]}_fp_']} в мин" for v in variants),
         **common, limits="для «удержания взгляда» отрицательный участок — просмотр экрана со сменой точки через 0.25–0.8 с")

    # 45 — P/R/F1 от порога закрытия
    cf = sel(W, param="close_fraction")
    if cf:
        vs = sorted({r["value"] for r in cf})
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        for key, c, lab in (("precision", NAVY, "точность"), ("recall", ORANGE, "полнота"), ("f1", TEAL, "F1")):
            m_ = [np.nanmean(col([r for r in cf if r["value"] == v], key)) for v in vs]
            ax.plot(vs, np.array(m_) * 100, "-o", color=c, ms=4, label=lab)
            for v, mv in zip(vs, m_):
                REG.num(f"cf{int(round(v * 100))}_{key}", mv * 100)
        for v in vs:
            REG.num(f"cf{int(round(v * 100))}_fpn", float(np.nansum(col([r for r in cf if r["value"] == v], "fp_natural"))), 0)
        ax.axvline(0.4, color=GRAPHITE, ls=":", lw=1)
        ax.set_xlabel("порог закрытия (доля диапазона EAR)")
        ax.set_ylabel("%")
        ax.set_ylim(0, 105)
        ax.set_title("Precision, Recall и F1 от порога закрытия (схема «моргание»)")
        ax.legend()
        save(fig, G, "prf_vs_threshold", num="45", title="Зависимость Precision, Recall и F1 от параметров детектора",
             purpose="Чувствительность к порогу закрытия", data=[path("blink", "sweep.csv")], n_obs=f"{len(vs)} × {nsub}",
             result="; ".join(f"порог {v:g}: P {REG.numbers[f'cf{int(round(v * 100))}_precision']} %, "
                              f"R {REG.numbers[f'cf{int(round(v * 100))}_recall']} %" for v in vs),
             **common, limits="порог открытия = порог закрытия + 0.2")

    # 41b — полнота по типам трудных жестов и пропуск кадров
    Cc = sel(rows("blink", "confusion"), scheme="blink")
    kinds = ["long", "partial_35", "partial_55", "asymmetric", "degraded", "face_lost"]
    exp = {"long": "left_click", "partial_35": "left_click", "partial_55": "left_click", "asymmetric": "left_click",
           "degraded": "left_click", "face_lost": "none"}
    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.0))
    share = []
    for k in kinds:
        tot = sum(r["n"] for r in Cc if r["gesture"] == k)
        ok = sum(r["n"] for r in Cc if r["gesture"] == k and r["detected"] == exp[k])
        share.append(ok / tot * 100 if tot else np.nan)
        REG.num(f"blink_ok_{k}", share[-1])
    axs[0].bar(range(len(kinds)), share, color=[NAVY, BLUE, LIGHTBLUE, TEAL, ORANGE, BURGUNDY])
    axs[0].set_xticks(range(len(kinds)))
    axs[0].set_xticklabels(["длинное", "неполн. 35 %", "неполн. 55 %", "асимметр.", "ухудш. ориент.", "потеря лица*"],
                           rotation=15)
    axs[0].set_ylabel("доля правильно обработанных, %")
    axs[0].set_title("Трудные случаи (* правильно — отмена жеста)")
    Dr = rows("blink", "drops")
    ps = sorted({r["drop_prob"] for r in Dr})
    for key, c, lab in (("recall", NAVY, "полнота"), ("precision", ORANGE, "точность")):
        axs[1].plot([p * 100 for p in ps], [np.nanmean(col(sel(Dr, drop_prob=p), key)) * 100 for p in ps], "-o", color=c, label=lab)
    axs[1].set_xlabel("доля потерянных кадров, %")
    axs[1].set_ylabel("%")
    axs[1].set_ylim(0, 105)
    axs[1].set_title("Пропуск кадров")
    axs[1].legend()
    save(fig, G, "hard_cases", num="41b", title="Неполное и асимметричное закрытие, потеря лица, ухудшение ориентиров, пропуск кадров",
         purpose="Границы применимости детектора", data=[path("blink", "confusion.csv"), path("blink", "drops.csv")],
         n_obs=f"6 жестов каждого вида × {nsub}", result=", ".join(f"{k}: {v:.0f} %" for k, v in zip(kinds, share)), **common,
         limits="неполное/асимметричное закрытие смоделировано глубиной закрытия век")


def _conf_text(gk, acts, M) -> str:
    out = []
    for i, g in enumerate(gk[:-1]):
        tot = M[i].sum()
        if tot:
            j = int(np.argmax(M[i]))
            out.append(f"{g} → {acts[j]} {M[i, j] / tot * 100:.0f} %")
    return "; ".join(out[:6])


# ============================================================================== производительность
def performance() -> None:
    G = "performance"
    P = STUDIES / "performance"
    pa = rows("performance", "per_frame_after")
    note = MEASURED
    if pa:
        stages = ["features", "quality", "regression", "filter", "gesture", "mouse", "snapshot"]
        lab = {"features": "признаки", "quality": "качество", "regression": "регрессия", "filter": "фильтр",
               "gesture": "жесты", "mouse": "событие мыши", "snapshot": "снимок для интерфейса"}
        # этапы «регрессия» и «фильтр» не выполняются в кадрах с закрытыми глазами — медиана по кадрам, где этап был
        med = [float(np.nanmedian(col(pa, s))) for s in stages]
        n_reg = int(np.sum(np.isfinite(col(pa, "regression"))))
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        ax.barh(range(len(stages)), med, color=[NAVY, BLUE, TEAL, ORANGE, BURGUNDY, GRAPHITE, LIGHTBLUE])
        for i, v in enumerate(med):
            ax.text(v, i, f" {v:.3f} мс", va="center", fontsize=8)
        ax.set_yticks(range(len(stages)))
        ax.set_yticklabels([lab[s] for s in stages])
        ax.set_xlabel("медианное время, мс на кадр (1280×720)")
        ax.set_title("Распределение вычислительного времени по этапам (MediaPipe исключён)")
        tot = np.median(col(pa, "total"))
        REG.num("perf_total_med", tot, 2)
        save(fig, G, "stages", num="47", title="Распределение вычислительного времени между компонентами",
             purpose="Узкие места конвейера (без MediaPipe)", data=[path("performance", "per_frame_after.csv")],
             n_obs=f"{len(pa)} кадров (регрессия и фильтр — {n_reg} кадров с открытыми глазами)", n_rep="1 прогон",
             dtype="измерение", note=note,
             result=f"всего {tot:.2f} мс на кадр; наибольший этап — {lab[stages[int(np.nanargmax(med))]]}",
             limits="MediaPipe и получение кадра с камеры не измерялись")
        # 49 — распределение времени обработки кадра
        tt = col(pa, "total")
        fig, ax = plt.subplots(figsize=(7.8, 4.0))
        ax.hist(tt, bins=60, color=BLUE, alpha=0.85, edgecolor="white")
        for q, c in ((50, NAVY), (90, TEAL), (95, ORANGE), (99, BURGUNDY)):
            v = np.percentile(tt, q)
            ax.axvline(v, color=c, ls="--", lw=1.2)
            ax.text(v, ax.get_ylim()[1] * (0.95 - q / 400), f" p{q} {v:.2f}", color=c, fontsize=8)
            REG.num(f"perf_p{q}", v, 2)
        ax.set_xlabel("время обработки кадра (без MediaPipe), мс")
        ax.set_ylabel("число кадров")
        ax.set_title("Распределение времени обработки кадра, 1280×720")
        save(fig, G, "frame_time_hist", num="49", title="Распределение времени обработки кадра (медиана, p90, p95, p99)",
             purpose="Хвосты распределения задержки", data=[path("performance", "per_frame_after.csv")],
             n_obs=f"{len(tt)} кадров", n_rep="1 прогон", dtype="измерение", note=note,
             result=f"p50 {np.percentile(tt, 50):.2f}, p99 {np.percentile(tt, 99):.2f} мс", limits="без MediaPipe")

    ra = P / "resolution_before_after.json"
    if ra.exists():
        R = json.loads(ra.read_text(encoding="utf-8"))
        res = ["640x480", "1280x720", "1920x1080"]
        fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0))
        w = 0.38
        for k, (tag, c, lab) in enumerate((("before", GRAPHITE, "до (INTER_AREA)"), ("after", ORANGE, "после (INTER_LINEAR)"))):
            axs[0].bar(np.arange(3) + (k - 0.5) * w, [R[f"{r}_{tag}"]["snapshot"] for r in res], w, color=c, label=lab)
            axs[1].bar(np.arange(3) + (k - 0.5) * w, [R[f"{r}_{tag}"]["total"] for r in res], w, color=c, label=lab)
        for ax, t in zip(axs, ("снимок для интерфейса, мс", "всего на кадр (без MediaPipe), мс")):
            ax.set_xticks(range(3))
            ax.set_xticklabels(res)
            ax.set_ylabel(t)
            ax.legend(fontsize=8)
        fig.suptitle("До и после оптимизации построения изображения для интерфейса (медианы)", fontweight="bold")
        REG.num("opt_1080_before", R["1920x1080_before"]["total"], 2)
        REG.num("opt_1080_after", R["1920x1080_after"]["total"], 2)
        save(fig, G, "before_after", num="55", title="Производительность до и после оптимизации подготовки изображения",
             purpose="Эффект замены INTER_AREA на INTER_LINEAR", data=[path("performance", "resolution_before_after.json")],
             n_obs="600 кадров на столбец", n_rep="1 прогон", dtype="измерение", note=note,
             result=f"1920×1080: {R['1920x1080_before']['total']:.2f} → {R['1920x1080_after']['total']:.2f} мс",
             limits="«до» воспроизведено подменой метода интерполяции только в замере")
        # 48 — разрешение
        fig, ax = plt.subplots(figsize=(7.6, 4.0))
        stages = ["features", "regression", "filter", "gesture", "quality", "snapshot"]
        bottom = np.zeros(3)
        for s, c in zip(stages, [NAVY, BLUE, TEAL, ORANGE, BURGUNDY, LIGHTBLUE]):
            v = np.array([R[f"{r}_after"].get(s, 0.0) for r in res])
            ax.bar(range(3), v, bottom=bottom, color=c, label=s)
            bottom += v
        ax.errorbar(range(3), [R[f"{r}_after"]["total"] for r in res],
                    yerr=[[0] * 3, [R[f"{r}_after"]["total_p95"] - R[f"{r}_after"]["total"] for r in res]], fmt="ko", ms=3,
                    capsize=3, label="всего: медиана и p95")
        ax.set_xticks(range(3))
        ax.set_xticklabels(res)
        ax.set_ylabel("мс на кадр")
        ax.set_title("Время обработки и разрешение кадра (MediaPipe исключён)")
        ax.legend(fontsize=7.5, ncol=2)
        for r in res:
            REG.num(f"res_{r}_total", R[f"{r}_after"]["total"], 2)
            REG.num(f"res_{r}_p95", R[f"{r}_after"]["total_p95"], 2)
            REG.num(f"res_{r}_before", R[f"{r}_before"]["total"], 2)
        save(fig, G, "resolution", num="48", title="Зависимость производительности от разрешения входного кадра",
             purpose="Масштабирование нагрузки", data=[path("performance", "resolution_before_after.json")],
             n_obs="600 кадров на разрешение", n_rep="1 прогон", dtype="измерение", note=note,
             result=", ".join(f"{r}: {R[f'{r}_after']['total']:.2f} мс" for r in res), limits="без MediaPipe")

    # 50, 51, 53 — двухчасовой тест
    soak = _soak(ROOT / "benchmarks" / "results" / "soak_20261214_162410" / "soak.csv")
    soak2 = _soak(ROOT / "benchmarks" / "results" / "soak_20261214_183124" / "soak.csv")
    if soak:
        t = np.array(soak["elapsed_min"])
        fig, ax = plt.subplots(figsize=(8.6, 3.6))
        ax.plot(t, soak["fps"], color=NAVY, lw=1.2)
        ax.set_ylim(28, 31)
        ax.set_xlabel("время, мин")
        ax.set_ylabel("кадр/с")
        ax.set_title("Частота обработки в двухчасовом тесте (замер раз в минуту)")
        save(fig, G, "soak_fps", num="50", title="Изменение FPS во времени", purpose="Стабильность частоты",
             data=["benchmarks/results/soak_20261214_162410/soak.csv"], n_obs=f"{len(t)} замеров", n_rep="1 прогон 2 ч",
             dtype="измерение", note=note + "; синтетический поток",
             result=f"медиана {np.median(soak['fps']):.1f}, минимум {np.min(soak['fps']):.2f} кадр/с", limits="детектор — симулятор")
        fig, ax = plt.subplots(figsize=(8.6, 3.6))
        ax.plot(t, soak["rss_mb"], color=BURGUNDY, lw=1.4, label="2 ч, коммит 8f8c279")
        if soak2:
            ax.plot(soak2["elapsed_min"], soak2["rss_mb"], color=TEAL, lw=1.4, label="30 мин, итоговая версия")
        ax.set_xlabel("время, мин")
        ax.set_ylabel("RSS процесса, МБ")
        ax.set_title("Потребление оперативной памяти")
        ax.legend()
        save(fig, G, "soak_memory", num="51", title="Изменение потребления оперативной памяти",
             purpose="Поиск утечек памяти", data=["benchmarks/results/soak_20261214_162410/soak.csv"],
             n_obs=f"{len(t)} замеров", n_rep="2 прогона", dtype="измерение", note=note + "; синтетический поток",
             result=f"{soak['rss_mb'][0]:.1f} → {soak['rss_mb'][-1]:.1f} МБ за 2 ч", limits="RSS по /proc/self/statm")
        fig, axs = plt.subplots(3, 1, figsize=(9.4, 6.6), sharex=True)
        axs[0].plot(t, soak["proc_median_ms"], color=NAVY, label="медиана")
        axs[0].plot(t, soak["proc_p95_ms"], color=ORANGE, label="p95")
        axs[0].set_ylabel("обработка, мс")
        axs[0].legend(fontsize=8)
        axs[1].plot(t, soak["frame_age_ms"], color=TEAL)
        axs[1].set_ylabel("возраст кадра, мс")
        axs[2].plot(t, soak["dropped"], color=BURGUNDY)
        axs[2].set_ylabel("пропущено кадров\n(нарастающим итогом)")
        axs[2].set_xlabel("время, мин")
        axs[0].set_title("Двухчасовое испытание стабильности (синтетический поток 640×480, 30 кадр/с)")
        save(fig, G, "soak_2h", num="53", title="Результаты двухчасового испытания стабильности",
             purpose="Отсутствие накопления задержки", data=["benchmarks/results/soak_20261214_162410/soak.csv"],
             n_obs=f"{len(t)} замеров", n_rep="1 прогон", dtype="измерение", note=note + "; синтетический поток",
             result=f"время обработки без тренда, возраст кадра ≈ {np.median(soak['frame_age_ms']):.2f} мс",
             limits="версия конвейера коммита 8f8c279; без MediaPipe и камеры")
    rt = rows("performance", "realtime_cpu")
    if rt:
        fig, ax = plt.subplots(figsize=(8.6, 3.6))
        ax.plot(col(rt, "t_s"), col(rt, "cpu_pct"), color=ORANGE, lw=1.2)
        ax.set_xlabel("время, с")
        ax.set_ylabel("загрузка процессора, % одного ядра")
        ax.set_title("Загрузка процессора процессом (синтетический источник с отрисовкой, 30 кадр/с)")
        REG.num("cpu_pct_median", np.median(col(rt, "cpu_pct")))
        save(fig, G, "cpu", num="52", title="Изменение загрузки процессора", purpose="Нагрузка на ЦП",
             data=[path("performance", "realtime_cpu.csv")], n_obs=f"{len(rt)} замеров", n_rep="1 прогон",
             dtype="измерение", note=note, result=f"медиана {np.median(col(rt, 'cpu_pct')):.0f} % одного ядра",
             limits="включает отрисовку синтетического кадра; без MediaPipe")
    lat = rows("performance", "latency_vs_fps")
    if lat:
        fps = sorted({r["fps_target"] for r in lat})
        fig, ax = plt.subplots(figsize=(7.8, 4.0))
        age = [np.median(col(sel(lat, fps_target=f), "frame_age_ms")) for f in fps]
        proc = [np.median(col(sel(lat, fps_target=f), "proc_median_ms")) for f in fps]
        for f, p_, a_ in zip(fps, proc, age):
            REG.num(f"lat_fps{f:.0f}", p_ + a_, 2)
        ax.bar(range(len(fps)), proc, color=NAVY, label="обработка (медиана)")
        ax.bar(range(len(fps)), age, bottom=proc, color=LIGHTBLUE, label="возраст кадра")
        ax.set_xticks(range(len(fps)))
        ax.set_xticklabels([f"{f:.0f}" for f in fps])
        ax.set_xlabel("частота поступления кадров, кадр/с")
        ax.set_ylabel("внутренняя задержка, мс")
        ax.set_title("Внутренняя задержка и частота кадров (без MediaPipe и камеры)")
        ax.legend()
        save(fig, G, "latency_vs_fps", num="54", title="Зависимость задержки от частоты поступления кадров",
             purpose="Нет ли накопления задержки при высокой частоте", data=[path("performance", "latency_vs_fps.csv")],
             n_obs=f"{len(lat)} замеров", n_rep="1 прогон на частоту", dtype="измерение", note=note,
             result=f"от {min(p + a for p, a in zip(proc, age)):.2f} до {max(p + a for p, a in zip(proc, age)):.2f} мс",
             limits="сквозная задержка «глаз → курсор» не измерялась")


def _soak(p):
    import csv

    if not p.exists():
        return None
    out = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k, v in r.items():
                try:
                    out.setdefault(k, []).append(float(v))
                except ValueError:
                    out.setdefault(k, []).append(v)
    return out


# ============================================================================== устойчивость
def robustness() -> None:
    G = "robustness"
    N = rows("robustness", "noise")
    if not N:
        return
    nsub = len({r["seed"] for r in N})
    common = dict(n_rep=f"{nsub} «испытуемых»")
    ks = sorted({r["noise_mult"] for r in N})
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.0))
    succ = [np.mean([r["calibrated"] and r["attempts"] == 1 for r in sel(N, noise_mult=k)]) * 100 for k in ks]
    succ3 = [np.mean([r["calibrated"] for r in sel(N, noise_mult=k)]) * 100 for k in ks]
    axs[0].plot(ks, succ, "-o", color=NAVY, label="с первой попытки")
    axs[0].plot(ks, succ3, "-s", color=TEAL, label="за 3 попытки")
    axs[0].set_ylabel("успешных калибровок, %")
    axs[0].set_ylim(0, 105)
    axs[0].legend(fontsize=8)
    for ax, key, lab in ((axs[1], "err_median", "медианная ошибка, px"), (axs[2], "jitter_px", "дрожание после фильтра, px")):
        st = [med_ci(subj_values(sel(N, noise_mult=k), key)) for k in ks]
        m, lo, hi = map(np.array, zip(*st))
        ax.plot(ks, m, "-o", color=ORANGE)
        ax.fill_between(ks, lo, hi, color=ORANGE, alpha=0.2)
        ax.set_ylabel(lab)
    for ax in axs:
        ax.set_xlabel("множитель шума ориентиров")
    fig.suptitle("Шум координат ориентиров (калибровка и работа при одном уровне шума)", fontweight="bold")
    for k, s1, s3 in zip(ks, succ, succ3):
        REG.num(f"noise{k:g}_calib1", s1)
        REG.num(f"noise{k:g}_calib3", s3)
    save(fig, G, "noise", num="R1", title="Устойчивость к шуму координат ориентиров", purpose="Предел работоспособности",
         data=[path("robustness", "noise.csv")], n_obs=f"{len(ks)} уровней × {nsub}",
         result=", ".join(f"×{k:g}: калибровка {s:.0f} %" for k, s in zip(ks, succ3)), **common,
         limits="ошибка и дрожание — только для успешно откалиброванных")

    O = rows("robustness", "outliers")
    ps = sorted({r["outlier_prob"] for r in O})
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.0))
    for v, c in (("стабилизатор", ORANGE), ("без проверки выбросов", GRAPHITE)):
        for ax, key, lab in ((axs[0], "false_jumps_per_min", "скачков > 100 px на фиксации в минуту"),
                             (axs[1], "err_median", "медианная ошибка, px")):
            st = [med_ci(subj_values(sel(O, outlier_prob=p, variant=v), key)) for p in ps]
            m, lo, hi = map(np.array, zip(*st))
            ax.plot(np.array(ps) * 100, m, "-o", color=c, label=v)
            ax.fill_between(np.array(ps) * 100, lo, hi, color=c, alpha=0.15)
            ax.set_ylabel(lab)
            ax.set_xlabel("доля кадров с выбросом ориентиров радужки, %")
    axs[0].legend(fontsize=8)
    fig.suptitle("Одиночные выбросы ориентиров (6–14 px в кадре камеры)", fontweight="bold")
    j0 = np.nanmedian(subj_values(sel(O, outlier_prob=ps[-1], variant="стабилизатор"), "false_jumps_per_min"))
    j1 = np.nanmedian(subj_values(sel(O, outlier_prob=ps[-1], variant="без проверки выбросов"), "false_jumps_per_min"))
    REG.num("outlier10_jumps_stab", j0)
    REG.num("outlier10_jumps_nostab", j1)
    save(fig, G, "outliers", num="R2", title="Устойчивость к единичным выбросам", purpose="Эффект проверки выбросов",
         data=[path("robustness", "outliers.csv")], n_obs=f"{len(ps)} уровней × 2 × {nsub}",
         result=f"при 10 % выбросов: {j0:.1f} против {j1:.1f} скачков в минуту", **common,
         limits="скачок — изменение выхода > 100 px между соседними кадрами на фиксации")

    Dr = rows("robustness", "drops")
    ps = sorted({r["drop_prob"] for r in Dr})
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 3.8))
    for ax, key, lab in ((axs[0], "err_median", "медианная ошибка, px"), (axs[1], "lag90_ms", "время до 90 % скачка, мс"),
                         (axs[2], "time_in_R60", "доля времени в цели R = 60 px")):
        st = [med_ci(subj_values(sel(Dr, drop_prob=p), key)) for p in ps]
        m, lo, hi = map(np.array, zip(*st))
        for p_, mv in zip(ps, m):
            REG.num(f"drop{int(round(p_ * 100))}_{key}", mv, 2 if key == "time_in_R60" else 1)
        ax.plot(np.array(ps) * 100, m, "-o", color=NAVY)
        ax.fill_between(np.array(ps) * 100, lo, hi, color=NAVY, alpha=0.15)
        ax.set_xlabel("потерянных кадров, %")
        ax.set_ylabel(lab)
    fig.suptitle("Потеря кадров", fontweight="bold")
    save(fig, G, "frame_loss", num="R3", title="Устойчивость к потерям кадров", purpose="Работа при нестабильной камере",
         data=[path("robustness", "drops.csv")], n_obs=f"{len(ps)} уровней × {nsub}",
         result="; ".join(f"{p_ * 100:g} % потерь: ошибка {REG.numbers[f'drop{int(round(p_ * 100))}_err_median']} px, "
                          f"lag90 {REG.numbers[f'drop{int(round(p_ * 100))}_lag90_ms']} мс" for p_ in ps), **common,
         limits="кадры теряются независимо")

    A = rows("robustness", "absence")
    ds = sorted({r["absence_s"] for r in A})
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    for key, c, lab in (("recovery_ms", TEAL, "90 % пути к новому положению"),
                        ("stay50_ms", GRAPHITE, "больше не отходит дальше 50 px (строгий критерий)")):
        if key not in (A[0] if A else {}):
            continue
        st = [med_ci(subj_values(sel(A, absence_s=d), key)) for d in ds]
        m, lo, hi = map(np.array, zip(*st))
        ax.errorbar(ds, m, yerr=[m - lo, hi - m], fmt="-o", color=c, capsize=3, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(ds)
    ax.set_xticklabels([f"{d:g}" for d in ds])
    ax.set_xlabel("длительность отсутствия лица, с")
    ax.set_ylabel("время после возвращения лица, мс")
    ax.set_title("Восстановление после потери лица (медиана, 95 % ДИ)")
    ax.legend(fontsize=8)
    stale = np.mean(col(A, "stale_frames"))
    REG.num("recovery_median", np.nanmedian(col(A, "recovery_ms")), 0)
    for d in ds:
        REG.num(f"recovery_{d:g}s", np.nanmedian(subj_values(sel(A, absence_s=d), "recovery_ms")), 0)
        REG.num(f"recovery_{d:g}s_p90", np.nanpercentile(col(sel(A, absence_s=d), "recovery_ms"), 90), 0)
    if A and "stay50_ms" in A[0]:
        REG.num("stay50_median", np.nanmedian(col(A, "stay50_ms")), 0)
    REG.num("stale_frames_mean", stale, 2)
    save(fig, G, "recovery", num="R4", title="Восстановление после потери отслеживания и длительного отсутствия лица",
         purpose="Поведение после возвращения лица", data=[path("robustness", "absence.csv")],
         n_obs=f"{len(ds)} длительностей × {nsub}", result=f"медиана {np.nanmedian(col(A, 'recovery_ms')):.0f} мс; "
                                                         f"кадров у старой цели после возвращения: {stale:.1f}", **common,
         limits="за время отсутствия взгляд переходит к новой цели; восстановление — 90 % пути от старой точки "
                "к установившемуся положению; строгий критерий 50 px чувствителен к остаточному дрожанию")

    Mf = rows("robustness", "misfix")
    ks = sorted({r["misfixated_points"] for r in Mf})
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    errbar(ax, range(len(ks)), [subj_values(sel(Mf, misfixated_points=k), "err_median") for k in ks], BURGUNDY)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels([f"{int(k)}" for k in ks])
    ax.set_xlabel("калибровочных точек с ошибкой фиксации 100 px (из 9)")
    ax.set_ylabel("медианная ошибка, px (95 % ДИ)")
    ax.set_title("Ошибки пользователя при калибровке")
    for k in ks:
        REG.num(f"misfix{int(k)}", np.nanmedian(subj_values(sel(Mf, misfixated_points=k), "err_median")))
    save(fig, G, "calibration_errors", num="R5", title="Устойчивость к калибровочным ошибкам",
         purpose="Влияние невнимательной калибровки", data=[path("robustness", "misfix.csv")],
         n_obs=f"{len(ks)} уровней × {nsub}", result=", ".join(f"{int(k)}: {REG.numbers[f'misfix{int(k)}']} px" for k in ks),
         **common, limits="калибровка не обнаруживает такие точки автоматически")

    Dt = rows("robustness", "drift")
    mins = sorted({r["minute"] for r in Dt})
    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    for v, c in (("C + этап головы", NAVY), ("C без этапа головы", ORANGE), ("B", BLUE)):
        st = [med_ci(subj_values(sel(Dt, minute=mm, variant=v), "err_median")) for mm in mins]
        m, lo, hi = map(np.array, zip(*st))
        ax.plot(mins, m, "-o", color=c, label=v, ms=4)
        ax.fill_between(mins, lo, hi, color=c, alpha=0.15)
        REG.num(f"drift10_{v[:1]}{'0' if 'без' in v else ''}", m[-1])
    ax.set_xlabel("время после калибровки, мин")
    ax.set_ylabel("медианная ошибка, px")
    ax.set_title("Медленный дрейф позы: pitch +0.5°/мин, y +2 мм/мин, z +4 мм/мин")
    ax.legend()
    save(fig, G, "drift", num="R6", title="Устойчивость к медленному дрейфу признаков (изменение посадки)",
         purpose="Когда нужна повторная калибровка", data=[path("robustness", "drift.csv")],
         n_obs=f"{len(mins)} замеров × 3 × {nsub}", result=f"через 10 мин: C + этап {REG.numbers.get('drift10_C')} px, "
                                                          f"без этапа {REG.numbers.get('drift10_C0')} px, B {REG.numbers.get('drift10_B')} px",
         **common, limits="дрейф моделирует «оседание» в кресле")


# ============================================================================== абляция
def ablation() -> None:
    G = "ablation"
    A = rows("ablation", "configs")
    if not A:
        return
    nsub = len({r["seed"] for r in A})
    common = dict(n_rep=f"{nsub} «испытуемых» (парно)", data=[path("ablation", "configs.csv")])
    seq = [c for c in dict.fromkeys(r["config"] for r in A if r["group"] == "seq")]
    loo = [c for c in dict.fromkeys(r["config"] for r in A if r["group"] == "loo")]
    keys = [("err_median", "медианная статическая ошибка, px"), ("time_in_R60", "доля времени в цели R = 60 px"),
            ("jitter_px", "остаточное дрожание, px"), ("lag90_ms", "время до 90 % скачка, мс")]
    fig, axs = plt.subplots(2, 2, figsize=(12.0, 7.4))
    for ax, (k, lab) in zip(axs.ravel(), keys):
        vals = [subj_values(sel(A, config=c), k) for c in seq]
        errbar(ax, range(len(seq)), vals, BLUE)
        ax.set_xticks(range(len(seq)))
        ax.set_xticklabels([c.split(":")[0] for c in seq])
        ax.set_ylabel(lab)
        if k == "err_median":
            ax.set_yscale("log")
    fig.suptitle("Последовательное добавление компонентов A → G (медиана, 95 % ДИ)", fontweight="bold")
    for c in seq:
        tag = c.split(":")[0]
        for k, _ in keys:
            REG.num(f"abl_{tag}_{k}", np.nanmedian(subj_values(sel(A, config=c), k)), 2 if k == "time_in_R60" else 1)
    save(fig, G, "sequence", num="A1", title="Абляция: последовательное добавление компонентов",
         purpose="Вклад каждого компонента", n_obs=f"{len(seq)} конфигураций × {nsub}",
         result="; ".join(f"{c.split(':')[0]} {REG.numbers[f'abl_{c.split(chr(58))[0]}_err_median']} px" for c in seq),
         limits="32 цели при непрерывных движениях головы; одинаковые данные для всех конфигураций", **common)

    # A2 — исключение по одному компоненту: парные разности с G
    from studies.stats import holm, paired

    full = "G: полная система (программа)"
    pg = per_subject(sel(A, config=full), "err_median")
    rows_ = []
    for c in loo:
        pc = per_subject(sel(A, config=c), "err_median")
        ss = [s for s in pg if s in pc]
        rows_.append((c, paired([pg[s] for s in ss], [pc[s] for s in ss])))
    adj = holm([r[1]["p"] for r in rows_])
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    y = np.arange(len(rows_))
    d = np.array([r[1]["median_diff"] for r in rows_])
    lo = np.array([r[1]["diff_ci95"][0] for r in rows_])
    hi = np.array([r[1]["diff_ci95"][1] for r in rows_])
    ax.barh(y, d, color=[BURGUNDY if v > 0 else TEAL for v in d], alpha=0.85)
    ax.errorbar(d, y, xerr=[d - lo, hi - d], fmt="none", ecolor="k", capsize=3)
    ax.axvline(0, color=GRAPHITE, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0].replace("G ", "") for r in rows_], fontsize=8.5)
    ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel("изменение медианной ошибки относительно G, px (> 0 — хуже)")
    for yi, (c, r), p in zip(y, rows_, adj):
        ax.text(ax.get_xlim()[1], yi, f"  p(Холм)={p:.1g}", va="center", fontsize=7.5)
    ax.set_title("Исключение одного компонента из полной системы (парная разность, 95 % ДИ)")
    for (c, r), p in zip(rows_, adj):
        REG.num("loo_" + c.replace(" ", "_")[:40], r["median_diff"])
        REG.num("loop_" + c.replace(" ", "_")[:40], p, 4)
    save(fig, G, "leave_one_out", num="A2", title="Абляция: исключение по одному компоненту",
         purpose="Какие компоненты дают измеримое улучшение", n_obs=f"{len(loo)} конфигураций × {nsub} пар",
         result="; ".join(f"{c.replace('G ', '')}: {r['median_diff']:+.0f} px (p_Холм={p:.2g})" for (c, r), p in zip(rows_, adj)),
         limits="критерий Уилкоксона, поправка Холма; единица — «испытуемый»", **common)

    # A3 — вычислительная стоимость
    fig, ax = plt.subplots(figsize=(9.0, 4.0))
    allc = seq + loo
    cost = [np.nanmedian(col(sel(A, config=c), "cost_us")) for c in allc]
    ax.barh(range(len(allc)), cost, color=[BLUE] * len(seq) + [GRAPHITE] * len(loo))
    ax.set_yticks(range(len(allc)))
    ax.set_yticklabels(allc, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("признаки + регрессия + фильтр, мкс на кадр")
    ax.set_title("Вычислительные затраты конфигураций")
    save(fig, G, "cost", num="A3", title="Абляция: вычислительные затраты", purpose="Цена компонентов",
         n_obs=f"{len(allc)} конфигураций", result=f"от {min(cost):.0f} до {max(cost):.0f} мкс на кадр",
         limits="замер в Python на этой машине", dtype="измерение и синтетические", **common)
