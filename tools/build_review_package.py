"""Сборка комплекта для независимой проверки (раздел 32 ТЗ) в каталог REVIEW_PACKAGE/.

    python tools/build_review_package.py              # запускает тесты, собирает все 10 файлов
    python tools/build_review_package.py --junit report.xml   # использовать готовый отчёт pytest

Комплект формируется из зафиксированного состояния репозитория (HEAD) и не хранится в Git:
он содержит архив самого репозитория и историю коммитов.

Нужны: git, pandoc (для .docx), python-docx, openpyxl, PySide6 (PDF со снимками).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

BASE = "1d37b1e"
BRANCH_DEFAULT = "feature/gaze-mouse-v2"
SOURCE_SUFFIXES = {".py", ".bat", ".sh", ".spec", ".toml", ".yml", ".yaml", ".cfg", ".ini"}
SOURCE_NAMES = {"requirements.txt", "requirements-dev.txt", ".gitignore", ".gitattributes"}


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True,
                          encoding="utf-8").stdout


def latest(pattern: str) -> Path | None:
    c = sorted((ROOT / "benchmarks" / "results").glob(pattern))
    return c[-1] if c else None


# ---------------------------------------------------------------------------------------------
def run_tests(out_xml: Path) -> None:
    env = dict(os.environ, QT_QPA_PLATFORM=os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={out_xml}"], cwd=ROOT, env=env)


def parse_junit(path: Path) -> list[dict]:
    rows = []
    for tc in ET.parse(path).getroot().iter("testcase"):
        status, msg = "пройден", ""
        for tag, st in (("failure", "не пройден"), ("error", "ошибка"), ("skipped", "пропущен")):
            el = tc.find(tag)
            if el is not None:
                status, msg = st, (el.get("message") or "")[:300]
        cls = tc.get("classname", "")
        rows.append({"file": cls.replace(".", "/") + ".py" if cls else "", "test": tc.get("name", ""),
                     "status": status, "time_s": float(tc.get("time", 0) or 0), "message": msg})
    return rows


# ---------------------------------------------------------------------------------------------
def commits(base: str) -> list[dict]:
    out = []
    fmt = "%H%x1f%h%x1f%ad%x1f%an%x1f%s%x1f%b%x1e"
    for rec in git("log", "--reverse", f"--format={fmt}", "--date=iso", f"{base}..HEAD").split("\x1e"):
        rec = rec.strip("\n")
        if not rec:
            continue
        h, short, date, author, subj, body = (rec.split("\x1f") + [""] * 6)[:6]
        stat = git("show", "--shortstat", "--format=", h).strip()
        out.append({"hash": h, "short": short, "date": date, "author": author, "subject": subj,
                    "body": body.strip(), "stat": stat})
    return out


def write_git_history(path: Path, branch: str, base: str) -> list[dict]:
    cs = commits(base)
    b = io.StringIO()
    w = b.write
    w("ИСТОРИЯ ИЗМЕНЕНИЙ GIT — Gaze Mouse 2.0\n")
    w(f"Сформировано: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
    try:
        remote = git("remote", "get-url", "origin").strip()
    except subprocess.CalledProcessError:
        remote = "(не настроен)"
    w(f"Удалённый репозиторий: {remote}\n")
    w(f"Ветка разработки: {branch} (локальная, не опубликована)\n")
    w(f"Текущий HEAD: {git('rev-parse', 'HEAD').strip()}\n\n")
    w("ИСХОДНОЕ СОСТОЯНИЕ (ветка main до начала работы)\n")
    w(git("log", "--format=  %H  %ad  %an%n    %s", "--date=iso", base))
    w("\n")
    w(f"НОВЫЕ ЛОКАЛЬНЫЕ КОММИТЫ ({len(cs)})\n")
    for i, c in enumerate(cs, 1):
        w(f"\n{i}. {c['hash']}\n   Дата: {c['date']}   Автор: {c['author']}\n   {c['subject']}\n")
        if c["body"]:
            for line in c["body"].splitlines():
                w(f"   {line}\n")
        if c["stat"]:
            w(f"   Изменения: {c['stat']}\n")
    w("\nИТОГ ОТНОСИТЕЛЬНО ИСХОДНОГО КОММИТА\n")
    w("  " + git("diff", "--shortstat", f"{base}..HEAD").strip() + "\n")
    w("\nПубликация: изменения не отправлены в удалённый репозиторий (git push не выполнялся).\n"
      "Принудительный push и сброс истории не выполнялись.\n")
    path.write_text(b.getvalue(), encoding="utf-8")
    return cs


# ---------------------------------------------------------------------------------------------
def write_sources(path: Path) -> int:
    files = [f for f in git("ls-files").splitlines()
             if (Path(f).suffix in SOURCE_SUFFIXES or Path(f).name in SOURCE_NAMES)
             and not f.startswith(("benchmarks/", "docs/"))]
    total = 0
    parts = []
    for f in files:
        text = (ROOT / f).read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        parts.append((f, text))
        total += text.count("\n") + 1
    b = io.StringIO()
    b.write("ИСХОДНЫЙ КОД ПРОЕКТА Gaze Mouse 2.0\n")
    b.write(f"Состояние: {git('rev-parse', 'HEAD').strip()} · файлов: {len(parts)} · строк: {total}\n")
    b.write("Включены собственные исходные файлы и конфигурации из Git; не включены окружение .venv, сторонние "
            "библиотеки, модель MediaPipe, персональные данные, кэши, документация и результаты замеров.\n\n")
    b.write("СОДЕРЖАНИЕ\n")
    for f, t in parts:
        b.write(f"  {f}  ({t.count(chr(10)) + 1} строк)\n")
    for f, t in parts:
        b.write("\n\n" + "=" * 100 + f"\n# ФАЙЛ: {f}\n" + "=" * 100 + "\n")
        b.write(t if t.endswith("\n") else t + "\n")
    path.write_text(b.getvalue(), encoding="utf-8")
    return len(parts)


# ---------------------------------------------------------------------------------------------
def _xl_styles():
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    thin = Side(style="thin", color="A0A4AB")
    return {
        "head": Font(name="Arial", bold=True, color="FFFFFF", size=10),
        "head_fill": PatternFill("solid", fgColor="2F4F7F"),
        "body": Font(name="Arial", size=10),
        "bold": Font(name="Arial", size=10, bold=True),
        "title": Font(name="Arial", size=13, bold=True),
        "wrap": Alignment(wrap_text=True, vertical="top"),
        "border": Border(left=thin, right=thin, top=thin, bottom=thin),
        "yes": PatternFill("solid", fgColor="DCEFD9"),
        "part": PatternFill("solid", fgColor="FFF2CC"),
        "no": PatternFill("solid", fgColor="F8D7D4"),
    }


def _table(ws, header: list[str], rows: list[list], widths: list[int], start_row: int = 1, status_cols=()):
    st = _xl_styles()
    for j, h in enumerate(header, 1):
        c = ws.cell(row=start_row, column=j, value=h)
        c.font, c.fill, c.alignment, c.border = st["head"], st["head_fill"], st["wrap"], st["border"]
    for i, r in enumerate(rows, start_row + 1):
        for j, v in enumerate(r, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font, c.alignment, c.border = st["body"], st["wrap"], st["border"]
            if j in status_cols and isinstance(v, str):
                k = v.split()[0] if v else ""
                fill = {"да": st["yes"], "частично": st["part"], "нет": st["no"]}.get(k)
                if fill is not None:
                    c.fill = fill
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = w
    ws.freeze_panes = ws.cell(row=start_row + 1, column=1)


def _acc_text() -> str:
    d = ROOT / "benchmarks" / "results" / "gui_session_synthetic"
    for f in sorted(d.glob("accuracy_pointing_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        return (f"после фильтра попаданий в R = 60 px {_pct(r.get('gaze_filtered') or {})}, без фильтра "
                f"{_pct(r.get('gaze_raw') or {})} ({len(r.get('trials', []))} попыток, один синтетический «испытуемый»)")
    return "прогон протокола на синтетическом источнике не найден"


def _pct(block: dict) -> str:
    m = block.get("hit_rate_main") or {}
    rate, ci = m.get("rate"), m.get("ci95")
    if rate is None:
        return "—"
    s = f"{rate * 100:.0f} %"
    if ci:
        s += f" (95 % ДИ {ci[0] * 100:.0f}–{ci[1] * 100:.0f} %)"
    return s


def _perf_text() -> str:
    b, s = latest("pipeline_*/pipeline.json"), latest("soak_*/summary.json")
    parts = []
    if b:
        r = json.loads(b.read_text(encoding="utf-8"))
        rr = {x["resolution"]: x for x in r["resolutions"]}
        x = rr.get("1280×720") or r["resolutions"][0]
        parts.append(f"обработка кадра без MediaPipe ({x['resolution']}): медиана {x['median_ms']:.2f} мс, P95 {x['p95_ms']:.2f} мс")
    if s:
        r = json.loads(s.read_text(encoding="utf-8"))
        if "fps_median" in r:
            parts.append(f"длительный тест {r['hours']:.1f} ч (синтетический поток): медиана {r['fps_median']:.1f} кадр/с, "
                         f"обработка {r['proc_median_ms']:.2f} мс, память {r['rss_start_mb']:.1f} → {r['rss_end_mb']:.1f} МБ "
                         f"({r['rss_slope_mb_per_hour']:+.2f} МБ/ч)")
    return "; ".join(parts) or "замеры не найдены"


def write_requirements_xlsx(path: Path, tests_total: int) -> None:
    from openpyxl import Workbook

    import review.requirements as R

    acc, perf = _acc_text(), _perf_text()
    fill = lambda s: s.replace("{acc}", acc).replace("{perf}", perf).replace("{tests}", f"{tests_total} автоматических тестов")  # noqa: E731
    wb = Workbook()
    ws = wb.active
    ws.title = "Требования ЛКИ ГУАП"
    rows = [[i + 1, *[fill(v) if isinstance(v, str) else v for v in r]] for i, r in enumerate(R.LKI)]
    _table(ws, R.COLUMNS, rows, [5, 8, 34, 32, 42, 30, 36, 38, 30, 13, 14, 16, 16], status_cols=(10, 11, 12, 13))
    ws2 = wb.create_sheet("Подробные требования")
    rows = [[i + 1, *[fill(v) if isinstance(v, str) else v for v in r]] for i, r in enumerate(R.DETAIL)]
    _table(ws2, R.COLUMNS, rows, [5, 8, 40, 28, 40, 30, 34, 34, 30, 13, 14, 16, 16], status_cols=(10, 11, 12, 13))
    ws3 = wb.create_sheet("Критерии готовности (р. 33)")
    rows = [[i + 1, *r] for i, r in enumerate(R.READINESS)]
    _table(ws3, ["№", "Критерий", "Реализовано", "Проверено автоматически", "Проверено на реальном оборудовании",
                 "Подтверждено пользовательским испытанием"], rows, [5, 52, 14, 34, 30, 22], status_cols=(3, 4, 5, 6))
    n = len(rows) + 1
    ws3.cell(row=n + 2, column=2, value="Итого «да» в столбце «Реализовано»:")
    ws3.cell(row=n + 2, column=3, value=f'=COUNTIF(C2:C{n},"да")')
    ws3.cell(row=n + 3, column=2, value="Итого «нет» в столбце «Подтверждено пользовательским испытанием»:")
    ws3.cell(row=n + 3, column=3, value=f'=COUNTIF(F2:F{n},"нет")')
    ws4 = wb.create_sheet("Легенда")
    legend = [
        ["Реализовано", "Функция есть в программе и доступна пользователю"],
        ["Проверено автоматически", "Проверено автоматическими тестами, симулятором, виртуальным дисплеем или инструментами замеров"],
        ["Проверено на реальном оборудовании", "Проверено с реальной веб-камерой, реальной ОС и мышью; «частично (Xvfb)» — только виртуальный X-сервер"],
        ["Подтверждено пользовательским испытанием", "Подтверждено испытанием с участием людей по протоколам разделов 24–25"],
        ["Синтетический", "Получено на геометрическом симуляторе пользователя; не является оценкой реальной точности"],
        ["Источник", f"Состояние репозитория {git('rev-parse', '--short', 'HEAD').strip()}, {time.strftime('%Y-%m-%d')}"],
    ]
    _table(ws4, ["Термин", "Значение"], legend, [36, 110])
    wb.save(path)


def write_results_xlsx(path: Path, tests: list[dict]) -> None:
    from openpyxl import Workbook

    st = _xl_styles()
    wb = Workbook()
    ws = wb.active
    ws.title = "Сводка"
    ws["A1"] = "Результаты тестирования Gaze Mouse 2.0"
    ws["A1"].font = st["title"]
    ws["A2"] = f"Состояние {git('rev-parse', '--short', 'HEAD').strip()}, сформировано {time.strftime('%Y-%m-%d %H:%M')}"
    ws["A2"].font = st["body"]
    n = len(tests) + 1
    summary = [
        ["Автоматических тестов всего", f"=COUNTA('Автотесты'!B2:B{n})"],
        ["Пройдено", f"=COUNTIF('Автотесты'!C2:C{n},\"пройден\")"],
        ["Не пройдено / ошибка", f"=COUNTIF('Автотесты'!C2:C{n},\"не пройден\")+COUNTIF('Автотесты'!C2:C{n},\"ошибка\")"],
        ["Пропущено", f"=COUNTIF('Автотесты'!C2:C{n},\"пропущен\")"],
        ["Суммарное время, с", f"=SUM('Автотесты'!D2:D{n})"],
    ]
    for i, (k, v) in enumerate(summary, 4):
        ws.cell(row=i, column=1, value=k).font = st["bold"]
        ws.cell(row=i, column=2, value=v).font = st["body"]
    ws.cell(row=8, column=2).number_format = "0.0"
    checks = [
        ["Автоматические тесты (pytest)", "Linux x86_64, Python 3.13.18; повторно Python 3.12.3 с версиями requirements.txt", "см. строки выше", "проверено автоматически"],
        ["Самопроверка python -m gazemouse selftest", "Linux; окружение start.sh; сборка PyInstaller (Linux)", "пройдена", "проверено автоматически"],
        ["start.sh с нуля", "Ubuntu 24.04, Python 3.12.3, каталог «/tmp/Проверка Gaze Mouse»", "окружение и зависимости установлены; модель не скачалась (HTTP 403 сети среды), выдано сообщение", "проверено автоматически"],
        ["Сборка PyInstaller", "Linux, каталог с кириллицей и пробелами", "собрана, selftest и интерфейс запускаются", "проверено автоматически"],
        ["Обход интерфейса и снимки экранов", "Xvfb 1920×1080, синтетический источник", "все экраны, 36 снимков", "проверено автоматически"],
        ["Длительный тест ≥ 2 ч", "синтетический поток 30 кадр/с, симулятор детектора", "см. лист «Длительный тест»", "проверено автоматически"],
        ["Профилирование конвейера", "синтетические кадры 640×480 … 1920×1080, без MediaPipe", "см. лист «Производительность»", "проверено автоматически"],
        ["Протоколы точности и моргания", "интерфейс, синтетический источник", "см. лист «Протоколы (синтетика)»", "проверено автоматически"],
        ["Вычислительные эксперименты", "геометрический симулятор, 4–6 «испытуемых»", "см. листы «Эксп.»", "проверено автоматически"],
        ["Windows: start.bat, SendInput, сборка exe", "—", "не выполнялось", "не проверено"],
        ["Реальная веб-камера и MediaPipe", "—", "не выполнялось (нет камеры и модели)", "не проверено"],
        ["Испытания с людьми (разделы 24, 25)", "—", "не проводились", "не проверено"],
        ["Сквозная задержка «глаз → курсор»", "—", "не измерялась (нужна высокоскоростная съёмка)", "не проверено"],
    ]
    ws.cell(row=11, column=1, value="Статусы проверок").font = st["title"]
    _table(ws, ["Проверка", "Среда", "Результат", "Статус"], checks, [44, 52, 60, 26], start_row=12)
    ws.freeze_panes = None

    wt = wb.create_sheet("Автотесты")
    _table(wt, ["Файл", "Тест", "Результат", "Время, с", "Сообщение"],
           [[t["file"], t["test"], t["status"], round(t["time_s"], 3), t["message"]] for t in tests], [32, 60, 14, 10, 60])

    b = latest("pipeline_*/pipeline.json")
    wp = wb.create_sheet("Производительность")
    if b:
        r = json.loads(b.read_text(encoding="utf-8"))
        wp["A1"] = f"Детектор: {r['detector']}. {r['note']}"
        wp["A2"] = "Оборудование: " + ", ".join(f"{k}={v}" for k, v in r["hardware"].items())
        rows = []
        for x in r["resolutions"]:
            for k, v in x.items():
                if k in ("convert", "mediapipe") and r["detector"].startswith("симулятор"):
                    continue                       # этапы детектора MediaPipe не выполнялись
                if isinstance(v, dict) and "median_ms" in v:
                    rows.append([x["resolution"], k, round(v["median_ms"], 4), round(v["p95_ms"], 4), round(v["max_ms"], 4)])
        ui = r.get("ui") or {}
        for k in ("ui_tick", "ui_paint_diagnostics"):
            if k in ui:
                rows.append([ui.get("window", ""), k, round(ui[k]["median_ms"], 3), round(ui[k]["p95_ms"], 3), round(ui[k]["max_ms"], 3)])
        _table(wp, ["Разрешение", "Этап", "Медиана, мс", "P95, мс", "Максимум, мс"], rows, [16, 26, 14, 14, 14], start_row=4)
        wp.cell(row=len(rows) + 6, column=1, value="Получение кадра с камеры: " + r.get("camera_read", "")).font = st["body"]
        wp.cell(row=len(rows) + 7, column=1, value="MediaPipe: не измерялось (модель недоступна в среде); этап «snapshot» — "
                                                   "построение снимка состояния и уменьшенного изображения для интерфейса.").font = st["body"]
    s = latest("soak_*/soak.csv")
    wsk = wb.create_sheet("Длительный тест")
    if s:
        with open(s, encoding="utf-8") as f:
            data = list(csv.reader(f))
        summ = s.parent / "summary.json"
        if summ.exists():
            js = json.loads(summ.read_text(encoding="utf-8"))
            wsk["A1"] = "Итог: " + json.dumps(js, ensure_ascii=False)[:1500]
        _table(wsk, data[0], [[_num(v) for v in row] for row in data[1:]], [12] * len(data[0]), start_row=3)

    e = latest("synthetic_*/experiments.json")
    if e:
        ex = json.loads(e.read_text(encoding="utf-8"))
        for title, key, cols in (
                ("Эксп. модели", "models_summary", ["model", "points", "median", "mean", "n"]),
                ("Эксп. голова", "head_summary", ["variant", "condition", "median", "mean", "n"]),
                ("Эксп. фильтры", "filters", ["filter", "jitter_px", "lag50_ms", "lag90_ms", "overshoot_pct", "settle_ms", "accuracy_px", "cpu_us_per_sample"]),
                ("Эксп. моргание", "blink_thresholds", ["mode", "natural_max_ms", "false_clicks", "minutes", "false_per_10min", "recall"])):
            w = wb.create_sheet(title)
            w["A1"] = ex.get("note", "") + f" Запуск {ex.get('started', '')}, длительность {ex.get('duration_s', 0):.0f} с."
            rows = [[_round(x.get(c)) for c in cols] for x in ex.get(key, [])]
            _table(w, cols, rows, [26] + [14] * (len(cols) - 1), start_row=3)

    wpr = wb.create_sheet("Протоколы (синтетика)")
    d = ROOT / "benchmarks" / "results" / "gui_session_synthetic"
    rows = []
    for f in sorted(d.glob("accuracy_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        for key in ("gaze_raw", "gaze_filtered", "cursor"):
            blk = r.get(key)
            if not blk:
                continue
            es = blk.get("stats") or {}
            for h in blk.get("hit_rates") or []:
                rows.append([f.name, key, h.get("radius"), _round(h.get("rate")),
                             "–".join(f"{v:.3f}" for v in (h.get("ci95") or [])),
                             _round(es.get("median")), _round(es.get("mean")), _round(es.get("p95"))])
    _table(wpr, ["Файл", "Сигнал", "Радиус, px", "Доля попаданий", "95 % ДИ", "Медиана, px", "Средняя, px", "P95, px"],
           rows, [34, 16, 12, 16, 22, 14, 14, 14])
    r0 = len(rows) + 4
    for f in sorted(d.glob("blink_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        c = r.get("classification", {})
        wpr.cell(row=r0, column=1, value=f"{f.name}: TP {c.get('tp')}, FP {c.get('fp')}, FN {c.get('fn')}, TN {c.get('tn')}, "
                                         f"precision {c.get('precision')}, recall {c.get('recall')}, F1 {c.get('f1')}; "
                                         f"ложных кликов {r.get('false_clicks_negative')} за {r.get('negative_time_min', 0):.1f} мин")
        r0 += 1
    wpr.cell(row=r0 + 1, column=1, value="Синтетический источник: это проверка работы протоколов, а не результат испытаний.")
    wb.save(path)


def _num(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() and "." not in v else f
    except (TypeError, ValueError):
        return v


def _round(v):
    return round(v, 4) if isinstance(v, float) else v


# ---------------------------------------------------------------------------------------------
def write_screenshots_pdf(path: Path) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QMarginsF, QRectF, Qt
    from PySide6.QtGui import QFont, QImage, QPageLayout, QPageSize, QPainter, QPdfWriter
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    shots = ROOT / "docs" / "screenshots"
    manifest = json.loads((shots / "manifest.json").read_text(encoding="utf-8"))
    pdf = QPdfWriter(str(path))
    pdf.setResolution(150)
    pdf.setPageLayout(QPageLayout(QPageSize(QPageSize.A4), QPageLayout.Landscape, QMarginsF(12, 12, 12, 12),
                                  QPageLayout.Millimeter))
    pdf.setTitle("Gaze Mouse 2.0 — скриншоты интерфейса")
    pdf.setCreator("tools/build_review_package.py")
    p = QPainter(pdf)
    W, H = pdf.width(), pdf.height()

    def text(rect, s, size, bold=False, flags=Qt.AlignLeft | Qt.AlignTop | Qt.TextWordWrap):
        f = QFont("DejaVu Sans")
        f.setStyleHint(QFont.SansSerif)
        f.setPointSizeF(size)
        f.setBold(bold)
        p.setFont(f)
        p.drawText(rect, flags, s)

    text(QRectF(0, H * 0.18, W, 120), "Gaze Mouse 2.0", 30, True, Qt.AlignHCenter | Qt.AlignTop)
    text(QRectF(0, H * 0.30, W, 100), "Скриншоты интерфейса", 20, False, Qt.AlignHCenter | Qt.AlignTop)
    text(QRectF(W * 0.12, H * 0.45, W * 0.76, H * 0.45),
         "Реальные снимки окон работающей программы (не макеты), сделанные инструментом tools/make_screenshots.py.\n\n"
         "Среда: Linux, виртуальный дисплей Xvfb 1920×1080, Qt xcb. Веб-камеры в среде разработки не было, поэтому "
         "источник кадров — синтетический «виртуальный пользователь» (схематичное лицо на изображении камеры); "
         "системная мышь заменена тестовым бэкендом. Все числа на снимках получены на синтетическом источнике и "
         "не являются результатами испытаний.\n\n"
         f"Состояние репозитория: {git('rev-parse', '--short', 'HEAD').strip()}, {time.strftime('%Y-%m-%d')}. "
         f"Снимков: {len(manifest)}.", 12)
    for i, m in enumerate(manifest, 1):
        pdf.newPage()
        text(QRectF(0, 0, W, 60), f"{i}. {m['caption']}", 13, True)
        text(QRectF(0, H - 34, W, 34), f"Файл: docs/screenshots/{m['file']}", 8, False, Qt.AlignRight | Qt.AlignBottom)
        img = QImage(str(shots / m["file"]))
        if img.isNull():
            continue
        box = QRectF(0, 70, W, H - 70 - 40)
        k = min(box.width() / img.width(), box.height() / img.height())
        w, h = img.width() * k, img.height() * k
        r = QRectF(box.x() + (box.width() - w) / 2, box.y() + (box.height() - h) / 2, w, h)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(r, img)
        p.setPen(Qt.gray)
        p.drawRect(r)
        p.setPen(Qt.black)
    p.end()
    return len(manifest)


# ---------------------------------------------------------------------------------------------
def _reference_docx(tmp: Path) -> Path:
    ref = tmp / "reference.docx"
    ref.write_bytes(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                                   check=True, capture_output=True).stdout)
    from docx import Document
    from docx.shared import Cm, Pt, RGBColor

    d = Document(str(ref))
    for name, size, bold in (("Normal", 11, False), ("Body Text", 11, False), ("First Paragraph", 11, False),
                             ("Title", 24, True), ("Subtitle", 14, False), ("Heading 1", 16, True),
                             ("Heading 2", 13.5, True), ("Heading 3", 12, True), ("Compact", 11, False),
                             ("Author", 11, False), ("Date", 11, False)):
        try:
            s = d.styles[name]
        except KeyError:
            continue
        s.font.name = "Arial"
        s.font.size = Pt(size)
        s.font.bold = bold
        if name.startswith("Heading") or name == "Title":
            s.font.color.rgb = RGBColor(0x1F, 0x3A, 0x60)
        rpr = s.element.get_or_add_rPr()
        fonts = rpr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rFonts")
        if fonts is not None:
            for a in ("ascii", "hAnsi", "cs", "eastAsia"):
                fonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}" + a, "Arial")
    for sec in d.sections:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.0)
        sec.top_margin = sec.bottom_margin = Cm(2.0)
    d.save(str(ref))
    return ref


def _postprocess_docx(path: Path) -> None:
    """Рамки таблиц, шрифт кода, A4 и поля для всех разделов."""
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm

    d = Document(str(path))
    for t in d.tables:
        tblPr = t._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), "4")
            e.set(qn("w:color"), "8A8F98")
            b.append(e)
        tblPr.append(b)
    for sec in d.sections:
        sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
        sec.left_margin = sec.right_margin = Cm(2.0)
    d.save(str(path))


PAGE_BREAK = '\n\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n\n'


def _strip_md_links(text: str) -> str:
    # ссылки на другие файлы репозитория в Word не работают — оставляем только текст
    return re.sub(r"\[([^\]]+)\]\((?!https?://)[^)]+\)", r"\1", text)


def pandoc_docx(md: str, out: Path, title: str, subtitle: str, tmp: Path, resource: Path, toc: bool = True) -> None:
    src = tmp / (out.stem + ".md")
    meta = (f"---\ntitle: \"{title}\"\nsubtitle: \"{subtitle}\"\nauthor: \"ЛКИ ИШ ГУАП · Gaze Mouse 2.0\"\n"
            f"date: \"{time.strftime('%d.%m.%Y')}\"\nlang: ru-RU\n---\n\n")
    if toc:
        # статическое содержание: поле TOC Word заполняется только после «Обновить поле» и пусто в других программах
        items, in_code = [], False
        for line in md.splitlines():
            if line.startswith("```"):
                in_code = not in_code
            elif not in_code and line.startswith("# "):
                items.append(f"* **{line[2:].strip()}**")
            elif not in_code and line.startswith("## "):
                # «1. Заголовок» внутри пункта списка pandoc понял бы как вложенный нумерованный список
                items.append("    * " + re.sub(r"^(\d+)\.", r"\1\\.", line[3:].strip()))
        md = "**Содержание**\n\n" + "\n".join(items) + PAGE_BREAK + md
    src.write_text(meta + md, encoding="utf-8")
    cmd = ["pandoc", str(src), "-f", "markdown+tex_math_dollars", "-o", str(out), f"--reference-doc={_reference_docx(tmp)}",
           f"--resource-path={resource}"]
    subprocess.run(cmd, check=True, cwd=resource)
    _postprocess_docx(out)


GUIDE_IMAGES = {
    "## 2. Первый запуск": ["10_home_calibrated.png", "02_diagnostics.png"],
    "## 3. Калибровка": ["06_calib_points.png", "09_calib_results.png"],
    "## 4. Управление компьютером": ["13_control_screen.png", "14_control_panel.png"],
    "## 8. Точное наведение": ["16_magnifier.png"],
    "## 9. Виртуальная клавиатура": ["22_keyboard.png"],
    "## 10. Рисование": ["24_drawing.png"],
    "## 11. Демонстрации": ["18_demo_hub.png"],
    "## 12. Профили": ["27_profiles.png"],
    "## 13. Настройки и доступность": ["26_settings_interface.png", "36_home_contrast.png"],
    "## 14. Исследовательский режим": ["33_research.png"],
}


def write_user_guide(out: Path, tmp: Path) -> None:
    shots = ROOT / "docs" / "screenshots"
    caps = {m["file"]: m["caption"] for m in json.loads((shots / "manifest.json").read_text(encoding="utf-8"))}
    parts = []
    for name in ("installation_ru.md", "user_guide_ru.md", "calibration_ru.md", "troubleshooting_ru.md",
                 "accessibility_ru.md", "privacy_ru.md"):
        t = _strip_md_links((ROOT / "docs" / name).read_text(encoding="utf-8"))
        if name == "user_guide_ru.md":
            lines = []
            for line in t.splitlines():
                lines.append(line)
                for head, imgs in GUIDE_IMAGES.items():
                    if line.startswith(head):
                        for im in imgs:
                            if (shots / im).exists():
                                lines += ["", f"![{caps.get(im, im)}](screenshots/{im}){{width=16cm}}", ""]
            t = "\n".join(lines)
        t = t.replace("](../THIRD_PARTY_LICENSES.md)", "]")
        parts.append(t)
    pandoc_docx(PAGE_BREAK.join(parts), out, "Gaze Mouse 2.0", "Руководство пользователя: установка, калибровка, работа",
                tmp, ROOT / "docs")


def write_math(out: Path, tmp: Path) -> None:
    t = _strip_md_links((ROOT / "docs" / "mathematical_model_ru.md").read_text(encoding="utf-8"))
    t = re.sub(r"^# .*\n", "", t, count=1)
    pandoc_docx(t, out, "Математическая модель Gaze Mouse", "Методы определения точки взгляда и распознавания жестов",
                tmp, ROOT / "docs", toc=False)


# ---------------------------------------------------------------------------------------------
def write_report(path: Path, cs: list[dict], tests: list[dict], branch: str) -> None:
    t = (ROOT / "tools" / "review" / "report_template_ru.md").read_text(encoding="utf-8")
    ok = sum(1 for x in tests if x["status"] == "пройден")
    bad = sum(1 for x in tests if x["status"] in ("не пройден", "ошибка"))
    skip = sum(1 for x in tests if x["status"] == "пропущен")
    groups = {"A": [], "M": [], "D": [], "R": []}
    for line in git("diff", "--name-status", "-M", f"{BASE}..HEAD").splitlines():
        parts = line.split("\t")
        groups.setdefault(parts[0][0], []).append(parts[-1] if parts[0][0] != "R" else f"{parts[1]} → {parts[2]}")
    files = []
    for k, title in (("A", "Созданы"), ("M", "Изменены"), ("R", "Переименованы"), ("D", "Удалены")):
        if groups.get(k):
            files.append(f"**{title} ({len(groups[k])}):** " + ", ".join(f"`{f}`" for f in sorted(groups[k])))
    clines = ["| № | Хеш | Дата | Содержание |", "|---|---|---|---|"]
    for i, c in enumerate(cs, 1):
        clines.append(f"| {i} | `{c['hash']}` | {c['date'][:16]} | {c['subject']} ({c['stat']}) |")
    rep = {"{{BASE}}": BASE, "{{BRANCH}}": branch, "{{DATE}}": time.strftime("%d.%m.%Y"),
           "{{TESTS_TOTAL}}": str(len(tests)),
           "{{TESTS_SUMMARY}}": f"{len(tests)} автоматических тестов: пройдено {ok}, не пройдено {bad}, пропущено {skip}",
           "{{DIFFSTAT}}": git("diff", "--shortstat", f"{BASE}..HEAD").strip(),
           "{{FILES}}": "\n\n".join(files), "{{COMMITS}}": "\n".join(clines)}
    for k, v in rep.items():
        t = t.replace(k, v)
    path.write_text(t, encoding="utf-8")


def write_audit(path: Path) -> None:
    t = (ROOT / "docs" / "audit_initial.md").read_text(encoding="utf-8")
    head = (f"> Аудит выполнен до изменения кода, на исходном коммите `{BASE}` ветки `main` репозитория "
            "ulyan17/gaze-mouse. Тот же документ находится в репозитории: `docs/audit_initial.md`.\n\n")
    lines = t.splitlines(keepends=True)
    path.write_text(lines[0] + "\n" + head + "".join(lines[1:]), encoding="utf-8")


def write_zip(path: Path) -> None:
    data = subprocess.run(["git", "archive", "--format=zip", "--prefix=gaze-mouse/", "HEAD"], cwd=ROOT, check=True,
                          capture_output=True).stdout
    path.write_bytes(data)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None


# ---------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "REVIEW_PACKAGE"))
    ap.add_argument("--junit", help="готовый отчёт pytest (JUnit XML); без него тесты запускаются")
    ap.add_argument("--branch", default=None)
    a = ap.parse_args()
    if git("status", "--porcelain", "--untracked-files=no").strip():
        print("ВНИМАНИЕ: в рабочем дереве есть незафиксированные изменения — комплект отражает HEAD, а не их.")
    branch = a.branch or git("rev-parse", "--abbrev-ref", "HEAD").strip() or BRANCH_DEFAULT
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    tmp = Path(tempfile.mkdtemp(prefix="gm_review_"))
    junit = Path(a.junit) if a.junit else tmp / "junit.xml"
    if not a.junit:
        print("запуск автоматических тестов…")
        run_tests(junit)
    tests = parse_junit(junit)
    print(f"тестов: {len(tests)}")
    write_audit(out / "01_Аудит_исходного_проекта.md")
    cs = write_git_history(out / "09_История_изменений_Git.txt", branch, BASE)
    write_report(out / "02_Отчет_о_доработках.md", cs, tests, branch)
    write_requirements_xlsx(out / "03_Соответствие_техническому_заданию.xlsx", len(tests))
    n = write_sources(out / "04_Исходный_код_проекта.txt")
    print(f"исходных файлов: {n}")
    k = write_screenshots_pdf(out / "05_Скриншоты_интерфейса.pdf")
    print(f"снимков в PDF: {k}")
    write_results_xlsx(out / "06_Результаты_тестирования.xlsx", tests)
    write_math(out / "07_Математическая_модель.docx", tmp)
    write_user_guide(out / "08_Руководство_пользователя.docx", tmp)
    write_zip(out / "10_Gaze_Mouse_полный_комплект.zip")
    shutil.copy2(ROOT / "README.md", out / "README.md")
    shutil.rmtree(tmp, ignore_errors=True)
    for f in sorted(out.iterdir()):
        print(f"  {f.name}  {f.stat().st_size / 1024:.0f} КБ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
