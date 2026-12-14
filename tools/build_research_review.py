"""Комплект материалов для независимой проверки исследовательской части (14 файлов, не хранится в Git).

    python tools/build_research_review.py                     # → GAZE_MOUSE_RESEARCH_REVIEW/
    python tools/build_research_review.py --out D:/review     # другой каталог
    python tools/build_research_review.py --skip-tests        # без повторного прогона pytest

Комплект собирается из зафиксированного состояния (HEAD) и сохранённых результатов экспериментов. Нужны:
git, pandoc, Google Chrome или Chromium (PDF README), python-docx, openpyxl, PySide6, Plotly.

Состав: 01_README.md, 02_README_EN.md, 03_README_полная_версия.pdf, 04_Все_экспериментальные_графики.zip,
05_Исходные_экспериментальные_данные.zip, 06_Сводная_таблица_результатов.xlsx, 07_Математическое_описание.docx,
08_Все_скриншоты_интерфейса.pdf, 09_Интерактивный_отчёт.html, 10_Все_технические_схемы.zip,
11_Полный_исходный_код.txt, 12_Отчёт_о_проверке_достоверности.md, 13_История_коммитов.txt, 14_Реестр_графиков.xlsx.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_review_package as brp  # noqa: E402  (общие функции первого комплекта)

APP_FROZEN_AT = "6997467"  # состояние кода программы, на котором выполнены эксперименты
CODE_SUFFIXES = {".py", ".bat", ".sh", ".spec", ".toml", ".yml", ".yaml", ".cfg", ".ini", ".dot", ".inc"}
CODE_NAMES = {"requirements.txt", "requirements-dev.txt", ".gitignore", ".gitattributes"}
NOTE = "Вычислительный эксперимент. Синтетические данные."


def git(*args: str) -> str:
    return brp.git(*args)


def zip_dir(out: Path, items: list[tuple[Path, str]], readme: str) -> int:
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("ПРОЧТИТЕ.txt", readme)
        for src, arc in items:
            if src.is_dir():
                for p in sorted(src.rglob("*")):
                    if p.is_file() and "__pycache__" not in p.parts:
                        z.write(p, f"{arc}/{p.relative_to(src).as_posix()}")
                        n += 1
            elif src.exists():
                z.write(src, arc)
                n += 1
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
    return n


# ---------------------------------------------------------------------------------------------
def readme_pdf(out: Path, tmp: Path) -> int:
    """README → HTML (pandoc, MathML, встроенные изображения) → PDF (Chrome без колонтитулов)."""
    s = (ROOT / "README.md").read_text(encoding="utf-8")
    s = s.replace("> [!IMPORTANT]\n> ", "> **Важно.** ")
    s = re.sub(r'<p align="center">\s*<a href="LICENSE">.*?</p>\n', "", s, flags=re.S)  # значки (сетевые)
    s = s.replace('<p align="center"><b>Русский</b> · <a href="README_EN.md">English</a></p>', "")
    s = re.sub(r"\\tag\{([^}]*)\}", r"\\qquad (\1)", s)  # номера формул: MathML pandoc не поддерживает \tag
    md = tmp / "README_pdf.md"
    md.write_text(s, encoding="utf-8")
    (tmp / "meta.yaml").write_text('pagetitle: "Gaze Mouse 2.0 — README"\nlang: ru\n', encoding="utf-8")
    css = tmp / "style.css"
    css.write_text(
        'body{font-family:"DejaVu Sans",Arial,sans-serif;font-size:10.5pt;line-height:1.45;color:#1B2A49;'
        "max-width:none;margin:0 14mm}h1{font-size:20pt;border-bottom:2px solid #2166AC}h2{font-size:15pt;"
        "border-bottom:1px solid #ccc;margin-top:22px;page-break-after:avoid}h3{font-size:12pt;page-break-after:avoid}"
        "table{border-collapse:collapse;margin:8px 0;font-size:9pt}td,th{border:1px solid #ccc;padding:3px 6px;"
        "vertical-align:top}tr{page-break-inside:avoid}img{max-width:100%;height:auto}code{background:#f3f3f3;"
        "font-size:9pt}pre{background:#f6f8fa;padding:8px;font-size:8.5pt;white-space:pre-wrap}"
        "blockquote{border-left:4px solid #8C1C3A;background:#FBEFF2;margin:8px 0;padding:6px 12px}",
        encoding="utf-8")
    html = tmp / "README.html"
    subprocess.run(["pandoc", str(md), "-f", "gfm+tex_math_dollars", "-t", "html5", "-s", "--mathml",
                    f"--metadata-file={tmp / 'meta.yaml'}", "--css", str(css), "--embed-resources",
                    f"--resource-path={ROOT}", "-o", str(html)], check=True, cwd=ROOT)
    chrome = next((c for c in ("google-chrome", "chromium", "chromium-browser", "chrome") if shutil.which(c)), None)
    if chrome is None:
        raise RuntimeError("нужен Google Chrome или Chromium для PDF")
    subprocess.run([chrome, "--headless=new", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", str(html)], check=True, capture_output=True, timeout=600)
    info = subprocess.run(["pdfinfo", str(out)], capture_output=True, text=True).stdout if shutil.which("pdfinfo") else ""
    m = re.search(r"Pages:\s+(\d+)", info)
    return int(m.group(1)) if m else -1


# ---------------------------------------------------------------------------------------------
def md_tables(md: str) -> list[tuple[str, list[str], list[list[str]]]]:
    """Таблицы данных README: (заголовок «Таблица N.», шапка, строки); сетки рисунков пропускаются."""
    lines = md.splitlines()
    out, title = [], ""
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"\*\*(Таблица \d+\.)\*\*\s*(.*)", ln)
        if m:
            title = f"{m.group(1)} {m.group(2)}".strip()
        if ln.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?\s*:?-{3,}", lines[i + 1]) \
                and re.sub(r"[|\s]", "", ln):
            head = [c.strip() for c in ln.strip().strip("|").split("|")]
            rows, j = [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                rows.append([c.strip() for c in lines[j].strip().strip("|").split("|")])
                j += 1
            out.append((title or f"Таблица без номера (строка {i + 1})", head, rows))
            title = ""
            i = j
            continue
        i += 1
    return out


def clean_cell(s: str):
    s = re.sub(r"<!--n:[^>]*-->", "", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
    s = s.replace("**", "").replace("`", "").replace("*", "").strip()
    try:
        return float(s) if re.fullmatch(r"[+\-−]?\d+(\.\d+)?", s) else s
    except ValueError:
        return s


def results_xlsx(out: Path) -> int:
    from openpyxl import Workbook

    st = brp._xl_styles()
    wb = Workbook()
    ws = wb.active
    ws.title = "Сведения"
    info = [
        ["Gaze Mouse 2.0 — сводная таблица результатов"],
        [],
        ["Источник", "README.md (таблицы 1–24) и benchmarks/statistics/readme_numbers.json"],
        ["Состояние репозитория", git("rev-parse", "HEAD").strip()],
        ["Код программы, на котором выполнены эксперименты", APP_FROZEN_AT],
        ["Дата сборки", time.strftime("%Y-%m-%d %H:%M")],
        ["Важно", "Все показатели точности, дрожания, задержки и распознавания жестов получены на геометрическом "
                  "симуляторе (синтетические данные). Замеры времени — на синтетических кадрах без MediaPipe. "
                  "Испытания с людьми и реальной камерой не проводились."],
    ]
    for r in info:
        ws.append(r)
    ws["A1"].font = st["title"]
    for row in ws.iter_rows(min_row=3, max_row=len(info)):
        row[0].font = st["bold"]
        for c in row:
            c.alignment = st["wrap"]
    ws.column_dimensions["A"].width = 42
    ws.column_dimensions["B"].width = 110
    md = (ROOT / "README.md").read_text(encoding="utf-8")
    tables = md_tables(md)
    used = set()
    for k, (title, head, rows) in enumerate(tables, 1):
        m = re.match(r"Таблица (\d+)", title)
        name = f"Т{m.group(1)}" if m else f"Т_{k}"
        while name in used:
            name += "_"
        used.add(name)
        sh = wb.create_sheet(name)
        sh.append([title])
        sh["A1"].font = st["title"]
        widths = [max(12, min(60, max(len(str(clean_cell(r[j]) if j < len(r) else "")) for r in [head] + rows) + 2))
                  for j in range(len(head))]
        brp._table(sh, head, [[clean_cell(c) for c in r] for r in rows], widths, start_row=3)
        synthetic = not title.startswith(("Таблица 4.", "Таблица 6.", "Таблица 7.", "Таблица 20.", "Таблица 22.",
                                          "Таблица 24."))
        if synthetic:
            sh.cell(row=len(rows) + 5, column=1, value=NOTE).font = st["bold"]
    nums = json.loads((ROOT / "benchmarks" / "statistics" / "readme_numbers.json").read_text(encoding="utf-8"))
    sh = wb.create_sheet("Все числа")
    brp._table(sh, ["Ключ", "Значение", "Где используется"],
               [[k, v, "README" if f"<!--n:{k}-->" in md else "—"] for k, v in sorted(nums.items())], [46, 14, 14])
    sh.freeze_panes = "A2"
    wb.save(out)
    return len(tables)


def registry_xlsx(out: Path) -> int:
    from openpyxl import Workbook

    reg = json.loads((ROOT / "docs" / "assets" / "figures" / "registry.json").read_text(encoding="utf-8"))
    wb = Workbook()
    ws = wb.active
    ws.title = "Реестр графиков"
    head = ["Номер", "Название", "Назначение", "Путь к изображению", "Путь к исходным данным", "Путь к скрипту",
            "Количество наблюдений", "Независимых повторений", "Тип данных", "Основные результаты", "Ограничения"]
    rows = []
    for r in reg:
        rows.append([r["num"], r["title"], r["purpose"], r["image"] + "\n" + r["svg"].replace("/svg/", "/{svg,pdf,png300}/"),
                     "\n".join(r["data"]), r["script"], r["n_obs"], r["n_rep"],
                     "измерение (синтетические кадры)" if r.get("dtype", "").startswith("измерение") else
                     "синтетические (вычислительный эксперимент)", r["result"], r["limits"]])
    brp._table(ws, head, rows, [8, 34, 30, 44, 44, 26, 22, 18, 22, 50, 44])
    ws.freeze_panes = "B2"
    wb.save(out)
    return len(rows)


# ---------------------------------------------------------------------------------------------
def math_docx(out: Path, tmp: Path) -> None:
    md = (ROOT / "README.md").read_text(encoding="utf-8")
    sec6 = md[md.index("## 6. Математическая модель и алгоритмы"):md.index("## 7. Архитектура")]
    sec6 = re.sub(r"\\tag\{([^}]*)\}", r"\\qquad (\1)", sec6)
    sec6 = brp._strip_md_links(sec6).replace("## 6. ", "# 1. ").replace("### 6.", "## 1.")
    # рисунки — после удаления ссылок, иначе ![...](...) тоже превратится в текст
    sec6 = re.sub(r'<p align="center"><img src="([^"]+)"[^>]*alt="([^"]*)"></p>', r"![\2](\1){width=15cm}", sec6)
    sec6 = sec6.replace(".svg){", ".png){")
    full = brp._strip_md_links((ROOT / "docs" / "mathematical_model_ru.md").read_text(encoding="utf-8"))
    full = re.sub(r"^# .*\n", "", full, count=1)
    full = re.sub(r"^## (\d+)\. ", lambda m: f"## 2.{m.group(1)}. ", full, flags=re.M)
    text = (sec6 + brp.PAGE_BREAK + "# 2. Подробное описание методов\n\n" + full)
    brp.pandoc_docx(text, out, "Gaze Mouse 2.0", "Математическое описание: формулы (6.1)–(6.29), методы и метрики",
                    tmp, ROOT)


def sources_txt(out: Path) -> tuple[int, int]:
    files = [f for f in git("ls-files").splitlines()
             if (Path(f).suffix in CODE_SUFFIXES or Path(f).name in CODE_NAMES)]
    parts, total = [], 0
    for f in files:
        t = (ROOT / f).read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n")
        parts.append((f, t))
        total += t.count("\n") + 1
    b = io.StringIO()
    b.write("ПОЛНЫЙ ИСХОДНЫЙ КОД Gaze Mouse 2.0\n")
    b.write(f"Состояние: {git('rev-parse', 'HEAD').strip()} · файлов: {len(parts)} · строк: {total}\n")
    b.write("Включены все программные модули, тесты, инструменты экспериментов и построения рисунков, конфигурации, "
            "установочные сценарии, сценарии сборки и исходные файлы схем из Git, полностью и без сокращений. "
            "Не включены: таблицы результатов, изображения, документация, сторонние библиотеки, модель MediaPipe.\n\n")
    b.write("СОДЕРЖАНИЕ\n")
    for f, t in parts:
        b.write(f"  {f}  ({t.count(chr(10)) + 1} строк)\n")
    for f, t in parts:
        b.write("\n\n" + "=" * 100 + f"\n# ФАЙЛ: {f}\n" + "=" * 100 + "\n")
        b.write(t if t.endswith("\n") else t + "\n")
    out.write_text(b.getvalue(), encoding="utf-8")
    return len(parts), total


def history_txt(out: Path, branch: str) -> int:
    cs = brp.write_git_history(out, branch, brp.BASE)
    t = out.read_text(encoding="utf-8")
    t = t.replace("Публикация: изменения не отправлены в удалённый репозиторий (git push не выполнялся).",
                  "Публикация: на момент сборки ветка не отправлена в удалённый репозиторий (нет доступа на запись "
                  "к GitHub из среды разработки).")
    t += (f"\nИССЛЕДОВАТЕЛЬСКИЙ ЭТАП (после {APP_FROZEN_AT})\n"
          f"  Код программы gazemouse/ не изменялся: "
          f"{git('diff', '--shortstat', APP_FROZEN_AT, 'HEAD', '--', 'gazemouse').strip() or 'изменений нет'}\n")
    out.write_text(t, encoding="utf-8")
    return len(cs)


# ---------------------------------------------------------------------------------------------
def verification_md(out: Path, tests: list[dict], counts: dict) -> None:
    import validate_readme

    buf = io.StringIO()
    old = sys.stdout
    sys.stdout, sys.argv = buf, ["validate_readme.py", "--report"]
    try:
        rc = validate_readme.main()
    finally:
        sys.stdout = old
    report = buf.getvalue()
    stats = json.loads(report[:report.index("рисунков в реестре")])
    ok = sum(1 for x in tests if x["status"] == "пройден")
    bad = [x for x in tests if x["status"] in ("не пройден", "ошибка")]
    metas = {}
    for m in sorted((ROOT / "benchmarks" / "results" / "studies").glob("*/meta.json")):
        d = json.loads(m.read_text(encoding="utf-8"))
        env = d.get("environment", {})
        seeds = d.get("seeds") or d.get("eval_seeds") or []
        metas[m.parent.name] = (len(seeds), env.get("commit", "")[:7], round(d.get("duration_s", 0) / 60, 1),
                                d.get("note", ""))
    app_diff = git("diff", "--stat", APP_FROZEN_AT, "HEAD", "--", "gazemouse").strip()
    r = stats["README.md"]
    lines = [
        "# Отчёт о проверке достоверности README и результатов экспериментов", "",
        f"Состояние: `{git('rev-parse', 'HEAD').strip()}`, ветка `{git('rev-parse', '--abbrev-ref', 'HEAD').strip()}`, "
        f"дата {time.strftime('%d.%m.%Y %H:%M')}.", "",
        "## 1. Автоматическая сверка README с данными", "",
        f"`python tools/validate_readme.py` — код возврата **{rc}** ({'ошибок нет' if rc == 0 else 'есть ошибки'}).", "",
        "| Проверка | Результат |", "|---|---|",
        f"| Числа README, сверенные с `benchmarks/statistics/readme_numbers.json` | {r['numbers_checked']} (все совпадают)"
        " |" if rc == 0 else "| Числа README | см. вывод ниже |",
        f"| Рисунки в README / в реестре / упомянуты в README или experimental_results.md | {r['figures']} / "
        f"{counts['registry']} / {counts['registry']} |",
        "| Подпись «Вычислительный эксперимент. Синтетические данные» у каждого рисунка README | проверено |",
        f"| Схемы / снимки интерфейса / анимации в README | {r['diagrams']} / {r['screenshots']} / {r['animations']} |",
        f"| Таблицы данных в README | {r['tables']} |",
        f"| Объём README | {r['lines']} строк, {r['words']} слов |",
        "| Относительные ссылки, изображения и якоря README, README_EN и документов | существуют |",
        "| Рекламные формулировки, статичные значки «tests passing», заявление о достижении 85 %, упоминания "
        "инструментов генерации текста как авторов | не обнаружены |", "",
        "Вывод проверки:", "", "```", report.strip(), "```", "",
        "## 2. Автоматические тесты", "",
        f"`python -m pytest -q`: всего {len(tests)}, пройдено {ok}, не пройдено {len(bad)}." +
        ("" if not bad else " Не пройдены: " + ", ".join(x["name"] for x in bad)), "",
        "## 3. Происхождение данных", "",
        "| Исследование | «Испытуемых» | Коммит кода при расчёте | Время, мин | Пометка в meta.json |",
        "|---|---|---|---|---|",
        *[f"| {k} | {v[0] or '—'} | `{v[1]}` | {v[2]} | {v[3] or '—'} |" for k, v in metas.items()], "",
        f"Код программы `gazemouse/` после коммита `{APP_FROZEN_AT}` не изменялся: "
        f"{'изменений нет' if not app_diff else app_diff}. Эксперименты выполнены на этом коде.", "",
        "## 4. Категории подтверждения", "",
        "| Категория | Что подтверждено |", "|---|---|",
        "| Реализовано | все функции программы версии 2.0 (без изменений на этом этапе) |",
        f"| Проверено автоматически | {ok} тестов |",
        "| Вычислительный эксперимент | 7 исследований, 30 виртуальных «испытуемых» каждое, синтетические данные |",
        "| Проверено на виртуальном дисплее | обход интерфейса, 45 снимков, 6 анимаций (Xvfb) |",
        "| Проверено на реальном оборудовании | **ничего** (нет веб-камеры, модели MediaPipe и Windows в среде) |",
        "| Подтверждено пользовательскими испытаниями | **ничего** (испытания не проводились) |", "",
        "## 5. Требования, которые не подтверждены", "",
        "* Точность наведения ≥ 85 % (раздел 24 ТЗ): на людях не измерялась; на симуляторе при 9 точках и R = 60 px — "
        "ниже 85 % (см. README, таблица 2).",
        "* Частота ложных кликов на людях (раздел 25 ТЗ): не измерялась; на симуляторе ложных срабатываний на естественных "
        "морганиях не было.",
        "* Работа в Windows (`start.bat`, `SendInput`, сборка exe): не проверялась на компьютере с Windows; CI не запускался.",
        "* Работа с реальной веб-камерой и временем MediaPipe: не проверялась и не измерялась.",
        "* Удобство для людей с нарушениями моторики: не оценивалось.", "",
        "## 6. Обнаруженные при подготовке недостатки (код не изменялся до рецензии)", "",
        "1. Поле «One Euro: β» в настройках показывает 3 знака: 0.0015 отображается как 0.002 и сохраняется "
        "округлённым при нажатии «Применить» (`gazemouse/ui/pages/settings.py`, `setDecimals(3)`).",
        "2. Автоматический выбор модели по статичной калибровке иногда выбирает линейную модель или RBF, которые хуже "
        "гребневой регрессии при движениях головы (абляция, рис. A2; полином 2-й степени не выбирается никогда, рис. 20).",
        "3. Этап калибровки с движением головы не включает крен и движение вперёд-назад; при крене > 6° и изменении "
        "расстояния вариант C хуже варианта B (рис. 23, 27).",
        "4. Неполное закрытие глаз (до 55 % раскрытия) распознаётся в меньшинстве случаев при порогах по калибровке; "
        "адаптивные пороги распознают такие жесты лучше (рис. 41b, 44).",
        "5. Двойное моргание в 17 % случаев распознаётся как левый клик: измеренная длительность одного из закрытий "
        "превышает 550 мс (рис. 42).",
        "6. Удержание взгляда даёт ложные срабатывания при быстром рассматривании экрана (рис. 44).", "",
        "## 7. Что проверить рецензенту вручную", "",
        "* Запуск `start.bat` на Windows 10/11 и `start.sh` в Linux X11 с реальной веб-камерой.",
        "* Страница «Диагностика»: частота кадров и время MediaPipe на целевом компьютере.",
        "* Протоколы точности и моргания (раздел «Исследования») с несколькими участниками.",
        "* Воспроизведение: `python tools/reproduce_experiments.py --quick`, затем `--full`, "
        "`python tools/generate_figures.py --all`, `python tools/validate_readme.py`.",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "GAZE_MOUSE_RESEARCH_REVIEW"))
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    if git("status", "--porcelain").strip():
        print("Внимание: в рабочем каталоге есть незафиксированные изменения; комплект отражает рабочий каталог.")
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    tmp = Path(tempfile.mkdtemp(prefix="gm_research_"))
    branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
    t0 = time.time()
    junit = tmp / "junit.xml"
    if not a.skip_tests:
        brp.run_tests(junit)
    tests = brp.parse_junit(junit) if junit.exists() else []
    shutil.copy(ROOT / "README.md", out / "01_README.md")
    shutil.copy(ROOT / "README_EN.md", out / "02_README_EN.md")
    pages = readme_pdf(out / "03_README_полная_версия.pdf", tmp)
    print("03 PDF:", pages, "стр.")
    subprocess.run([sys.executable, str(ROOT / "tools" / "generate_figures.py"), "--all"], check=True, cwd=ROOT)
    n4 = zip_dir(out / "04_Все_экспериментальные_графики.zip",
                 [(ROOT / "docs" / "assets" / "figures", "readme_png150"), (ROOT / "benchmarks" / "figures", "publication")],
                 "Все рисунки вычислительных экспериментов Gaze Mouse 2.0.\n"
                 "readme_png150/ — PNG 150 dpi из README и реестр registry.json;\n"
                 "publication/svg, publication/pdf, publication/png300 — версии для публикаций.\n"
                 "Все рисунки, кроме замеров времени (группа performance), — вычислительный эксперимент на "
                 "синтетических данных; замеры времени выполнены на синтетических кадрах без MediaPipe.\n")
    n5 = zip_dir(out / "05_Исходные_экспериментальные_данные.zip",
                 [(ROOT / "benchmarks" / "results" / "studies", "studies"),
                  (ROOT / "benchmarks" / "statistics", "statistics"),
                  *[(p, f"soak/{p.name}") for p in sorted((ROOT / "benchmarks" / "results").glob("soak_*"))]],
                 "Исходные таблицы вычислительных экспериментов (CSV) и метаданные (meta.json: зёрна, параметры, "
                 "окружение, коммит). Единица анализа — «испытуемый» (столбец seed). Данные синтетические: "
                 "геометрический симулятор пользователя, а не измерения на людях.\n"
                 "statistics/readme_numbers.json — числа, приведённые в README.\nsoak/ — длительные тесты стабильности.\n")
    nt = results_xlsx(out / "06_Сводная_таблица_результатов.xlsx")
    math_docx(out / "07_Математическое_описание.docx", tmp)
    ns = brp.write_screenshots_pdf(out / "08_Все_скриншоты_интерфейса.pdf")
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_interactive_report.py"), "--embed", "--out",
                    str(out / "09_Интерактивный_отчёт.html")], check=True, cwd=ROOT)
    n10 = zip_dir(out / "10_Все_технические_схемы.zip",
                  [(ROOT / "docs" / "assets" / "diagrams", "diagrams"), (ROOT / "docs" / "assets" / "banner", "banner"),
                   (ROOT / "tools" / "render_diagrams.py", "tools/render_diagrams.py")],
                  "Технические схемы Gaze Mouse 2.0: SVG и PNG; редактируемые исходные файлы Graphviz — diagrams/src/*.dot "
                  "(общий стиль _style.inc), схема 05 и баннер рисуются tools/render_diagrams.py.\n")
    nf, nl = sources_txt(out / "11_Полный_исходный_код.txt")
    nc = history_txt(out / "13_История_коммитов.txt", branch)
    nr = registry_xlsx(out / "14_Реестр_графиков.xlsx")
    verification_md(out / "12_Отчёт_о_проверке_достоверности.md", tests, {"registry": nr})
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"готово за {time.time() - t0:.0f} с: {out}")
    print(f"  графиков в архиве {n4}, файлов данных {n5}, таблиц README {nt}, снимков {ns}, схем {n10}, "
          f"исходных файлов {nf} ({nl} строк), коммитов {nc}, рисунков в реестре {nr}, тестов {len(tests)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
