"""Проверка README и документации экспериментов на согласованность с данными.

    python tools/validate_readme.py            # код возврата 1 при ошибках
    python tools/validate_readme.py --report   # подробная сводка (числа, рисунки, объём текста)

Что проверяется:
  * существование всех относительных ссылок и изображений, якорей внутри Markdown-файлов;
  * числа, помеченные в тексте как <!--n:ключ-->значение, совпадают с
    benchmarks/statistics/readme_numbers.json (значения пересчитываются tools/generate_figures.py);
  * каждый рисунок из docs/assets/figures, показанный в README, есть в реестре рисунков и подписан как
    вычислительный эксперимент на синтетических данных; каждый рисунок реестра упомянут в README
    или в docs/experimental_results.md;
  * взаимные ссылки README.md ↔ README_EN.md;
  * отсутствие рекламных формулировок, статичных значков «tests passing» и упоминаний
    инструментов генерации текста в качестве авторов;
  * объём README (строки, слова, рисунки, схемы, снимки, таблицы); README должен показывать все рисунки реестра.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "README_EN.md", "docs/experimental_results.md", "docs/limitations.md",
        "docs/developer_guide_ru.md", "docs/mathematical_model_ru.md", "docs/references_ru.md"]
NUMBERS = ROOT / "benchmarks" / "statistics" / "readme_numbers.json"
REGISTRY = ROOT / "docs" / "assets" / "figures" / "registry.json"

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
IMG_HTML_RE = re.compile(r"<img[^>]+src=\"([^\"]+)\"")
HREF_RE = re.compile(r"<a[^>]+href=\"([^\"]+)\"")
NUM_RE = re.compile(r"<!--n:([\w.\-]+)-->\s*([+\-−]?\d+(?:[.,]\d+)?)")
HEAD_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FORBIDDEN = [
    (r"революцион", "рекламная формулировка"), (r"не имеющ\w+ аналогов", "рекламная формулировка"),
    (r"лучш\w+ в мире", "рекламная формулировка"), (r"\bбезупречн", "рекламная формулировка"),
    (r"\bидеальн\w+ точн", "рекламная формулировка"), (r"\brevolutionary\b", "promotional wording"),
    (r"\bworld[- ]class\b", "promotional wording"), (r"\bflawless\b", "promotional wording"),
    (r"\bunmatched\b", "promotional wording"), (r"\bClaude\b", "упоминание инструмента генерации текста"),
    (r"ChatGPT", "упоминание инструмента генерации текста"), (r"\bOpenAI\b", "упоминание инструмента генерации текста"),
    (r"\bAnthropic\b", "упоминание инструмента генерации текста"),
    (r"shields\.io/badge/tests?-passing", "статичный значок прохождения тестов"),
    (r"достигнута точность\s*(не менее\s*)?85", "заявление о достижении 85 % без измерения"),
    (r"accuracy of (at least )?85\s*% (is|was) (achieved|reached)", "85 % claim without measurement"),
]


def slugify(text: str) -> str:
    """Якорь заголовка по правилам GitHub (Юникод-буквы сохраняются)."""
    t = re.sub(r"<[^>]+>", "", text)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", t)
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = t.replace("`", "").strip().lower()
    t = re.sub(r"[^\w\- ]", "", t, flags=re.UNICODE)
    return t.replace(" ", "-")


def anchors(md: str) -> set[str]:
    out: set[str] = set()
    seen: Counter = Counter()
    in_code = False
    for line in md.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = HEAD_RE.match(line)
        if m:
            s = slugify(m.group(2))
            out.add(s if seen[s] == 0 else f"{s}-{seen[s]}")
            seen[s] += 1
    out.update(re.findall(r"<a\s+(?:name|id)=\"([^\"]+)\"", md))
    return out


def strip_code(md: str) -> str:
    md = re.sub(r"```.*?```", "", md, flags=re.S)
    return re.sub(r"`[^`\n]*`", "", md)


def fmt_like(value: float, shown: str) -> str:
    nd = len(shown.split(".")[1]) if "." in shown else 0
    return f"{value:.{nd}f}"


def words(md: str) -> int:
    t = strip_code(md)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"\]\([^)]*\)", "]", t)
    t = re.sub(r"<[^>]+>", " ", t)
    return len(re.findall(r"[A-Za-zА-Яа-яЁё0-9][\w\-–.,%°/]*", t))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    errors: list[str] = []
    warnings: list[str] = []
    numbers = json.loads(NUMBERS.read_text(encoding="utf-8")) if NUMBERS.exists() else {}
    registry = json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else []
    reg_images = {r["image"]: r for r in registry}
    if not numbers:
        errors.append(f"нет {NUMBERS.relative_to(ROOT)} — запустите tools/generate_figures.py --all")
    if not registry:
        errors.append(f"нет {REGISTRY.relative_to(ROOT)} — запустите tools/generate_figures.py --all")

    anchor_cache: dict[Path, set[str]] = {}
    referenced_figs: set[str] = set()
    stats: dict[str, dict] = {}
    for rel in DOCS:
        p = ROOT / rel
        if not p.exists():
            (errors if rel in ("README.md", "README_EN.md", "docs/experimental_results.md") else warnings).append(
                f"{rel}: файл отсутствует")
            continue
        md = p.read_text(encoding="utf-8")
        anchor_cache[p] = anchors(md)
        body = strip_code(md)
        targets = LINK_RE.findall(body) + IMG_HTML_RE.findall(body) + HREF_RE.findall(body)
        for t in targets:
            if re.match(r"^[a-z]+://", t) or t.startswith("mailto:"):
                continue
            path, _, frag = t.partition("#")
            dest = p if not path else (p.parent / unquote(path)).resolve()
            if path and not dest.exists():
                errors.append(f"{rel}: нет файла по ссылке {t}")
                continue
            try:
                relp = dest.relative_to(ROOT).as_posix()
            except ValueError:
                errors.append(f"{rel}: ссылка за пределы репозитория {t}")
                continue
            if relp.startswith("docs/assets/figures/"):
                referenced_figs.add(relp)
            if frag and dest.suffix == ".md":
                if dest not in anchor_cache:
                    anchor_cache[dest] = anchors(dest.read_text(encoding="utf-8"))
                if unquote(frag) not in anchor_cache[dest]:
                    errors.append(f"{rel}: нет якоря #{frag} в {relp}")
        # числа
        checked = 0
        for key, shown in NUM_RE.findall(md):
            checked += 1
            if key not in numbers:
                errors.append(f"{rel}: число <{key}> отсутствует в readme_numbers.json")
                continue
            v = numbers[key]
            if v is None:
                errors.append(f"{rel}: число <{key}> не определено в данных")
                continue
            s = shown.replace(",", ".").replace("−", "-")
            if fmt_like(float(v), s) != s:
                errors.append(f"{rel}: <{key}> в тексте {shown}, в данных {v}")
        # подписи рисунков
        lines = md.splitlines()
        for i, line in enumerate(lines):
            for t in LINK_RE.findall(line) + IMG_HTML_RE.findall(line):
                if ("docs/assets/figures/" in t or t.startswith("assets/figures/")) and re.search(r"\.(png|svg)$", t):
                    relp = (p.parent / t).resolve().relative_to(ROOT).as_posix()
                    if relp not in reg_images:
                        errors.append(f"{rel}:{i + 1}: рисунок {t} отсутствует в реестре")
                    window = " ".join(lines[max(0, i - 1): i + 4]).lower()
                    if "синтетическ" not in window and "synthetic" not in window:
                        errors.append(f"{rel}:{i + 1}: рисунок {t} без пометки о синтетических данных")
        for pat, why in FORBIDDEN:
            for m in re.finditer(pat, body, flags=re.I):
                ln = body[: m.start()].count("\n") + 1
                errors.append(f"{rel}: {why}: «{m.group(0)}» (строка ≈{ln})")
        imgs = LINK_RE.findall(md) + IMG_HTML_RE.findall(md)
        imgs = [x for x in imgs if re.search(r"\.(png|svg|gif|jpg)$", x, re.I)]
        stats[rel] = {
            "lines": len(lines), "words": words(md), "numbers_checked": checked,
            "figures": len({x for x in imgs if "assets/figures/" in x}),
            "diagrams": len({x for x in imgs if "assets/diagrams/" in x}),
            "screenshots": len({x for x in imgs if "screenshots/" in x}),
            "animations": len({x for x in imgs if "animations/" in x}),
            # таблицы данных: строка-разделитель после непустой строки заголовка (сетки рисунков «| | |» не считаются)
            "tables": sum(1 for j, ln in enumerate(lines[1:], 1)
                          if re.match(r"^\|?\s*:?-{3,}", ln) and lines[j - 1].strip().startswith("|")
                          and re.sub(r"[|\s]", "", lines[j - 1])),
        }

    for img in reg_images:
        if img not in referenced_figs:
            errors.append(f"рисунок реестра не упомянут в README/experimental_results: {img}")
    ru = (ROOT / "README.md").read_text(encoding="utf-8") if (ROOT / "README.md").exists() else ""
    en = (ROOT / "README_EN.md").read_text(encoding="utf-8") if (ROOT / "README_EN.md").exists() else ""
    if "README_EN.md" not in ru:
        errors.append("README.md не ссылается на README_EN.md")
    if en and "README.md" not in en:
        errors.append("README_EN.md не ссылается на README.md")
    r = stats.get("README.md")
    if r:
        # нижние границы из задания; README по решению автора содержит все рисунки, снимки и таблицы результатов
        if r["lines"] < 800:
            warnings.append(f"README.md: {r['lines']} строк (не меньше 800)")
        if r["words"] < 5000:
            warnings.append(f"README.md: {r['words']} слов (не меньше 5000)")
        if r["figures"] < len(reg_images):
            warnings.append(f"README.md: {r['figures']} из {len(reg_images)} экспериментальных рисунков")
        if r["diagrams"] < 8:
            warnings.append(f"README.md: {r['diagrams']} схем (не меньше 8)")
        if r["screenshots"] < 15:
            warnings.append(f"README.md: {r['screenshots']} снимков интерфейса (не меньше 15)")
        if r["tables"] < 15:
            warnings.append(f"README.md: {r['tables']} таблиц (не меньше 15)")

    if a.report:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        print(f"рисунков в реестре: {len(registry)}, упомянуто: {len(referenced_figs & set(reg_images))}")
    for w in warnings:
        print("ПРЕДУПРЕЖДЕНИЕ:", w)
    for e in errors:
        print("ОШИБКА:", e)
    print(f"Итог: ошибок {len(errors)}, предупреждений {len(warnings)}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
