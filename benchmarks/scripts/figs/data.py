"""Загрузка таблиц результатов и группировка по «испытуемым»."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
STUDIES = ROOT / "benchmarks" / "results" / "studies"


def rows(study: str, name: str) -> list[dict]:
    p = STUDIES / study / f"{name}.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        out = list(csv.DictReader(f))
    for r in out:
        for k, v in list(r.items()):
            if v is None:
                continue
            if v in ("True", "False"):
                r[k] = v == "True"
                continue
            try:
                r[k] = float(v) if v != "" else float("nan")
            except ValueError:
                pass
    return out


def meta(study: str) -> dict:
    p = STUDIES / study / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def path(study: str, name: str) -> str:
    return f"benchmarks/results/studies/{study}/{name}"


def sel(rs: list[dict], **kw) -> list[dict]:
    return [r for r in rs if all(r.get(k) == v for k, v in kw.items())]


def col(rs: list[dict], key: str) -> np.ndarray:
    return np.array([r.get(key, np.nan) for r in rs], float)


def per_subject(rs: list[dict], key: str, agg=np.nanmedian, subject: str = "seed") -> dict:
    g = defaultdict(list)
    for r in rs:
        g[r[subject]].append(r.get(key, np.nan))
    return {s: float(agg(np.array(v, float))) if np.isfinite(np.array(v, float)).any() else np.nan for s, v in g.items()}


def subj_values(rs: list[dict], key: str, agg=np.nanmedian) -> list[float]:
    return list(per_subject(rs, key, agg).values())


def hits_by_subject(rs: list[dict], radius: float, key: str = "err") -> list[np.ndarray]:
    """Попадания (неудачные фиксации — промахи) по «испытуемым» — для кластерного бутстрепа."""
    g = defaultdict(list)
    for r in rs:
        e = r.get(key, np.nan)
        g[r["seed"]].append(bool(np.isfinite(e) and e <= radius))
    return [np.array(v, float) for v in g.values()]
