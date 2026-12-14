"""Инструменты вычислительных экспериментов и проверки документации (не код программы).

Проверяются статистические функции исследований, якоря заголовков для проверки ссылок README
и согласованность README с данными экспериментов. Камера, модель и мышь не нужны.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))


def test_holm_matches_textbook_example():
    from studies.stats import holm

    # Холм (1979): p = 0.01, 0.04, 0.03, 0.005 при m = 4 → 0.03, 0.06, 0.06, 0.02
    adj = holm([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(adj, [0.03, 0.06, 0.06, 0.02])
    assert holm([0.5, float("nan")])[0] == pytest.approx(0.5)


def test_wilson_and_bootstrap_are_reproducible():
    from studies.stats import bootstrap_ci, cluster_bootstrap_rate, wilson

    lo, hi = wilson(17, 20)
    assert lo == pytest.approx(0.6396, abs=1e-3) and hi == pytest.approx(0.9476, abs=1e-3)
    x = np.arange(30, dtype=float)
    assert bootstrap_ci(x, seed=3) == bootstrap_ci(x, seed=3)
    est, a, b = cluster_bootstrap_rate([np.ones(10), np.zeros(10)], n=500)
    assert est == pytest.approx(0.5) and a <= est <= b


def test_github_anchor_for_cyrillic_heading():
    from validate_readme import anchors, slugify

    assert slugify("2. Статус проверки и основные результаты") == "2-статус-проверки-и-основные-результаты"
    assert slugify("11.2. Откуда берутся ≈ 400 мс задержки") == "112-откуда-берутся--400-мс-задержки"
    assert anchors("# A\n## A\n```\n# не заголовок\n```\n") == {"a", "a-1"}


@pytest.mark.skipif(not (ROOT / "benchmarks" / "statistics" / "readme_numbers.json").exists(),
                    reason="нет результатов экспериментов")
def test_readme_is_consistent_with_experiment_data(capsys):
    import validate_readme

    sys.argv = ["validate_readme.py"]
    assert validate_readme.main() == 0, capsys.readouterr().out
