import csv

import numpy as np
import pytest

from gazemouse.research import metrics as M
from gazemouse.research.logger import ResearchLogger, export_xlsx


def test_error_stats():
    st = M.error_stats([3, 4, 5, None, float("nan")])
    assert st["n"] == 3 and st["mean"] == pytest.approx(4) and st["median"] == 4
    assert st["rmse"] == pytest.approx(np.sqrt((9 + 16 + 25) / 3))
    assert M.error_stats([])["mean"] is None


def test_hit_rate_counts_failures_as_misses():
    r = M.hit_rate([10, 20, 70], 60, failures=1)
    assert r["hits"] == 2 and r["n"] == 4 and r["rate"] == 0.5
    lo, hi = r["ci95"]
    assert 0 < lo < 0.5 < hi < 1


def test_wilson_and_poisson_known_values():
    lo, hi = M.wilson_ci(85, 100)
    assert lo == pytest.approx(0.767, abs=0.005) and hi == pytest.approx(0.907, abs=0.005)
    lo, hi = M.poisson_rate_ci(0, 10.0)      # 0 событий за 10 минут
    assert lo == 0 and hi == pytest.approx(3.689 / 10, abs=0.005)
    lo, hi = M.poisson_rate_ci(5, 1.0)
    assert lo == pytest.approx(1.6235, abs=0.01) and hi == pytest.approx(11.668, abs=0.02)


def test_bootstrap_deterministic_and_classification():
    v = np.random.default_rng(0).normal(50, 10, 40)
    assert M.bootstrap_ci(v, seed=1) == M.bootstrap_ci(v, seed=1)
    c = M.classification(19, 1, 1, 30)
    assert c["precision"] == pytest.approx(0.95) and c["recall"] == pytest.approx(0.95) and c["f1"] == pytest.approx(0.95)


def test_regions_and_angles():
    assert M.center_or_periphery(960, 540, 1920, 1080) == "центр"
    assert M.center_or_periphery(50, 50, 1920, 1080) == "периферия"
    assert M.region_of(10, 10, 1920, 1080) == "верх-лево"
    assert M.angular_error_deg(100, 100 / 25.4 * 0.0 + 3.78, 600) == pytest.approx(np.degrees(np.arctan2(100 / 3.78, 600)))


def test_logger_requires_consent_and_writes(tmp_path):
    with pytest.raises(PermissionError):
        ResearchLogger(tmp_path, consent=False)
    lg = ResearchLogger(tmp_path, consent=True, profile_id="abc", meta={"note": "тест"})
    lg.log_frame({"t": lg.t0 + 0.1, "frame": 1, "raw_x": 1.23456789, "text": "секрет"})
    lg.log_event(lg.t0 + 0.2, "gesture", action="left_click")
    lg.close()
    rows = list(csv.DictReader(open(lg.dir / "frames.csv", encoding="utf-8")))
    assert rows[0]["profile"] == "abc" and rows[0]["raw_x"] == "1.2346"
    assert "text" not in rows[0]                       # посторонние поля не записываются
    x = export_xlsx(lg.dir)
    assert x.exists() and x.stat().st_size > 1000
