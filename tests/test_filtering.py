import math

import numpy as np
import pytest

from gazemouse.config import FilterSettings
from gazemouse.filtering import (AdaptiveEMA, DeadZone, EMAFilter, GazeStabilizer, IdentityFilter, Kalman2D,
                                 OneEuro2D, make_filter)

FILTERS = [EMAFilter(0.12), AdaptiveEMA(), OneEuro2D(0.6, 0.004), Kalman2D(4e5, 45)]


def _run(f, xs, ys, ts):
    f.reset()
    return np.array([f(x, y, t) for x, y, t in zip(xs, ys, ts)])


@pytest.mark.parametrize("f", FILTERS, ids=lambda f: f.name)
def test_reduces_jitter(f):
    rng = np.random.default_rng(1)
    n = 300
    ts = np.arange(n) / 30
    xs, ys = 800 + rng.normal(0, 25, n), 500 + rng.normal(0, 25, n)
    out = _run(f, xs, ys, ts)
    assert out[60:, 0].std() < 0.6 * xs[60:].std()
    assert abs(out[60:, 0].mean() - 800) < 10


@pytest.mark.parametrize("f", FILTERS, ids=lambda f: f.name)
def test_follows_saccade(f):
    n = 90
    ts = np.arange(n) / 30
    xs = np.r_[np.full(30, 200.0), np.full(60, 1600.0)]
    out = _run(f, xs, np.full(n, 500.0), ts)
    assert out[45, 0] > 200 + 0.8 * 1400          # 0.5 с после скачка — ближе 20 % к цели


@pytest.mark.parametrize("f", FILTERS, ids=lambda f: f.name)
def test_variable_frame_rate_and_finite(f):
    rng = np.random.default_rng(2)
    dts = rng.choice([1 / 60, 1 / 30, 1 / 15, 0.2], 400)
    ts = np.cumsum(dts)
    xs = 900 + 300 * np.sin(ts)
    out = _run(f, xs, xs * 0.5, ts)
    assert np.all(np.isfinite(out))


def test_ema_uses_real_dt():
    a, b = EMAFilter(0.2), EMAFilter(0.2)
    xa = _run(a, np.r_[0.0, np.full(30, 100.0)], np.zeros(31), np.arange(31) / 30)
    xb = _run(b, np.r_[0.0, np.full(60, 100.0)], np.zeros(61), np.arange(61) / 60)
    assert xa[30, 0] == pytest.approx(xb[60, 0], abs=1.0)   # одинаковое время → одинаковый отклик


def _stab(**kw):
    fs = FilterSettings(**kw)
    return GazeStabilizer(fs, (0, 0, 1920, 1080))


def test_single_outlier_rejected_and_jump_confirmed():
    s = _stab(method="none", deadzone_px=0)
    for i in range(10):
        s(500, 500, i / 30)
    out = s(1500, 900, 10 / 30)          # одиночный выброс
    assert (out.x, out.y) == (500, 500)
    out = s(505, 500, 11 / 30)
    assert out.x == pytest.approx(505) and s.rejected >= 1
    s(1500, 900, 12 / 30)                # настоящая саккада
    out = s(1505, 902, 13 / 30)
    assert out.x == pytest.approx(1505) and out.state == "saccade"


def test_stale_nan_and_bounds():
    s = _stab(method="none", deadzone_px=0)
    s(500, 500, 0.0)
    assert s(900, 900, 0.03, age_ms=1000).reason == "stale"
    assert s(float("nan"), 3, 0.06).x == 500
    assert s(-5000, 300, 0.09).reason == "out_of_bounds"
    out = s(1925, 300, 0.12)                    # чуть за краем — ограничивается экраном
    assert out is None or out.x <= 1919


def test_reset_after_long_loss():
    s = _stab(method="ema", ema_tau_ms=500, deadzone_px=0, outlier_jump_px=0)
    for i in range(30):
        s(200, 200, i / 30)
    out = s(1500, 800, 5.0)          # через 4 с — фильтр начинает заново, без «дотягивания»
    assert out.x == pytest.approx(1500)


def test_deadzone():
    dz = DeadZone(20)
    assert dz(100, 100) == (100, 100)
    assert dz(110, 105) == (100, 100)
    x, y = dz(140, 100)
    assert math.hypot(140 - x, 100 - y) == pytest.approx(20)


def test_factory():
    for m in ("none", "ema", "adaptive_ema", "one_euro", "kalman"):
        assert make_filter(FilterSettings(method=m)).name == m
    assert isinstance(make_filter(FilterSettings(method="none")), IdentityFilter)
