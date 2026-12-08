import numpy as np

from gazemouse.config import Config
from gazemouse.filters import DeadZone, GazeSmoother, Kalman2D, OneEuro2D


def _run(f, xs, ys, fps=30):
    out = [f(x, y, i / fps) for i, (x, y) in enumerate(zip(xs, ys))]
    return np.array(out)


def test_one_euro_reduces_jitter_on_fixation():
    rng = np.random.default_rng(1)
    n = 300
    xs, ys = 800 + rng.normal(0, 25, n), 500 + rng.normal(0, 25, n)
    out = _run(OneEuro2D(0.5, 0.002, 1.0), xs, ys)
    assert out[50:, 0].std() < 0.35 * xs[50:].std()


def test_one_euro_follows_saccade_quickly():
    n = 120
    xs = np.r_[np.full(60, 200.0), np.full(60, 1600.0)]
    out = _run(OneEuro2D(0.5, 0.002, 1.0), xs, np.full(n, 500.0))
    # через 10 кадров (~0.33 с) после скачка курсор прошёл > 85 % пути
    assert out[70, 0] > 200 + 0.85 * 1400


def test_kalman_converges():
    rng = np.random.default_rng(2)
    xs, ys = 1000 + rng.normal(0, 30, 200), 300 + rng.normal(0, 30, 200)
    out = _run(Kalman2D(50, 2500), xs, ys)
    assert abs(out[-50:, 0].mean() - 1000) < 15
    assert out[-50:, 0].std() < xs.std() * 0.5


def test_deadzone_holds_and_moves_smoothly():
    dz = DeadZone(20)
    assert dz(100, 100) == (100, 100)
    assert dz(110, 105) == (100, 100)          # внутри круга — без движения
    x, y = dz(140, 100)                        # выход за круг: якорь на расстоянии радиуса
    assert np.isclose(np.hypot(140 - x, 100 - y), 20)


def test_smoother_from_config_all_types():
    for kind in ("one_euro", "kalman", "ema", "none"):
        cfg = Config(filter_type=kind)
        s = GazeSmoother(cfg)
        p = s(10, 20, 0.0)
        assert len(p) == 2
