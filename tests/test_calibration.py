import numpy as np

from gazemouse.calibration import (GazeModel, accuracy_report, calibration_targets, robust_samples,
                                   validation_targets)

SW, SH = 1920, 1080


def synthetic_features(pts, rng, noise=0.003, head=None):
    """Модельная «физика»: смещение радужки ≈ линейно-квадратичная функция точки на экране."""
    X = []
    for x, y in pts:
        u, v = x / SW - 0.5, y / SH - 0.5
        gx = -0.12 * u + 0.02 * u * u
        gy = 0.05 * v + 0.01 * u * v
        lid = 0.30 - 0.05 * v
        yaw, pitch = (head or (0.0, 0.0))
        X.append([gx + rng.normal(0, noise), gy + rng.normal(0, noise * 0.6), lid + rng.normal(0, noise),
                  yaw + rng.normal(0, 0.002), pitch + rng.normal(0, 0.002), 0.5, 0.5])
    return np.array(X)


def test_targets():
    assert len(calibration_targets(9, SW, SH, 0.08)) == 9
    assert len(calibration_targets(16, SW, SH, 0.08)) == 16
    t = calibration_targets(9, SW, SH, 0.1)
    assert min(p[0] for p in t) == int(0.1 * SW)
    v = validation_targets(5, SW, SH, 0.1)
    assert not set(v) & set(t)  # проверочные точки отличаются от калибровочных


def test_fit_and_accuracy():
    rng = np.random.default_rng(0)
    targets = calibration_targets(9, SW, SH, 0.08)
    X = np.vstack([synthetic_features([p] * 30, rng) for p in targets])
    Y = np.vstack([np.tile(p, (30, 1)) for p in targets])
    m = GazeModel(screen_w=SW, screen_h=SH).fit(X, Y)
    vt = validation_targets(9, SW, SH, 0.12)
    preds = np.array([np.median(m.predict_many(synthetic_features([p] * 20, rng)), axis=0) for p in vt])
    rep = accuracy_report(np.array(vt), preds, SW / 12, SW, 34.5, 60)
    assert rep["hit_rate"] >= 0.85
    assert rep["mean_error_px"] < 120


def test_save_load_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    targets = calibration_targets(9, SW, SH, 0.08)
    X = np.vstack([synthetic_features([p] * 10, rng) for p in targets])
    Y = np.vstack([np.tile(p, (10, 1)) for p in targets])
    m = GazeModel(screen_w=SW, screen_h=SH).fit(X, Y)
    m.save(tmp_path / "c.json")
    m2 = GazeModel.load(tmp_path / "c.json")
    assert np.allclose(m.predict_many(X), m2.predict_many(X))


def test_drift_correction():
    rng = np.random.default_rng(2)
    targets = calibration_targets(9, SW, SH, 0.08)
    X = np.vstack([synthetic_features([p] * 10, rng) for p in targets])
    Y = np.vstack([np.tile(p, (10, 1)) for p in targets])
    m = GazeModel(screen_w=SW, screen_h=SH).fit(X, Y)
    x = synthetic_features([(960, 540)], rng, noise=0)[0]
    x[0] += 0.01  # «дрейф» — сдвиг признака
    m.drift_correct(x, (960, 540))
    assert np.allclose(m.predict(x), (960, 540), atol=1)


def test_robust_samples_drop_outliers():
    rng = np.random.default_rng(3)
    s = rng.normal(0, 1, (50, 3))
    s[:3] = 50
    r = robust_samples(s)
    assert len(r) <= 47 and np.abs(r).max() < 10


def test_corrupted_profile_returns_none(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    assert GazeModel.load(p) is None
