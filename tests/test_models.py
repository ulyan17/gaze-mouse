import numpy as np
import pytest

from gazemouse.gaze.models import Regressor, candidates, logo_cv, select_model


def _groups(fn, n_side=4, per=15, noise=0.02, seed=0):
    rng = np.random.default_rng(seed)
    gZ, gY = [], []
    for a in np.linspace(-1, 1, n_side):
        for b in np.linspace(-1, 1, n_side):
            Z = np.array([a, b, 0.0]) + rng.normal(0, noise, (per, 3))
            gZ.append(Z)
            gY.append(np.tile(fn(a, b), (per, 1)))
    return gZ, gY


def test_linear_recovers_exact_map():
    Z = np.random.default_rng(1).normal(size=(40, 3))
    Y = Z @ np.array([[100, 5], [-3, 80], [0, 0]]) + [960, 540]
    for kind in ("linear", "ridge"):
        r = Regressor(kind, 1e-6).fit(Z, Y)
        assert np.allclose(r.predict(Z), Y, atol=0.5)


def test_poly2_beats_linear_on_curved_map():
    f = lambda a, b: np.array([960 + 500 * a + 120 * a * a, 540 + 300 * b + 80 * a * b])
    gZ, gY = _groups(f)
    lin = logo_cv(Regressor("linear", 0.0), gZ, gY).mean()
    poly = logo_cv(Regressor("poly2", 1e-4), gZ, gY).mean()
    assert poly < 0.5 * lin


def test_rbf_fits_and_predicts_finite():
    f = lambda a, b: np.array([960 + 500 * np.tanh(a), 540 + 300 * b])
    gZ, gY = _groups(f)
    r = Regressor("rbf", 1e-2, 0.2).fit(np.vstack(gZ), np.vstack(gY))
    p = r.predict(np.array([[0.3, -0.2, 0.0], [5.0, 5.0, 5.0]]))
    assert np.all(np.isfinite(p))


def test_selection_uses_grouped_cv_and_roundtrip():
    f = lambda a, b: np.array([960 + 500 * a, 540 + 300 * b])
    gZ, gY = _groups(f, n_side=3)
    reg, rep = select_model(gZ, gY)
    assert rep.cv and all("cv_mean_px" in r for r in rep.cv)
    assert reg.kind in ("linear", "ridge")       # на линейных данных выбирается простая модель
    r2 = Regressor.from_dict(reg.to_dict())
    Z = np.vstack(gZ)
    assert np.allclose(r2.predict(Z), reg.predict(Z))


def test_underdetermined_does_not_crash():
    gZ = [np.random.default_rng(i).normal(size=(5, 9)) for i in range(5)]
    gY = [np.tile([100.0 * i, 50.0], (5, 1)) for i in range(5)]
    reg, rep = select_model(gZ, gY)
    assert np.all(np.isfinite(reg.predict(np.zeros((1, 9)))))


def test_candidates_filter():
    assert {c.kind for c in candidates("poly2")} == {"poly2"}
    assert len(candidates("auto")) > 8
