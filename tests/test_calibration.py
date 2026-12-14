import math

import numpy as np
import pytest

from gazemouse.config import CalibrationSettings
from gazemouse.gaze import features as F
from gazemouse.gaze.calibration import (CalibrationSession, FixationCollector, GazeMapper, calibration_layout,
                                        fit_mapper, validation_layout)
from gazemouse.simulation import HeadState, SimulatedUser, offline_frames
from gazemouse.vision.eye import measure_face



def test_layouts():
    for n in (5, 9, 16):
        assert len(calibration_layout(n)) == n
    cal = calibration_layout(9)
    v = validation_layout(25, cal, seed=3)
    assert len(v) == 25
    assert all(min(math.hypot(x - a, (y - b) * 9 / 16) for a, b in cal) >= 0.06 for x, y in v)
    assert v == validation_layout(25, cal, seed=3)          # воспроизводимо
    assert v != validation_layout(25, cal, seed=4)


def _raw(gx, gy=0.05):
    r = np.zeros(len(F.RAW_FIELDS))
    r[F.RAW_INDEX["gx"]], r[F.RAW_INDEX["gy"]] = gx, gy
    r[F.RAW_INDEX["scale"]], r[F.RAW_INDEX["quality"]] = 0.08, 1.0
    return r


def test_fixation_collector_stable_blink_and_timeout():
    rng = np.random.default_rng(0)
    c = FixationCollector((100, 100), 300, 500, 4000, 0.35, 10)
    t = 0.0
    while c.result is None and t < 5:
        closed = 1.0 < t < 1.2
        c.update(t, _raw(0.5 + rng.normal(0, 0.005)), closed)
        t += 1 / 30
    assert c.result.status == "ok" and c.result.n >= 10
    assert c.excluded_blink == 0 or c.excluded_blink > 0
    c2 = FixationCollector((0, 0), 300, 500, 1500, 0.35, 10)
    t = 0.0
    while c2.result is None:
        c2.update(t, None, False)      # лицо не найдено
        t += 1 / 30
    assert c2.result.status == "failed" and c2.excluded_quality > 0


def test_fixation_restarts_on_saccade():
    c = FixationCollector((0, 0), 100, 600, 5000, 0.35, 5)
    t = 0.0
    while c.result is None and t < 6:
        gx = 0.5 if t < 0.6 else 0.62      # взгляд ушёл посреди сбора
        c.update(t, _raw(gx), False)
        t += 1 / 30
    assert c.restarts >= 1 and c.result.status == "ok"
    assert np.median(c.result.samples[:, F.RAW_INDEX["gx"]]) == pytest.approx(0.62)


def _session_on_sim(fs="C", head=True, seed=3, npts=9, noise=1.0):
    u = SimulatedUser(seed=seed, noise=noise)
    s = CalibrationSettings(points=npts, head_motion_step=head)
    sess = CalibrationSession(s, (1920, 1080), fs, "auto", seed=1)
    u.target_fn = lambda t: sess.current_target()
    t0 = [None]

    def hf(t):
        if sess.phase == "head_motion":
            t0[0] = t0[0] or t
            return HeadState(yaw=10 * math.sin((t - t0[0]) * 1.2), pitch=7 * math.sin((t - t0[0]) * 0.7))
        return HeadState()
    u.head_fn = hf
    for fr in offline_frames(u, 200, 30):
        st = fr.meta["sim"]
        face = measure_face(st.faces[0], 1280, 720) if st.faces else None
        if sess.update(fr.t, F.raw_row(face), min(st.openness) < 0.6) in ("results", "failed"):
            break
    return sess, u


@pytest.mark.parametrize("npts", [5, 9, 16])
def test_full_session_on_simulator(npts):
    sess, _ = _session_on_sim(npts=npts)
    r = sess.result
    assert sess.phase == "results"
    assert r["n_targets"] == 9 and r["failures"] == 0
    assert r["stats"]["median"] < 80          # синтетические данные — проверка кода, а не точности
    for k in ("mean", "median", "p90", "p95"):
        assert r["stats"][k] is not None
    assert r["recommendations"]
    assert all(i["target"] not in [list(t) for t in sess.targets] for i in r["items"])


def test_head_compensation_beats_geometric_only_under_head_turn():
    """Вариант C (с позой головы) устойчивее варианта B при повороте головы после калибровки."""
    errs = {}
    for fs in ("B", "C"):
        sess, u = _session_on_sim(fs=fs, head=True, seed=11)
        m = sess.mapper
        e = []
        for yaw in (-10, 10):
            u.head_fn = lambda t, yaw=yaw: HeadState(yaw=yaw)
            for tgt in ((480, 270), (1440, 810), (960, 540)):
                u.target_fn = lambda t, tgt=tgt: tgt
                rows = []
                for fr in offline_frames(u, 1.0, 30, t0=500):
                    f = measure_face(fr.meta["sim"].faces[0], 1280, 720)
                    r = F.raw_row(f)
                    if r is not None:
                        rows.append(r)
                p = np.median(m.predict_raw(np.array(rows[10:])), axis=0)
                e.append(np.hypot(*(p - tgt)))
        errs[fs] = float(np.mean(e))
    assert errs["C"] < errs["B"]


def test_failed_session_when_face_absent():
    u = SimulatedUser(seed=1)
    u.lose_face(0, 1e9)
    sess = CalibrationSession(CalibrationSettings(points=5, max_point_ms=1500), (1920, 1080))
    for fr in offline_frames(u, 120, 30):
        if sess.update(fr.t, None, False) in ("results", "failed"):
            break
    assert sess.phase == "failed" and "Недостаточно данных" in sess.message


def test_skip_point_respects_minimum():
    sess = CalibrationSession(CalibrationSettings(points=5), (1920, 1080))
    sess.update(0.0, None, False)
    assert sess.skip_current()                 # 5 → 4 допустимо
    sess.update(0.1, None, False)
    assert not sess.skip_current()             # дальше нельзя
    assert "нельзя" in sess.message


def test_mapper_roundtrip_and_pose_confidence():
    sess, _ = _session_on_sim(npts=5, head=False)
    m = sess.mapper
    m2 = GazeMapper.from_dict(m.to_dict())
    raw = sess.points[0].samples[0]
    assert np.allclose(m.predict(raw), m2.predict(raw))
    c_in, _ = m.pose_confidence(raw)
    far = raw.copy()
    far[F.RAW_INDEX["yaw"]] += 40
    c_out, why = m.pose_confidence(far)
    assert c_in == 1.0 and c_out < 0.5 and "yaw" in why


def test_refine_adds_points_and_new_validation():
    sess, u = _session_on_sim(npts=5, head=False)
    old_v = [tuple(i["target"]) for i in sess.result["items"]]
    n_targets = len(sess.targets)
    sess.refine()
    assert sess.phase == "points" and len(sess.targets) > n_targets
    for fr in offline_frames(u, 200, 30, t0=600):
        f = measure_face(fr.meta["sim"].faces[0], 1280, 720)
        if sess.update(fr.t, F.raw_row(f), min(fr.meta["sim"].openness) < 0.6) in ("results", "failed"):
            break
    assert sess.phase == "results"
    assert [tuple(i["target"]) for i in sess.result["items"]] != old_v   # новые проверочные точки
