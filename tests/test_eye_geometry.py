import numpy as np
import pytest

from gazemouse.simulation import HeadState, SimulatedUser
from gazemouse.vision import landmarks as L
from gazemouse.vision.eye import eye_aspect_ratio, measure_face
from gazemouse.vision.head_pose import estimate_head_pose

W, H = 1280, 720


def face_at(target=(960, 540), head=None, seed=0, noise=0.0, openness=None):
    u = SimulatedUser(seed=seed, noise=noise, natural_blinks_per_min=0, head_sway=0)
    u.target_fn = lambda t: target
    u.head_fn = lambda t: head or HeadState()
    if openness is not None:
        u.gesture(0.0, 10.0, openness)
    st = None
    for t in np.arange(0.0, 1.0, 1 / 30):
        st = u.state(t)
    return st.faces[0]


def test_iris_belongs_to_own_eye():
    p = face_at() * np.array([W, H, W])
    for corners, iris in (((L.RIGHT_EYE_OUTER, L.RIGHT_EYE_INNER), L.RIGHT_IRIS),
                          ((L.LEFT_EYE_INNER, L.LEFT_EYE_OUTER), L.LEFT_IRIS)):
        xs = sorted(p[list(corners), 0])
        assert xs[0] < p[iris[0], 0] < xs[1]
    # правый глаз пользователя — слева в немзеркальном кадре
    assert p[L.RIGHT_IRIS[0], 0] < p[L.LEFT_IRIS[0], 0]


def test_normalized_features_follow_spec_formula():
    f = measure_face(face_at(), W, H)
    e = f.right
    ex = (e.p_right - e.p_left) / np.linalg.norm(e.p_right - e.p_left)
    gx = float((e.iris - e.p_left) @ ex) / np.linalg.norm(e.p_right - e.p_left)
    assert e.gx == pytest.approx(gx)
    assert 0.35 < e.gx < 0.65
    assert f.right.valid and f.left.valid


def test_gaze_left_right_changes_gx_sign_consistently():
    a = measure_face(face_at((100, 540)), W, H)     # левая часть экрана с точки зрения пользователя
    b = measure_face(face_at((1820, 540)), W, H)
    for ea, eb in ((a.right, b.right), (a.left, b.left)):
        assert ea.gx > eb.gx + 0.05   # в немзеркальном кадре радужка смещается вправо
    up = measure_face(face_at((960, 50)), W, H)
    down = measure_face(face_at((960, 1050)), W, H)
    assert down.right.gy > up.right.gy and down.right.openness_ratio < up.right.openness_ratio + 0.05


def test_mirror_equivariance():
    pts = face_at((400, 300))
    m = pts.copy()
    m[:, 0] = 1.0 - m[:, 0]
    a = measure_face(pts, W, H)
    b = measure_face(m, W, H)
    assert b.right.gx == pytest.approx(1.0 - a.right.gx, abs=1e-9)
    assert b.right.gy == pytest.approx(a.right.gy, abs=1e-9)


def test_closed_eye_low_ear_and_invalid():
    o = measure_face(face_at(), W, H)
    c = measure_face(face_at(openness="both"), W, H)
    assert c.right.ear < 0.35 * o.right.ear
    assert not c.right.valid and not c.left.valid


def test_zero_width_eye_and_missing_points():
    pts = face_at()
    z = pts.copy()
    z[L.RIGHT_EYE_INNER] = z[L.RIGHT_EYE_OUTER]
    f = measure_face(z, W, H)
    assert f is not None and not f.right.valid and np.isfinite(f.right.gx)
    assert measure_face(pts[:468], W, H) is None
    nan = pts.copy()
    nan[L.LEFT_IRIS[0], 0] = np.nan
    assert measure_face(nan, W, H) is None
    assert measure_face(None, W, H) is None


def test_ear_formula():
    p = np.array([[0, 0], [1, -1], [3, -1], [4, 0], [3, 1], [1, 1]], float)
    assert eye_aspect_ratio(p, (0, 1, 2, 3, 4, 5)) == pytest.approx(0.5)
    assert eye_aspect_ratio(np.zeros((6, 2)), (0, 1, 2, 3, 4, 5)) == 0.0


@pytest.mark.parametrize("yaw,pitch,roll", [(10, 0, 0), (-12, 0, 0), (0, 8, 0), (0, -8, 0), (0, 0, 10), (8, -5, 4)])
def test_head_pose_geometric(yaw, pitch, roll):
    ref = estimate_head_pose(face_at(), W, H)
    p = estimate_head_pose(face_at(head=HeadState(yaw=yaw, pitch=pitch, roll=roll)), W, H)
    assert p.valid
    assert p.yaw - ref.yaw == pytest.approx(yaw, abs=2.5)
    assert p.pitch - ref.pitch == pytest.approx(pitch, abs=2.5)
    assert p.roll - ref.roll == pytest.approx(roll, abs=2.5)


def test_head_pose_other_methods_are_finite():
    pts = face_at(head=HeadState(yaw=10))
    p = estimate_head_pose(pts, W, H, method="solvepnp")
    assert p.method == "solvepnp" and np.isfinite(p.yaw)
    q = estimate_head_pose(pts, W, H, matrix=np.eye(4) * 50, method="matrix")
    assert q.method in ("geometric", "matrix")


def test_scale_grows_when_closer():
    far = measure_face(face_at(head=HeadState(z=700)), W, H)
    near = measure_face(face_at(head=HeadState(z=500)), W, H)
    assert near.scale > far.scale * 1.3
