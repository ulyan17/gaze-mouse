import numpy as np

from gazemouse import landmarks as L
from gazemouse.features import extract

W, H = 1280, 720


def face(iris_dx=0.0, iris_dy=0.0, eye_open=1.0):
    """Синтетическое «лицо» из 478 точек: корректны только точки глаз и лица."""
    p = np.full((478, 3), 0.5)

    def eye(outer, inner, top, bottom, iris, ear_idx, cx, cy, left_to_right):
        h = 0.012 * eye_open
        # точки век
        p[ear_idx[1], :2] = (cx - 0.01, cy - h)
        p[ear_idx[2], :2] = (cx + 0.01, cy - h)
        p[ear_idx[4], :2] = (cx + 0.01, cy + h)
        p[ear_idx[5], :2] = (cx - 0.01, cy + h)
        p[top, :2], p[bottom, :2] = (cx, cy - h), (cx, cy + h)
        c = (cx + iris_dx * 0.06, cy + iris_dy * 0.06 * W / H)
        p[iris[0], :2] = c
        for k, (dx, dy) in zip(iris[1:], ((0.006, 0), (0, 0.006), (-0.006, 0), (0, -0.006))):
            p[k, :2] = (c[0] + dx, c[1] + dy)

    # правый глаз пользователя — слева в кадре: 33 (внешний) левее 133
    eye(L.RIGHT_EYE_OUTER, L.RIGHT_EYE_INNER, L.RIGHT_EYE_TOP, L.RIGHT_EYE_BOTTOM, L.RIGHT_IRIS,
        L.RIGHT_EYE_EAR, 0.42, 0.45, True)
    p[L.RIGHT_EYE_OUTER, :2], p[L.RIGHT_EYE_INNER, :2] = (0.39, 0.45), (0.45, 0.45)
    eye(L.LEFT_EYE_INNER, L.LEFT_EYE_OUTER, L.LEFT_EYE_TOP, L.LEFT_EYE_BOTTOM, L.LEFT_IRIS,
        L.LEFT_EYE_EAR, 0.58, 0.45, True)
    p[L.LEFT_EYE_INNER, :2], p[L.LEFT_EYE_OUTER, :2] = (0.55, 0.45), (0.61, 0.45)
    p[L.FACE_LEFT_EDGE, :2], p[L.FACE_RIGHT_EDGE, :2] = (0.32, 0.5), (0.68, 0.5)
    p[L.FOREHEAD, :2], p[L.CHIN, :2], p[L.NOSE_TIP, :2] = (0.5, 0.3), (0.5, 0.75), (0.5, 0.525)
    return p


def test_iris_offset_sign():
    c = extract(face(), W, H)
    r = extract(face(iris_dx=0.1), W, H)
    assert r.gaze_xy[0] > c.gaze_xy[0] + 0.05
    d = extract(face(iris_dy=0.1), W, H)
    assert d.gaze_xy[1] > c.gaze_xy[1]


def test_ear_drops_when_eye_closes():
    open_ = extract(face(eye_open=1.0), W, H)
    closed = extract(face(eye_open=0.15), W, H)
    assert closed.right.ear < 0.3 * open_.right.ear
    assert closed.left.ear < 0.3 * open_.left.ear


def test_head_pose_centered():
    f = extract(face(), W, H)
    assert abs(f.yaw) < 1e-6 and abs(f.pitch) < 0.05


def test_vector_shapes():
    f = extract(face(), W, H)
    assert f.vector("gaze").shape == (7,)
    assert f.vector("head").shape == (4,)


def test_too_few_points():
    assert extract(np.zeros((468, 3)), W, H) is None
