import numpy as np

from gazemouse.simulation import HeadState, SimulatedUser, render_face
from gazemouse.vision.eye import measure_face
from gazemouse.vision.quality import QualityMonitor, assess, image_metrics


def _face(z=600.0):
    u = SimulatedUser(seed=1, noise=0, natural_blinks_per_min=0, head_sway=0)
    u.head_fn = lambda t: HeadState(z=z)
    st = u.state(0.5)
    return st, measure_face(st.faces[0], 1280, 720)


def test_dark_and_bright_images():
    st, f = _face()
    img = render_face(st, 1280, 720)
    msgs = assess(image_metrics((img * 0.25).astype(np.uint8), f.bbox), f, 1).messages()
    assert "Недостаточное освещение лица" in msgs
    bright = np.clip(img.astype(int) + 150, 0, 255).astype(np.uint8)
    assert any("засветка" in m for m in assess(image_metrics(bright, f.bbox), f, 1).messages())


def test_distance_messages():
    _, far = _face(1600)
    assert "Расположитесь немного ближе к камере" in assess({}, far, 1).messages()
    _, near = _face(250)
    assert "Отодвиньтесь немного от камеры" in assess({}, near, 1).messages()


def test_no_face_and_multiple_faces():
    assert "Лицо не найдено — посмотрите в камеру" in assess({}, None, 0).messages()
    _, f = _face()
    assert any("несколько лиц" in m for m in assess({}, f, 2).messages())


def test_monitor_requires_persistence():
    st, f = _face(1600)
    qm = QualityMonitor(persist_s=1.0)
    assert qm.update(None, f, 1, t=0.0).messages() == []        # одиночный кадр не вызывает сообщения
    assert "Расположитесь немного ближе к камере" in qm.update(None, f, 1, t=1.1).messages()
    assert any("несколько лиц" in m for m in qm.update(None, f, 2, t=1.2).messages())  # немедленно
