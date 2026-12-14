import json

import pytest

from gazemouse.config import ControlSettings
from gazemouse.control.monitors import Monitor
from gazemouse.profiles import Profile, ProfileError, ProfileStore
from gazemouse.safety import AppState, SafetySupervisor


def sup(**kw):
    released = []
    s = SafetySupervisor(ControlSettings(**kw), on_release=lambda: released.append(1))
    return s, released


def test_starts_in_preview_and_requires_calibration():
    s, _ = sup()
    assert s.state == AppState.PREVIEW and not s.controlling
    ok, msg = s.request_activation(0.0, calibrated=False)
    assert not ok and "калибровку" in msg


def test_countdown_then_active_then_tracking_lost_and_recovery():
    s, rel = sup(countdown_s=3.0, recovery_ms=700)
    s.request_activation(0.0, True)
    s.on_frame(1.0, True, 1, 10)
    assert s.state == AppState.COUNTDOWN and s.countdown_left(1.0) == pytest.approx(2.0)
    s.on_frame(3.1, True, 1, 10)
    assert s.state == AppState.ACTIVE
    n = len(rel)
    s.on_frame(3.2, False, 0, 10)
    assert s.state == AppState.TRACKING_LOST and len(rel) > n       # кнопки отпущены
    assert not s.allows_clicks(1.0, 0.5)
    s.on_frame(3.3, True, 1, 10)
    s.on_frame(3.7, True, 1, 10)
    assert s.state == AppState.TRACKING_LOST
    s.on_frame(4.1, True, 1, 10)
    assert s.state == AppState.ACTIVE


def test_multiple_faces_and_stale_frames():
    s, _ = sup(countdown_s=0)
    s.request_activation(0.0)
    s.on_frame(0.1, True, 1, 10)
    s.on_frame(0.2, True, 2, 10)
    assert s.state == AppState.TRACKING_LOST and "несколько лиц" in s.reason
    s2, _ = sup(countdown_s=0)
    s2.request_activation(0.0)
    s2.on_frame(0.1, True, 1, 10)
    s2.on_frame(0.2, True, 1, 900)
    assert s2.state == AppState.TRACKING_LOST and "Устаревший" in s2.reason


def test_countdown_cancelled_if_face_lost():
    s, _ = sup(countdown_s=3)
    s.request_activation(0.0)
    s.on_frame(0.5, False, 0, 10)
    s.on_frame(1.2, False, 0, 10)
    assert s.state == AppState.PREVIEW and "отменён" in s.reason


def test_emergency_stop_pause_resume_device_error():
    s, rel = sup(countdown_s=0)
    s.request_activation(0.0)
    s.on_frame(0.1, True, 1, 10)
    s.pause("тест")
    assert s.state == AppState.PAUSED
    s.resume(1.0)
    assert s.state == AppState.COUNTDOWN
    s.on_frame(3.5, True, 1, 10)
    assert s.state == AppState.ACTIVE
    s.emergency_stop()
    assert s.state == AppState.PREVIEW
    s.request_activation(4.0)
    s.on_frame(4.1, True, 1, 10)
    s.on_camera(False, "Камера отключена")
    assert s.state == AppState.DEVICE_ERROR
    ok, _ = s.request_activation(5.0)
    assert not ok
    s.on_camera(True)
    assert s.state == AppState.PREVIEW
    assert rel


def test_profile_store_crud(tmp_path):
    st = ProfileStore(tmp_path)
    p = st.create("Иван")
    assert st.load(p.id).name == "Иван"
    q = st.create("Иван")
    assert q.name == "Иван (2)"
    st.rename(p.id, "Пётр")
    assert {x.name for x in st.list()} == {"Пётр", "Иван (2)"}
    out = st.export(p.id, tmp_path / "exp" / "p.json")
    imp = st.import_file(out)
    assert imp.id != p.id and imp.name.startswith("Пётр")
    st.delete(p.id)
    with pytest.raises(ProfileError):
        st.load(p.id)
    with pytest.raises(ProfileError):
        st.rename(q.id, "  ")
    with pytest.raises(ProfileError):
        st.load("../evil")


def test_corrupted_profiles(tmp_path):
    st = ProfileStore(tmp_path)
    (tmp_path / "bad.json").write_text("{nope", encoding="utf-8")
    (tmp_path / "bad2.json").write_text(json.dumps({"id": "x"}), encoding="utf-8")
    (tmp_path / "bad3.json").write_text(json.dumps({"id": "y", "name": "n", "created": "c", "updated": "u",
                                                     "calibration": {"mapper": {"garbage": 1}}}), encoding="utf-8")
    assert st.list() == []
    assert len(st.broken()) == 3
    with pytest.raises(ProfileError):
        st.import_file(tmp_path / "bad.json")


def test_compatibility_and_anonymity():
    p = Profile.new("Мария Иванова")
    assert p.compatibility(None, None) == ["Профиль не откалиброван"]
    p.calibration = {"mapper": {"x": 1}, "monitor": Monitor("A", "A", 0, 0, 1920, 1080, 1.0).to_dict(),
                     "camera": {"index": 0, "width": 1280, "height": 720}}
    warn = p.compatibility(Monitor("A", "A", 0, 0, 2560, 1440, 1.5), {"index": 1, "width": 640, "height": 480})
    text = " ".join(warn)
    assert "разрешение экрана" in text and "масштаб" in text and "другая камера" in text and "разрешение камеры" in text
    assert "Мария" not in p.anonymous_id() and len(p.anonymous_id()) == 12
