import json

from gazemouse.config import Settings, atomic_write_json


def test_defaults_are_safe():
    s = Settings()
    assert s.control.countdown_s >= 1.0          # обратный отсчёт перед управлением
    assert s.blink.scheme == "blink"             # подмигивание не обязательно
    assert 300 <= s.dwell.time_ms <= 3000
    assert s.calibration.hit_radius_px == 60.0   # протокол ЛКИ: радиус 60 px


def test_roundtrip(tmp_path):
    s = Settings()
    s.filter.method = "kalman"
    s.ui.font_scale = 1.4
    p = s.save(tmp_path / "s.json")
    s2, issues = Settings.load(p)
    assert issues == []
    assert s2.filter.method == "kalman" and s2.ui.font_scale == 1.4


def test_invalid_values_are_reported_not_fatal():
    s, issues = Settings.from_dict({
        "filter": {"method": "magic", "deadzone_px": "big"},
        "dwell": {"time_ms": 50},                    # меньше минимума → ограничивается
        "camera": {"width": 777},                   # не из списка допустимых
        "ui": "не раздел",
        "unknown": 1,
    })
    assert s.filter.method == "one_euro"
    assert s.dwell.time_ms == 300.0
    assert s.camera.width == 1280
    assert len(issues) == 5


def test_corrupted_file(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{oops", encoding="utf-8")
    s, issues = Settings.load(p)
    assert s.version == 2 and issues and "повреждён" in issues[0]


def test_nan_and_bool_rejected():
    s, issues = Settings.from_dict({"filter": {"kalman_r_px": float("nan")}, "control": {"max_clicks": True}})
    assert s.filter.kalman_r_px == 45.0 and s.control.max_clicks == 4 and len(issues) == 2


def test_atomic_write(tmp_path):
    p = tmp_path / "a" / "b.json"
    atomic_write_json(p, {"x": "тест"})
    assert json.loads(p.read_text(encoding="utf-8")) == {"x": "тест"}
    assert not list(p.parent.glob("*.tmp"))
