import math

import numpy as np
import pytest

from gazemouse.engine import EngineEvent
from gazemouse.gaze.calibration import calibration_layout
from gazemouse.research.protocols import AccuracyConfig, AccuracyProtocol, BlinkProtocol, default_scenarios


def run_accuracy(cfg, noise=10.0, lose_every=0, seed=0):
    rng = np.random.default_rng(seed)
    p = AccuracyProtocol(cfg)
    t = 0.0
    p.start(t)
    k = 0
    while not p.done and t < 1000:
        tr = p.current()
        ok = not (lose_every and tr.id % lose_every == 0)
        raw = (tr.target[0] + rng.normal(0, noise), tr.target[1] + rng.normal(0, noise))
        filt = (tr.target[0] + rng.normal(0, noise / 3), tr.target[1] + rng.normal(0, noise / 3))
        p.update(t, raw, filt, None, ok)
        t += 1 / 30
        k += 1
    return p


def test_accuracy_protocol_definition():
    cal = calibration_layout(9)
    cfg = AccuracyConfig(calibration_points=cal, repetitions=2, seed=5)
    p = AccuracyProtocol(cfg)
    assert len(p.positions) >= 25 and len(p.trials) == 2 * len(p.positions)
    w, h = cfg.screen
    for x, y in p.positions:
        assert min(math.hypot(x / w - a, (y / h - b) * 9 / 16) for a, b in cal) >= 0.06
    assert [t.target for t in p.trials] == [t.target for t in AccuracyProtocol(cfg).trials]   # воспроизводимо
    assert [t.target for t in p.trials] != [t.target for t in AccuracyProtocol(AccuracyConfig(seed=6)).trials]


def test_accuracy_protocol_metrics_and_failures():
    p = run_accuracy(AccuracyConfig(repetitions=1), noise=8.0, lose_every=5)
    r = p.results()
    raw = r["gaze_raw"]
    assert raw["failures"] == 5                          # 25 попыток, каждая пятая — без отслеживания
    assert raw["hit_rate_main"]["n"] == 25               # неудачные — в знаменателе
    assert raw["hit_rate_main"]["rate"] == pytest.approx(20 / 25)
    assert r["gaze_filtered"]["stats"]["median"] < raw["stats"]["median"]
    assert r["cursor"] is None                           # курсор не измерялся
    assert r["tracking_loss_fraction"] > 0.1
    assert "angular_deg" not in raw                      # без измеренных размеров — без градусов
    assert {"центр", "периферия"} >= set(raw["by_zone"])


def test_accuracy_protocol_angular_only_with_measurements():
    p = run_accuracy(AccuracyConfig(repetitions=1, screen_width_mm=344.0, distance_mm=600.0), noise=5.0)
    assert p.results()["gaze_raw"]["angular_deg"]["median"] < 1.0


def test_selection_and_click_modes():
    p = run_accuracy(AccuracyConfig(repetitions=1, mode="selection"), noise=5.0)
    assert p.results()["selection"]["rate"] == 1.0
    p = AccuracyProtocol(AccuracyConfig(repetitions=1, mode="click"))
    p.start(0.0)
    t = 0.0
    while not p.done:
        tr = p.current()
        t += 0.5
        p.gesture(t, (tr.target[0] + 10, tr.target[1]) if tr.id % 2 else (tr.target[0] + 200, tr.target[1]))
    c = p.results()["click"]
    assert 0.3 < c["rate"] < 0.7


def ev(t, action):
    return EngineEvent("gesture", t, {"action": action, "gesture": "long", "latency_ms": 70.0})


def test_blink_protocol_scoring():
    sc = default_scenarios("blink", True, short=True)
    p = BlinkProtocol(sc, "blink")
    t = 0.0
    p.next(t)
    while not p.done:
        cur = p.current()
        events = []
        for c in p.cues:
            if c["scenario"] == cur.key and c["expected"] and abs(t - (c["t"] + 1.0)) < 0.017:
                events.append(ev(t, c["expected"]))
        if cur.key == "natural" and abs(t - 10.0) < 0.017:
            events.append(ev(t, "left_click"))           # одна ложная активация
        p.update(t, events, [])
        t += 1 / 30
    r = p.results()
    cl = r["classification"]
    assert cl["fn"] == 0 and cl["tp"] == sum(1 for c in p.cues if c["expected"])
    assert r["false_clicks_negative"] == 1 and r["false_clicks_per_min_ci95"][1] > r["false_clicks_per_min"]
    assert r["confusion"]["left_click"]["left_click"] >= 3
    assert "Целевые показатели" in r["note"]
