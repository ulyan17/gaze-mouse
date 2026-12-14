import numpy as np
import pytest

from gazemouse.config import BlinkSettings
from gazemouse.gestures import blink as B
from gazemouse.gestures.blink_calibration import BlinkCalibration
from gazemouse.gestures.dwell import DwellDetector

OPEN, CLOSED = 0.30, 0.06


def simulate(segments, fps=30, settings=None, levels=True, lost=()):
    """segments: [(длительность_с, ear_правый, ear_левый)] → (действия, автомат)."""
    s = settings or BlinkSettings()
    lv = (B.EyeLevels(OPEN, CLOSED), B.EyeLevels(OPEN, CLOSED)) if levels else None
    m = B.BlinkStateMachine(s, lv)
    t, events = 0.0, []
    for dur, er, el in [(1.0, OPEN, OPEN)] + segments + [(2.0, OPEN, OPEN)]:
        for _ in range(int(round(dur * fps))):
            if any(a <= t < b for a, b in lost):
                m.tracking_lost(t)
            else:
                events += m.update(t, er, el)
            t += 1.0 / fps
    return [e.action for e in events], m, events


def test_natural_blinks_ignored():
    seg = []
    for _ in range(20):
        seg += [(0.15, CLOSED, CLOSED), (2.0, OPEN, OPEN)]
    acts, m, _ = simulate(seg)
    assert acts == []
    assert sum(e.kind == B.NATURAL for e in m.history) == 20


def test_long_blink_left_click():
    acts, _, ev = simulate([(0.8, CLOSED, CLOSED)])
    assert acts == [B.LEFT_CLICK]
    assert 0 <= ev[0].latency_ms < 150


def test_double_short_is_double_without_extra_single():
    acts, _, _ = simulate([(0.4, CLOSED, CLOSED), (0.25, OPEN, OPEN), (0.4, CLOSED, CLOSED)])
    assert acts == [B.DOUBLE_CLICK]


def test_single_short_blink_does_nothing():
    acts, m, _ = simulate([(0.4, CLOSED, CLOSED)])
    assert acts == [] and m.pending is None


def test_extra_long_right_click_and_very_long_pause():
    assert simulate([(2.0, CLOSED, CLOSED)])[0] == [B.RIGHT_CLICK]
    assert simulate([(3.6, CLOSED, CLOSED)])[0] == [B.TOGGLE_PAUSE]
    s = BlinkSettings(pause_on_very_long=False)
    assert simulate([(3.6, CLOSED, CLOSED)], settings=s)[0] == []


def test_wink_scheme():
    s = BlinkSettings(scheme="wink")
    assert simulate([(0.5, OPEN, CLOSED)], settings=s)[0] == [B.LEFT_CLICK]
    assert simulate([(0.5, CLOSED, OPEN)], settings=s)[0] == [B.RIGHT_CLICK]
    assert simulate([(0.8, CLOSED, CLOSED)], settings=s)[0] == [B.DOUBLE_CLICK]
    assert simulate([(0.12, OPEN, CLOSED)], settings=s)[0] == []        # слишком короткое


def test_panel_and_dwell_schemes():
    assert simulate([(0.8, CLOSED, CLOSED)], settings=BlinkSettings(scheme="panel"))[0] == [B.CONFIRM]
    assert simulate([(0.8, CLOSED, CLOSED)], settings=BlinkSettings(scheme="dwell"))[0] == []


def test_debounce_single_frame_flicker():
    acts, m, _ = simulate([(1 / 30, CLOSED, CLOSED)] + [(0.1, OPEN, OPEN), (1 / 30, CLOSED, OPEN)] * 5)
    assert acts == [] and len(m.history) == 0


def test_reopen_flicker_inside_long_blink_is_one_episode():
    acts, m, _ = simulate([(0.35, CLOSED, CLOSED), (1 / 30, OPEN, OPEN), (0.4, CLOSED, CLOSED)])
    assert acts == [B.LEFT_CLICK] and len(m.history) == 1


def test_face_loss_mid_blink_cancels_gesture():
    """Регрессия дефекта D1: потеря лица посреди моргания не должна давать клик."""
    acts, m, _ = simulate([(0.15, CLOSED, CLOSED), (0.6, CLOSED, CLOSED), (0.1, OPEN, OPEN)], lost=[(1.15, 1.75)])
    assert acts == []
    acts, m, _ = simulate([(0.5, CLOSED, CLOSED), (0.8, CLOSED, CLOSED)], lost=[(1.3, 1.8)])
    assert acts == [] and m.cancelled >= 1


def test_gap_in_frames_cancels():
    s = BlinkSettings()
    m = B.BlinkStateMachine(s, (B.EyeLevels(OPEN, CLOSED), B.EyeLevels(OPEN, CLOSED)))
    ev = []
    t = 0.0
    for _ in range(30):
        ev += m.update(t, OPEN, OPEN); t += 1 / 30
    for _ in range(5):
        ev += m.update(t, CLOSED, CLOSED); t += 1 / 30
    t += 0.5   # пропуск кадров
    for _ in range(60):
        ev += m.update(t, OPEN, OPEN); t += 1 / 30
    assert ev == []


@pytest.mark.parametrize("fps", [15, 24, 30, 60])
def test_durations_independent_of_fps(fps):
    assert simulate([(0.8, CLOSED, CLOSED)], fps=fps)[0] == [B.LEFT_CLICK]
    assert simulate([(0.15, CLOSED, CLOSED)], fps=fps)[0] == []


def test_adaptive_thresholds_low_baseline():
    acts, m, _ = simulate([(0.8, 0.05, 0.05)], levels=False)
    assert acts == [B.LEFT_CLICK]
    # узкий разрез глаз: EAR открытого 0.18
    s = BlinkSettings()
    m = B.BlinkStateMachine(s)
    t, ev = 0.0, []
    for dur, e in [(1.5, 0.18), (0.8, 0.04), (1.5, 0.18)]:
        for _ in range(int(dur * 30)):
            ev += m.update(t, e, e); t += 1 / 30
    assert [x.action for x in ev] == [B.LEFT_CLICK]


def test_cooldown_blocks_repeated_clicks():
    s = BlinkSettings(cooldown_ms=3000)
    acts, _, _ = simulate([(0.8, CLOSED, CLOSED), (0.3, OPEN, OPEN), (0.8, CLOSED, CLOSED)], settings=s)
    assert acts == [B.LEFT_CLICK]


def test_states_reported():
    s = BlinkSettings()
    m = B.BlinkStateMachine(s, (B.EyeLevels(OPEN, CLOSED), B.EyeLevels(OPEN, CLOSED)))
    m.update(0.0, OPEN, OPEN)
    assert m.state == B.OPEN
    m.update(0.03, CLOSED, CLOSED)
    assert m.state == B.CLOSING and m.eyes_closed
    m.tracking_lost(0.06)
    assert m.state == B.TRACKING_LOST


def test_blink_calibration_levels_and_winks():
    bc = BlinkCalibration(natural_s=6.0)
    rng = np.random.default_rng(0)
    t = 0.0
    while bc.step != "done":
        v = bc.view(t)
        er = el = 0.31 + rng.normal(0, 0.005)
        if bc.step == "natural" and int(t * 10) % 25 == 0:
            er = el = 0.07
        if v["cue"] == "close":
            if bc.step == "closed":
                er = el = 0.07
            elif bc.step == "wink_left":
                el = 0.07
            elif bc.step == "wink_right":
                er = 0.07
        bc.update(t, er, el)
        t += 1 / 30
    r = bc.result
    assert r.right.open == pytest.approx(0.31, abs=0.02) and r.right.closed < 0.12
    assert r.wink_left_ok and r.wink_right_ok and r.recommended_scheme == "wink"
    assert 250 <= r.natural_max_ms <= 450
    assert B.EyeLevels(**r.right.to_dict()) == r.right


def test_dwell_detector():
    d = DwellDetector(1000, 60, 150, 1.5, 0)
    t, fired = 0.0, []
    rng = np.random.default_rng(3)
    while t < 1.5:
        e = d.update((500 + rng.normal(0, 10), 400 + rng.normal(0, 10)), t)
        if e:
            fired.append(e)
        t += 1 / 30
    assert len(fired) == 1 and 1000 <= fired[0].duration_ms < 1100
    # без ухода взгляда повторного клика нет
    for _ in range(90):
        assert d.update((500, 400), t) is None
        t += 1 / 30
    # ушли и вернулись — снова можно
    d.update((900, 400), t); t += 0.2
    got = None
    for _ in range(45):
        got = d.update((500, 400), t) or got
        t += 1 / 30
    assert got is not None


def test_dwell_tolerance_and_no_data():
    d = DwellDetector(600, 50, 150, 1.5, 0)
    t = 0.0
    for _ in range(9):
        d.update((300, 300), t); t += 1 / 30
    d.update((400, 300), t); t += 1 / 30           # кратковременный выход
    d.update(None, t); t += 1 / 30                 # моргание
    ev = None
    for _ in range(12):
        ev = d.update((302, 301), t) or ev
        t += 1 / 30
    assert ev is not None
    d2 = DwellDetector(600, 50, 100, 1.5, 0)
    d2.update((300, 300), 0.0)
    d2.update(None, 0.5)
    assert d2.anchor is None and d2.progress == 0.0
