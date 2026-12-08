"""Детектор морганий на синтетических последовательностях EAR (30 кадров/с)."""
from gazemouse.blink import (DOUBLE_CLICK, LEFT_CLICK, NATURAL_BLINK, RIGHT_CLICK, TOGGLE_PAUSE,
                             BlinkDetector)
from gazemouse.config import Config

FPS = 30
OPEN, CLOSED = 0.30, 0.08


def simulate(cfg, segments):
    """segments: [(длительность_с, ear_правый, ear_левый), ...] → список событий."""
    det = BlinkDetector(cfg)
    t, events = 0.0, []
    for dur, er, el in [(1.0, OPEN, OPEN)] + segments + [(2.0, OPEN, OPEN)]:
        for _ in range(int(round(dur * FPS))):
            events += det.update(er, el, t)
            t += 1 / FPS
    return [e.kind for e in events], det


def test_natural_blink_ignored():
    kinds, det = simulate(Config(), [(0.15, CLOSED, CLOSED)])
    assert kinds == []
    assert det.history[-1].kind == NATURAL_BLINK


def test_left_wink_is_left_click():
    kinds, _ = simulate(Config(), [(0.5, OPEN, CLOSED)])
    assert kinds == [LEFT_CLICK]


def test_right_wink_is_right_click():
    kinds, _ = simulate(Config(), [(0.5, CLOSED, OPEN)])
    assert kinds == [RIGHT_CLICK]


def test_long_blink_is_double_click():
    kinds, _ = simulate(Config(), [(0.7, CLOSED, CLOSED)])
    assert kinds == [DOUBLE_CLICK]


def test_very_long_blink_toggles_pause():
    kinds, _ = simulate(Config(), [(3.0, CLOSED, CLOSED)])
    assert kinds == [TOGGLE_PAUSE]


def test_series_of_natural_blinks_no_clicks():
    seg = []
    for _ in range(10):
        seg += [(0.12, CLOSED, CLOSED), (2.5, OPEN, OPEN)]
    kinds, det = simulate(Config(), seg)
    assert kinds == []
    assert sum(e.kind == NATURAL_BLINK for e in det.history) == 10


def test_blink_scheme_single_and_double():
    cfg = Config(click_scheme="blink")
    kinds, _ = simulate(cfg, [(0.6, CLOSED, CLOSED)])
    assert kinds == [LEFT_CLICK]
    kinds, _ = simulate(cfg, [(0.6, CLOSED, CLOSED), (0.4, OPEN, OPEN), (0.6, CLOSED, CLOSED)])
    assert kinds == [DOUBLE_CLICK]
    kinds, _ = simulate(cfg, [(1.6, CLOSED, CLOSED)])
    assert kinds == [RIGHT_CLICK]


def test_adaptive_threshold_low_baseline():
    """У человека с узким разрезом глаз EAR открытого глаза ~0.2 — порог подстраивается."""
    det = BlinkDetector(Config())
    t = 0.0
    evs = []
    for dur, e in [(1.0, 0.20), (0.5, 0.06), (2.0, 0.20)]:
        for _ in range(int(dur * FPS)):
            evs += det.update(0.20, e, t)
            t += 1 / FPS
    assert [x.kind for x in evs] == [LEFT_CLICK]
