import json

import numpy as np
import pytest

from gazemouse.config import Settings
from gazemouse.control.backends import RecordingBackend
from gazemouse.control.monitors import Monitor, VirtualDesktop
from gazemouse.engine import GazeEngine
from gazemouse.research import experiments as X
from gazemouse.research.logger import ResearchLogger
from gazemouse.research.plots import build_all
from gazemouse.research.protocols import AccuracyConfig, AccuracyProtocol
from gazemouse.simulation import SimulatedDetector, SimulatedUser, SyntheticSource

from .conftest import advance, run_calibration


def test_logged_session_and_plots(tmp_path):
    s = Settings()
    u = SimulatedUser(seed=9)
    mon = Monitor("m", "m", 0, 0, 1920, 1080, 1.0, True)
    eng = GazeEngine(s, SyntheticSource(u), SimulatedDetector(), RecordingBackend(), VirtualDesktop([mon]), mon)
    sess = run_calibration(eng, u, s)
    eng.mapper = sess.mapper
    lg = ResearchLogger(tmp_path, True, "anon", {"source": "synthetic", "monitor": mon.to_dict()})
    eng.logger = lg
    proto = AccuracyProtocol(AccuracyConfig(repetitions=1))
    proto.start(u._t_end)
    u.target_fn = lambda t: proto.current().target if proto.current() else (960, 540)
    from gazemouse.simulation import offline_frames
    for fr in offline_frames(u, 120, 30, t0=u._t_end):
        snap = eng.process(fr)
        tr = proto.current()
        if tr is not None:
            eng.target = tr.target
        proto.update(fr.t, snap.raw_gaze, snap.gaze, None, snap.tracking_ok and not snap.eyes_closed)
        if proto.done:
            break
    u.gesture(fr.t + 0.5, 0.9)
    u._t_end = fr.t
    advance(eng, u, 2)
    res = proto.results()
    res["source"] = "synthetic"
    lg.write_json("accuracy_pointing.json", res)
    lg.close()
    made = build_all(lg.dir)
    names = {p.name.split("_")[0] for p in made}
    assert {"01", "02", "03", "04", "05", "07", "11"} <= names
    assert res["gaze_raw"]["stats"]["n"] >= 20


def test_filter_experiment_shape():
    rows = X.exp_filters(seed=2, log=lambda *a: None)
    assert len(rows) == 10
    raw = next(r for r in rows if r["method"] == "none" and not r["stabilizer"])
    oe = next(r for r in rows if r["method"] == "one_euro" and not r["stabilizer"])
    assert oe["jitter_px"] < raw["jitter_px"]
    for r in rows:
        assert r["cpu_us_per_sample"] > 0


def test_blink_threshold_experiment_smoke():
    rows = X.exp_blink_thresholds(subjects=(3,), natural_minutes=0.5, natural_max=(320,), log=lambda *a: None)
    assert {r["mode"] for r in rows} == {"фиксированный порог", "адаптивный", "индивидуальный"}
    assert all(0.0 <= r["recall"] <= 1.0 for r in rows)
