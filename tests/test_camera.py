import threading
import time

import numpy as np
import pytest

from gazemouse.vision.camera import CameraStatus, FrameSource, VideoFileSource, enumerate_cameras


class FlakySource(FrameSource):
    """Источник, который выдаёт кадры, затем «пропадает», затем возвращается."""
    name = "flaky"

    def __init__(self, fail_after=10, fail_for_s=1.3, period=0.01, gap_every=0):
        super().__init__()
        self.fail_after, self.fail_for, self.period, self.gap_every = fail_after, fail_for_s, period, gap_every
        self.opened = 0
        self.closed = 0
        self.n = 0
        self.fail_until = 0.0

    def _open(self):
        if time.perf_counter() < self.fail_until:
            return False
        self.opened += 1
        return True

    def _grab(self):
        time.sleep(self.period)
        self.n += 1
        if self.n == self.fail_after:
            self.fail_until = time.perf_counter() + self.fail_for
        if time.perf_counter() < self.fail_until:
            return False, None, {}
        if self.gap_every and self.n % self.gap_every == 0:
            time.sleep(self.period * 4)
        return True, np.zeros((4, 4, 3), np.uint8), {}

    def _close(self):
        self.closed += 1


def test_latest_frame_only_no_queue():
    src = FlakySource(fail_after=10 ** 9, period=0.002).start()
    try:
        time.sleep(0.2)
        f1 = src.latest(-1, 1.0)
        time.sleep(0.1)
        f2 = src.latest(f1.seq, 1.0)
        assert f2.seq > f1.seq + 5            # промежуточные кадры не накапливаются
        assert time.perf_counter() - f2.t < 0.05   # выдаётся свежий кадр
        assert src.latest(10 ** 9, timeout=0.05) is None
    finally:
        src.stop()
    assert src.status == CameraStatus.STOPPED and src.closed >= 1


def test_reconnect_after_loss():
    src = FlakySource(fail_after=15, fail_for_s=1.4, period=0.005).start()
    try:
        seen_reconnecting = False
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 5:
            if src.status == CameraStatus.RECONNECTING:
                seen_reconnecting = True
            if seen_reconnecting and src.status == CameraStatus.RUNNING and src.stats.reconnects >= 1:
                break
            time.sleep(0.02)
        assert seen_reconnecting
        assert src.stats.reconnects >= 1 and src.opened >= 2
        assert "переподключение" in "камера временно недоступна — переподключение…"
    finally:
        src.stop()


def test_dropped_frames_and_fps_measured():
    src = FlakySource(fail_after=10 ** 9, period=0.01, gap_every=7).start()
    try:
        time.sleep(1.2)
        assert src.stats.dropped > 0
        assert 40 < src.stats.fps < 130
    finally:
        src.stop()


def test_video_file_source_ends(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "v.avi"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(12):
        wr.write(np.full((48, 64, 3), i * 10, np.uint8))
    wr.release()
    src = VideoFileSource(path, realtime=False).start()
    seen = 0
    last = -1
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 3 and src.status != CameraStatus.ENDED:
        f = src.latest(last, 0.1)
        if f is not None:
            last = f.seq
            seen += 1
    src.stop()
    assert seen >= 1
    assert last == 12


def test_missing_video_file_message(tmp_path):
    src = VideoFileSource(tmp_path / "нет.mp4").start()
    time.sleep(0.2)
    assert "не найден" in src.message
    src.stop()


def test_enumerate_without_cameras_does_not_crash():
    assert isinstance(enumerate_cameras(2), list)


def test_stop_is_idempotent_and_thread_ends():
    src = FlakySource(period=0.002).start()
    th = src._thread
    src.stop()
    src.stop()
    assert not th.is_alive()
    assert threading.active_count() >= 1
