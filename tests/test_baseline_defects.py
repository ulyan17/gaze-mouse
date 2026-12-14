"""Воспроизведение дефектов, найденных при первоначальном аудите (docs/audit_initial.md).

Тесты помечены xfail(strict=True): они фиксируют, что дефект существует в
исходной версии. После исправления эти тесты заменяются рабочими тестами
нового кода.
"""
import numpy as np
import pytest

from gazemouse.blink import BlinkDetector
from gazemouse.calibration import calibration_targets
from gazemouse.config import Config


@pytest.mark.xfail(strict=True, reason="D1: потеря лица посреди моргания даёт ложный клик")
def test_face_loss_mid_blink_produces_no_click():
    det, t, events = BlinkDetector(Config()), 0.0, []
    for _ in range(30):
        events += det.update(0.3, 0.3, t)
        t += 1 / 30
    for _ in range(4):  # естественное моргание 0.13 с
        events += det.update(0.08, 0.08, t)
        t += 1 / 30
    t += 0.6  # лицо потеряно на 0.6 с: движок не вызывает update
    for _ in range(60):
        events += det.update(0.3, 0.3, t)
        t += 1 / 30
    assert events == []


@pytest.mark.xfail(strict=True, reason="D5: цели теста точности пересекаются с калибровочными")
def test_accuracy_targets_do_not_overlap_calibration():
    calib = set(calibration_targets(9, 1920, 1080, 0.08))
    xs, ys = np.linspace(0.1, 0.9, 5), np.linspace(0.15, 0.85, 3)
    acc = {(int(x * 1920), int(y * 1080)) for y in ys for x in xs}
    assert not calib & acc
