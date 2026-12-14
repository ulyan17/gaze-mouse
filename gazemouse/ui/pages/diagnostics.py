"""Диагностика: видеопоток с ориентирами, EAR, поза головы, частота кадров, задержка, состояние жестов."""
from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ...gestures.blink import STATE_RU
from ..widgets import Card, CameraView, RollingPlot, label


class DiagnosticsPage(QWidget):
    FIELDS = [("state", "Состояние"), ("quality", "Качество отслеживания"), ("ear", "EAR правый / левый"),
              ("open", "Раскрытие правый / левый"), ("gaze_eye", "Радужка g_x, g_y (пр./лев.)"),
              ("head", "Положение головы"), ("blink", "Распознавание жестов"), ("screen", "Экранные координаты"),
              ("fps", "Частота обработки / камеры"), ("latency", "Обработка кадра (медиана / P95)"),
              ("age", "Возраст кадра"), ("dropped", "Пропущено кадров")]

    def __init__(self, ctl, win) -> None:
        super().__init__()
        self.ctl = ctl
        h = QHBoxLayout(self)
        h.setSpacing(14)
        left = QVBoxLayout()
        self.cam = CameraView()
        left.addWidget(self.cam, 3)
        self.plot = RollingPlot([("EAR правый", "accent"), ("EAR левый", "warn")])
        left.addWidget(self.plot, 1)
        h.addLayout(left, 3)
        side = Card()
        side.lay.addWidget(label("Показатели", "h2"))
        grid = QGridLayout()
        grid.setVerticalSpacing(6)
        self.vals: dict[str, QLabel] = {}
        for i, (k, t) in enumerate(self.FIELDS):
            grid.addWidget(label(t, "muted"), i, 0)
            v = label("—", "value")
            self.vals[k] = v
            grid.addWidget(v, i, 1)
        side.lay.addLayout(grid)
        self.tech = QCheckBox("Показывать техническую информацию")
        self.tech.setChecked(ctl.settings.ui.show_technical)
        side.lay.addWidget(self.tech)
        self.timings = label("", "muted")
        side.lay.addWidget(self.timings)
        self.overlay = QCheckBox("Ориентиры глаз на изображении")
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(lambda v: setattr(self.cam, "show_overlay", v))
        side.lay.addWidget(self.overlay)
        side.lay.addStretch(1)
        h.addWidget(side, 2)

    def on_snapshot(self, s) -> None:
        self.cam.set_snapshot(s, self.ctl.settings.camera.mirror_preview)
        e = s.eyes or {}
        ear_r, ear_l = e.get("ear_r"), e.get("ear_l")
        self.plot.add(s.t, {"EAR правый": ear_r, "EAR левый": ear_l})
        bl = self.ctl.engine.blink if self.ctl.engine else None
        if bl is not None and bl.right.thresholds():
            self.plot.lines = [(bl.right.thresholds()[0], "danger"), (bl.right.thresholds()[1], "ok")]
        v = self.vals
        v["state"].setText(s.app_state_ru)
        if s.calibrated:
            v["quality"].setText(f"{s.confidence * 100:.0f} %" + ("" if s.tracking_ok else " — нет отслеживания"))
        elif e:
            v["quality"].setText(f"глаза {e.get('q_r', 0) * 100:.0f} % / {e.get('q_l', 0) * 100:.0f} % (калибровки нет)")
        else:
            v["quality"].setText("лицо не найдено")
        v["ear"].setText(f"{ear_r:.3f} / {ear_l:.3f}" if ear_r is not None else "—")
        v["open"].setText(f"{e.get('open_r', 0) * 100:.0f} % / {e.get('open_l', 0) * 100:.0f} %" if e else "—")
        v["gaze_eye"].setText(f"{e.get('gx_r', 0):.3f}, {e.get('gy_r', 0):.3f} / {e.get('gx_l', 0):.3f}, {e.get('gy_l', 0):.3f}" if e else "—")
        hd = s.head or {}
        v["head"].setText(hd.get("text", "—"))
        v["blink"].setText(STATE_RU.get(s.blink_state, s.blink_state))
        v["screen"].setText(f"x = {s.gaze[0]:.0f}, y = {s.gaze[1]:.0f}" if s.gaze else "—")
        v["fps"].setText(f"{s.fps:.1f} / {s.camera_fps:.1f} кадр/с")
        v["latency"].setText(f"{s.latency_ms:.1f} / {s.latency_p95_ms:.1f} мс")
        v["age"].setText(f"{s.frame_age_ms:.0f} мс")
        v["dropped"].setText(str(s.dropped))
        if self.tech.isChecked():
            t = s.timings or {}
            names = {"convert": "преобразование", "mediapipe": "MediaPipe", "features": "признаки",
                     "quality": "качество", "gesture": "жесты", "regression": "регрессия", "filter": "фильтр",
                     "mouse": "мышь", "total": "всего"}
            self.timings.setText("Этапы, мс: " + ", ".join(f"{names.get(k, k)} {t[k]:.2f}" for k in names if k in t)
                                 + f"\nКамера: {(s.camera_info or {}).get('backend', '—')}, "
                                   f"поза головы: {hd.get('method', '—')}")
        else:
            self.timings.setText("")
