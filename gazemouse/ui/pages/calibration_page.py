"""Страница калибровки: выбор режима и монитора, запуск мастера, последний результат."""
from __future__ import annotations

from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

from ..calibration_window import CalibrationWindow, ErrorMap
from ..widgets import Card, DwellButton, label

MODES = [(5, "Быстрая — 5 точек (≈30 с)"), (9, "Стандартная — 9 точек (≈45 с)"), (16, "Расширенная — 16 точек (≈70 с)")]


class CalibrationPage(QWidget):
    def __init__(self, ctl, win) -> None:
        super().__init__()
        self.ctl = ctl
        v = QVBoxLayout(self)
        v.setSpacing(14)
        top = QHBoxLayout()
        opts = Card()
        opts.lay.addWidget(label("Параметры калибровки", "h2"))
        g = QGridLayout()
        g.addWidget(label("Режим"), 0, 0)
        self.mode = QComboBox()
        for n, t in MODES:
            self.mode.addItem(t, n)
        self.mode.setCurrentIndex([m[0] for m in MODES].index(ctl.settings.calibration.points))
        g.addWidget(self.mode, 0, 1)
        g.addWidget(label("Монитор"), 1, 0)
        self.monitor = QComboBox()
        for m in ctl.monitors:
            self.monitor.addItem(m.describe(), m.id)
        idx = self.monitor.findData(ctl.monitor.id)
        self.monitor.setCurrentIndex(max(0, idx))
        self.monitor.currentIndexChanged.connect(lambda _: ctl.set_monitor(self.monitor.currentData()))
        g.addWidget(self.monitor, 1, 1)
        opts.lay.addLayout(g)
        self.head = QCheckBox("Этап движения головы (рекомендуется: компенсация поворотов головы)")
        self.head.setChecked(ctl.settings.calibration.head_motion_step)
        self.blink = QCheckBox("Сначала откалибровать моргание (уровни открытого и закрытого глаза)")
        self.blink.setChecked(ctl.profile is not None and not ctl.profile.blink)
        opts.lay.addWidget(self.head)
        opts.lay.addWidget(self.blink)
        row = QHBoxLayout()
        b = DwellButton("◎  Начать калибровку", role="primary")
        b.setMinimumHeight(90)
        b.clicked.connect(self.start)
        bb = DwellButton("◉  Только калибровка моргания")
        bb.setMinimumHeight(90)
        bb.clicked.connect(lambda: self.start(blink_only=True))
        row.addWidget(b, 2)
        row.addWidget(bb, 1)
        opts.lay.addLayout(row)
        opts.lay.addWidget(label(
            "Калибровку можно пройти без мыши и клавиатуры: она начинается сама, когда лицо найдено, а переход "
            "между точками происходит, когда взгляд устойчиво остановился на точке. Помощник может использовать "
            "клавиши: Пробел — начать, R — повторить точку, S — пропустить, Esc — отмена.", "muted"))
        opts.lay.addStretch(1)
        top.addWidget(opts, 1)
        res = Card()
        res.lay.addWidget(label("Последний результат", "h2"))
        self.summary = label("", None)
        res.lay.addWidget(self.summary)
        self.map = ErrorMap()
        res.lay.addWidget(self.map, 1)
        top.addWidget(res, 1)
        v.addLayout(top, 1)

    def on_show(self) -> None:
        p = self.ctl.profile
        if p is not None and p.calibrated:
            c = p.calibration
            m = c.get("metrics", {})
            st = m.get("stats") or {}
            lines = [f"Профиль: {p.name}", f"Дата: {c.get('date')}", f"Модель: {m.get('model')} (признаки {m.get('feature_set')})"]
            if st.get("median") is not None:
                lines.append(f"Медиана {st['median']:.0f} px, средняя {st['mean']:.0f} px, P95 {st['p95']:.0f} px")
            if m.get("hit_rate") is not None:
                lo, hi = m.get("hit_ci95") or (0, 1)
                lines.append(f"Попаданий в R = {m.get('radius', 60):.0f} px: {m['hit_rate'] * 100:.0f} % "
                             f"(95 % ДИ {lo * 100:.0f}–{hi * 100:.0f} %, проверочных точек {m.get('n_targets')})")
            lines += [f"⚠ {w}" for w in self.ctl.compatibility()]
            self.summary.setText("\n".join(lines))
            mon = c.get("monitor", {})
            self.map.set_data(c.get("validation_items", []), (mon.get("width", 1920), mon.get("height", 1080)),
                              m.get("radius", 60))
        else:
            self.summary.setText("Калибровка ещё не выполнена.")
            self.map.set_data([], (self.ctl.monitor.width, self.ctl.monitor.height), 60)

    def start(self, blink_only: bool = False) -> None:
        if self.ctl.calibration_window is not None or self.ctl.protocol_window is not None:
            return
        if self.ctl.engine is None:
            self.ctl.message.emit(self.ctl.error or "Камера не подключена")
            return
        self.ctl.stop_control("Калибровка")
        w = CalibrationWindow(self.ctl, self.mode.currentData(), self.head.isChecked(), self.blink.isChecked(), blink_only)
        self.ctl.calibration_window = w
        w.destroyed.connect(self.on_show)
        w.open_on_monitor()
