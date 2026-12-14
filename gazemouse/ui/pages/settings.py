"""Настройки: форма строится по описанию полей (тип, диапазон, допустимые значения) из config.py."""
from __future__ import annotations

import threading
from dataclasses import fields

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QScrollArea, QSpinBox,
                               QTabWidget, QVBoxLayout, QWidget)

from ...config import Settings
from ..theme import THEME_RU
from ..widgets import ConfirmDialog, DwellButton, label

SECTIONS = [("camera", "Камера"), ("tracking", "Отслеживание"), ("filter", "Сглаживание"), ("blink", "Моргание"),
            ("dwell", "Удержание взгляда"), ("control", "Управление"), ("ui", "Интерфейс"), ("calibration", "Калибровка")]

CHOICE_RU = {
    "auto": "автоматически", "msmf": "Media Foundation", "dshow": "DirectShow", "v4l2": "V4L2", "any": "любой",
    "A": "A — без компенсации головы", "B": "B — геометрическая нормализация", "C": "C — с позой головы",
    "linear": "линейная", "ridge": "ridge", "poly2": "полином 2-й степени", "rbf": "радиально-базисная",
    "geometric": "геометрическая", "solvepnp": "solvePnP", "matrix": "матрица MediaPipe",
    "none": "нет", "ema": "EMA", "adaptive_ema": "адаптивное EMA", "one_euro": "One Euro", "kalman": "Калман",
    "blink": "моргание обоими глазами", "wink": "подмигивание", "panel": "панель + подтверждение",
    "dwell": "удержание взгляда", "extra_long": "очень длинное моргание", "wink_left": "подмигивание левым",
    "wink_right": "подмигивание правым", "left": "левый клик", "right": "правый клик", "double": "двойной клик",
    "absolute": "абсолютное", "relative": "относительное", **THEME_RU,
}
EXTRA_LABELS = {"ema_tau_ms": "Постоянная времени EMA, мс", "one_euro_min_cutoff": "One Euro: минимальная частота среза",
                "one_euro_beta": "One Euro: β (реакция на скорость)", "scroll_speed": "Скорость прокрутки"}


class _Cams(QObject):
    found = Signal(list)


class SettingsPage(QWidget):
    def __init__(self, ctl, win) -> None:
        super().__init__()
        self.ctl = ctl
        v = QVBoxLayout(self)
        self.tabs = QTabWidget()
        v.addWidget(self.tabs, 1)
        self.editors: dict[tuple[str, str], QWidget] = {}
        self._build(ctl.settings)
        row = QHBoxLayout()
        self.b_cams = DwellButton("⟳  Найти камеры")
        self.b_cams.clicked.connect(self.find_cameras)
        b_apply = DwellButton("✓  Применить", role="primary")
        b_apply.clicked.connect(self.apply)
        b_reset = DwellButton("↺  По умолчанию")
        b_reset.clicked.connect(self.reset)
        row.addWidget(self.b_cams)
        row.addStretch(1)
        row.addWidget(b_reset)
        row.addWidget(b_apply)
        v.addLayout(row)
        self._cams = _Cams()
        self._cams.found.connect(self._on_cams)

    def _build(self, s: Settings) -> None:
        self.tabs.clear()
        self.editors.clear()
        for key, title in SECTIONS:
            sec = getattr(s, key)
            page = QWidget()
            form = QFormLayout(page)
            form.setLabelAlignment(Qt.AlignLeft)
            form.setVerticalSpacing(10)
            for f in fields(sec):
                meta = f.metadata or {}
                text = meta.get("label") or EXTRA_LABELS.get(f.name)
                if not text:
                    continue  # служебные параметры — только в файле настроек
                val = getattr(sec, f.name)
                if isinstance(val, bool):
                    w = QCheckBox()
                    w.setChecked(val)
                elif meta.get("choices"):
                    w = QComboBox()
                    for c in meta["choices"]:
                        w.addItem(CHOICE_RU.get(str(c), str(c)), c)
                    w.setCurrentIndex(max(0, w.findData(val)))
                elif isinstance(val, int):
                    w = QSpinBox()
                    w.setRange(int(meta.get("min") or 0), int(meta.get("max") or 100000))
                    w.setValue(val)
                else:
                    w = QDoubleSpinBox()
                    lo, hi = float(meta.get("min") or 0.0), float(meta.get("max") or 1e9)
                    w.setDecimals(3 if hi <= 10 else 1)
                    w.setRange(lo, hi)
                    w.setSingleStep((hi - lo) / 100 if hi < 1e8 else 1.0)
                    w.setValue(val)
                w.setAccessibleName(text)
                form.addRow(label(text), w)
                self.editors[(key, f.name)] = w
            sc = QScrollArea()
            sc.setWidgetResizable(True)
            sc.setWidget(page)
            self.tabs.addTab(sc, title)
        info = QWidget()
        il = QVBoxLayout(info)
        il.addWidget(label("Мониторы", "h2"))
        il.addWidget(label("\n".join(f"•  {m.describe()}, начало ({m.x}, {m.y})" for m in self.ctl.monitors)))
        il.addWidget(label("Управление мышью", "h2"))
        il.addWidget(label(self.ctl.backend_info.message))
        il.addWidget(label("Файл настроек и профили хранятся в пользовательском каталоге; удалить их можно на "
                           "странице «Профили» и «Исследования».", "muted"))
        il.addStretch(1)
        self.tabs.addTab(info, "Система")

    def collect(self) -> Settings:
        s = self.ctl.settings.copy()
        for (sec, name), w in self.editors.items():
            obj = getattr(s, sec)
            if isinstance(w, QCheckBox):
                setattr(obj, name, w.isChecked())
            elif isinstance(w, QComboBox):
                setattr(obj, name, w.currentData())
            else:
                setattr(obj, name, type(getattr(obj, name))(w.value()))
        # сочетания, которые должны оставаться согласованными
        if s.blink.open_fraction <= s.blink.close_fraction:
            s.blink.open_fraction = min(0.95, s.blink.close_fraction + 0.1)
        return s

    def apply(self) -> None:
        new = self.collect()
        from ..app import apply_theme

        self.ctl.apply_settings(new)
        apply_theme(self.ctl.app, new.ui)
        self.ctl.message.emit("Настройки применены")

    def reset(self) -> None:
        if ConfirmDialog("Вернуть все настройки к значениям по умолчанию?", self).exec():
            s = Settings()
            s.active_profile = self.ctl.settings.active_profile
            self._build(s)

    def find_cameras(self) -> None:
        self.b_cams.setEnabled(False)
        self.b_cams.setText("Поиск камер…")

        def work():
            from ...vision.camera import enumerate_cameras

            self._cams.found.emit(enumerate_cameras())
        threading.Thread(target=work, daemon=True).start()

    def _on_cams(self, cams: list) -> None:
        self.b_cams.setEnabled(True)
        self.b_cams.setText("⟳  Найти камеры")
        if not cams:
            self.ctl.message.emit("Камеры не найдены (если камера используется программой, она может не отображаться)")
            return
        self.ctl.message.emit("Найдены камеры: " + "; ".join(f"{c['index']} — {c['name']} ({c['width']}×{c['height']})" for c in cams))
        w = self.editors.get(("camera", "index"))
        if isinstance(w, QSpinBox) and cams:
            w.setValue(cams[0]["index"])
