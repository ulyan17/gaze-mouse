"""Исследовательский режим ЛКИ ГУАП: запись данных с согласия, протоколы испытаний, экспорт, графики."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QListWidget,
                               QListWidgetItem, QVBoxLayout, QWidget)

from ...paths import research_dir
from ...research.logger import ResearchLogger, export_xlsx
from ..protocol_window import ProtocolWindow, summarize_accuracy, summarize_blink
from ..widgets import Card, DwellButton, confirm, label

CONSENT_TEXT = (
    "Я согласен(на) на запись обезличенных данных отслеживания: координаты взгляда, признаки глаз, положение головы, "
    "EAR, события жестов, показатели производительности. Изображения и видео с камеры, содержимое экрана и набираемый "
    "текст НЕ записываются. Данные хранятся только на этом компьютере и могут быть удалены в любой момент."
)


class ResearchPage(QWidget):
    def __init__(self, ctl, win) -> None:
        super().__init__()
        self.ctl = ctl
        self.logger: ResearchLogger | None = None
        h = QHBoxLayout(self)
        left = QVBoxLayout()
        rec = Card()
        rec.lay.addWidget(label("Запись сеанса", "h2"))
        self.consent = QCheckBox("Согласие участника на запись данных")
        self.consent.setToolTip(CONSENT_TEXT)
        rec.lay.addWidget(self.consent)
        rec.lay.addWidget(label(CONSENT_TEXT, "muted"))
        row = QHBoxLayout()
        self.b_rec = DwellButton("●  Начать запись")
        self.b_rec.clicked.connect(self.toggle_record)
        row.addWidget(self.b_rec)
        self.rec_state = label("Запись не ведётся", "value")
        row.addWidget(self.rec_state, 1)
        rec.lay.addLayout(row)
        left.addWidget(rec)
        tests = Card()
        tests.lay.addWidget(label("Протоколы испытаний", "h2"))
        g = QGridLayout()
        g.addWidget(label("Режим протокола точности"), 0, 0)
        self.mode = QComboBox()
        for k, t in (("pointing", "Точность позиционирования (фиксация)"), ("selection", "Выбор цели удержанием"),
                     ("click", "Клик морганием по цели")):
            self.mode.addItem(t, k)
        g.addWidget(self.mode, 0, 1)
        g.addWidget(label("Ширина экрана, мм (измеренная, необязательно)"), 1, 0)
        self.width_mm = QDoubleSpinBox()
        self.width_mm.setRange(0, 2000)
        self.width_mm.setSpecialValueText("не измерено")
        g.addWidget(self.width_mm, 1, 1)
        g.addWidget(label("Расстояние до глаз, мм (измеренное)"), 2, 0)
        self.dist_mm = QDoubleSpinBox()
        self.dist_mm.setRange(0, 2000)
        self.dist_mm.setSpecialValueText("не измерено")
        g.addWidget(self.dist_mm, 2, 1)
        self.short = QCheckBox("Сокращённый вариант (для демонстрации; не для отчётов)")
        g.addWidget(self.short, 3, 0, 1, 2)
        tests.lay.addLayout(g)
        r2 = QHBoxLayout()
        b_acc = DwellButton("◎  Протокол точности", role="primary")
        b_acc.clicked.connect(lambda: self.run("accuracy"))
        b_bl = DwellButton("◉  Протокол моргания")
        b_bl.clicked.connect(lambda: self.run("blink"))
        r2.addWidget(b_acc)
        r2.addWidget(b_bl)
        tests.lay.addLayout(r2)
        tests.lay.addWidget(label("Угловая ошибка в градусах вычисляется только при введённых измеренных значениях. "
                                  "Результаты испытаний сохраняются в каталоге сеанса.", "muted"))
        left.addWidget(tests)
        h.addLayout(left, 1)
        right = Card()
        right.lay.addWidget(label("Сохранённые сеансы и результаты", "h2"))
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._details)
        right.lay.addWidget(self.list, 1)
        self.details = label("", None)
        right.lay.addWidget(self.details)
        r3 = QHBoxLayout()
        for t, fn in (("⇪  XLSX", self.export_xlsx), ("📈  Графики", self.plots), ("📂  Открыть папку", self.open_dir),
                      ("🗑  Удалить все данные", self.delete_all)):
            b = DwellButton(t, role="danger" if "Удалить" in t else None)
            b.clicked.connect(fn)
            r3.addWidget(b)
        right.lay.addLayout(r3)
        h.addWidget(right, 1)

    def on_show(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        self.list.clear()
        for d in sorted(research_dir().iterdir(), reverse=True):
            if d.is_dir():
                n = len(list(d.glob("*.json")))
                it = QListWidgetItem(f"{d.name}  ({n} файл(ов) результатов)")
                it.setData(256, str(d))
                self.list.addItem(it)

    def _dir(self) -> Path | None:
        it = self.list.currentItem()
        return Path(it.data(256)) if it else None

    def _details(self, *a) -> None:
        d = self._dir()
        if d is None:
            self.details.setText("")
            return
        parts = []
        for f in sorted(d.glob("*.json")):
            if f.name == "meta.json":
                continue
            try:
                r = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            src = " (синтетический источник)" if r.get("source") == "synthetic" else ""
            if r.get("protocol") == "accuracy":
                parts.append(f"{f.name}{src}:\n{summarize_accuracy(r)}")
            elif r.get("protocol") == "blink":
                parts.append(f"{f.name}{src}:\n{summarize_blink(r)}")
        self.details.setText("\n\n".join(parts[:3]) or "Протоколы в этом сеансе не проводились")

    def toggle_record(self) -> None:
        e = self.ctl.engine
        if self.logger is None:
            if not self.consent.isChecked():
                self.ctl.message.emit("Запись возможна только после отметки согласия участника")
                return
            meta = {"source": self.ctl.source_kind, "settings": self.ctl.settings.to_dict(),
                    "monitor": self.ctl.monitor.to_dict()}
            if self.ctl.profile and self.ctl.profile.calibrated:
                meta["calibration"] = {k: self.ctl.profile.calibration.get(k) for k in ("date", "metrics", "monitor", "camera")}
                meta["calibration"]["model"] = self.ctl.profile.calibration["mapper"].get("selection", {}).get("chosen")
            self.logger = ResearchLogger(research_dir(), True, self.ctl.profile.anonymous_id() if self.ctl.profile else "", meta)
            if e is not None:
                e.set_logger(self.logger)
            self.b_rec.setText("■  Остановить запись")
            self.rec_state.setText(f"● Идёт запись: {self.logger.session}")
        else:
            if e is not None:
                e.set_logger(None)
            self.logger.close()
            self.logger = None
            self.b_rec.setText("●  Начать запись")
            self.rec_state.setText("Запись не ведётся")
            self.refresh()

    def run(self, kind: str) -> None:
        if self.ctl.protocol_window is not None or self.ctl.calibration_window is not None:
            return                                   # второй протокол поверх открытого не запускается
        if self.ctl.engine is None:
            self.ctl.message.emit(self.ctl.error or "Камера не подключена")
            return
        if kind == "accuracy" and not (self.ctl.profile and self.ctl.profile.calibrated):
            self.ctl.message.emit("Для протокола точности нужна калибровка")
            return
        mm = (self.width_mm.value(), self.dist_mm.value()) if self.width_mm.value() > 0 and self.dist_mm.value() > 0 else None
        w = ProtocolWindow(self.ctl, kind, self.logger, self.mode.currentData(), self.short.isChecked(), mm=mm)
        w.destroyed.connect(self.refresh)
        self.ctl.protocol_window = w
        w.open_full()

    def export_xlsx(self) -> None:
        d = self._dir()
        if d is None or not (d / "frames.csv").exists():
            self.ctl.message.emit("Выберите сеанс с записью данных")
            return
        p = export_xlsx(d)
        self.ctl.message.emit(f"Сохранено: {p}")

    def plots(self) -> None:
        d = self._dir()
        if d is None:
            return
        from ...research.plots import build_all

        made = build_all(d)
        self.ctl.message.emit(f"Построено графиков: {len(made)} (папка {d / 'plots'})")

    def open_dir(self) -> None:
        d = self._dir() or research_dir()
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(d)))

    def delete_all(self) -> None:
        if not confirm(self, "Удалить все сохранённые исследовательские данные на этом компьютере? Действие нельзя отменить.",
                       "Удалить", "Отмена"):
            return
        if self.logger is not None:
            self.toggle_record()
        for d in research_dir().iterdir():
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
            else:
                d.unlink(missing_ok=True)
        self.refresh()
        self.ctl.message.emit("Исследовательские данные удалены")
