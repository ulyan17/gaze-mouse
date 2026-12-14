"""Профили: создание, переименование, выбор, удаление с подтверждением, экспорт, импорт, перекалибровка."""
from __future__ import annotations

from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QInputDialog, QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from ...profiles import ProfileError
from ..widgets import Card, DwellButton, confirm, label


class ProfilesPage(QWidget):
    def __init__(self, ctl, win) -> None:
        super().__init__()
        self.ctl, self.win = ctl, win
        h = QHBoxLayout(self)
        left = Card()
        left.lay.addWidget(label("Профили пользователей", "h2"))
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._details)
        left.lay.addWidget(self.list, 1)
        h.addWidget(left, 1)
        right = Card()
        right.lay.addWidget(label("Профиль", "h2"))
        self.info = label("", None)
        right.lay.addWidget(self.info)
        right.lay.addStretch(1)
        grid = QVBoxLayout()
        acts = [("✓  Выбрать", self.select, "primary"), ("＋  Создать", self.create, None),
                ("✎  Переименовать", self.rename, None), ("◎  Перекалибровать", self.recalibrate, None),
                ("⇪  Экспорт…", self.export, None), ("⇩  Импорт…", self.import_, None), ("🗑  Удалить", self.delete, "danger")]
        row = None
        for i, (t, fn, role) in enumerate(acts):
            if i % 2 == 0:
                row = QHBoxLayout()
                grid.addLayout(row)
            b = DwellButton(t, role=role)
            b.clicked.connect(fn)
            row.addWidget(b)
        right.lay.addLayout(grid)
        right.lay.addWidget(label("Профили хранятся только на этом компьютере. В журналы исследований имя профиля "
                                  "не записывается — только обезличенный идентификатор.", "muted"))
        h.addWidget(right, 1)
        ctl.profile_changed.connect(self.refresh)

    def on_show(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for p in self.ctl.store.list():
            mark = "●  " if self.ctl.profile and p.id == self.ctl.profile.id else "    "
            it = QListWidgetItem(mark + p.name + ("" if p.calibrated else "  (не откалиброван)"))
            it.setData(256, p.id)
            self.list.addItem(it)
            if self.ctl.profile and p.id == self.ctl.profile.id:
                self.list.setCurrentItem(it)
        self.list.blockSignals(False)
        self._details()
        broken = self.ctl.store.broken()
        if broken:
            self.ctl.message.emit(f"Повреждённых файлов профилей: {len(broken)} (пропущены)")

    def _pid(self):
        it = self.list.currentItem()
        return it.data(256) if it else None

    def _details(self, *a) -> None:
        pid = self._pid()
        if not pid:
            self.info.setText("Выберите профиль")
            return
        try:
            p = self.ctl.store.load(pid)
        except ProfileError as exc:
            self.info.setText(str(exc))
            return
        lines = [f"Имя: {p.name}", f"Создан: {p.created}", f"Изменён: {p.updated}"]
        if p.calibrated:
            c = p.calibration
            m = c.get("metrics", {})
            mon = c.get("monitor", {})
            cam = c.get("camera", {})
            lines += [f"Калибровка: {c.get('date')}", f"Монитор: {mon.get('name')} {mon.get('width')}×{mon.get('height')}, "
                      f"масштаб {float(mon.get('scale', 1)) * 100:.0f} %",
                      f"Камера: №{cam.get('index')} {cam.get('width')}×{cam.get('height')}",
                      f"Модель: {m.get('model')} (признаки {m.get('feature_set')})"]
            if m.get("hit_rate") is not None:
                lines.append(f"Попаданий на проверке: {m['hit_rate'] * 100:.0f} % (R = {m.get('radius', 60):.0f} px)")
            if p.id == (self.ctl.profile.id if self.ctl.profile else None):
                lines += [f"⚠ {w}" for w in self.ctl.compatibility()]
        else:
            lines.append("Калибровка не выполнена")
        lines.append("Калибровка моргания: " + ("выполнена" if p.blink else "не выполнена"))
        self.info.setText("\n".join(lines))

    def select(self) -> None:
        if self._pid():
            self.ctl.select_profile(self._pid())
            self.ctl.message.emit("Профиль выбран")

    def create(self) -> None:
        name, ok = QInputDialog.getText(self, "Новый профиль", "Имя профиля (можно псевдоним):")
        if ok:
            p = self.ctl.store.create(name)
            self.ctl.select_profile(p.id)

    def rename(self) -> None:
        pid = self._pid()
        if not pid:
            return
        name, ok = QInputDialog.getText(self, "Переименование", "Новое имя:")
        if ok:
            try:
                p = self.ctl.store.rename(pid, name)
                if self.ctl.profile and self.ctl.profile.id == pid:
                    self.ctl.profile = p
                self.refresh()
            except ProfileError as exc:
                self.ctl.message.emit(str(exc))

    def recalibrate(self) -> None:
        if self._pid():
            self.ctl.select_profile(self._pid())
            self.win.show_page("calib")

    def delete(self) -> None:
        pid = self._pid()
        if not pid:
            return
        p = self.ctl.store.load(pid)
        if not confirm(self, f"Удалить профиль «{p.name}» вместе с калибровкой? Действие нельзя отменить.", "Удалить", "Отмена"):
            return
        self.ctl.store.delete(pid)
        if self.ctl.profile and self.ctl.profile.id == pid:
            rest = self.ctl.store.list()
            nxt = rest[0] if rest else self.ctl.store.create("Профиль 1")
            self.ctl.select_profile(nxt.id)
        self.refresh()

    def export(self) -> None:
        pid = self._pid()
        if not pid:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Экспорт профиля", "profile.gazeprofile.json", "Профиль (*.json)")
        if path:
            self.ctl.store.export(pid, path)
            self.ctl.message.emit(f"Профиль сохранён: {path}")

    def import_(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Импорт профиля", "", "Профиль (*.json)")
        if path:
            try:
                p = self.ctl.store.import_file(path)
                self.ctl.message.emit(f"Импортирован профиль «{p.name}»")
                self.refresh()
            except ProfileError as exc:
                self.ctl.message.emit(str(exc))
