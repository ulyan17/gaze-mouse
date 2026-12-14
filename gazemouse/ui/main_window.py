"""Главное окно: боковая навигация крупными кнопками, верхняя панель состояния, страницы."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMainWindow, QStackedWidget, QVBoxLayout, QWidget

from .. import APP_NAME, APP_SUBTITLE, __version__
from ..safety import AppState
from .widgets import DwellButton, label, pal

STATE_SYMBOL = {
    AppState.ACTIVE.value: "●", AppState.COUNTDOWN.value: "◔", AppState.PAUSED.value: "‖",
    AppState.TRACKING_LOST.value: "⚠", AppState.DEVICE_ERROR.value: "✕", AppState.PREVIEW.value: "○",
    AppState.CALIBRATION.value: "◎", AppState.VALIDATION.value: "◎", AppState.DEMO.value: "★",
    AppState.CAMERA_OFF.value: "○",
}


class MainWindow(QMainWindow):
    PAGES = [("home", "⌂  Главная"), ("diag", "◉  Диагностика"), ("calib", "◎  Калибровка"),
             ("demo", "★  Демонстрация"), ("keyboard", "⌨  Клавиатура"), ("draw", "✎  Рисование"),
             ("settings", "⚙  Настройки"), ("profiles", "☺  Профили"), ("research", "∑  Исследования")]

    def __init__(self, ctl) -> None:
        super().__init__()
        self.ctl = ctl
        self.setWindowTitle(f"{APP_NAME} — {APP_SUBTITLE}")
        self.resize(1440, 900)
        root = QWidget()
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        side = QFrame()
        side.setProperty("role", "sidebar")
        side.setFixedWidth(270)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(14, 18, 14, 14)
        sv.setSpacing(6)
        t = label(APP_NAME, "title")
        sv.addWidget(t)
        sv.addWidget(label(APP_SUBTITLE, "subtitle"))
        sv.addSpacing(14)
        self.stack = QStackedWidget()
        self.nav: dict[str, DwellButton] = {}
        from .pages.calibration_page import CalibrationPage
        from .pages.demo import DemoPage
        from .pages.diagnostics import DiagnosticsPage
        from .pages.drawing import DrawingPage
        from .pages.home import HomePage
        from .pages.keyboard import KeyboardPage
        from .pages.profiles import ProfilesPage
        from .pages.research import ResearchPage
        from .pages.settings import SettingsPage

        classes = {"home": HomePage, "diag": DiagnosticsPage, "calib": CalibrationPage, "demo": DemoPage,
                   "keyboard": KeyboardPage, "draw": DrawingPage, "settings": SettingsPage, "profiles": ProfilesPage,
                   "research": ResearchPage}
        self.pages = {}
        for key, text in self.PAGES:
            b = DwellButton(text, role="nav")
            b.setCheckable(True)
            b.clicked.connect(lambda _=False, k=key: self.show_page(k))
            sv.addWidget(b)
            self.nav[key] = b
            page = classes[key](ctl, self)
            self.pages[key] = page
            self.stack.addWidget(page)
        sv.addStretch(1)
        sv.addWidget(label(f"Версия {__version__}\nЛКИ ИШ ГУАП", "muted"))
        h.addWidget(side)

        main = QWidget()
        mv = QVBoxLayout(main)
        mv.setContentsMargins(22, 14, 22, 14)
        mv.setSpacing(10)
        top = QHBoxLayout()
        self.state_lbl = label("", "h2", wrap=False)
        self.state_lbl.setAccessibleName("Состояние программы")
        top.addWidget(self.state_lbl, 1)
        self.banner = label("", "banner")
        self.banner.setVisible(False)
        top.addWidget(self.banner)
        self.btn_pause = DwellButton("‖  Пауза", always=True)
        self.btn_pause.clicked.connect(ctl.toggle_pause)
        top.addWidget(self.btn_pause)
        self.btn_stop = DwellButton("■  СТОП", role="danger", always=True)
        self.btn_stop.setMinimumWidth(190)
        self.btn_stop.setToolTip("Остановить управление мышью (аварийная клавиша — " + ctl.settings.control.hotkey + ")")
        self.btn_stop.clicked.connect(lambda: ctl.stop_control("Остановлено кнопкой «Стоп»"))
        top.addWidget(self.btn_stop)
        mv.addLayout(top)
        mv.addWidget(self.stack, 1)
        self.msg = label("", "muted")
        self.msg.setMinimumHeight(28)
        mv.addWidget(self.msg)
        h.addWidget(main, 1)
        self.setCentralWidget(root)

        if ctl.source_kind == "synthetic":
            self.banner.setText("Синтетический источник данных (без камеры) — режим проверки интерфейса")
            self.banner.setVisible(True)
        elif not ctl.backend_info.backend.real:
            self.banner.setText(ctl.backend_info.message)
            self.banner.setVisible(True)

        ctl.updated.connect(self.on_snapshot)
        ctl.message.connect(self.show_message)
        self._msg_timer = QTimer(self)
        self._msg_timer.setSingleShot(True)
        self._msg_timer.timeout.connect(lambda: self.msg.setText(""))
        QShortcut(QKeySequence("F11"), self, activated=self.toggle_fullscreen)
        QShortcut(QKeySequence("Escape"), self, activated=lambda: ctl.stop_control("Остановлено клавишей Esc"))
        for i, (key, _) in enumerate(self.PAGES, 1):
            QShortcut(QKeySequence(f"Ctrl+{i}"), self, activated=lambda k=key: self.show_page(k))
        self.show_page("home")
        for issue in ctl.issues:
            self.show_message(issue)
        if ctl.error:
            self.show_message(ctl.error)

    def show_page(self, key: str) -> None:
        for k, b in self.nav.items():
            b.setChecked(k == key)
        page = self.pages[key]
        self.stack.setCurrentWidget(page)
        if hasattr(page, "on_show"):
            page.on_show()

    def show_message(self, text: str) -> None:
        if text:
            self.msg.setText("•  " + text)
            self._msg_timer.start(8000)

    def toggle_fullscreen(self) -> None:
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    def on_snapshot(self, s) -> None:
        sym = STATE_SYMBOL.get(s.app_state, "•")
        text = f"{sym}  {s.app_state_ru}"
        if s.countdown > 0:
            text += f": {s.countdown:.0f} с"
        if s.reason and s.app_state != "active":
            text += f" — {s.reason}"
        self.state_lbl.setText(text)
        color = {"active": "ok", "tracking_lost": "warn", "device_error": "danger", "paused": "warn"}.get(s.app_state, "text")
        self.state_lbl.setStyleSheet(f"color: {pal()[color]};")
        controlling = s.app_state in ("active", "countdown", "paused", "tracking_lost")
        self.btn_pause.setVisible(controlling)
        self.btn_pause.setText("▶  Продолжить" if s.app_state == "paused" else "‖  Пауза")
        page = self.stack.currentWidget()
        if hasattr(page, "on_snapshot"):
            page.on_snapshot(s)

    def closeEvent(self, e):
        self.ctl.shutdown()
        super().closeEvent(e)
