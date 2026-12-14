"""Запуск графического интерфейса."""
from __future__ import annotations

import sys

from .. import APP_NAME


def apply_theme(app, ui) -> None:
    from PySide6.QtGui import QFont

    from .theme import stylesheet
    from .widgets import set_theme_name

    set_theme_name(ui.theme)
    app.setStyleSheet(stylesheet(ui))
    f = app.font()
    f.setPointSizeF(10.5 * ui.font_scale)
    app.setFont(f)


def run(args) -> int:
    from ..control.monitors import ensure_dpi_awareness

    ensure_dpi_awareness()
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from .controller import AppController
    from .main_window import MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setQuitOnLastWindowClosed(True)
    ctl = AppController(app, args)
    apply_theme(app, ctl.settings.ui)
    win = MainWindow(ctl)
    ctl.main_window = win
    win.show()
    app.aboutToQuit.connect(ctl.shutdown)
    return app.exec()
