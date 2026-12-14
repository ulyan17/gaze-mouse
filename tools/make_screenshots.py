"""Автоматический обход интерфейса и снимки экранов (для документации и проверки).

Запускает настоящий интерфейс с синтетическим источником кадров («виртуальный
пользователь» вместо камеры) и тестовым бэкендом мыши (системный курсор не
двигается), проходит калибровку моргания и взгляда, включает управление,
открывает панель, лупу, демонстрации, клавиатуру, рисование, настройки,
профили, исследовательский режим и протоколы испытаний, переключает темы.

Снимки — это реальные окна программы; источник данных при этом
синтетический, что указано в баннере интерфейса и в подписях.

    xvfb-run -s "-screen 0 1920x1080x24" python tools/make_screenshots.py --out docs/screenshots
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "screenshots"))
    ap.add_argument("--fast", action="store_true", help="без протоколов испытаний (быстрее)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.gettempdir()) / "GazeMouse-demo"
    import shutil as _sh
    _sh.rmtree(home, ignore_errors=True)
    os.environ["GAZEMOUSE_HOME"] = str(home)  # нейтральный путь: он виден на экранах результатов протоколов

    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from gazemouse.ui.app import apply_theme
    from gazemouse.ui.controller import AppController
    from gazemouse.ui.main_window import MainWindow

    app = QApplication([])
    args = types.SimpleNamespace(source="synthetic", backend="recording", camera=None, video=None)
    ctl = AppController(app, args)
    ctl.settings.calibration.points = 9
    apply_theme(app, ctl.settings.ui)
    win = MainWindow(ctl)
    ctl.main_window = win
    win.setGeometry(0, 0, 1920, 1040)
    win.show()
    manifest = []

    def shot(name: str, caption: str, widget=None, screen: bool = False) -> None:
        p = out / f"{len(manifest) + 1:02d}_{name}.png"
        if screen:
            img = QGuiApplication.primaryScreen().grabWindow(0)
        else:
            img = (widget or win).grab()
        img.save(str(p))
        manifest.append({"file": p.name, "caption": caption})
        print("снимок:", p.name, flush=True)

    def wait(sec: float):
        t_end = time.perf_counter() + sec
        while time.perf_counter() < t_end:
            yield

    def until(cond, timeout: float):
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end and not cond():
            yield

    def scenario():
        yield from wait(2.0)
        shot("home_uncalibrated", "Главная страница до калибровки")
        win.show_page("diag")
        yield from wait(1.5)
        shot("diagnostics", "Диагностика: изображение, ориентиры глаз, EAR, поза головы, задержка")
        win.show_page("calib")
        yield from wait(0.5)
        page = win.pages["calib"]
        page.blink.setChecked(True)
        shot("calibration_page", "Страница калибровки: режимы 5/9/16 точек, монитор, этапы")
        page.start()
        cw = ctl.calibration_window
        yield from wait(1.2)
        shot("calib_intro", "Мастер калибровки: автоматический старт, когда лицо найдено", cw)
        yield from until(lambda: cw.stage == "blink", 15)
        yield from wait(15.0)
        shot("calib_blink", "Калибровка моргания: сигнал закрыть глаза", cw)
        yield from until(lambda: cw.stage == "gaze", 60)
        yield from wait(6.0)
        shot("calib_points", "Калибровка взгляда: крупная цель, индикатор прогресса фиксации", cw)
        yield from until(lambda: (cw.view or {}).get("phase") == "head_motion", 90)
        yield from wait(2.0)
        shot("calib_head", "Этап движения головы: компенсация поворотов", cw)
        yield from until(lambda: (cw.view or {}).get("phase") == "validation", 60)
        yield from wait(2.5)
        shot("calib_validation", "Проверка точности на новых точках", cw)
        yield from until(lambda: cw.stage == "results", 90)
        yield from wait(1.0)
        shot("calib_results", "Результаты калибровки: метрики, карта ошибок, рекомендации", cw)
        cw._save()
        yield from wait(1.0)
        win.show_page("home")
        yield from wait(1.0)
        shot("home_calibrated", "Главная страница после калибровки")
        win.show_page("calib")
        yield from wait(0.5)
        shot("calibration_result_page", "Последний результат калибровки в профиле")
        win.show_page("home")
        ctl.start_control()
        yield from wait(1.2)
        shot("countdown_screen", "Обратный отсчёт перед включением управления (весь экран)", screen=True)
        yield from until(lambda: ctl.snapshot.app_state == "active", 10)
        yield from wait(2.0)
        shot("control_screen", "Активное управление: индикатор взгляда и плавающая панель (весь экран)", screen=True)
        shot("control_panel", "Плавающая панель действий, выбираемых взглядом", ctl.panel)
        ctl.engine.arm("right_click")
        yield from wait(0.6)
        shot("control_panel_armed", "Выбрано одноразовое действие «Правый клик»", ctl.panel)
        ctl.open_magnifier(ctl.snapshot.gaze or (960, 540))
        yield from wait(1.5)
        shot("magnifier", "Точное наведение: увеличенная область экрана", ctl.magnifier)
        ctl.magnifier.close()
        ctl.toggle_pause()
        yield from wait(1.0)
        shot("paused_screen", "Пауза: управление приостановлено, панель доступна (весь экран)", screen=True)
        ctl.stop_control("Снимки экрана")
        yield from wait(1.0)
        win.show_page("demo")
        yield from wait(0.8)
        shot("demo_hub", "Демонстрации внутри программы")
        demo = win.pages["demo"]
        demo.open("targets")
        yield from wait(9.0)
        shot("demo_targets", "Демонстрация «Выбор целей»: попадания, время наведения и подтверждения")
        demo.open("object")
        yield from wait(6.0)
        shot("demo_object", "Демонстрация «Управление объектом»")
        demo.open("text")
        for ch in "ПРИВЕ":
            demo.text._type(ch)
            yield from wait(0.25)
        yield from wait(0.5)
        shot("demo_text", "Демонстрация «Набор текста»: задание, подсказки, скорость набора")
        demo.open(None)
        win.show_page("keyboard")
        kb = win.pages["keyboard"].kb
        for ch in "ДОБРЫЙ ДЕНЬ":
            kb._type(ch) if ch != " " else kb._control("space")
            yield from wait(0.1)
        for ch in "ЛАБ":
            kb._type(ch)
        yield from wait(0.8)
        shot("keyboard", "Виртуальная клавиатура: русская раскладка, подсказки слов, управление взглядом")
        kb._control("sym")
        yield from wait(0.5)
        shot("keyboard_symbols", "Цифры и знаки препинания")
        kb._control("sym")
        win.show_page("draw")
        dp = win.pages["draw"]
        dp.next_shape()
        dp.toggle_pen()
        yield from wait(9.0)
        dp.toggle_pen()
        yield from wait(0.5)
        shot("drawing", "Рисование взглядом: упражнение «обведи фигуру» с оценкой отклонения")
        win.show_page("settings")
        sp = win.pages["settings"]
        for i, name in ((3, "settings_blink"), (6, "settings_interface")):
            sp.tabs.setCurrentIndex(i)
            yield from wait(0.4)
            shot(name, "Настройки: " + sp.tabs.tabText(i))
        win.show_page("profiles")
        yield from wait(0.6)
        shot("profiles", "Профили пользователей")
        if not a.fast:
            win.show_page("research")
            rp = win.pages["research"]
            rp.consent.setChecked(True)
            rp.toggle_record()
            rp.short.setChecked(True)
            yield from wait(0.5)
            rp.run("accuracy")
            pw = ctl.protocol_window
            yield from wait(1.0)
            shot("protocol_accuracy_intro", "Протокол точности: заранее заданные параметры", pw)
            pw.start()
            yield from wait(4.0)
            shot("protocol_accuracy_run", "Протокол точности: контрольная цель Ø120 px", pw)
            yield from until(lambda: pw.result is not None, 240)
            yield from wait(0.8)
            shot("protocol_accuracy_result", "Итоги протокола точности (синтетический источник)", pw)
            pw.close()
            rp.run("blink")
            pw = ctl.protocol_window
            yield from wait(0.8)
            pw.start()
            yield from until(lambda: pw.proto.i >= 1 and any(c["t"] <= ctl.snapshot.t <= c["t"] + 0.9 for c in pw.proto.cues), 120)
            yield from wait(0.2)
            shot("protocol_blink_run", "Протокол проверки моргания: сигнал к жесту", pw)
            yield from until(lambda: pw.result is not None, 600)
            yield from wait(0.8)
            shot("protocol_blink_result", "Итоги протокола моргания (синтетический источник)", pw)
            pw.close()
            rp.toggle_record()
            yield from wait(0.5)
            rp.list.setCurrentRow(0)
            rp.plots()
            yield from wait(1.0)
            shot("research", "Исследовательский режим: запись с согласия, протоколы, результаты")
        from gazemouse.ui.widgets import ConfirmDialog
        dlg = ConfirmDialog("Очистить полотно? Рисунок будет удалён.", win, "Очистить", "Отмена")
        dlg.show()
        yield from wait(0.5)
        shot("confirm_dialog", "Подтверждение крупными кнопками, доступными для взгляда", dlg)
        dlg.close()
        for theme, cap in (("dark", "Тёмная тема"), ("contrast", "Высококонтрастная тема")):
            ctl.settings.ui.theme = theme
            apply_theme(app, ctl.settings.ui)
            win.show_page("home")
            yield from wait(0.8)
            shot(f"home_{theme}", cap)
        # дополнительные экраны — в конце, чтобы номера прежних снимков не менялись
        ctl.settings.ui.theme = "light"
        apply_theme(app, ctl.settings.ui)
        win.show_page("settings")
        for i in range(sp.tabs.count()):
            if i in (3, 6):
                continue
            sp.tabs.setCurrentIndex(i)
            yield from wait(0.4)
            shot(f"settings_tab{i}", "Настройки: " + sp.tabs.tabText(i))
        win.show_page("keyboard")
        kb._control("lang")
        for ch in "GAZE MOUSE":
            kb._type(ch) if ch != " " else kb._control("space")
            yield from wait(0.05)
        yield from wait(0.6)
        shot("keyboard_en", "Виртуальная клавиатура: английская раскладка")
        kb._control("lang")
        win.show_page("home")
        ctl.start_control()
        yield from until(lambda: ctl.snapshot.app_state == "active", 15)
        yield from wait(1.5)
        ctl._hotkey_stop()
        yield from wait(1.2)
        shot("emergency_stop", "Состояние после аварийной остановки клавишей F9 (весь экран)", screen=True)
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if not a.fast:
            import shutil
            from gazemouse.paths import research_dir
            sess = sorted(p for p in research_dir().iterdir() if p.is_dir())
            if sess:
                dst = ROOT / "benchmarks" / "results" / "gui_session_synthetic"
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(sess[-1], dst)
        app.quit()

    gen = scenario()

    def tick():
        try:
            next(gen)
        except StopIteration:
            return
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            app.exit(1)
            return
        QTimer.singleShot(30, tick)

    QTimer.singleShot(500, tick)
    rc = app.exec()
    ctl.shutdown()
    print(f"готово: {len(manifest)} снимков в {out}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
