"""Точка входа: ``python -m gazemouse [команда] [параметры]``.

Команды:
    menu       главное меню (по умолчанию)
    calibrate  калибровка + проверка точности
    mouse      управление системным курсором
    draw       рисование взглядом
    type       экранная клавиатура
    game       игра «Лови цели»
    test       тест точности позиционирования
    demo       полная демонстрационная сессия с записью видео, скриншотов и графиков
    plots      построить графики и отчёт по папке сессии
    check      проверить камеру, MediaPipe и экран (без интерфейса)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import __version__
from .config import CONFIG_PATH, Config


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gazemouse", description="Управление курсором взглядом через веб-камеру")
    p.add_argument("command", nargs="?", default="menu",
                   choices=["menu", "calibrate", "mouse", "draw", "type", "game", "test", "demo", "plots", "check"])
    p.add_argument("path", nargs="?", help="папка сессии (для команды plots)")
    p.add_argument("--record", action="store_true", help="записывать сессию (видео, логи, скриншоты)")
    p.add_argument("--camera", type=int, help="номер камеры (0, 1, …)")
    p.add_argument("--video", help="использовать видеофайл вместо камеры")
    p.add_argument("--mode", choices=["gaze", "head", "hybrid"], help="режим трекинга")
    p.add_argument("--scheme", choices=["wink", "blink"], help="схема кликов")
    p.add_argument("--filter", choices=["one_euro", "kalman", "ema", "none"], help="фильтр сглаживания")
    p.add_argument("--points", type=int, choices=[5, 9, 16], help="число точек калибровки")
    p.add_argument("--dwell", action="store_true", help="клик задержкой взгляда (в режиме mouse)")
    p.add_argument("--time", type=float, help="ограничение времени работы режима, с")
    p.add_argument("--dry-run", action="store_true", help="не двигать системный курсор")
    p.add_argument("--no-screen", action="store_true", help="не записывать экран в режиме mouse")
    p.add_argument("--version", action="version", version=f"GazeMouse {__version__}")
    return p.parse_args()


def _config(a) -> Config:
    cfg = Config.load()
    if not CONFIG_PATH.exists():
        cfg.save()
    for attr, val in (("camera_index", a.camera), ("tracking_mode", a.mode), ("click_scheme", a.scheme),
                      ("filter_type", a.filter), ("calib_points", a.points)):
        if val is not None:
            setattr(cfg, attr, val)
    if a.dwell:
        cfg.dwell_click = True
    return cfg


def main() -> int:
    a = _parse()
    if a.command == "plots":
        from .report import build_report

        if not a.path:
            sessions = sorted(Path("sessions").glob("*/frames.csv"))
            if not sessions:
                print("Укажите папку сессии: python -m gazemouse plots sessions/<папка>")
                return 1
            a.path = str(sessions[-1].parent)
        build_report(a.path)
        return 0

    import cv2

    from .engine import GazeEngine
    from .mouse import screen_size
    from .recorder import Session

    cfg = _config(a)
    screen = screen_size()
    record = a.record or a.command == "demo"
    session = Session(cfg.sessions_dir, enabled=record)
    print(f"GazeMouse {__version__} · экран {screen[0]}x{screen[1]} · режим {cfg.tracking_mode} · "
          f"клики {cfg.click_scheme} · фильтр {cfg.filter_type}")
    try:
        engine = GazeEngine(cfg, session, video=a.video)
    except RuntimeError as exc:
        print(f"ОШИБКА: {exc}")
        session.close()
        return 2

    if a.command == "check":
        t0, n, faces = time.perf_counter(), 0, 0
        while time.perf_counter() - t0 < 5:
            st = engine.step()
            if st.new_frame:
                n += 1
                faces += int(st.face)
        print(f"Камера: {engine.camera.width}x{engine.camera.height}; кадров за 5 с: {n} ({n / 5:.1f} FPS); "
              f"лицо найдено в {faces} кадрах; MediaPipe: {engine.tracker.backend}")
        engine.close()
        session.close()
        return 0 if faces > 0 else 3

    from .apps.accuracy import AccuracyTest
    from .apps.calibrate import run_calibration
    from .apps.desktop import run_desktop
    from .apps.draw import DrawApp
    from .apps.game import GameApp
    from .apps.keyboard import KeyboardApp
    from .apps.launcher import Launcher, splash

    def need_model() -> bool:
        if engine.model is None:
            run_calibration(engine, screen)
        return engine.model is not None

    try:
        if a.command == "demo":
            run_demo(engine, screen, cfg, a, splash, run_calibration, AccuracyTest, DrawApp, KeyboardApp,
                     GameApp, run_desktop)
        elif a.command == "calibrate":
            run_calibration(engine, screen)
        elif a.command == "mouse":
            if need_model():
                cv2.destroyAllWindows()
                run_desktop(engine, screen, a.time, a.dry_run, record_screen=not a.no_screen)
        elif a.command in ("draw", "type", "game", "test"):
            if need_model():
                cls = {"draw": DrawApp, "type": KeyboardApp, "game": GameApp, "test": AccuracyTest}[a.command]
                cls(engine, screen, time_limit=a.time).run()
        else:  # меню
            while True:
                menu = Launcher(engine, screen)
                menu.run()
                ch = menu.choice
                if ch is None:
                    break
                if ch == "calibrate":
                    run_calibration(engine, screen)
                elif not need_model():
                    continue
                elif ch == "mouse":
                    cv2.destroyAllWindows()
                    run_desktop(engine, screen, a.time, a.dry_run, record_screen=record and not a.no_screen)
                else:
                    cls = {"draw": DrawApp, "type": KeyboardApp, "game": GameApp, "test": AccuracyTest}[ch]
                    cls(engine, screen).run()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        engine.close()
        session.close()
    if record:
        try:
            from .report import build_report

            rep = build_report(session.dir)
            print(f"\nСессия сохранена: {session.dir.resolve()}\nОтчёт: {rep.resolve()}")
        except Exception as exc:  # noqa: BLE001
            print(f"[report] не удалось построить отчёт: {exc}")
    return 0


def run_demo(engine, screen, cfg, a, splash, run_calibration, AccuracyTest, DrawApp, KeyboardApp, GameApp,
             run_desktop) -> None:
    """Полная демонстрация: все функции по очереди, с записью всего."""
    import cv2

    stages = [
        ("Шаг 1. Калибровка", ["Следите глазами за точкой. Голову держите ровно.",
                               "После калибровки — проверка на новых точках и экран результатов."]),
        ("Шаг 2. Тест точности", ["15 целей по всему экрану, по 2 секунды на каждую.",
                                  "Просто смотрите на цель."]),
        ("Шаг 3. Рисование взглядом", ["Подмигните ЛЕВЫМ глазом — опустить/поднять перо.",
                                       "Подмигните ПРАВЫМ — сменить цвет. Кнопки сверху — задержкой взгляда.",
                                       "Нарисуйте что-нибудь простое: домик, улыбку. 60 секунд."]),
        ("Шаг 4. Печать взглядом", ["Задержите взгляд на клавише ~1 секунду — она нажмётся.",
                                    "Наберите «ПРИВЕТ МИР». 90 секунд."]),
        ("Шаг 5. Игра", ["Ловите цели взглядом: задержите взгляд на цели. 60 секунд."]),
        ("Шаг 6. Управление курсором Windows", [
            "Курсор будет следовать за взглядом. Записывается весь экран.",
            "Подмигните ЛЕВЫМ — левый клик, ПРАВЫМ — правый клик,",
            "закройте оба глаза на ~0.7 с — двойной клик, на 2+ с — пауза.",
            "Попробуйте открыть Пуск или папку на рабочем столе. 60 секунд. F10 — досрочно."]),
    ]
    limits = [None, None, 60, 90, 60, 60]
    for i, (title, lines) in enumerate(stages):
        if a.time and i >= 2:
            limits[i] = a.time
        if not splash(engine, screen, title, lines, 6 if i else 8):
            break
        if i == 0:
            run_calibration(engine, screen, auto=True)
            if engine.model is None:
                print("Калибровка не выполнена — демонстрация остановлена")
                break
        elif i == 1:
            AccuracyTest(engine, screen).run()
        elif i == 2:
            DrawApp(engine, screen, time_limit=limits[i]).run()
        elif i == 3:
            KeyboardApp(engine, screen, time_limit=limits[i]).run()
        elif i == 4:
            GameApp(engine, screen, time_limit=limits[i]).run()
        elif i == 5:
            cv2.destroyAllWindows()
            run_desktop(engine, screen, limits[i], a.dry_run, record_screen=not a.no_screen)


if __name__ == "__main__":
    sys.exit(main())
