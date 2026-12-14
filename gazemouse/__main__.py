"""Точка входа: ``python -m gazemouse [команда] [параметры]``.

Команды:
    (без команды)  графический интерфейс
    check          проверка камеры, модели MediaPipe и управления мышью (без интерфейса)
    cameras        список доступных камер и их режимов
    selftest       самопроверка без камеры: конвейер на синтетическом источнике и создание окон
                   (используется для проверки сборки; результат — logs/selftest.json)
"""
from __future__ import annotations

import argparse
import sys
import time

from . import __version__


def _parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gazemouse", description="Gaze Mouse — управление компьютером с помощью взгляда")
    p.add_argument("command", nargs="?", default="gui", choices=["gui", "check", "cameras", "selftest"])
    p.add_argument("--camera", type=int, help="номер камеры")
    p.add_argument("--source", choices=["camera", "synthetic", "video"], default="camera",
                   help="источник кадров: камера, синтетический пользователь (без камеры) или видеофайл")
    p.add_argument("--video", help="видеофайл для --source video")
    p.add_argument("--backend", choices=["auto", "recording", "win32", "x11", "ydotool"], default="auto",
                   help="управление мышью: auto — системное, recording — тестовое без перемещения курсора")
    p.add_argument("--version", action="version", version=f"Gaze Mouse {__version__}")
    return p.parse_args(argv)


def cmd_check(a) -> int:
    from .config import Settings
    from .control.backends import create_backend
    from .control.monitors import enumerate_monitors
    from .paths import find_model, user_data_dir
    from .vision.camera import OpenCVCamera
    from .vision.detector import DetectorError, MediaPipeDetector
    from .vision.eye import measure_face

    s, issues = Settings.load()
    print(f"Gaze Mouse {__version__}")
    print(f"Каталог данных: {user_data_dir()}")
    for i in issues:
        print(f"  настройки: {i}")
    for m in enumerate_monitors():
        print(f"Монитор: {m.describe()}, начало ({m.x}, {m.y})")
    info = create_backend(a.backend)
    print(f"Управление мышью: {info.message}")
    model = find_model()
    print(f"Модель MediaPipe: {model or 'не найдена'}")
    try:
        det = MediaPipeDetector(num_faces=2)
    except DetectorError as exc:
        print(f"ОШИБКА: {exc}")
        return 2
    idx = a.camera if a.camera is not None else s.camera.index
    cam = OpenCVCamera(idx, s.camera.width, s.camera.height, s.camera.fps, s.camera.backend).start()
    t0, n, faces, last = time.perf_counter(), 0, 0, -1
    while time.perf_counter() - t0 < 6:
        f = cam.latest(last, 0.5)
        if f is None:
            continue
        last = f.seq
        n += 1
        d = det.detect(f)
        if d.faces and measure_face(d.faces[0], f.width, f.height) is not None:
            faces += 1
    cam.stop()
    det.close()
    print(f"Камера {idx}: {cam.message}; {cam.info.get('width')}×{cam.info.get('height')} "
          f"({cam.info.get('backend')}), {cam.stats.fps:.1f} кадр/с, пропусков {cam.stats.dropped}")
    print(f"Кадров обработано: {n}, лицо найдено в {faces}")
    return 0 if faces else 3


def cmd_cameras(a) -> int:
    from .vision.camera import enumerate_cameras, probe_modes

    cams = enumerate_cameras()
    if not cams:
        print("Камеры не найдены")
        return 1
    for c in cams:
        print(f"[{c['index']}] {c['name']} — {c['width']}×{c['height']} ({c['backend']})")
        for m in probe_modes(c["index"]):
            w, h, fps = m["requested"]
            print(f"    запрошено {w}×{h}@{fps} → получено {m['actual'][0]}×{m['actual'][1]}, {m['fps_measured']} кадр/с")
    return 0


def cmd_selftest(a) -> int:
    import json
    import os

    from .paths import find_model, logs_dir, resource_dir

    out = {"version": __version__, "resources": (resource_dir() / "words_ru.txt").exists(),
           "model": str(find_model() or "")}
    try:
        from .config import Settings
        from .control.backends import RecordingBackend
        from .control.monitors import Monitor, VirtualDesktop
        from .engine import GazeEngine
        from .simulation import SimulatedDetector, SimulatedUser, SyntheticSource

        mon = Monitor("t", "t", 0, 0, 1920, 1080, 1.0, True)
        eng = GazeEngine(Settings(), SyntheticSource(SimulatedUser(seed=1), render=True), SimulatedDetector(),
                         RecordingBackend(), VirtualDesktop([mon]), mon).start()
        time.sleep(3.0)
        snap = eng.snapshot()
        eng.stop()
        out.update(engine_fps=round(snap.fps, 1), face=snap.face_found, latency_ms=round(snap.latency_ms, 2))
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        import types

        from .ui.controller import AppController
        from .ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        ctl = AppController(app, types.SimpleNamespace(source="synthetic", backend="recording", camera=None, video=None))
        win = MainWindow(ctl)
        for key, _ in win.PAGES:
            win.show_page(key)
        app.processEvents()
        ctl.shutdown()
        out["gui"] = True
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{exc.__class__.__name__}: {exc}"
    ok = bool(out.get("resources") and out.get("face") and out.get("gui"))
    out["ok"] = ok
    (logs_dir() / "selftest.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0 if ok else 1


def main(argv=None) -> int:
    a = _parse(argv)
    if a.command == "selftest":
        return cmd_selftest(a)
    if a.command == "check":
        return cmd_check(a)
    if a.command == "cameras":
        return cmd_cameras(a)
    try:
        from .ui.app import run
    except ImportError as exc:
        print(f"Графический интерфейс недоступен: {exc}")
        return 4
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
