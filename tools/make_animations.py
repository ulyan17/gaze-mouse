"""Короткие GIF-демонстрации работающего приложения (синтетический источник взгляда).

Запускает настоящий интерфейс с «виртуальным пользователем» вместо камеры и тестовым бэкендом мыши
(системный курсор не двигается), снимает экран во время сценариев и собирает GIF с подписью
«Симуляция: синтетический источник взгляда». Это не запись испытаний с человеком.

    xvfb-run -s "-screen 0 1920x1080x24" python tools/make_animations.py --out docs/assets/animations

Нужны ffmpeg и (по желанию) gifsicle.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LABEL = "Симуляция: синтетический источник взгляда (не испытание с человеком)"


def build_gif(frames_dir: Path, out: Path, fps: float, label: str, width: int = 960) -> None:
    txt = frames_dir / "label.txt"
    txt.write_text(label, encoding="utf-8")
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    vf = (f"scale={width}:-1:flags=lanczos,drawtext=fontfile={font}:textfile={txt}:x=12:y=h-th-12:fontsize=17:"
          f"fontcolor=white:box=1:boxcolor=0x8C1C3A@0.88:boxborderw=7,split[a][b];"
          f"[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", str(frames_dir / "f%05d.jpg"),
                    "-vf", vf, "-loop", "0", str(out)], check=True)
    if shutil.which("gifsicle"):
        subprocess.run(["gifsicle", "-O3", "--lossy=40", "-b", str(out)], check=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / "assets" / "animations"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.gettempdir()) / "GazeMouse-anim"
    shutil.rmtree(home, ignore_errors=True)
    os.environ["GAZEMOUSE_HOME"] = str(home)

    from PySide6.QtCore import QTimer
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    from gazemouse.ui.app import apply_theme
    from gazemouse.ui.controller import AppController
    from gazemouse.ui.main_window import MainWindow

    app = QApplication([])
    ctl = AppController(app, types.SimpleNamespace(source="synthetic", backend="recording", camera=None, video=None))
    ctl.settings.calibration.points = 9
    apply_theme(app, ctl.settings.ui)
    win = MainWindow(ctl)
    ctl.main_window = win
    win.setGeometry(0, 0, 1920, 1040)
    win.show()
    rec = {"dir": None, "n": 0, "next": 0.0, "period": 0.15}
    made = []

    def start_rec(period: float):
        d = Path(tempfile.mkdtemp(prefix="gm_frames_"))
        rec.update(dir=d, n=0, next=0.0, period=period)

    def stop_rec(name: str, fps: float, label: str = LABEL):
        d = rec["dir"]
        rec["dir"] = None
        if d is not None and rec["n"] > 3:
            build_gif(d, out / f"{name}.gif", fps, label)
            made.append(out / f"{name}.gif")
            print("анимация:", name, rec["n"], "кадров", flush=True)
        if d is not None:
            shutil.rmtree(d, ignore_errors=True)

    def capture():
        if rec["dir"] is None or time.perf_counter() < rec["next"]:
            return
        rec["next"] = time.perf_counter() + rec["period"]
        rec["n"] += 1
        QGuiApplication.primaryScreen().grabWindow(0).save(str(rec["dir"] / f"f{rec['n']:05d}.jpg"), "JPG", 88)

    def wait(sec: float):
        t_end = time.perf_counter() + sec
        while time.perf_counter() < t_end:
            capture()
            yield

    def until(cond, timeout: float):
        t_end = time.perf_counter() + timeout
        while time.perf_counter() < t_end and not cond():
            capture()
            yield

    def key_center(kb, ch: str):
        for i in range(kb.grid.count()):
            w = kb.grid.itemAt(i).widget()
            if w is not None and w.text().upper() == ch.upper():
                c = w.mapToGlobal(w.rect().center())
                return (c.x(), c.y())
        return None

    def scenario():
        yield from wait(2.0)
        # 1. калибровка (9 точек, ускорено ×2)
        win.show_page("calib")
        page = win.pages["calib"]
        page.blink.setChecked(False)
        yield from wait(0.5)
        page.start()
        cw = ctl.calibration_window
        start_rec(0.33)
        yield from until(lambda: cw.stage == "results", 150)
        yield from wait(2.5)
        stop_rec("01_calibration", 6.0, LABEL + " · ускорено ×2")
        cw._save()
        yield from wait(1.0)
        # 2. перемещение курсора в демонстрации «Выбор целей»
        win.show_page("demo")
        demo = win.pages["demo"]
        demo.open("targets")
        yield from wait(1.0)
        start_rec(0.12)
        yield from wait(10.0)
        stop_rec("02_demo_targets", 8.0)
        demo.open(None)
        # 3. ввод текста виртуальной клавиатурой (взгляд на клавишу до срабатывания удержания)
        win.show_page("keyboard")
        kb = win.pages["keyboard"].kb
        yield from wait(1.0)
        start_rec(0.15)
        for ch in "ДОМ":
            c = key_center(kb, ch)
            if c is not None:
                ctl.set_sim_target_global(c)
                yield from wait(2.2)
        ctl.set_sim_target_global(None)
        yield from wait(1.0)
        stop_rec("03_keyboard", 7.0)
        # 4. рисование
        win.show_page("draw")
        dp = win.pages["draw"]
        dp.next_shape()
        yield from wait(0.5)
        start_rec(0.15)
        dp.toggle_pen()
        yield from wait(10.0)
        dp.toggle_pen()
        yield from wait(1.0)
        stop_rec("04_drawing", 7.0)
        # 5. точное наведение (лупа)
        win.show_page("home")
        ctl.start_control()
        yield from until(lambda: ctl.snapshot.app_state == "active", 15)
        yield from wait(1.0)
        start_rec(0.15)
        yield from wait(1.5)
        ctl.open_magnifier(ctl.snapshot.gaze or (960, 540))
        yield from wait(5.0)
        if ctl.magnifier is not None:
            ctl.magnifier.close()
        yield from wait(1.0)
        stop_rec("05_magnifier", 7.0)
        ctl.stop_control("Анимации")
        yield from wait(1.0)
        # 6. протокол точности (сокращённый, первые 12 с)
        win.show_page("research")
        rp = win.pages["research"]
        rp.short.setChecked(True)
        rp.run("accuracy")
        pw = ctl.protocol_window
        yield from wait(1.0)
        pw.start()
        start_rec(0.15)
        yield from wait(12.0)
        stop_rec("06_accuracy_protocol", 7.0)
        pw.close()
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
        QTimer.singleShot(20, tick)

    QTimer.singleShot(500, tick)
    rc = app.exec()
    ctl.shutdown()
    for p in made:
        print(f"{p.name}: {p.stat().st_size / 1024:.0f} КБ")
    return rc


if __name__ == "__main__":
    sys.exit(main())
