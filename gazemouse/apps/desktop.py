"""Управление системным курсором взглядом (основной режим).

Курсор Windows/Linux следует за отфильтрованной точкой взгляда, клики —
по событиям детектора морганий (или по задержке взгляда, если включён
``dwell_click``). Окно-панель HUD показывает камеру, EAR, мини-карту и
события; оно закреплено поверх остальных окон.

Горячие клавиши (работают в любом окне, только Windows):
    F9  — пауза / продолжить
    F10 — выход
В окне HUD: P — пауза, C — коррекция дрейфа (смотрите в центр экрана),
S — скриншот, Q/Esc — выход.
"""
from __future__ import annotations

import sys
import time

import cv2
import numpy as np

from .. import ui
from ..blink import DOUBLE_CLICK, EVENT_NAMES_RU, LEFT_CLICK, RIGHT_CLICK, TOGGLE_PAUSE
from ..mouse import create_mouse

HUD_WIN = "GazeMouse - panel"


class DwellClicker:
    def __init__(self, dwell_s: float, radius: float) -> None:
        self.dwell_s, self.radius = dwell_s, radius
        self.anchor = None
        self.since = 0.0
        self.armed = True
        self.progress = 0.0

    def update(self, p, t: float) -> bool:
        if p is None:
            self.anchor, self.progress = None, 0.0
            return False
        if self.anchor is None or np.hypot(p[0] - self.anchor[0], p[1] - self.anchor[1]) > self.radius:
            self.anchor, self.since, self.armed = p, t, True
            self.progress = 0.0
            return False
        self.progress = (t - self.since) / self.dwell_s if self.armed else 0.0
        if self.armed and self.progress >= 1.0:
            self.armed, self.progress = False, 0.0
            return True
        return False


def _global_keys():
    if not sys.platform.startswith("win"):
        return lambda vk: False
    import ctypes

    gaks = ctypes.windll.user32.GetAsyncKeyState
    return lambda vk: bool(gaks(vk) & 0x0001)  # нажатие с прошлого опроса


def run_desktop(engine, screen, time_limit: float | None = None, dry_run: bool = False,
                record_screen: bool = True) -> dict:
    cfg, session = engine.cfg, engine.session
    session.stage = "desktop"
    mouse = create_mouse(dry_run)
    hud = ui.Hud(*screen)
    dwell = DwellClicker(cfg.dwell_time_s, cfg.dwell_radius_px) if cfg.dwell_click else None
    pressed = _global_keys()
    cv2.namedWindow(HUD_WIN, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(HUD_WIN, screen[0] - ui.Hud.W - 20, 40)
    ui.make_topmost(HUD_WIN)
    if record_screen:
        session.start_screen_capture(cfg.record_screen_fps, cursor_fn=mouse.position,
                                     gaze_fn=lambda: engine._last.filtered)
    stats = {"left_click": 0, "right_click": 0, "double_click": 0, "dwell_click": 0, "pauses": 0}
    t0 = time.perf_counter()
    shot_done = False
    if engine.model is None:
        hud.add_event(t0, "Нет калибровки! Запустите калибровку")
    try:
        while True:
            st = engine.step()
            if pressed(0x78):  # F9
                engine.paused = not engine.paused
                hud.add_event(st.t, "Пауза (F9)" if engine.paused else "Продолжение (F9)")
            if pressed(0x79):  # F10
                break
            st.paused = engine.paused
            if not engine.paused and st.filtered is not None and st.new_frame:
                mouse.move(*st.filtered)
            for ev in st.events:
                hud.add_event(st.t, engine.describe(ev))
                if ev.kind == TOGGLE_PAUSE:
                    stats["pauses"] += 1
                    continue
                if engine.paused:
                    continue
                xy = st.click_points.get(id(ev))
                if xy is not None:
                    mouse.move(*xy)  # клик там, куда смотрели ДО моргания
                if ev.kind == LEFT_CLICK:
                    mouse.click("left")
                elif ev.kind == RIGHT_CLICK:
                    mouse.click("right")
                elif ev.kind == DOUBLE_CLICK:
                    mouse.double_click()
                stats[ev.kind] += 1
            if dwell is not None and not engine.paused and dwell.update(st.filtered, st.t):
                mouse.click("left")
                stats["dwell_click"] += 1
                hud.add_event(st.t, "Клик задержкой взгляда")
                session.log_event(st.t, "dwell_click", "", cfg.dwell_time_s, st.filtered)
            extra = [f"Клики Л/П/2x: {stats['left_click']}/{stats['right_click']}/{stats['double_click']}"]
            if time_limit:
                extra.append(f"Осталось: {max(0, time_limit - (time.perf_counter() - t0)):.0f} с")
            img = hud.render(st, "Управление курсором", extra)
            cv2.imshow(HUD_WIN, img)
            if st.new_frame:
                session.write_video("hud", img, fps=max(min(st.fps, 30.0), 10.0))
            if not shot_done and time.perf_counter() - t0 > 8:
                session.screenshot("hud", img)
                shot_done = True
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
            if key in (ord("p"), ord("P")):
                engine.paused = not engine.paused
            if key in (ord("s"), ord("S")):
                session.screenshot("hud_manual", img)
            if key in (ord("c"), ord("C")) and engine.drift_correct((screen[0] / 2, screen[1] / 2)):
                hud.add_event(st.t, "Коррекция дрейфа")
            if time_limit and time.perf_counter() - t0 > time_limit:
                break
            if ui.window_closed(HUD_WIN):
                break
    finally:
        session.stop_screen_capture()
        cv2.destroyWindow(HUD_WIN)
    stats["duration_s"] = time.perf_counter() - t0
    stats["names"] = {k: EVENT_NAMES_RU.get(k, k) for k in stats if isinstance(stats[k], int)}
    session.save_json("desktop.json", stats)
    return stats
