"""Полноэкранный мастер калибровки: инструкция → калибровка моргания → точки → движение головы →
проверка → результаты. Все шаги проходят без клавиатуры: старт — автоматически, когда лицо найдено,
переход между точками — по устойчивой фиксации, кнопки результатов — удержанием взгляда."""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ..gaze.calibration import CalibrationSession
from ..gestures.blink_calibration import BlinkCalibration
from .widgets import ROUTER, DwellButton, draw_gaze_cursor, draw_ring, label, pal, qcolor


class ErrorMap(QWidget):
    """Карта ошибок: цели проверки, оценки взгляда, круги допустимого радиуса (попадание/промах подписаны)."""

    def __init__(self) -> None:
        super().__init__()
        self.items: list[dict] = []
        self.screen = (1920, 1080)
        self.radius = 60.0
        self.calib_points: list = []
        self.setMinimumSize(320, 180)

    def set_data(self, items, screen, radius, calib_points=()) -> None:
        self.items, self.screen, self.radius, self.calib_points = list(items or []), tuple(screen), float(radius), list(calib_points)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        sw, sh = self.screen
        k = min((self.width() - 8) / sw, (self.height() - 8) / sh)
        ox, oy = (self.width() - sw * k) / 2, (self.height() - sh * k) / 2
        p.fillRect(QRectF(ox, oy, sw * k, sh * k), qcolor("surface"))
        p.setPen(QPen(qcolor("border"), 2))
        p.drawRect(QRectF(ox, oy, sw * k, sh * k))

        def m(x, y):
            return QPointF(ox + x * k, oy + y * k)

        p.setPen(QPen(qcolor("muted"), 1))
        for c in self.calib_points:
            t = c["target"] if isinstance(c, dict) else c
            p.drawEllipse(m(*t), 4, 4)
        f = p.font()
        f.setPointSizeF(max(7.0, f.pointSizeF() * 0.8))
        p.setFont(f)
        for it in self.items:
            tx, ty = it["target"]
            if it.get("pred") is None:
                p.setPen(QPen(qcolor("danger"), 3))
                c = m(tx, ty)
                p.drawLine(QPointF(c.x() - 8, c.y() - 8), QPointF(c.x() + 8, c.y() + 8))
                p.drawLine(QPointF(c.x() - 8, c.y() + 8), QPointF(c.x() + 8, c.y() - 8))
                p.drawText(QPointF(c.x() + 10, c.y() - 10), "нет данных")
                continue
            hit = it["error"] <= self.radius
            col = qcolor("ok" if hit else "danger")
            p.setPen(QPen(col, 2))
            p.drawEllipse(m(tx, ty), self.radius * k, self.radius * k)
            p.setPen(QPen(qcolor("text"), 2))
            p.drawLine(m(tx, ty), m(*it["pred"]))
            p.setBrush(qcolor("accent"))
            p.drawEllipse(m(*it["pred"]), 4, 4)
            p.setBrush(Qt.NoBrush)
            c = m(tx, ty)
            p.drawLine(QPointF(c.x() - 6, c.y()), QPointF(c.x() + 6, c.y()))
            p.drawLine(QPointF(c.x(), c.y() - 6), QPointF(c.x(), c.y() + 6))
            p.setPen(col)
            p.drawText(QPointF(c.x() + self.radius * k + 3, c.y() + 4), f"{'✓' if hit else '✕'} {it['error']:.0f}")
        p.end()


class CalibrationWindow(QWidget):
    def __init__(self, ctl, points: int = 9, head_motion: bool = True, blink: bool = False,
                 blink_only: bool = False) -> None:
        super().__init__()
        self.ctl = ctl
        self.points, self.head_motion, self.do_blink, self.blink_only = points, head_motion, blink or blink_only, blink_only
        self.setWindowTitle("Калибровка — Gaze Mouse")
        self.setWindowFlag(Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.stage = "intro"
        self.session: CalibrationSession | None = None
        self.result = None
        self.ready_since: float | None = None
        self.countdown_end: float | None = None
        self._prev_target = None
        self._target_anim_t = 0.0
        self._last_index = 0
        self.view = {}
        self.bview = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 30, 40, 30)
        self.title = label("Калибровка", "title")
        self.text = label("", "subtitle")
        lay.addWidget(self.title)
        lay.addWidget(self.text)
        lay.addStretch(1)
        self.result_box = QWidget()
        rb = QHBoxLayout(self.result_box)
        self.map = ErrorMap()
        rb.addWidget(self.map, 3)
        right = QVBoxLayout()
        self.metrics = label("", "h2")
        self.recs = label("", None)
        right.addWidget(self.metrics)
        right.addWidget(self.recs)
        right.addStretch(1)
        rb.addLayout(right, 2)
        self.result_box.setVisible(False)
        lay.addWidget(self.result_box, 6)
        row = QHBoxLayout()
        self.b_start = DwellButton("▶  Начать сейчас", role="primary", always=True)
        self.b_repeat = DwellButton("↻  Повторить точку", dwell_ms=2000, always=True)
        self.b_skip = DwellButton("⏭  Пропустить точку", dwell_ms=2000, always=True)
        self.b_save = DwellButton("✓  Сохранить", role="primary", always=True)
        self.b_refine = DwellButton("◎  Уточнить области", always=True)
        self.b_again = DwellButton("⟲  Повторить калибровку", always=True)
        self.b_cancel = DwellButton("✕  Отмена", dwell_ms=2000, always=True)
        for b in (self.b_start, self.b_repeat, self.b_skip, self.b_save, self.b_refine, self.b_again, self.b_cancel):
            b.setMinimumSize(230, 80)
            row.addWidget(b)
        lay.addLayout(row)
        self.b_start.clicked.connect(self._begin)
        self.b_repeat.clicked.connect(lambda: self.session and self.session.repeat_current())
        self.b_skip.clicked.connect(self._skip)
        self.b_save.clicked.connect(self._save)
        self.b_refine.clicked.connect(self._refine)
        self.b_again.clicked.connect(self._again)
        self.b_cancel.clicked.connect(self._cancel)
        QShortcut(QKeySequence("Escape"), self, activated=self._cancel)
        QShortcut(QKeySequence("Space"), self, activated=self._begin)
        QShortcut(QKeySequence("R"), self, activated=lambda: self.session and self.session.repeat_current())
        QShortcut(QKeySequence("S"), self, activated=self._skip)
        ctl.updated.connect(self._on_snapshot)
        ctl.engine_event.connect(self._on_event)
        self._buttons()

    # --- геометрия ------------------------------------------------------------
    def open_on_monitor(self) -> None:
        from PySide6.QtGui import QGuiApplication

        m = self.ctl.monitor
        scr = next((s for s in QGuiApplication.screens() if s.geometry().x() == m.x and s.geometry().y() == m.y),
                   QGuiApplication.primaryScreen())
        self.setGeometry(scr.geometry())
        self.dpr = scr.devicePixelRatio()
        self.showFullScreen()
        self.raise_()
        self.activateWindow()

    def _to_local(self, pt):
        dpr = getattr(self, "dpr", 1.0)
        return QPointF(pt[0] / dpr, pt[1] / dpr)

    def _buttons(self) -> None:
        st = self.stage
        # во время сбора точек кнопки скрыты: точки у нижнего края не должны совпадать с кнопками,
        # выбираемыми взглядом; помощник использует клавиши R/S/Esc, пользователь — закрытие глаз на 3 с
        self.b_start.setVisible(st == "intro")
        self.b_repeat.setVisible(False)
        self.b_skip.setVisible(False)
        self.b_cancel.setVisible(st in ("intro", "results"))
        for b in (self.b_save, self.b_refine, self.b_again):
            b.setVisible(st == "results" and self.result is not None and self.session is not None
                         and self.session.phase == "results")
        self.b_again.setVisible(st == "results")
        self.result_box.setVisible(st == "results")
        self.b_cancel.setText("✕  Закрыть" if st == "results" else "✕  Отмена")

    # --- этапы ------------------------------------------------------------------
    def _begin(self) -> None:
        if self.stage != "intro":
            return
        if self.do_blink:
            self.stage = "blink"
            self.ctl.engine.start_blink_calibration(BlinkCalibration())
        else:
            self._start_gaze()
        self._buttons()

    def _start_gaze(self) -> None:
        s = self.ctl.settings
        cs = s.calibration
        cs = type(cs)(**{**cs.__dict__, "points": self.points, "head_motion_step": self.head_motion})
        m = self.ctl.monitor
        self.session = CalibrationSession(cs, (m.width, m.height), s.tracking.feature_set, s.tracking.model)
        self.ctl.engine.start_calibration(self.session)
        self.stage = "gaze"
        self._last_index = 0
        self._buttons()

    def _skip(self) -> None:
        if self.session is not None and not self.session.skip_current():
            self.ctl.message.emit(self.session.message)

    def _save(self) -> None:
        sess, ctl = self.session, self.ctl
        if sess is None or sess.mapper is None or ctl.profile is None:
            return
        snap_settings = {"filter": ctl.settings.filter.__dict__, "dwell": ctl.settings.dwell.__dict__,
                         "blink_scheme": ctl.settings.blink.scheme}
        info = dict(ctl.snapshot.camera_info or {})
        info.setdefault("index", ctl.settings.camera.index)
        ctl.profile.set_calibration(sess.mapper, self.result, ctl.monitor, info, snap_settings)
        ctl.save_profile()
        ctl.sounds.play("success")
        ctl.message.emit("Калибровка сохранена в профиле «%s»" % ctl.profile.name)
        self.close()

    def _refine(self) -> None:
        if self.session is not None:
            self.session.refine()
            self.ctl.engine.start_calibration(self.session)
            self.stage = "gaze"
            self.result = None
            self._buttons()

    def _again(self) -> None:
        self.result = None
        self._start_gaze()

    def _cancel(self) -> None:
        if self.stage in ("gaze", "blink") and self.ctl.engine is not None:
            self.ctl.engine.cancel_calibration()
            self.ctl.engine.blink_calibration = None
        self.close()

    def showEvent(self, e):
        ROUTER.push_exclusive(self)        # кнопки главного окна под мастером недоступны для взгляда
        super().showEvent(e)

    def hideEvent(self, e):
        ROUTER.pop_exclusive(self)
        super().hideEvent(e)

    def closeEvent(self, e):
        try:
            self.ctl.updated.disconnect(self._on_snapshot)
            self.ctl.engine_event.disconnect(self._on_event)
        except (RuntimeError, TypeError):
            pass
        ROUTER.pop_exclusive(self)
        self.ctl.calibration_window = None
        super().closeEvent(e)

    # --- данные конвейера -----------------------------------------------------------
    def _on_event(self, ev) -> None:
        if ev.kind == "gesture" and ev.data.get("action") == "toggle_pause" and self.stage == "gaze":
            self.ctl.message.emit("Калибровка прервана (глаза закрыты дольше 3 с)")
            self._cancel()
            return
        if ev.kind == "blink_calibration" and self.stage == "blink":
            if self.blink_only:
                r = ev.data["result"]
                self.stage = "results"
                self.result = None
                self.metrics.setText("Калибровка моргания завершена")
                self.recs.setText(self._blink_text(r))
                self.map.set_data([], (self.ctl.monitor.width, self.ctl.monitor.height), 60)
                self._buttons()
            else:
                self._start_gaze()
        elif ev.kind == "calibration" and self.stage == "gaze":
            sess = ev.data["session"]
            self.stage = "results"
            self.result = sess.result
            self.title.setText("Результаты калибровки")
            self.text.setText("Проверка выполнена на новых точках, не совпадающих с калибровочными")
            if sess.phase == "results":
                r = sess.result
                st = r["stats"]
                self.metrics.setText(
                    f"Попаданий в радиус {r['radius']:.0f} px: {r['hit_rate'] * 100:.0f} % "
                    f"({sum(1 for i in r['items'] if i['error'] is not None and i['error'] <= r['radius'])} из {r['n_targets']})\n"
                    f"Медиана {st['median']:.0f} px · средняя {st['mean']:.0f} px\nP90 {st['p90']:.0f} px · P95 {st['p95']:.0f} px\n"
                    f"Модель: {r['model']}, признаки {r['feature_set']}")
                self.recs.setText("\n".join("•  " + x for x in r["recommendations"]) +
                                  "\n\nЭто проверка на новых точках, не совпадающих с калибровочными. "
                                  "Отдельные испытания точности — в разделе «Исследования».")
                self.map.set_data(r["items"], (self.ctl.monitor.width, self.ctl.monitor.height), r["radius"],
                                  r.get("calibration_points", []))
                self.ctl.sounds.play("success")
            else:
                self.metrics.setText("Калибровка не удалась")
                self.recs.setText(sess.message)
                self.ctl.sounds.play("warn")
            self._buttons()

    @staticmethod
    def _blink_text(r) -> str:
        lines = [f"Правый глаз: открыт EAR {r.right.open:.3f}, закрыт {r.right.closed:.3f}",
                 f"Левый глаз: открыт EAR {r.left.open:.3f}, закрыт {r.left.closed:.3f}",
                 f"Граница естественного моргания: {r.natural_max_ms:.0f} мс",
                 "Подмигивание: " + ("получается обоими глазами — доступна схема «подмигивание»"
                                     if r.recommended_scheme == "wink" else "не обязательно, рекомендуется схема «моргание»")]
        return "\n".join("•  " + x for x in lines + r.warnings)

    def _on_snapshot(self, s) -> None:
        now = time.perf_counter()
        if self.stage == "intro":
            ok = s.face_found and not s.eyes_closed and s.n_faces <= 1
            if ok:
                self.ready_since = self.ready_since or now
                if now - self.ready_since > 1.5 and self.countdown_end is None:
                    self.countdown_end = now + 3.0
            else:
                self.ready_since, self.countdown_end = None, None
            if self.countdown_end is not None and now >= self.countdown_end:
                self.countdown_end = None
                self._begin()
            what = "движения головы, " if self.head_motion else ""
            self.text.setText(
                f"Сядьте удобно на расстоянии 50–70 см от экрана. На экране появятся {self.points} точек — следите за ними "
                f"глазами. Переход к следующей точке — автоматический. Затем — этап {what}проверка на новых точках.\n\n"
                + ("✓ Лицо найдено. " + (f"Начинаем через {self.countdown_end - now:.0f} с…" if self.countdown_end else "")
                   if ok else "⚠ " + (s.quality[0] if s.quality else "Посмотрите в камеру")))
        elif self.stage == "blink":
            self.bview = s.blink_calibration or self.bview
            self.text.setText(self.bview.get("message", ""))
        elif self.stage == "gaze":
            v = s.calibration or self.view
            if v.get("target") != self.view.get("target"):
                self._prev_target = self.view.get("target")
                self._target_anim_t = now
            if v.get("index", 0) > self._last_index:
                self._last_index = v["index"]
                if self.ctl.settings.calibration.sound:
                    self.ctl.sounds.play("point")
            self.view = v
            self.title.setText({"points": "Калибровка", "head_motion": "Движение головы", "validation": "Проверка точности"}
                               .get(v.get("phase"), "Калибровка"))
            self.text.setText(f"{v.get('message', '')}   ·   {v.get('index', 0)} из {v.get('total', 0)}   ·   "
                              "прервать — закрыть глаза на 3 с (помощник: Esc, R — повторить точку, S — пропустить)")
        self.update()

    # --- отрисовка ---------------------------------------------------------------
    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), qcolor("bg"))
        if self.stage == "gaze" and self.view:
            v = self.view
            w = self.width()
            p.fillRect(QRectF(0, 0, w * v.get("progress", 0), 10), qcolor("accent"))
            tgt = v.get("target")
            if tgt is not None:
                c = self._to_local(tgt)
                anim = self.ctl.settings.ui.animations
                if anim and self._prev_target is not None and v.get("target_phase") == "moving":
                    a = min(1.0, (time.perf_counter() - self._target_anim_t) / 0.35)
                    a = a * a * (3 - 2 * a)
                    pc = self._to_local(self._prev_target)
                    c = QPointF(pc.x() + (c.x() - pc.x()) * a, pc.y() + (c.y() - pc.y()) * a)
                phase = v.get("target_phase")
                outer = 44 if phase == "moving" else (30 if phase == "seeking" else 22)
                p.setPen(Qt.NoPen)
                p.setBrush(qcolor("target"))
                p.drawEllipse(c, outer, outer)
                p.setBrush(qcolor("bg"))
                p.drawEllipse(c, 7, 7)
                p.setBrush(qcolor("text"))
                p.drawEllipse(c, 3, 3)
                if v.get("phase") == "head_motion":
                    draw_ring(p, c, outer + 18, v.get("head_progress", 0), qcolor("ok"), 8)
                else:
                    draw_ring(p, c, outer + 14, v.get("point_progress", 0), qcolor("ok"), 8)
        elif self.stage == "blink" and self.bview:
            cue = self.bview.get("cue", "wait")
            col = {"close": "danger", "open": "ok", "wait": "accent"}[cue]
            c = QPointF(self.width() / 2, self.height() / 2)
            p.setPen(Qt.NoPen)
            p.setBrush(qcolor(col))
            p.drawEllipse(c, 70, 70)
            p.setPen(qcolor("text"))
            f = QFont(self.font())
            f.setPointSize(28)
            f.setBold(True)
            p.setFont(f)
            txt = {"close": "ЗАКРОЙТЕ", "open": "ОТКРОЙТЕ", "wait": "СМОТРИТЕ"}[cue]
            p.drawText(QRectF(c.x() - 300, c.y() + 90, 600, 60), Qt.AlignCenter, txt)
            draw_ring(p, c, 90, self.bview.get("progress", 0), qcolor("accent"), 6)
        elif self.stage == "intro":
            gp = self.ctl.gaze_logical()
            if gp is not None and self.ctl.snapshot.calibrated:
                draw_gaze_cursor(p, QPointF(self.mapFromGlobal(gp.toPoint())), 30)
        p.end()
