"""Полноэкранное проведение протоколов испытаний (точность и моргание)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ..paths import research_dir
from ..research.protocols import AccuracyConfig, AccuracyProtocol, BlinkProtocol, default_scenarios
from ..safety import AppState
from .widgets import ROUTER, DwellButton, draw_ring, label, qcolor


def summarize_accuracy(r: dict) -> str:
    lines = []
    for key, name in (("gaze_raw", "Прогноз модели (без фильтра)"), ("gaze_filtered", "После фильтрации"),
                      ("cursor", "Системный курсор")):
        s = r.get(key)
        if not s:
            continue
        st = s["stats"]
        hr = s["hit_rate_main"]
        if st["n"]:
            lines.append(f"{name}: медиана {st['median']:.0f} px, средняя {st['mean']:.0f} px, RMSE {st['rmse']:.0f}, "
                         f"P95 {st['p95']:.0f}; попаданий в R={hr['radius']:.0f}: {hr['rate'] * 100:.0f} % "
                         f"(ДИ {hr['ci95'][0] * 100:.0f}–{hr['ci95'][1] * 100:.0f} %), неудачных попыток {s['failures']}")
    for key, name in (("selection", "Выбор цели удержанием"), ("click", "Клик морганием по цели")):
        s = r.get(key)
        if s:
            lines.append(f"{name}: {s['success']} из {s['n']} ({s['rate'] * 100:.0f} %, ДИ {s['ci95'][0] * 100:.0f}–"
                         f"{s['ci95'][1] * 100:.0f} %)")
    if r.get("tracking_loss_fraction") is not None:
        lines.append(f"Доля кадров без отслеживания: {r['tracking_loss_fraction'] * 100:.1f} %")
    return "\n".join(lines) or "Нет данных"


def summarize_blink(r: dict) -> str:
    c = r["classification"]
    pr = f"{c['precision'] * 100:.0f} %" if c["precision"] is not None else "—"
    rc = f"{c['recall'] * 100:.0f} %" if c["recall"] is not None else "—"
    f1 = f"{c['f1']:.2f}" if c["f1"] is not None else "—"
    lines = [f"TP {c['tp']}, FP {c['fp']}, FN {c['fn']}, TN {c['tn']}", f"Precision {pr}, Recall {rc}, F1 {f1}"]
    if r.get("false_clicks_per_min") is not None:
        lo, hi = r["false_clicks_per_min_ci95"]
        lines.append(f"Ложных кликов в отрицательных сценариях: {r['false_clicks_negative']} за {r['negative_time_min']:.1f} мин "
                     f"({r['false_clicks_per_min']:.2f}/мин, 95 % ДИ {lo:.2f}–{hi:.2f})")
    if r["latency_ms"]["n"]:
        lines.append(f"Задержка от открытия глаз до действия: медиана {r['latency_ms']['median']:.0f} мс")
    lines.append(r["note"])
    return "\n".join(lines)


class ProtocolWindow(QWidget):
    def __init__(self, ctl, kind: str, logger=None, mode: str = "pointing", short: bool = False, seed: int = 2026,
                 mm: tuple | None = None) -> None:
        super().__init__()
        self.ctl, self.kind, self.logger = ctl, kind, logger
        self.setWindowFlag(Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_DeleteOnClose)
        m = ctl.monitor
        if kind == "accuracy":
            cal = []
            if ctl.profile and ctl.profile.calibrated:
                # контрольные цели не должны совпадать с точками, на которых обучалась модель
                cal = [(c["target"][0] / m.width, c["target"][1] / m.height)
                       for c in ctl.profile.calibration.get("calibration_points", [])]
            cfg = AccuracyConfig(screen=(m.width, m.height), mode=mode, seed=seed, calibration_points=cal,
                                 repetitions=1 if short else 2, n_positions=25,
                                 screen_width_mm=mm[0] if mm else None, distance_mm=mm[1] if mm else None)
            from ..gaze.calibration import calibration_layout

            cfg.calibration_points += calibration_layout(ctl.settings.calibration.points, ctl.settings.calibration.margin)
            self.proto = AccuracyProtocol(cfg)
        else:
            s = ctl.settings.blink
            self.proto = BlinkProtocol(default_scenarios(s.scheme, s.pause_on_very_long, short), s.scheme)
        self.result = None
        self._ep_seen = 0
        v = QVBoxLayout(self)
        v.setContentsMargins(40, 30, 40, 30)
        self.title = label("Протокол точности позиционирования" if kind == "accuracy" else "Протокол проверки моргания", "title")
        self.text = label("", "subtitle")
        v.addWidget(self.title)
        v.addWidget(self.text)
        v.addStretch(1)
        from .calibration_window import ErrorMap

        self.map = ErrorMap()                      # карта ошибок после завершения протокола точности
        self.map.setVisible(False)
        v.addWidget(self.map, 6)
        self.details = label("", "body")            # таблицы итогов протокола моргания
        self.details.setTextFormat(Qt.RichText)
        self.details.setVisible(False)
        v.addWidget(self.details, 6)
        self.summary = label("", "h2")
        v.addWidget(self.summary)
        row = QHBoxLayout()
        self.b_start = DwellButton("▶  Начать", role="primary", always=True)
        self.b_close = DwellButton("✕  Закрыть", dwell_ms=2000, always=True)
        for b in (self.b_start, self.b_close):
            b.setMinimumSize(240, 80)
            row.addWidget(b)
        v.addLayout(row)
        self.b_start.clicked.connect(self.start)
        self.b_close.clicked.connect(self.close)
        QShortcut(QKeySequence("Escape"), self, activated=self.close)
        QShortcut(QKeySequence("Space"), self, activated=self.start)
        ctl.updated.connect(self._on_snapshot)
        ctl.engine_event.connect(self._on_event)
        self._events = []
        self._intro()

    def _intro(self) -> None:
        if self.kind == "accuracy":
            c = self.proto.cfg
            mode = {"pointing": "фиксация взгляда на цели", "selection": "выбор цели удержанием взгляда",
                    "click": "клик морганием по цели"}[c.mode]
            self.text.setText(
                f"Режим: {mode}. Контрольных положений: {len(self.proto.positions)}, повторений: {c.repetitions}, всего "
                f"попыток: {len(self.proto.trials)}. Цель Ø{c.target_diameter:.0f} px, основной радиус {c.main_radius:.0f} px. "
                f"Ожидание перевода взгляда {c.transition_ms:.0f} мс, окно измерения {c.window_ms:.0f} мс. "
                f"Порядок перемешан (зерно {c.seed}). Смотрите в центр каждой цели.")
        else:
            self.text.setText(f"Сценариев: {len(self.proto.scenarios)}. Следуйте инструкциям на экране; сигнал — "
                              "красный круг и звук. Продолжительность ≈ "
                              f"{sum(s.duration_s for s in self.proto.scenarios) / 60:.0f} мин.")

    def open_full(self) -> None:
        from PySide6.QtGui import QGuiApplication

        m = self.ctl.monitor
        scr = next((s for s in QGuiApplication.screens() if s.geometry().x() == m.x and s.geometry().y() == m.y),
                   QGuiApplication.primaryScreen())
        self.dpr = scr.devicePixelRatio()
        self.setGeometry(scr.geometry())
        self.showFullScreen()

    def start(self) -> None:
        if self.proto.phase != "intro":
            return
        e = self.ctl.engine
        if e is not None:
            e.set_mode(AppState.VALIDATION, "Протокол испытаний")
            self._t0 = e.now()
        t = self.ctl.snapshot.t
        if self.kind == "accuracy":
            self.proto.start(t)
        else:
            self.proto.next(t)
        self.b_start.setVisible(False)
        if self.logger is not None:
            self.logger.stage = f"protocol_{self.kind}"

    def _on_event(self, ev) -> None:
        self._events.append(ev)
        if self.kind == "accuracy" and ev.kind == "gesture" and self.proto.cfg.mode == "click":
            self.proto.gesture(ev.t, ev.data.get("point"))

    def _on_snapshot(self, s) -> None:
        e = self.ctl.engine
        p = self.proto
        if p.phase == "done":
            if self.result is None:
                self._finish()
            return
        if p.phase == "intro":
            return                                  # до запуска цель не задаётся и не журналируется
        if self.kind == "accuracy":
            tr = p.current()
            if e is not None and tr is not None:
                e.target = self.ctl.monitor.to_global(*tr.target)
                mon = self.ctl.monitor
                raw = mon.to_local(*s.raw_gaze) if s.raw_gaze else None
                filt = mon.to_local(*s.gaze) if s.gaze else None
                cur = None
                if s.app_state == "active":
                    pos = self.ctl.backend_info.backend.position()
                    cur = mon.to_local(*pos) if pos else None
                p.update(s.t, raw, filt, cur, s.tracking_ok and not s.eyes_closed)
                if self.ctl.source_kind == "synthetic" and p.current() is not None:
                    self.ctl.set_sim_target_global(mon.to_global(*p.current().target))
            v = p.view(s.t)
            if p.phase != "intro":
                self.text.setText(f"Попытка {v['index'] + 1} из {v['total']}" + (" · измерение" if v["measuring"] else ""))
        else:
            ev, self._events = self._events, []
            eps = []
            if e is not None:
                hist = list(e.blink.history)
                for x in hist[self._ep_seen:]:
                    eps.append({"kind": x.kind, "duration_ms": x.duration_ms, "cancelled": x.cancelled})
                self._ep_seen = len(hist)
            before = p.i
            p.update(s.t, ev, eps)
            v = p.view(s.t)
            if p.phase == "run":
                self.title.setText(f"{v['index'] + 1}/{v['total']}. {v['title']}")
                self.text.setText(v["instruction"] + f"   (осталось {v['left_s']:.0f} с)")
                if v["cue"] and not getattr(self, "_cue_on", False):
                    self.ctl.sounds.play("tick")
                    self._script_sim(p.current())
                self._cue_on = v["cue"]
        self.update()

    def _script_sim(self, sc) -> None:
        """Синтетический режим: виртуальный пользователь выполняет жест по сигналу."""
        if self.ctl.source_kind != "synthetic" or sc is None:
            return
        if sc.key in ("occlusion", "camera_loss", "return") and self.ctl.sim_user is not None:
            t = time.perf_counter() - getattr(self.ctl.engine.source, "_t0", time.perf_counter())
            self.ctl.sim_user.lose_face(t + 0.3, t + 2.8)
            return
        if not sc.expected:
            return
        if self.ctl.settings.blink.scheme == "wink":
            g = {"left_click": (0.5, "left"), "right_click": (0.5, "right"), "double_click": (0.9, "both")}
        else:
            g = {"left_click": (0.9, "both"), "right_click": (2.0, "both"), "double_click": None, "toggle_pause": (5.0, "both")}
        spec = g.get(sc.expected)
        if sc.expected == "double_click" and spec is None:
            self.ctl.sim_gesture(0.42, "both", 0.4)
            self.ctl.sim_gesture(0.42, "both", 0.4 + 0.42 + 0.3)
        elif spec:
            self.ctl.sim_gesture(spec[0], spec[1], 0.4)

    def _finish(self) -> None:
        self.result = self.proto.results()
        self.result["source"] = self.ctl.source_kind
        self.result["profile"] = self.ctl.profile.anonymous_id() if self.ctl.profile else ""
        if self.ctl.engine is not None:
            self.ctl.engine.target = None
            self.ctl.engine.set_mode(AppState.PREVIEW)
        out_dir = self.logger.dir if self.logger is not None else research_dir() / time.strftime("protocol_%Y%m%d_%H%M%S")
        out_dir.mkdir(parents=True, exist_ok=True)
        name = f"{self.kind}_{self.proto.cfg.mode if self.kind == 'accuracy' else 'blink'}_{time.strftime('%H%M%S')}.json"
        (Path(out_dir) / name).write_text(json.dumps(self.result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        self.saved_path = Path(out_dir) / name
        self.title.setText("Испытание завершено")
        self.text.setText(f"Результаты сохранены: {self.saved_path}" +
                          ("\nИсточник данных синтетический — это проверка программы, а не результат испытаний."
                           if self.ctl.source_kind == "synthetic" else ""))
        self.summary.setText(summarize_accuracy(self.result) if self.kind == "accuracy" else summarize_blink(self.result))
        if self.kind == "accuracy":
            items = [{"target": it["target"], "pred": it.get("estimate"), "error": it.get("error")}
                     for it in self.result.get("gaze_raw", {}).get("items", [])]
            c = self.proto.cfg
            self.map.set_data(items, c.screen, c.main_radius, [(x * c.screen[0], y * c.screen[1])
                                                               for x, y in c.calibration_points])
            self.map.setVisible(bool(items))
        else:
            self.details.setText(blink_tables_html(self.result))
            self.details.setVisible(True)
        self.ctl.sounds.play("success")
        self.ctl.set_sim_target_global(None)

    def showEvent(self, e):
        ROUTER.push_exclusive(self)        # кнопки главного окна под протоколом недоступны для взгляда
        super().showEvent(e)

    def hideEvent(self, e):
        ROUTER.pop_exclusive(self)
        super().hideEvent(e)

    def closeEvent(self, e):
        ROUTER.pop_exclusive(self)
        if self.ctl.protocol_window is self:
            self.ctl.protocol_window = None
        try:
            self.ctl.updated.disconnect(self._on_snapshot)
            self.ctl.engine_event.disconnect(self._on_event)
        except (RuntimeError, TypeError):
            pass
        if self.ctl.engine is not None and self.result is None:
            self.ctl.engine.target = None
            self.ctl.engine.set_mode(AppState.PREVIEW)
        super().closeEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), qcolor("bg"))
        dpr = getattr(self, "dpr", 1.0)
        if self.kind == "accuracy" and self.proto.phase in ("transition", "measure"):
            tr = self.proto.current()
            if tr is not None:
                c = QPointF(tr.target[0] / dpr, tr.target[1] / dpr)
                r = self.proto.cfg.target_diameter / 2 / dpr
                p.setPen(Qt.NoPen)
                p.setBrush(qcolor("surface2"))
                p.drawEllipse(c, r, r)
                p.setBrush(qcolor("target"))
                p.drawEllipse(c, 16, 16)
                p.setBrush(qcolor("bg"))
                p.drawEllipse(c, 4, 4)
                if self.proto.phase == "measure":
                    draw_ring(p, c, r + 6, min(1.0, (self.proto.view(self.ctl.snapshot.t)["elapsed_ms"]
                                                     - self.proto.cfg.transition_ms) / self.proto.cfg.window_ms), qcolor("ok"), 6)
        elif self.kind == "blink" and self.proto.phase == "run":
            v = self.proto.view(self.ctl.snapshot.t)
            c = QPointF(self.width() / 2, self.height() / 2)
            p.setPen(Qt.NoPen)
            p.setBrush(qcolor("danger" if v.get("cue") else "surface2"))
            p.drawEllipse(c, 80, 80)
            if v.get("cue"):
                f = QFont(self.font())
                f.setPointSize(30)
                f.setBold(True)
                p.setFont(f)
                p.setPen(qcolor("text"))
                p.drawText(QRectF(c.x() - 500, c.y() + 100, 1000, 70), Qt.AlignCenter, "СЕЙЧАС: " + v.get("cue_text", ""))
            draw_ring(p, c, 100, v.get("progress", 0), qcolor("accent"), 6)
        p.end()


ACTION_RU = {"left_click": "левый клик", "right_click": "правый клик", "double_click": "двойной клик",
             "toggle_pause": "пауза", "confirm": "подтверждение", "none": "нет действия", None: "—"}


def blink_tables_html(res: dict) -> str:
    """Матрица ошибок и итоги по сценариям протокола моргания (HTML для QLabel)."""
    conf = res.get("confusion") or {}
    cols = ["left_click", "right_click", "double_click", "toggle_pause", "none"]
    cell = "padding:4px 14px; border:1px solid #8a8f98;"
    h = ["<p><b>Матрица ошибок</b> (строка — ожидаемый жест, столбец — распознанное действие)</p>",
         f"<table style='border-collapse:collapse'><tr><th style='{cell}'>ожидалось \\ распознано</th>"]
    h += [f"<th style='{cell}'>{ACTION_RU[c]}</th>" for c in cols] + ["</tr>"]
    for exp, row in conf.items():
        h.append(f"<tr><td style='{cell}'>{ACTION_RU.get(exp, exp)}</td>")
        h += [f"<td style='{cell}' align='center'>{row.get(c, 0)}</td>" for c in cols] + ["</tr>"]
    h.append("</table>")
    cues, events = res.get("cues") or [], res.get("events") or []
    h += ["<p><b>По сценариям</b></p>", f"<table style='border-collapse:collapse'><tr>"
          f"<th style='{cell}'>сценарий</th><th style='{cell}'>длительность, с</th><th style='{cell}'>сигналов</th>"
          f"<th style='{cell}'>распознано верно</th><th style='{cell}'>лишних действий</th></tr>"]
    for sc in res.get("scenarios") or []:
        k = sc.get("key")
        ok = sum(1 for c in cues if c.get("scenario") == k and c.get("detected") == c.get("expected"))
        extra = sum(1 for e in events if e.get("scenario") == k and not e.get("matched"))
        h.append(f"<tr><td style='{cell}'>{sc.get('title', k)}</td><td style='{cell}' align='center'>{sc.get('duration_s', 0):.0f}</td>"
                 f"<td style='{cell}' align='center'>{sc.get('n_cues', 0)}</td><td style='{cell}' align='center'>{ok}</td>"
                 f"<td style='{cell}' align='center'>{extra}</td></tr>")
    h.append("</table>")
    return "".join(h)
