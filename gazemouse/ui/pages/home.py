"""Главная страница: состояние, профиль, результат калибровки, крупные кнопки действий."""
from __future__ import annotations

from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QVBoxLayout, QWidget

from ...gestures.blink import ACTION_RU
from ..widgets import Card, DwellButton, StatusCard, label

SCHEME_RU = {"blink": "моргание обоими глазами", "wink": "подмигивание", "panel": "панель + подтверждение морганием",
             "dwell": "удержание взгляда (без моргания)"}


class HomePage(QWidget):
    def __init__(self, ctl, win) -> None:
        super().__init__()
        self.ctl, self.win = ctl, win
        v = QVBoxLayout(self)
        v.setSpacing(14)
        grid = QGridLayout()
        grid.setSpacing(12)
        self.cards = {}
        for i, (k, t) in enumerate([("camera", "Камера"), ("face", "Лицо"), ("eyes", "Глаза"),
                                    ("profile", "Профиль"), ("calib", "Последняя калибровка"), ("scheme", "Способ клика")]):
            c = StatusCard(t)
            self.cards[k] = c
            grid.addWidget(c, i // 3, i % 3)
        v.addLayout(grid)

        row = QHBoxLayout()
        row.setSpacing(14)
        self.b_start = DwellButton("▶  Начать управление", role="primary")
        self.b_calib = DwellButton("◎  Калибровка")
        self.b_demo = DwellButton("★  Демонстрация")
        self.b_stop = DwellButton("■  Стоп", role="danger", always=True)
        for b in (self.b_start, self.b_calib, self.b_demo, self.b_stop):
            b.setMinimumHeight(96)
            row.addWidget(b, 1)
        self.b_start.clicked.connect(ctl.start_control)
        self.b_start.setEnabled(False)
        self.b_calib.clicked.connect(lambda: win.show_page("calib"))
        self.b_demo.clicked.connect(lambda: win.show_page("demo"))
        self.b_stop.clicked.connect(lambda: ctl.stop_control("Остановлено кнопкой «Стоп»"))
        v.addLayout(row)

        tips = Card()
        tips.lay.addWidget(label("Рекомендации", "h2"))
        self.tips = label("", None)
        tips.lay.addWidget(self.tips)
        tips.lay.addStretch(1)
        v.addWidget(tips, 1)

        about = Card()
        about.lay.addWidget(label("О программе", "h2"))
        about.lay.addWidget(label(
            "Gaze Mouse — управление компьютером с помощью взгляда, движений глаз и намеренного моргания "
            "через обычную веб-камеру, без специального оборудования. Инициатор проекта — Лаборатория когнитивных "
            "исследований Инженерной школы ГУАП. Автор — Белкин Ульян Вячеславович. Программа не является "
            "медицинским изделием. Изображение с камеры обрабатывается только на этом компьютере.", "muted"))
        v.addWidget(about)

    def on_show(self) -> None:
        self.on_snapshot(self.ctl.snapshot)

    def on_snapshot(self, s) -> None:
        ctl = self.ctl
        if ctl.engine is None:
            self.cards["camera"].set(ctl.error.split("\n")[0] if ctl.error else "Не подключена", "bad")
        else:
            st = s.camera_status
            info = s.camera_info or {}
            if st == "running":
                self.cards["camera"].set(f"Работает · {info.get('width', '?')}×{info.get('height', '?')}, "
                                         f"{s.camera_fps:.0f} кадр/с", "ok")
            elif st in ("opening", "reconnecting"):
                self.cards["camera"].set(s.camera_message, "warn")
            else:
                self.cards["camera"].set(s.camera_message or "Недоступна", "bad")
        if s.n_faces > 1:
            self.cards["face"].set(f"В кадре несколько лиц ({s.n_faces})", "warn")
        else:
            self.cards["face"].set("Найдено" if s.face_found else "Не найдено", "ok" if s.face_found else "bad")
        e = s.eyes or {}
        if not s.face_found:
            self.cards["eyes"].set("Нет данных", "off")
        elif s.eyes_closed:
            self.cards["eyes"].set("Закрыты", "info")
        else:
            ok_r, ok_l = e.get("valid_r"), e.get("valid_l")
            if ok_r and ok_l:
                self.cards["eyes"].set("Оба глаза отслеживаются", "ok")
            else:
                self.cards["eyes"].set(("Правый" if not ok_r else "Левый") + " глаз не виден", "warn")
        p = ctl.profile
        self.cards["profile"].set(p.name if p else "Не выбран", "info" if p else "warn")
        if p is not None and p.calibrated:
            m = p.calibration.get("metrics", {})
            st = m.get("stats") or {}
            hr = m.get("hit_rate")
            txt = f"{p.calibration.get('date', '')[:16]}"
            if st.get("median") is not None:
                txt += f" · медиана {st['median']:.0f} px"
            if hr is not None:
                txt += f" · попаданий {hr * 100:.0f} % (R={m.get('radius', 60):.0f})"
            self.cards["calib"].set(txt, "ok")
        else:
            self.cards["calib"].set("Не выполнена", "warn")
        scheme = ctl.settings.blink.scheme
        armed = f" · следующее: {ACTION_RU.get(s.armed, s.armed)}" if s.armed else ""
        self.cards["scheme"].set(SCHEME_RU.get(scheme, scheme) + armed, "info")
        tips = list(s.quality)
        tips += [f"Калибровка может не подходить: {w}" for w in ctl.compatibility()]
        if p is not None and not p.calibrated:
            tips.append("Выполните калибровку — без неё управление взглядом недоступно.")
        if not ctl.backend_info.backend.real:
            tips.append(ctl.backend_info.message)
        if not ctl.hotkey.ok and ctl.hotkey.message:
            tips.append(ctl.hotkey.message + " — используйте кнопку «Стоп» или панель управления.")
        elif ctl.hotkey.ok:
            tips.append(f"Аварийная остановка — клавиша {ctl.settings.control.hotkey}, кнопка «Стоп» или долгое "
                        "закрытие глаз (пауза).")
        if not tips:
            tips = ["Условия съёмки хорошие."]
        self.tips.setText("\n".join("•  " + t for t in tips[:8]))
        controlling = s.app_state in ("active", "countdown", "paused", "tracking_lost")
        self.b_start.setEnabled(bool(p and p.calibrated and ctl.engine is not None) and not controlling)
