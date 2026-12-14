"""Темы оформления: светлая, тёмная и высококонтрастная.

Контрастность основных пар «текст/фон» не ниже 7:1 (высококонтрастная тема —
чёрный/белый/жёлтый), состояния никогда не обозначаются только цветом:
рядом всегда есть текст и символ (✓, ⚠, ✕, ■).
"""
from __future__ import annotations

PALETTES = {
    "light": {"bg": "#F3F5F8", "surface": "#FFFFFF", "surface2": "#E9EDF2", "text": "#14181D", "muted": "#4D5763",
              "accent": "#1F5FD1", "accent_text": "#FFFFFF", "danger": "#B3261E", "danger_text": "#FFFFFF",
              "ok": "#1B6B30", "warn": "#8A5300", "border": "#C5CDD6", "focus": "#1F5FD1", "gaze": "#1F5FD1",
              "canvas": "#FFFFFF", "target": "#1F5FD1"},
    "dark": {"bg": "#121417", "surface": "#1C2025", "surface2": "#262B31", "text": "#EEF2F6", "muted": "#A8B2BD",
             "accent": "#5B9DFF", "accent_text": "#0B1220", "danger": "#FF6B61", "danger_text": "#1A0503",
             "ok": "#4CC774", "warn": "#E2A93B", "border": "#3A414A", "focus": "#8AB8FF", "gaze": "#5B9DFF",
             "canvas": "#1C2025", "target": "#FFD54A"},
    "contrast": {"bg": "#000000", "surface": "#000000", "surface2": "#1A1A1A", "text": "#FFFFFF", "muted": "#FFFF66",
                 "accent": "#FFFF00", "accent_text": "#000000", "danger": "#FF3B3B", "danger_text": "#000000",
                 "ok": "#00FF66", "warn": "#FFB000", "border": "#FFFFFF", "focus": "#00FFFF", "gaze": "#00FFFF",
                 "canvas": "#000000", "target": "#FFFF00"},
}

THEME_RU = {"light": "Светлая", "dark": "Тёмная", "contrast": "Высококонтрастная"}


def palette(name: str) -> dict:
    return PALETTES.get(name, PALETTES["light"])


def stylesheet(ui) -> str:
    p = palette(ui.theme)
    fs = int(round(16 * ui.font_scale))
    bh = int(round(56 * ui.button_scale))
    bw = 3 if ui.theme == "contrast" else 1
    return f"""
    QWidget {{ background: {p['bg']}; color: {p['text']}; font-size: {fs}px; }}
    QMainWindow, QDialog {{ background: {p['bg']}; }}
    QLabel {{ background: transparent; }}
    QLabel[role="title"] {{ font-size: {int(fs * 1.9)}px; font-weight: 700; }}
    QLabel[role="subtitle"] {{ font-size: {int(fs * 1.1)}px; color: {p['muted']}; }}
    QLabel[role="h2"] {{ font-size: {int(fs * 1.35)}px; font-weight: 700; }}
    QLabel[role="muted"] {{ color: {p['muted']}; }}
    QLabel[role="value"] {{ font-size: {int(fs * 1.15)}px; font-weight: 600; }}
    QLabel[role="banner"] {{ background: {p['warn']}; color: {p['bg']}; padding: 6px 12px; border-radius: 6px; font-weight: 600; }}
    QFrame[role="card"] {{ background: {p['surface']}; border: {bw}px solid {p['border']}; border-radius: 12px; }}
    QFrame[role="sidebar"] {{ background: {p['surface']}; border-right: {bw}px solid {p['border']}; }}
    QPushButton {{ background: {p['surface2']}; color: {p['text']}; border: {bw}px solid {p['border']};
                   border-radius: 10px; padding: 8px 18px; min-height: {bh}px; font-weight: 600; }}
    QPushButton:hover {{ border-color: {p['accent']}; }}
    QPushButton:focus {{ border: {max(2, bw)}px solid {p['focus']}; }}
    QPushButton:disabled {{ color: {p['muted']}; background: {p['bg']}; }}
    QPushButton[role="primary"] {{ background: {p['accent']}; color: {p['accent_text']}; border-color: {p['accent']}; }}
    QPushButton[role="danger"] {{ background: {p['danger']}; color: {p['danger_text']}; border-color: {p['danger']};
                                  font-size: {int(fs * 1.15)}px; }}
    QPushButton[role="nav"] {{ text-align: left; padding-left: 18px; background: transparent; border: {bw}px solid transparent; }}
    QPushButton[role="nav"]:checked {{ background: {p['accent']}; color: {p['accent_text']}; }}
    QPushButton[role="key"] {{ font-size: {int(fs * 1.5)}px; padding: 4px; }}
    QPushButton[role="tile"] {{ font-size: {int(fs * 1.3)}px; min-height: {int(bh * 2.2)}px; text-align: left; padding: 18px; }}
    QCheckBox {{ spacing: 12px; min-height: {int(bh * 0.7)}px; background: transparent; }}
    QCheckBox::indicator {{ width: {int(fs * 1.5)}px; height: {int(fs * 1.5)}px; border: 2px solid {p['border']};
                            border-radius: 4px; background: {p['surface']}; }}
    QCheckBox::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; }}
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{ background: {p['surface']}; border: {bw}px solid {p['border']};
                            border-radius: 8px; padding: 6px 10px; min-height: {int(bh * 0.7)}px; }}
    QPlainTextEdit, QTextEdit, QListWidget, QTableWidget {{ background: {p['surface']}; border: {bw}px solid {p['border']};
                            border-radius: 8px; }}
    QListWidget::item {{ padding: 10px; }}
    QListWidget::item:selected {{ background: {p['accent']}; color: {p['accent_text']}; }}
    QHeaderView::section {{ background: {p['surface2']}; padding: 6px; border: none; }}
    QProgressBar {{ border: {bw}px solid {p['border']}; border-radius: 8px; text-align: center; min-height: 22px;
                    background: {p['surface']}; }}
    QProgressBar::chunk {{ background: {p['accent']}; border-radius: 6px; }}
    QGroupBox {{ border: {bw}px solid {p['border']}; border-radius: 10px; margin-top: 18px; padding: 14px; font-weight: 700; }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 6px; }}
    QTabBar::tab {{ padding: 10px 18px; min-height: {int(bh * 0.6)}px; background: {p['surface2']}; border-radius: 8px; margin: 2px; }}
    QTabBar::tab:selected {{ background: {p['accent']}; color: {p['accent_text']}; }}
    QScrollBar:vertical {{ width: {int(fs * 1.2)}px; background: {p['bg']}; }}
    QScrollBar::handle:vertical {{ background: {p['border']}; border-radius: 6px; min-height: 40px; }}
    QToolTip {{ background: {p['surface']}; color: {p['text']}; border: 1px solid {p['border']}; }}
    """
