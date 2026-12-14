"""Журнал исследовательского сеанса (только с явного согласия).

Что записывается (``frames.csv``): отметка времени, идентификатор сеанса,
обезличенный идентификатор профиля, номер кадра, признаки глаз, поза головы,
координаты взгляда до и после фильтрации, координаты контрольной цели и
ошибка (если идёт испытание), EAR, состояние детектора моргания, тип
действия, прогресс удержания, качество отслеживания, FPS, задержка, тип
алгоритма. ``events.csv`` — жесты и действия. ``meta.json`` — параметры
калибровки и конфигурация, оборудование, версии библиотек.

Что **не** записывается никогда: изображения и видео с камеры, содержимое
экрана и сторонних окон, набираемый текст, имя профиля.
"""
from __future__ import annotations

import csv
import json
import platform
import sys
import threading
import time
import uuid
from pathlib import Path

FRAME_FIELDS = [
    "t", "session", "profile", "frame", "stage",
    "gx", "gy", "open", "gx_r", "gy_r", "gx_l", "gy_l", "quality_r", "quality_l",
    "yaw", "pitch", "roll", "tx", "ty", "scale",
    "raw_x", "raw_y", "filt_x", "filt_y", "gaze_state", "target_x", "target_y", "error_px",
    "ear_r", "ear_l", "blink_state", "action", "dwell_progress", "confidence", "tracking_ok",
    "n_faces", "fps", "frame_age_ms", "processing_ms", "filter", "model", "feature_set", "app_state",
]
EVENT_FIELDS = ["t", "session", "kind", "action", "gesture", "duration_ms", "latency_ms", "x", "y", "detail"]


def hardware_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "python": sys.version.split()[0]}
    for mod in ("mediapipe", "cv2", "numpy", "PySide6"):
        try:
            m = __import__(mod)
            info[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            info[mod] = None
    try:
        import os

        info["cpu_count"] = os.cpu_count()
    except Exception:  # noqa: BLE001
        pass
    return info


class ResearchLogger:
    def __init__(self, root: Path | str, consent: bool, profile_id: str = "", meta: dict | None = None,
                 session: str | None = None) -> None:
        if not consent:
            raise PermissionError("Запись исследовательских данных возможна только с согласия участника")
        self.session = session or time.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
        self.dir = Path(root) / self.session
        self.dir.mkdir(parents=True, exist_ok=True)
        self.profile = profile_id
        self.t0 = time.perf_counter()
        self.enabled = True
        self.stage = "session"
        self._lock = threading.Lock()
        self._ff = open(self.dir / "frames.csv", "w", newline="", encoding="utf-8")
        self._fw = csv.DictWriter(self._ff, FRAME_FIELDS, extrasaction="ignore")
        self._fw.writeheader()
        self._ef = open(self.dir / "events.csv", "w", newline="", encoding="utf-8")
        self._ew = csv.DictWriter(self._ef, EVENT_FIELDS, extrasaction="ignore")
        self._ew.writeheader()
        self.meta = {"session": self.session, "profile": profile_id, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "consent": True, "hardware": hardware_info(), **(meta or {})}
        self.write_json("meta.json", self.meta)
        self.n_frames = 0

    def rel(self, t: float) -> float:
        return round(t - self.t0, 4)

    def log_frame(self, row: dict) -> None:
        if not self.enabled:
            return
        row = dict(row)
        row["t"] = self.rel(row.get("t", time.perf_counter()))
        row["session"], row["profile"], row["stage"] = self.session, self.profile, self.stage
        with self._lock:
            self._fw.writerow({k: _fmt(v) for k, v in row.items()})
            self.n_frames += 1
            if self.n_frames % 300 == 0:
                self._ff.flush()

    def log_event(self, t: float, kind: str, **kw) -> None:
        if not self.enabled:
            return
        row = {"t": self.rel(t), "session": self.session, "kind": kind, **kw}
        with self._lock:
            self._ew.writerow({k: _fmt(v) for k, v in row.items()})
            self._ef.flush()

    def write_json(self, name: str, data) -> Path:
        p = self.dir / name
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")
        return p

    def close(self) -> None:
        with self._lock:
            if not self.enabled:
                return
            self.enabled = False
            self.meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.meta["frames"] = self.n_frames
            self._ff.close()
            self._ef.close()
        self.write_json("meta.json", self.meta)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.5g}"
    if v is None:
        return ""
    return v


def _json_default(o):
    try:
        import numpy as np

        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except Exception:  # noqa: BLE001
        pass
    return str(o)


def export_xlsx(session_dir: Path | str, dest: Path | str | None = None) -> Path:
    """CSV сеанса → XLSX (листы frames, events, meta). Требует openpyxl."""
    from openpyxl import Workbook

    sdir = Path(session_dir)
    dest = Path(dest) if dest else sdir / "session.xlsx"
    wb = Workbook()
    wb.remove(wb.active)
    for name in ("frames", "events"):
        f = sdir / f"{name}.csv"
        if not f.exists():
            continue
        ws = wb.create_sheet(name)
        with open(f, encoding="utf-8") as fh:
            for i, row in enumerate(csv.reader(fh)):
                ws.append([_num(c) for c in row] if i else row)
                if i > 200_000:
                    break
    meta = sdir / "meta.json"
    if meta.exists():
        ws = wb.create_sheet("meta")
        for k, v in json.loads(meta.read_text(encoding="utf-8")).items():
            ws.append([k, json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v])
    wb.save(dest)
    return dest


def _num(c: str):
    try:
        return float(c) if c not in ("",) else None
    except ValueError:
        return c
