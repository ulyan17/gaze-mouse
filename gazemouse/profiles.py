"""Персональные профили: калибровка взгляда, калибровка моргания, индивидуальные параметры.

Профили — JSON-файлы в пользовательском каталоге (``paths.profiles_dir()``),
в Git не попадают. Запись атомарная. При загрузке проверяется формат; при
смене монитора, разрешения, масштаба или камеры профиль помечается как
требующий проверки (:meth:`Profile.compatibility`).

В журналы исследований попадает только обезличенный идентификатор профиля
(:meth:`Profile.anonymous_id`), но не имя.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import atomic_write_json

PROFILE_VERSION = 2


class ProfileError(ValueError):
    pass


@dataclass
class Profile:
    id: str
    name: str
    created: str
    updated: str
    version: int = PROFILE_VERSION
    calibration: dict | None = None        # GazeMapper + метаданные
    blink: dict | None = None              # BlinkCalibrationResult
    overrides: dict = field(default_factory=dict)  # индивидуальные параметры (схема, удержание, фильтр)

    @classmethod
    def new(cls, name: str) -> "Profile":
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        return cls(uuid.uuid4().hex, name.strip() or "Профиль", now, now)

    @property
    def calibrated(self) -> bool:
        return bool(self.calibration and self.calibration.get("mapper"))

    def anonymous_id(self) -> str:
        return hashlib.sha256(("gazemouse:" + self.id).encode()).hexdigest()[:12]

    def mapper(self):
        from .gaze.calibration import GazeMapper

        if not self.calibrated:
            return None
        try:
            return GazeMapper.from_dict(self.calibration["mapper"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ProfileError(f"Данные калибровки повреждены ({exc.__class__.__name__})") from exc

    def blink_levels(self):
        from .gestures.blink_calibration import BlinkCalibrationResult

        if not self.blink:
            return None
        try:
            return BlinkCalibrationResult.from_dict(self.blink)
        except (KeyError, TypeError, ValueError):
            return None

    def set_calibration(self, mapper, result: dict, monitor, camera_info: dict, settings_snapshot: dict) -> None:
        self.calibration = {
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mapper": mapper.to_dict(),
            "metrics": {k: result.get(k) for k in ("stats", "hit_rate", "hit_ci95", "radius", "failures",
                                                   "n_targets", "model", "feature_set", "seed")},
            "validation_items": result.get("items", []),
            "calibration_points": result.get("calibration_points", []),
            "monitor": monitor.to_dict(),
            "camera": {k: camera_info.get(k) for k in ("index", "width", "height", "backend")},
            "settings": settings_snapshot,
        }
        self.touch()

    def touch(self) -> None:
        self.updated = time.strftime("%Y-%m-%d %H:%M:%S")

    def compatibility(self, monitor, camera_info: dict | None) -> list[str]:
        """Причины, по которым сохранённая калибровка может не подходить к текущей конфигурации."""
        if not self.calibrated:
            return ["Профиль не откалиброван"]
        out = []
        m = self.calibration.get("monitor", {})
        if monitor is not None:
            if (m.get("width"), m.get("height")) != (monitor.width, monitor.height):
                out.append(f"Изменилось разрешение экрана ({m.get('width')}×{m.get('height')} → "
                           f"{monitor.width}×{monitor.height})")
            if abs(float(m.get("scale", 1.0)) - monitor.scale) > 0.01:
                out.append(f"Изменился масштаб интерфейса ({float(m.get('scale', 1)) * 100:.0f} % → {monitor.scale * 100:.0f} %)")
            if m.get("id") and m.get("id") != monitor.id:
                out.append("Выбран другой монитор")
            if (m.get("x"), m.get("y")) != (monitor.x, monitor.y):
                out.append("Изменилось расположение мониторов")
        c = self.calibration.get("camera", {})
        if camera_info:
            if c.get("index") is not None and camera_info.get("index") is not None and c.get("index") != camera_info.get("index"):
                out.append("Выбрана другая камера")
            if c.get("width") and camera_info.get("width") and (c.get("width"), c.get("height")) != (
                    camera_info.get("width"), camera_info.get("height")):
                out.append(f"Изменилось разрешение камеры ({c.get('width')}×{c.get('height')} → "
                           f"{camera_info.get('width')}×{camera_info.get('height')})")
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        if not isinstance(d, dict):
            raise ProfileError("Файл профиля имеет неверный формат")
        for k in ("id", "name", "created", "updated"):
            if not isinstance(d.get(k), str) or not d.get(k):
                raise ProfileError(f"В профиле нет обязательного поля «{k}»")
        ver = d.get("version", 1)
        if not isinstance(ver, int) or ver > PROFILE_VERSION:
            raise ProfileError("Профиль создан более новой версией программы")
        cal = d.get("calibration")
        if cal is not None and not isinstance(cal, dict):
            raise ProfileError("Раздел калибровки повреждён")
        p = cls(d["id"], d["name"], d["created"], d["updated"], PROFILE_VERSION, cal,
                d.get("blink") if isinstance(d.get("blink"), dict) else None,
                d.get("overrides") if isinstance(d.get("overrides"), dict) else {})
        if p.calibrated:
            p.mapper()  # проверка, что модель читается
        return p


class ProfileStore:
    def __init__(self, directory: Path | str | None = None) -> None:
        from .paths import profiles_dir

        self.dir = Path(directory) if directory else profiles_dir()
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, pid: str) -> Path:
        if not pid or any(c in pid for c in "/\\.:"):
            raise ProfileError("Неверный идентификатор профиля")
        return self.dir / f"{pid}.json"

    def list(self) -> list[Profile]:
        out = []
        for f in sorted(self.dir.glob("*.json")):
            try:
                out.append(Profile.from_dict(json.loads(f.read_text(encoding="utf-8"))))
            except (OSError, ValueError, ProfileError):
                continue
        return sorted(out, key=lambda p: p.name.lower())

    def broken(self) -> list[Path]:
        bad = []
        for f in sorted(self.dir.glob("*.json")):
            try:
                Profile.from_dict(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError, ProfileError):
                bad.append(f)
        return bad

    def load(self, pid: str) -> Profile:
        path = self._path(pid)
        try:
            return Profile.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError as exc:
            raise ProfileError("Профиль не найден") from exc
        except (OSError, json.JSONDecodeError) as exc:
            raise ProfileError("Файл профиля повреждён") from exc

    def save(self, p: Profile) -> Path:
        path = self._path(p.id)
        atomic_write_json(path, p.to_dict())
        return path

    def create(self, name: str) -> Profile:
        p = Profile.new(self.unique_name(name))
        self.save(p)
        return p

    def unique_name(self, name: str) -> str:
        names = {p.name for p in self.list()}
        base = name.strip() or "Профиль"
        if base not in names:
            return base
        i = 2
        while f"{base} ({i})" in names:
            i += 1
        return f"{base} ({i})"

    def rename(self, pid: str, name: str) -> Profile:
        p = self.load(pid)
        name = name.strip()
        if not name:
            raise ProfileError("Имя профиля не может быть пустым")
        p.name = name
        p.touch()
        self.save(p)
        return p

    def delete(self, pid: str) -> None:
        path = self._path(pid)
        if path.exists():
            path.unlink()

    def export(self, pid: str, dest: Path | str) -> Path:
        dest = Path(dest)
        atomic_write_json(dest, self.load(pid).to_dict())
        return dest

    def import_file(self, src: Path | str) -> Profile:
        try:
            data = json.loads(Path(src).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ProfileError("Не удалось прочитать файл профиля") from exc
        p = Profile.from_dict(data)
        if self._path(p.id).exists():
            p.id = uuid.uuid4().hex
        p.name = self.unique_name(p.name)
        self.save(p)
        return p
