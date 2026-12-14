"""Загрузка и проверка модели MediaPipe Face Landmarker.

    python -m gazemouse.setup_model           # скачать, если модели нет
    python -m gazemouse.setup_model --check   # только проверить

Модель скачивается с официального адреса Google при установке (а не при
каждом запуске), сохраняется в ``models/face_landmarker.task`` и проверяется:
размер, структура архива .task (должны быть face_detector.tflite и
face_landmarks_detector.tflite) и SHA-256. Ожидаемая сумма взята из открытого
обсуждения на форуме Google AI Edge (ноябрь 2026); при расхождении выводится
предупреждение — файл не используется вслепую, но и не удаляется, чтобы его
можно было проверить вручную.

Лицензия: карточки моделей MediaPipe ссылаются на Apache License 2.0. Модель
не хранится в Git-репозитории; перед публичным распространением сборки с
вложенной моделью следует перепроверить условия на странице модели.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

from .paths import MODEL_FILENAME, MODEL_MIN_BYTES, MODEL_URL, find_model, project_dir

EXPECTED_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
REQUIRED_MEMBERS = ("face_detector.tflite", "face_landmarks_detector.tflite")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path) -> tuple[bool, list[str]]:
    notes = []
    if not path.is_file() or path.stat().st_size < MODEL_MIN_BYTES:
        return False, [f"Файл модели отсутствует или слишком мал: {path}"]
    if not zipfile.is_zipfile(path):
        return False, ["Файл модели повреждён (не является архивом .task)"]
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
    missing = [m for m in REQUIRED_MEMBERS if m not in names]
    if missing:
        return False, [f"В архиве модели нет: {', '.join(missing)}"]
    digest = sha256(path)
    notes.append(f"SHA-256: {digest}")
    if digest != EXPECTED_SHA256:
        notes.append("Внимание: контрольная сумма отличается от ожидаемой для версии float16/1. "
                     "Проверьте источник файла.")
    return True, notes


def download(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print(f"Скачивание модели MediaPipe ({MODEL_URL})…")

    def hook(blocks, bs, total):
        if total > 0:
            done = min(100, blocks * bs * 100 // total)
            print(f"\r  {done:3d} %", end="", flush=True)

    urllib.request.urlretrieve(MODEL_URL, tmp, hook)
    print()
    tmp.replace(dest)
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Модель MediaPipe Face Landmarker")
    ap.add_argument("--check", action="store_true", help="только проверить наличие и целостность")
    a = ap.parse_args(argv)
    path = find_model()
    if path is None and a.check:
        print("Модель не найдена. Запустите: python -m gazemouse.setup_model")
        return 1
    if path is None:
        try:
            path = download(project_dir() / "models" / MODEL_FILENAME)
        except OSError as exc:
            print(f"Не удалось скачать модель ({exc.__class__.__name__}: {exc}).\n"
                  f"Скачайте вручную: {MODEL_URL}\nи положите в папку: {project_dir() / 'models'}")
            return 2
    ok, notes = verify(path)
    print(("Модель в порядке: " if ok else "Модель НЕ прошла проверку: ") + str(path))
    for n in notes:
        print("  " + n)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
