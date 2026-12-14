# -*- mode: python ; coding: utf-8 -*-
"""Сборка PyInstaller (папка с исполняемым файлом, Python не требуется).

    pip install pyinstaller==6.22.3
    python -m gazemouse.setup_model          # модель попадёт в сборку из models/
    pyinstaller packaging/gazemouse.spec --noconfirm

Результат: dist/GazeMouse/GazeMouse(.exe). Проверка сборки: GazeMouse selftest.
"""
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).resolve().parent
datas = [(str(ROOT / "gazemouse" / "resources"), "gazemouse/resources")]
datas += collect_data_files("mediapipe")
binaries = collect_dynamic_libs("mediapipe")
model = ROOT / "models" / "face_landmarker.task"
if model.exists():
    datas.append((str(model), "models"))
else:
    print("ВНИМАНИЕ: модель MediaPipe не найдена — сборка будет без неё (python -m gazemouse.setup_model)")
for lic in ("LICENSE", "THIRD_PARTY_LICENSES.md"):
    if (ROOT / lic).exists():
        datas.append((str(ROOT / lic), "."))

a = Analysis(
    [str(ROOT / "main.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=["PySide6.QtMultimedia", "gazemouse.ui.app", "gazemouse.setup_model"],
    excludes=["tkinter", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.Qt3DCore",
              "PySide6.QtQuick3D", "scipy", "sklearn", "IPython", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="GazeMouse", console=False,
          disable_windowed_traceback=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name="GazeMouse")
