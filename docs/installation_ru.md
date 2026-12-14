# Установка Gaze Mouse

## Системные требования

* Windows 10/11 (64-бит) или Linux x86_64 с glibc ≥ 2.28 (Ubuntu 20.04 и новее).
* Python 3.10–3.13 (рекомендуется **3.12**). Для готовой сборки Windows Python не нужен.
* Любая веб-камера (встроенная или USB), 640×480 и выше; рекомендуется 1280×720, 30 кадр/с.
* Процессор x86_64 не старше ~2015 г.; видеокарта и CUDA не нужны.
* Интернет — только при первой установке (зависимости и модель ≈ 3.6 МБ). После установки программа работает без сети.
* ≈ 1.5 ГБ на диске для окружения `.venv`.

## Windows

1. Установите Python 3.12 с <https://www.python.org/downloads/> и отметьте «Add python.exe to PATH».
2. Скачайте проект (`Code → Download ZIP`) и распакуйте в любую папку. Путь может содержать пробелы и русские буквы.
3. Дважды щёлкните **`start.bat`**. При первом запуске он:
   * найдёт Python 3.12 (или 3.11/3.13) через `py` или `PATH`;
   * создаст окружение `.venv` **в папке программы** (системный Python не меняется);
   * установит проверенные версии из `requirements.txt`;
   * скачает и проверит модель MediaPipe в `models/`;
   * запустит программу.
4. Если что-то пошло не так, окно не закроется, а подробности будут в `logs\start.log`.

Разрешите доступ к камере: «Параметры → Конфиденциальность и защита → Камера → Разрешить классическим приложениям доступ к камере».

> Состояние проверки: `start.bat` написан, но **на Windows в рамках этой работы не запускался** (среда разработки — Linux). Наличие колёс всех зависимостей для Windows x64 + Python 3.12 проверено командой `pip download --platform win_amd64`.

## Linux

```bash
sudo apt install python3.12 python3.12-venv libxcb-cursor0   # Ubuntu/Debian
./start.sh
```

`start.sh` выполняет те же шаги, что и `start.bat`. Проверено в Ubuntu 24.04 (Python 3.12.3) из каталога `/tmp/Проверка Gaze Mouse`: окружение создано, зависимости установлены, 151 тест пройден. Доступ к камере в Linux требует членства в группе `video`: `sudo usermod -aG video $USER` (затем выйти и войти снова).

### X11 и Wayland

* **X11** — управление курсором через расширение XTest (входит в состав X.Org). Ввод текста в другие программы — через `xdotool` (`sudo apt install xdotool`).
* **Wayland** — по соображениям безопасности программы не могут управлять чужим вводом. Варианты: войти в сеанс «на Xorg» (выбор на экране входа) или (экспериментально, не проверено) настроить `ydotool`:
  ```bash
  sudo apt install ydotool
  sudo systemctl enable --now ydotoold   # или запустить ydotoold вручную с доступом к /dev/uinput
  ```
  Демонстрации, клавиатура и рисование внутри программы работают в любом сеансе.
* Индикатор взгляда поверх экрана использует прозрачное окно; без композитного менеджера (редкие лёгкие оконные менеджеры) включается упрощённый индикатор-кольцо.

## Ручная установка (для разработчиков)

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt   # Windows: .venv\Scripts\pip
.venv/bin/python -m gazemouse.setup_model
.venv/bin/python -m gazemouse                    # интерфейс
.venv/bin/python -m gazemouse check              # камера + MediaPipe без интерфейса
.venv/bin/python -m gazemouse cameras            # список камер и реальных режимов
.venv/bin/python -m gazemouse --source synthetic --backend recording   # без камеры и без управления мышью
```

Если модель не скачивается (корпоративная сеть), скачайте файл
<https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task>
и положите в папку `models/` рядом с `start.bat`.

## Сборка без Python (Windows)

```bash
pip install -r requirements-dev.txt
python -m gazemouse.setup_model
pyinstaller packaging/gazemouse.spec --noconfirm
dist\GazeMouse\GazeMouse.exe selftest     # самопроверка сборки
```

Сборка автоматизирована в GitHub Actions (`.github/workflows/ci.yml`, задание `windows-build`), архив публикуется как артефакт `GazeMouse-windows`.

> Состояние проверки: сборка PyInstaller **для Linux** выполнена и запущена из каталога с пробелами и кириллицей (самопроверка, интерфейс с синтетическим источником). **Windows-сборка не запускалась** в рамках этой работы; конфигурация и проверка `selftest` в CI подготовлены, но до первого успешного прогона CI работоспособность exe не подтверждена.

Лицензия модели: карточки моделей MediaPipe ссылаются на Apache License 2.0; перед публичным распространением сборки с вложенной моделью перепроверьте условия на странице модели (см. [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)).
