# Руководство разработчика Gaze Mouse 2.0

Документ для тех, кто будет развивать программу или повторять эксперименты. Пользовательские инструкции — в [user_guide_ru.md](user_guide_ru.md), устройство системы — в [architecture_ru.md](architecture_ru.md), формулы — в [mathematical_model_ru.md](mathematical_model_ru.md).

## 1. Рабочее окружение

```bash
git clone https://github.com/ulyan17/gaze-mouse.git
cd gaze-mouse
git switch feature/gaze-mouse-v2
python3.12 -m venv .venv
. .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt  # программа + pytest, PyInstaller, python-docx, SciPy, Plotly
python -m gazemouse.setup_model      # модель MediaPipe Face Landmarker → models/
python -m pytest -q
```

`requirements.txt` содержит только зависимости программы с закреплёнными версиями. SciPy и Plotly нужны **только** инструментам экспериментов и отчётов (`requirements-dev.txt`); сама программа их не импортирует.

Запуск без камеры и без управления системным курсором:

```bash
python -m gazemouse --source synthetic --backend recording
```

`synthetic` — геометрический симулятор пользователя вместо камеры; `recording` — бэкенд, который записывает события мыши в память и не двигает системный курсор. Этот режим используется при разработке, в тестах и для снимков экрана.

## 2. Устройство кода

| Подпакет | Назначение | Ключевые объекты |
|---|---|---|
| `gazemouse/vision` | захват, детектор, геометрия глаз, поза головы, качество | `measure_face`, `_measure_eye`, `estimate_head_pose`, `QualityMonitor` |
| `gazemouse/gaze` | признаки, регрессия, калибровка | `raw_row`, `features_from_raw`, `Regressor`, `select_model`, `CalibrationSession`, `GazeMapper` |
| `gazemouse/filtering.py` | фильтры и стабилизатор фиксаций | `OneEuro2D`, `Kalman2D`, `AdaptiveEMA`, `GazeStabilizer` |
| `gazemouse/gestures` | моргание, калибровка моргания, удержание | `BlinkStateMachine`, `BlinkCalibration`, `DwellDetector` |
| `gazemouse/control` | мониторы, бэкенды ОС, действия, глобальная клавиша | `MouseController`, `Win32Backend`, `X11Backend`, `RecordingBackend` |
| `gazemouse/engine.py` | конвейер в отдельном потоке | `GazeEngine.process`, `Snapshot` |
| `gazemouse/safety.py` | состояния и правила безопасности | `SafetySupervisor`, `AppState` |
| `gazemouse/research` | метрики, протоколы, журнал, графики | `hit_rate`, `wilson_ci`, `poisson_rate_ci`, `AccuracyProtocol` |
| `gazemouse/ui` | интерфейс PySide6 | `MainWindow`, `AppController`, страницы, `GazeTarget`, `GazeRouter`, `DwellButton` |
| `gazemouse/simulation.py` | виртуальный пользователь | `SimulatedUser`, `offline_frames`, `SyntheticSource` |

Правила, которые важно сохранить:

1. **Конвейер не зависит от Qt.** `GazeEngine.process(frame)` вызывается и в потоке, и синхронно в тестах; новый код в конвейере не должен импортировать PySide6.
2. **Время — монотонное**, интервалы между кадрами берутся фактические (`Δt` из меток времени), а не номинальные 1/FPS.
3. **Ни одного действия мыши без явного включения.** Новые действия проходят через `SafetySupervisor` и `MouseController`; бэкенд отпускает кнопки при остановке.
4. **Персональные данные не покидают компьютер** и не попадают в Git: `.gitignore` исключает профили, журналы, кадры и видео.

## 3. Как добавить…

**Фильтр.** Класс с методами `reset()` и `__call__(x, y, t) -> (x, y)` в `filtering.py`, ветка в `make_filter`, поле метода в `FilterSettings` (`config.py`), пункт в настройках интерфейса. Добавьте тест в `tests/test_filtering.py` (дрожание на фиксации, реакция на скачок, переменная частота кадров) и конфигурацию в `benchmarks/scripts/studies/s_filters.py`.

**Регрессионную модель.** Ветка `kind` в `gaze/models.py:_design` или `Regressor.fit/predict`, кандидаты в `candidates()`, сериализация в `to_dict/from_dict`. Выбор между моделями делает `select_model` перекрёстной проверкой с исключением целой калибровочной точки; не используйте проверку по отдельным кадрам — кадры одной фиксации коррелированы.

**Жест.** Новый класс эпизода в `BlinkStateMachine.classify`, отображение на действие в `_map`, пороги в `BlinkSettings`, тесты в `tests/test_blink.py` (обязательно: естественные моргания не дают действий; потеря лица посреди эпизода отменяет жест).

**Страницу интерфейса.** Модуль в `gazemouse/ui/pages/`, регистрация в `MainWindow`; элементы, которые нужно выбирать взглядом, — `DwellButton` или собственные наследники `GazeTarget` (их обходит `GazeRouter`); тест открытия страницы в `tests/test_gui.py`.

## 4. Тесты

```bash
python -m pytest -q                                   # все тесты
QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_gui.py
python -m gazemouse selftest                          # самопроверка установленной программы или сборки
```

Тесты не требуют камеры, модели MediaPipe и реальной мыши. Состав — [testing_ru.md](testing_ru.md). Прохождение тестов подтверждает поведение кода на контролируемых данных и **не подтверждает** точность отслеживания реального взгляда.

## 5. Вычислительные эксперименты

```bash
python tools/reproduce_experiments.py --quick        # проверка, 4–6 «испытуемых»
python tools/reproduce_experiments.py --full         # 30 «испытуемых» на исследование
python tools/reproduce_experiments.py --full --only filters blink
python tools/generate_figures.py --all               # рисунки 01–55 + дополнительные
python tools/build_interactive_report.py             # docs/interactive_report.html
python tools/validate_readme.py --report             # согласованность README с данными
./run_experiments.sh                                 # всё вместе (Windows: run_experiments.bat)
```

| Каталог | Содержимое |
|---|---|
| `benchmarks/scripts/studies/` | исследования: `s_core` (точность, модели, калибровка), `s_head`, `s_filters`, `s_blink`, `s_robustness`, `s_ablation`, `s_performance`; общий код `common.py`, статистика `stats.py` |
| `benchmarks/scripts/figs/` | построение рисунков по сохранённым таблицам; стиль и реестр — `style.py` |
| `benchmarks/results/studies/<исследование>/` | таблицы CSV и `meta.json` (зёрна, параметры, окружение, коммит) |
| `benchmarks/statistics/readme_numbers.json` | числа, которые README берёт из данных (проверяются `validate_readme.py`) |
| `benchmarks/figures/{svg,pdf,png300}/` | рисунки для публикаций (SVG, PDF, PNG 300 dpi; хранятся в Git, повторное построение не меняет файлы) |
| `docs/assets/figures/` | рисунки PNG 150 dpi для README и реестр `registry.json` |

Принципы, которые обязательны для новых исследований:

* единица анализа — «испытуемый»; зёрна оценки — `EVAL_SEEDS` (100–129), подбора параметров — `TUNE_SEEDS` (500–509); параметры подбираются только на `TUNE_SEEDS`;
* каждый рисунок и таблица получают пометку «Вычислительный эксперимент. Синтетические данные»;
* числа в README не вписываются вручную: значение записывается в `REG.num(...)` при построении рисунка, а в тексте помечается `<!--n:ключ-->значение`;
* замеры производительности (`s_performance`) запускаются отдельно от остальных расчётов, чтобы параллельные процессы не искажали время.

## 6. Снимки экрана и анимации

```bash
xvfb-run -s "-screen 0 1920x1080x24" python tools/make_screenshots.py --out docs/screenshots
xvfb-run -s "-screen 0 1920x1080x24" python tools/make_animations.py
python tools/render_diagrams.py                      # схемы из docs/assets/diagrams/src (Graphviz) и баннер
```

Снимки — реальные окна программы с синтетическим источником кадров и тестовым бэкендом мыши; анимации подписаны как симуляция. Схемы хранятся в редактируемом виде (`.dot`) и пересобираются командой выше.

## 7. Сборка

```bash
pyinstaller packaging/gazemouse.spec --noconfirm
dist/GazeMouse/GazeMouse selftest
```

Сборка для Windows описана в `.github/workflows/ci.yml` (задание `windows-build`); на Windows в рамках этой работы она не выполнялась.

## 8. Данные и конфиденциальность

В репозиторий не добавляются: видео и кадры с камеры, изображения лиц, профили и калибровки пользователей, журналы исследований, медицинские сведения, файлы `.env` и ключи. Исследовательский журнал программы создаётся только после отметки согласия участника и хранится в пользовательском каталоге (`GAZEMOUSE_HOME`), вне репозитория.

## 9. Ветки и коммиты

* Работа ведётся в ветке `feature/gaze-mouse-v2`; `main` не изменяется до рецензирования.
* История не переписывается, принудительная отправка не используется.
* Один коммит — одно логическое изменение; сообщение описывает, что и зачем изменено.
