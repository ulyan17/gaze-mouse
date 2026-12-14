# Архитектура Gaze Mouse 2.0

## Структура пакета

Пакет сохранил имя `gazemouse` исходного проекта (на него ссылаются команды запуска и документация), но разделён на независимые подпакеты. Ориентировочная структура из ТЗ (`src/gaze_mouse/...`) не копировалась буквально: отдельный уровень `src/` и переименование пакета не дают технической выгоды и сломали бы совместимость; пустые каталоги не создавались.

```
gazemouse/
  __main__.py          CLI: интерфейс (по умолчанию), check, cameras, selftest
  config.py            настройки по разделам с проверкой типов и диапазонов
  paths.py             пользовательские каталоги, ресурсы, поиск модели
  setup_model.py       загрузка и проверка модели MediaPipe
  engine.py            конвейер обработки (отдельный поток), снимки состояния, события
  filtering.py         EMA, адаптивное EMA, One Euro, Калман, стабилизатор
  safety.py            состояния приложения и правила безопасности
  profiles.py          персональные профили
  simulation.py        геометрический «виртуальный пользователь» для тестов
  vision/              камера, детектор MediaPipe, ориентиры, геометрия глаз,
                       поза головы, качество съёмки, уточнение зрачка
  gaze/                признаки A/B/C, регрессионные модели, калибровка
  gestures/            автомат моргания, калибровка моргания, удержание взгляда
  control/             мониторы, бэкенды ОС (Win32/X11/ydotool/тестовый),
                       действия мыши, глобальная аварийная клавиша
  research/            метрики, протоколы испытаний, журнал, графики, эксперименты
  textinput/           логика виртуальной клавиатуры
  ui/                  интерфейс PySide6 (окна, страницы, виджеты, темы, звуки)
  resources/           словари подсказок, задания для тренировки
tests/                 автоматические тесты (pytest)
tools/                 скриншоты, эксперименты, профилирование, длительный тест
packaging/             сборка PyInstaller
benchmarks/results/    результаты замеров и вычислительных экспериментов
docs/                  документация
```

## Потоки и независимость компонентов

```mermaid
flowchart LR
    subgraph T1[Поток захвата]
      CAM[FrameSource<br/>камера / видео / симулятор] -->|последний кадр| BUF[(Frame)]
    end
    subgraph T2[Поток конвейера GazeEngine]
      BUF --> DET[Детектор<br/>MediaPipe / симулятор]
      DET --> EYE[measure_face<br/>глаза + поза]
      EYE --> Q[QualityMonitor]
      EYE --> FEAT[raw_row → признаки]
      FEAT --> MAP[GazeMapper]
      MAP --> STAB[GazeStabilizer]
      EYE --> BLINK[BlinkStateMachine]
      STAB --> DWELL[DwellDetector]
      STAB & BLINK & DWELL --> SAFE[SafetySupervisor]
      SAFE --> CTRL[MouseController]
      CTRL --> OS[MouseBackend<br/>Win32 / X11 / ydotool / тестовый]
      STAB & BLINK & SAFE --> SNAP[(Snapshot + события)]
    end
    subgraph T3[Поток интерфейса Qt]
      SNAP -->|QTimer 33 мс| UI[AppController → окна]
      UI -->|post команды| T2
    end
    HK[Поток глобальной клавиши] -->|emergency_stop| SAFE
```

* **Захват** не знает о распознавании; хранит только последний кадр, задержка не накапливается.
* **Конвейер** не зависит от Qt: тот же код работает в тестах в «виртуальном времени» (`engine.process(frame)` без потока).
* **Интерфейс** только читает снимки и отправляет команды (`engine.post`). Тяжёлых вычислений в потоке интерфейса нет, поэтому он не зависает при обработке видео.
* **Аварийная остановка** выполняется из любого потока: `SafetySupervisor` потокобезопасен, освобождение кнопок мыши идёт под блокировкой бэкенда. Глобальная клавиша работает в собственном потоке со своим циклом сообщений (`RegisterHotKey` / `XGrabKey`) и не зависит от обработки видео.
* **Тестирование без камеры**: `SyntheticSource` + `SimulatedDetector` заменяют камеру и MediaPipe; `RecordingBackend` заменяет системную мышь.

## Путь обработки кадра

| № | Этап | Модуль |
|---|---|---|
| 1 | Получение изображения, отметка времени, пропуски, переподключение | `vision/camera.py` |
| 2 | Обнаружение лица (до двух лиц) | `vision/detector.py` |
| 3 | Ориентиры глаз (индексы MediaPipe) | `vision/landmarks.py` |
| 4 | Центр и радиус радужки, раскрытие, EAR, качество | `vision/eye.py` |
| 5 | Признаки направления взгляда A/B/C | `gaze/features.py` |
| 6 | Поза головы, отклонение от калибровочной позы | `vision/head_pose.py`, `gaze/features.py` |
| 7 | Признаки → экран (персональная модель) | `gaze/models.py`, `gaze/calibration.py:GazeMapper` |
| 8 | Сглаживание, выбросы, фиксация/саккада | `filtering.py` |
| 9 | Моргание и жесты | `gestures/blink.py` |
| 10 | Действие мыши (с учётом безопасности) | `control/actions.py`, `safety.py` |
| 11 | Передача события ОС | `control/backends.py` |
| 12 | Визуализация | `ui/*` |

## Состояния приложения

```mermaid
stateDiagram-v2
    [*] --> PREVIEW
    PREVIEW --> CALIBRATION
    CALIBRATION --> PREVIEW
    PREVIEW --> DEMO
    DEMO --> PREVIEW
    PREVIEW --> VALIDATION: протокол испытаний
    VALIDATION --> PREVIEW
    PREVIEW --> COUNTDOWN: «Начать управление»
    COUNTDOWN --> ACTIVE: отсчёт истёк
    COUNTDOWN --> PREVIEW: лицо потеряно
    ACTIVE --> TRACKING_LOST: нет лица / несколько лиц / устаревший кадр
    TRACKING_LOST --> ACTIVE: 700 мс устойчивого отслеживания
    ACTIVE --> PAUSED: пауза / физическая мышь / серия кликов
    PAUSED --> COUNTDOWN: «Продолжить»
    ACTIVE --> PREVIEW: «Стоп» / аварийная клавиша
    ACTIVE --> DEVICE_ERROR: камера недоступна
    DEVICE_ERROR --> PREVIEW: камера вернулась
```

При любом выходе из `ACTIVE` нажатые кнопки отпускаются, перетаскивание и прокрутка отменяются.

## Хранение данных

| Данные | Где | В Git |
|---|---|---|
| Настройки | `%APPDATA%\GazeMouse\settings.json` / `~/.local/share/gazemouse/settings.json` | нет |
| Профили | `…/profiles/*.json` | нет |
| Исследования | `…/research/<сеанс>/` | нет |
| Тексты и рисунки пользователя | `Документы/GazeMouse` | нет |
| Модель MediaPipe | `models/face_landmarker.task` | нет (скачивается) |
| Результаты синтетических экспериментов и замеров | `benchmarks/results/` | да (персональных данных нет) |
