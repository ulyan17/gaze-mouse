#!/usr/bin/env bash
# Gaze Mouse — запуск в Linux.
# Создаёт локальное окружение .venv (глобальное окружение не меняется), устанавливает
# проверенные зависимости, проверяет модель MediaPipe и запускает программу.
# Ошибки записываются в logs/start.log.
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1
export PYTHONUTF8=1
mkdir -p logs
LOG="$PWD/logs/start.log"
echo "==== $(date) ====" >> "$LOG"
VPY="$PWD/.venv/bin/python"

fail() {
  echo
  echo "Ошибка: $1"
  echo "Подробности: $LOG"
  exit 1
}

need_install=1
if [ -x "$VPY" ] && "$VPY" -c "import gazemouse, mediapipe, cv2, PySide6" >>"$LOG" 2>&1; then
  need_install=0
fi

if [ "$need_install" = 1 ]; then
  if [ ! -x "$VPY" ]; then
    PY=""
    for c in python3.12 python3.11 python3.13 python3; do
      if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)' 2>/dev/null; then
        PY="$c"; break
      fi
    done
    [ -n "$PY" ] || fail "не найден Python 3.10–3.13 (установите python3.12 и python3.12-venv)"
    echo "Используется: $PY"
    "$PY" -m venv .venv >>"$LOG" 2>&1 || fail "не удалось создать .venv (установите пакет python3-venv)"
  fi
  echo "Установка зависимостей (первый запуск занимает несколько минут)…"
  "$VPY" -m pip install --upgrade pip >>"$LOG" 2>&1
  "$VPY" -m pip install -r requirements.txt >>"$LOG" 2>&1 || fail "не удалось установить зависимости"
fi

"$VPY" -m gazemouse.setup_model >>"$LOG" 2>&1 || fail "не удалось подготовить модель MediaPipe"

if [ "${XDG_SESSION_TYPE:-}" = "wayland" ]; then
  echo "Сеанс Wayland: управление системным курсором ограничено (см. docs/installation_ru.md)."
fi
echo "Запуск Gaze Mouse…"
"$VPY" -m gazemouse "$@" 2>>"$LOG" || fail "программа завершилась с ошибкой"
